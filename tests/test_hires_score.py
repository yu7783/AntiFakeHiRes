"""Tests for strict 10,000-point HiRes Score system and enhanced diagnosis forensics."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

from antifakehires.analyzer.hires_score import HIRES_PILLAR_MAX, HIRES_SCORE_MAX
from antifakehires.analyzer.pipeline import analyze_file
from antifakehires.config import resolve_ffmpeg_binaries
from antifakehires.models import AppSettings, Verdict
from test_forensics import _make_rich_signal


def _make_dynamic_hires(
    sr: int,
    max_freq_hz: float,
    duration_sec: float = 5.5,
    noise_amp: float = 1e-7,
    target_peak: float = 0.72,
    seed: int = 21,
) -> np.ndarray:
    """Create a wide-dynamic-range, low-noise stereo signal with musical harmonics."""
    sig = _make_rich_signal(
        sr,
        duration_sec=duration_sec,
        max_freq_hz=max_freq_hz,
        noise_amp=0.0,
        seed=seed,
    )
    n = len(sig)
    t = np.arange(n, dtype=np.float64) / float(sr)
    # Build loud transient bursts + quiet passages so DR >= 12 dB and LRA >= 4 LU
    macro_env = np.where(t < duration_sec * 0.48, 0.22, 0.95)
    burst = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 1.4 * t)) ** 4
    # Include a 0.35s quiet tail so 50ms frame noise floor reflects the true quantization floor
    macro_env[-int(0.35 * sr) :] = 0.0
    out = sig * (macro_env * burst)[:, None]
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out *= target_peak / peak
    if noise_amp > 0:
        rng = np.random.default_rng(seed + 1)
        out += rng.normal(0.0, noise_amp, out.shape)
    return np.clip(out, -0.99, 0.99)


class HiResScoreAndDiagnosisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.settings = AppSettings(fft_size=4096)
        cls.ffmpeg_cmd, _ = resolve_ffmpeg_binaries(cls.settings)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_strict_hires_score_monotonic_calibration(self) -> None:
        # 1. Ultimate 24/192 dynamic reference (harmonics up to 76 kHz so floor band >=82k remains clean)
        p192 = self.dir / "ref_24_192.flac"
        s192 = _make_dynamic_hires(192000, max_freq_hz=76000.0, duration_sec=5.5, noise_amp=5e-8)
        sf.write(p192, s192, 192000, subtype="PCM_24")
        r192 = analyze_file(str(p192), self.settings)
        self.assertEqual(r192.diagnosis.verdict, Verdict.AUTHENTIC_HIRES)
        self.assertGreaterEqual(r192.diagnosis.hires_score, 8000)
        self.assertLess(r192.diagnosis.hires_score, HIRES_SCORE_MAX)
        self.assertIn(r192.diagnosis.hires_grade, ("SSS", "SS", "S"))
        self.assertEqual(set(r192.diagnosis.hires_score_breakdown.keys()), set(HIRES_PILLAR_MAX.keys()))

        # 2. Genuine 24/96 clean dynamic master (should NOT approach 9500+)
        p96 = self.dir / "ref_24_96.flac"
        s96 = _make_dynamic_hires(96000, max_freq_hz=42000.0, duration_sec=5.5, noise_amp=1e-7)
        sf.write(p96, s96, 96000, subtype="PCM_24")
        r96 = analyze_file(str(p96), self.settings)
        self.assertEqual(r96.diagnosis.verdict, Verdict.AUTHENTIC_HIRES)
        self.assertGreaterEqual(r96.diagnosis.hires_score, 6200)
        self.assertLess(r96.diagnosis.hires_score, 9500)
        self.assertGreater(r192.diagnosis.hires_score, r96.diagnosis.hires_score)

        # 3. Genuine 24/96 loudness-war hard-clipped master (substantially lower score than dynamic 24/96)
        p96_clip = self.dir / "clip_24_96.wav"
        s96_raw = _make_rich_signal(96000, duration_sec=5.5, max_freq_hz=42000.0, noise_amp=1e-6)
        s96_clip = np.clip(s96_raw * 6.5, -1.0, 1.0)
        sf.write(p96_clip, s96_clip, 96000, subtype="PCM_24")
        r96_clip = analyze_file(str(p96_clip), self.settings)
        self.assertGreater(r96.diagnosis.hires_score - r96_clip.diagnosis.hires_score, 900)

        # 4. Genuine 16/44.1 CD FLAC
        p_cd = self.dir / "ref_16_44.flac"
        s_cd = _make_dynamic_hires(44100, max_freq_hz=20500.0, duration_sec=5.0, noise_amp=1e-5)
        sf.write(p_cd, s_cd, 44100, subtype="PCM_16")
        r_cd = analyze_file(str(p_cd), self.settings)
        self.assertEqual(r_cd.diagnosis.verdict, Verdict.AUTHENTIC_CD)
        self.assertGreaterEqual(r_cd.diagnosis.hires_score, 2800)
        self.assertLessEqual(r_cd.diagnosis.hires_score, 5200)
        self.assertGreater(r96.diagnosis.hires_score, r_cd.diagnosis.hires_score)

        # 5. Fake Hi-Res (16/44.1 -> 24/96 upsample)
        p_fake = self.dir / "fake_44_to_96.flac"
        up96 = resample_poly(s_cd, 320, 147, axis=0, window=("kaiser", 12.0))
        sf.write(p_fake, up96, 96000, subtype="PCM_24")
        r_fake = analyze_file(str(p_fake), self.settings)
        self.assertEqual(r_fake.diagnosis.verdict, Verdict.FAKE_HIRES)
        self.assertLessEqual(r_fake.diagnosis.hires_score, 2800)
        self.assertGreater(r_cd.diagnosis.hires_score, r_fake.diagnosis.hires_score)

        # 6. Silent WAV -> 0 / F
        p_sil = self.dir / "silent.wav"
        sf.write(p_sil, np.zeros((44100, 2), dtype=np.float64), 44100, subtype="PCM_16")
        r_sil = analyze_file(str(p_sil), self.settings)
        self.assertEqual(r_sil.diagnosis.hires_score, 0)
        self.assertEqual(r_sil.diagnosis.hires_grade, "F")

    def test_lossy_transcode_hires_score_cap(self) -> None:
        if not self.ffmpeg_cmd:
            self.skipTest("ffmpeg unavailable")
        src = self.dir / "src_mp3.wav"
        mp3 = self.dir / "enc128.mp3"
        flac = self.dir / "trans_mp3_96.flac"
        sig = _make_rich_signal(44100, duration_sec=4.0, max_freq_hz=20500.0, noise_amp=0.0)
        sf.write(src, sig, 44100, subtype="PCM_16")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        subprocess.run(
            [self.ffmpeg_cmd, "-y", "-v", "error", "-i", str(src), "-b:a", "128k", str(mp3)],
            check=True,
            creationflags=flags,
            timeout=30,
        )
        subprocess.run(
            [self.ffmpeg_cmd, "-y", "-v", "error", "-i", str(mp3), "-ar", "96000", "-sample_fmt", "s32", str(flac)],
            check=True,
            creationflags=flags,
            timeout=30,
        )
        r = analyze_file(str(flac), self.settings)
        self.assertEqual(r.diagnosis.verdict, Verdict.LOSSY_TRANSCODE)
        self.assertLessEqual(r.diagnosis.hires_score, 1800)

    def test_sparse_lsb_pseudo_24bit_detected(self) -> None:
        # 16-bit audio shifted to 24-bit, then 1 isolated sample sets bit 24 LSB (bit 8 of int32) to 1
        # so active_bits == 24 (bypassing naive OR-mask check), yet lower 8 bits have near-zero entropy
        sr = 44100
        sig = _make_rich_signal(sr, duration_sec=3.0, max_freq_hz=20000.0, noise_amp=0.0)
        i16 = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int32)
        i32 = i16 << 16
        # Flip bit 24 (1 << 8 in 32-bit MSB container) on a single sample
        i32[1000, 0] |= 1 << 8
        p_sparse = self.dir / "sparse_lsb_pseudo24.wav"
        sf.write(p_sparse, i32, sr, subtype="PCM_24")

        rep = analyze_file(str(p_sparse), self.settings)
        self.assertEqual(rep.bitdepth.active_bits, 24)
        self.assertTrue(rep.bitdepth.sparse_lsb_detected)
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_HIRES)
        self.assertLessEqual(rep.diagnosis.hires_score, 2800)

    def test_uncorrelated_weak_ultrasonic_noise_flagged(self) -> None:
        # 44.1kHz CD base (soft rolloff to ~21.2 kHz) upsampled to 96kHz + uncorrelated white noise above 24.5 kHz
        sr = 96000
        dur = 4.0
        n = int(sr * dur)
        cd = _make_rich_signal(44100, duration_sec=dur, max_freq_hz=21200.0, noise_amp=0.0)
        up96 = resample_poly(cd, 320, 147, axis=0, window=("kaiser", 10.0))[:n]
        rng = np.random.default_rng(909)
        white = rng.normal(0.0, 1.0, (n, 2))
        sos_u = butter(6, [24500.0, 42000.0], btype="bandpass", fs=sr, output="sos")
        uhiss = sosfilt(sos_u, white, axis=0) * (10.0 ** (-78.0 / 20.0))
        out = np.clip(up96 + uhiss, -0.99, 0.99)
        p_uhiss = self.dir / "uncorr_ultrasonic_hiss_96.wav"
        sf.write(p_uhiss, out, sr, subtype="PCM_24")

        rep = analyze_file(str(p_uhiss), self.settings)
        self.assertGreater(rep.spectrum.cutoff_hz, 24500.0)
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_HIRES)

    def test_16bit_48khz_tpdf_dither_upsampled_to_24_96_detected(self) -> None:
        sr = 48000
        dur = 4.0
        n = int(sr * dur)
        rng = np.random.default_rng(515)
        music = _make_rich_signal(sr, duration_sec=dur, max_freq_hz=22200.0, noise_amp=0.0)
        env = np.ones(n, dtype=np.float64)
        env[: int(0.8 * sr)] = 0.0
        music *= env[:, None]
        tpdf = (rng.uniform(-1.0, 1.0, (n, 2)) + rng.uniform(-1.0, 1.0, (n, 2))) / 32768.0
        src_48 = np.clip(music + tpdf, -0.99, 0.99)
        # Sharp SRC 2x upsample (real SRC equivalent instead of 41-tap 2:1 kernel)
        up_raw = resample_poly(src_48, 2, 1, axis=0, window=("kaiser", 14.0))
        sos_lp = butter(10, 23200.0, btype="lowpass", fs=96000, output="sos")
        up_96 = np.clip(sosfilt(sos_lp, up_raw, axis=0), -0.99, 0.99)
        p_48 = self.dir / "tpdf_48_in_96.wav"
        sf.write(p_48, up_96, 96000, subtype="PCM_24")

        rep = analyze_file(str(p_48), self.settings)
        self.assertEqual(rep.bitdepth.dither_type, "16-bit TPDF")
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_HIRES)

    def test_separate_44k_to_48k_resample_from_opus_transcode(self) -> None:
        if not self.ffmpeg_cmd:
            self.skipTest("ffmpeg unavailable")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

        # 1. 44.1kHz/24-bit CD-bandlimited master (20.8-21.35 kHz steep CD anti-aliasing wall) -> 48kHz/24-bit FLAC
        s44_raw = _make_rich_signal(44100, duration_sec=4.5, max_freq_hz=21300.0, noise_amp=1e-6)
        sp44 = np.fft.rfft(s44_raw, axis=0)
        fr44 = np.fft.rfftfreq(len(s44_raw), 1.0 / 44100.0)
        atten = np.where(fr44 <= 20900.0, 1.0, np.where(fr44 >= 21350.0, 0.0, 1.0 - (fr44 - 20900.0) / 450.0))
        s44 = np.clip(np.fft.irfft(sp44 * atten[:, None], n=len(s44_raw), axis=0), -0.99, 0.99)
        p_s44 = self.dir / "master_44_src.wav"
        p_44to48 = self.dir / "master_44_to_48.flac"
        sf.write(p_s44, s44, 44100, subtype="PCM_24")
        res_48 = subprocess.run(
            [self.ffmpeg_cmd, "-y", "-v", "error", "-i", str(p_s44), "-af", "aresample=48000:resampler=soxr", "-sample_fmt", "s32", str(p_44to48)],
            capture_output=True,
            creationflags=flags,
            timeout=30,
        )
        if res_48.returncode != 0:
            up48 = np.clip(resample_poly(s44, 160, 147, axis=0, window=("kaiser", 24.0)), -0.99, 0.99)
            sf.write(p_44to48, up48, 48000, subtype="PCM_24")

        # 2. Genuine 48kHz/24-bit -> libopus 192k -> 48kHz/24-bit FLAC
        s48 = _make_rich_signal(48000, duration_sec=4.5, max_freq_hz=23200.0, noise_amp=1e-6)
        p_s48 = self.dir / "src_for_opus_48.wav"
        p_opus = self.dir / "enc_192.opus"
        p_opus_48 = self.dir / "trans_opus_48.flac"
        sf.write(p_s48, s48, 48000, subtype="PCM_24")
        res = subprocess.run(
            [self.ffmpeg_cmd, "-y", "-v", "error", "-i", str(p_s48), "-c:a", "libopus", "-b:a", "192k", str(p_opus)],
            capture_output=True,
            creationflags=flags,
            timeout=30,
        )
        if res.returncode != 0:
            self.skipTest("libopus unavailable")
        subprocess.run(
            [self.ffmpeg_cmd, "-y", "-v", "error", "-i", str(p_opus), "-ar", "48000", "-sample_fmt", "s32", str(p_opus_48)],
            check=True,
            creationflags=flags,
            timeout=30,
        )

        r_resamp = analyze_file(str(p_44to48), self.settings)
        r_opus = analyze_file(str(p_opus_48), self.settings)

        # Verify Opus transcode detection
        self.assertEqual(r_opus.diagnosis.verdict, Verdict.LOSSY_TRANSCODE)
        self.assertIn("Opus", r_opus.forensics.suspected_codec)
        self.assertGreaterEqual(r_opus.forensics.opus_20k_cliff_db, 20.0)
        self.assertFalse(r_opus.forensics.resampled_44k_to_48k_detected)
        self.assertLessEqual(r_opus.diagnosis.hires_score, 1800)

        # Verify 44.1k->48k lossless resample is NOT misclassified as Opus or LOSSY_TRANSCODE
        self.assertNotEqual(r_resamp.diagnosis.verdict, Verdict.LOSSY_TRANSCODE)
        self.assertNotIn("Opus", r_resamp.forensics.suspected_codec)
        self.assertTrue(r_resamp.forensics.resampled_44k_to_48k_detected)
        self.assertGreaterEqual(r_resamp.forensics.cd44_22k_cliff_db, 16.0)
        self.assertLess(r_resamp.forensics.opus_20k_cliff_db, 18.0)
        self.assertTrue(any("44.1kHz" in f.title for f in r_resamp.diagnosis.findings))

    def test_quiet_solo_piano_rescue_and_fake_piano_still_caught(self) -> None:
        def make_solo_piano(sr: int, dur: float = 5.5) -> np.ndarray:
            rng = np.random.default_rng(42)
            n = int(sr * dur)
            t = np.arange(n, dtype=np.float64) / float(sr)
            sig_l = np.zeros(n, dtype=np.float64)
            sig_r = np.zeros(n, dtype=np.float64)
            notes = [
                (0.2, 261.63), (0.9, 329.63), (1.6, 392.00),
                (2.3, 493.88), (3.1, 587.33), (4.0, 783.99), (4.7, 392.00),
            ]
            for t0, f0 in notes:
                m = t >= t0
                dt = t[m] - t0
                for h in range(1, 22):
                    fh = f0 * h
                    if fh >= 0.45 * sr:
                        break
                    amp = (0.25 / (h ** 2.3)) * np.exp(-dt * (0.9 + 0.35 * h))
                    ph = rng.uniform(0, 2 * np.pi)
                    sig_l[m] += amp * np.sin(2.0 * np.pi * fh * dt + ph)
                    sig_r[m] += amp * np.sin(2.0 * np.pi * fh * dt + ph + 0.25)
            sos_room = butter(2, 6000.0, btype="lowpass", fs=sr, output="sos")
            room = sosfilt(sos_room, rng.normal(0.0, 1.0, (n, 2)), axis=0) * (10.0 ** (-92.0 / 20.0))
            out = np.stack([sig_l, sig_r], axis=1) * 0.65 + room + rng.normal(0.0, 1e-6, (n, 2))
            return np.clip(out, -0.95, 0.95)

        # 1. Genuine 24/96 solo piano -> rescued as LIKELY_HIRES with solid HiRes Score
        pia96 = make_solo_piano(96000)
        p_pia96 = self.dir / "piano_24_96.flac"
        sf.write(p_pia96, pia96, 96000, subtype="PCM_24")
        r_p96 = analyze_file(str(p_pia96), self.settings)
        self.assertTrue(r_p96.forensics.is_soft_acoustic_profile)
        self.assertEqual(r_p96.diagnosis.verdict, Verdict.LIKELY_HIRES)
        self.assertGreaterEqual(r_p96.diagnosis.hires_score, 5200)

        # 2. Genuine 16/44.1 solo piano -> rescued as AUTHENTIC_CD
        pia44 = make_solo_piano(44100)
        p_pia44 = self.dir / "piano_16_44.flac"
        sf.write(p_pia44, pia44, 44100, subtype="PCM_16")
        r_p44 = analyze_file(str(p_pia44), self.settings)
        self.assertTrue(r_p44.forensics.is_soft_acoustic_profile)
        self.assertEqual(r_p44.diagnosis.verdict, Verdict.AUTHENTIC_CD)
        self.assertGreaterEqual(r_p44.diagnosis.hires_score, 3500)

        # 3. Fake 16-bit zero-padded solo piano in 24/96 -> NOT rescued, caught as FAKE_HIRES
        i16 = np.clip(np.round(pia96 * 32767.0), -32768, 32767).astype(np.int32)
        p_pia_zp = self.dir / "piano_fake_zp_24_96.wav"
        sf.write(p_pia_zp, i16 << 16, 96000, subtype="PCM_24")
        r_pzp = analyze_file(str(p_pia_zp), self.settings)
        self.assertFalse(r_pzp.forensics.is_soft_acoustic_profile)
        self.assertEqual(r_pzp.diagnosis.verdict, Verdict.FAKE_HIRES)
        self.assertLessEqual(r_pzp.diagnosis.hires_score, 2800)

        # 4. MP3 128k transcoded acoustic track in 48k/24b -> NOT rescued, caught as LOSSY_TRANSCODE
        if self.ffmpeg_cmd:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            bright_acoustic = np.clip(
                make_solo_piano(48000, dur=4.5) * 0.8 + _make_rich_signal(48000, duration_sec=4.5, max_freq_hz=21000.0, noise_amp=0.0) * 0.25,
                -0.95,
                0.95,
            )
            p_src = self.dir / "piano_bright_48.wav"
            p_mp3 = self.dir / "piano_bright_128.mp3"
            p_trans = self.dir / "piano_mp3_trans_48.flac"
            sf.write(p_src, bright_acoustic, 48000, subtype="PCM_24")
            subprocess.run(
                [self.ffmpeg_cmd, "-y", "-v", "error", "-i", str(p_src), "-b:a", "128k", str(p_mp3)],
                check=True,
                creationflags=flags,
                timeout=30,
            )
            subprocess.run(
                [self.ffmpeg_cmd, "-y", "-v", "error", "-i", str(p_mp3), "-ar", "48000", "-sample_fmt", "s32", str(p_trans)],
                check=True,
                creationflags=flags,
                timeout=30,
            )
            r_trans = analyze_file(str(p_trans), self.settings)
            self.assertFalse(r_trans.forensics.is_soft_acoustic_profile)
            self.assertEqual(r_trans.diagnosis.verdict, Verdict.LOSSY_TRANSCODE)

    def test_native_48k_22_6khz_filter_not_flagged_as_44k_resample(self) -> None:
        # Native 48kHz/24-bit signal with sharp DAC/SRC lowpass cutting at 22.65 kHz (>22.2 kHz)
        s48_raw = _make_rich_signal(48000, duration_sec=4.5, max_freq_hz=23200.0, noise_amp=1e-6)
        sp48 = np.fft.rfft(s48_raw, axis=0)
        fr48 = np.fft.rfftfreq(len(s48_raw), 1.0 / 48000.0)
        atten = np.where(fr48 <= 22450.0, 1.0, np.where(fr48 >= 22950.0, 0.0, 1.0 - (fr48 - 22450.0) / 500.0))
        s48 = np.clip(np.fft.irfft(sp48 * atten[:, None], n=len(s48_raw), axis=0), -0.99, 0.99)
        p48 = self.dir / "native_48k_22650hz.flac"
        sf.write(p48, s48, 48000, subtype="PCM_24")

        rep = analyze_file(str(p48), self.settings)
        self.assertGreater(rep.spectrum.cutoff_hz, 22200.0)
        self.assertFalse(rep.forensics.resampled_44k_to_48k_detected)
        self.assertNotIn("Opus", rep.forensics.suspected_codec)
        self.assertEqual(rep.diagnosis.verdict, Verdict.AUTHENTIC_HIRES)

    def test_ultra_quiet_16khz_tail_24_48_rescued(self) -> None:
        # Ultra-quiet 24-bit/48kHz warm track whose 14-16 kHz tail is <= -100 dBFS and drops around 16 kHz
        sr = 48000
        dur = 5.0
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float64) / float(sr)
        rng = np.random.default_rng(707)
        env = 0.20 + 0.80 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.6 * t)) ** 2
        low_l = 0.12 * np.sin(2.0 * np.pi * 220.0 * t) + 0.06 * np.sin(2.0 * np.pi * 440.0 * t + 0.3)
        low_r = 0.12 * np.sin(2.0 * np.pi * 220.0 * t + 0.4) + 0.06 * np.sin(2.0 * np.pi * 440.0 * t + 0.9)
        body = np.stack([low_l * env, low_r * env], axis=1)
        # Weak high-frequency acoustic air tail (~ -105 dBFS around 14-15.6 kHz, dropping below -125 dBFS >16.3 kHz)
        sos_air = butter(8, 15400.0, btype="lowpass", fs=sr, output="sos")
        sos_hp = butter(4, 12000.0, btype="highpass", fs=sr, output="sos")
        air = sosfilt(sos_air, sosfilt(sos_hp, rng.normal(0.0, 1.0, (n, 2)), axis=0), axis=0) * (10.0 ** (-89.0 / 20.0))
        out = np.clip(body + air + rng.normal(0.0, 1e-7, (n, 2)), -0.95, 0.95)
        p_uq = self.dir / "ultra_quiet_24_48.flac"
        sf.write(p_uq, out, sr, subtype="PCM_24")

        rep = analyze_file(str(p_uq), self.settings)
        self.assertEqual(rep.spectrum.sfb21_drop_db, 0.0)
        self.assertFalse(rep.spectrum.has_sharp_brickwall)
        self.assertTrue(rep.forensics.is_soft_acoustic_profile)
        self.assertEqual(rep.diagnosis.verdict, Verdict.AUTHENTIC_HIRES)


if __name__ == "__main__":
    unittest.main()
