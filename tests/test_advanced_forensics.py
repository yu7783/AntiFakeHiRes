"""Tests for advanced forensic features: codec fingerprinting, exciter, noise-shaped dither, temporal consistency, R128."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

from antifakehires.analyzer.pipeline import analyze_file
from antifakehires.config import resolve_ffmpeg_binaries
from antifakehires.models import AppSettings, Verdict
from test_forensics import _make_rich_signal


class AdvancedForensicsTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.settings = AppSettings(fft_size=4096)
        cls.ffmpeg_cmd, _ = resolve_ffmpeg_binaries(cls.settings)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _run_ffmpeg(self, args: list[str]) -> bool:
        if not self.ffmpeg_cmd:
            self.skipTest("ffmpeg not installed")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.run(
            [self.ffmpeg_cmd, "-y", "-v", "error", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
            timeout=30,
        )
        return proc.returncode == 0

    def test_aac_128k_transcode_detection(self) -> None:
        src = self.dir / "src_aac.wav"
        m4a = self.dir / "enc_128.m4a"
        flac = self.dir / "trans_aac_96_24.flac"
        sig = _make_rich_signal(44100, duration_sec=5.0, max_freq_hz=20500.0, noise_amp=0.0)
        sf.write(src, sig, 44100, subtype="PCM_16")
        if not self._run_ffmpeg(["-i", str(src), "-c:a", "aac", "-b:a", "128k", str(m4a)]):
            self.skipTest("aac encoder unavailable")
        self.assertTrue(self._run_ffmpeg(["-i", str(m4a), "-ar", "96000", "-sample_fmt", "s32", str(flac)]))

        rep = analyze_file(str(flac), self.settings)
        self.assertEqual(rep.diagnosis.verdict, Verdict.LOSSY_TRANSCODE)
        self.assertGreaterEqual(rep.forensics.lossy_fingerprint_score, 52.0)

    def test_opus_128k_transcode_detection(self) -> None:
        src = self.dir / "src_opus.wav"
        opus = self.dir / "enc_128.opus"
        flac = self.dir / "trans_opus_96_24.flac"
        sig = _make_rich_signal(48000, duration_sec=5.0, max_freq_hz=22500.0, noise_amp=0.0)
        sf.write(src, sig, 48000, subtype="PCM_16")
        if not self._run_ffmpeg(["-i", str(src), "-c:a", "libopus", "-b:a", "128k", str(opus)]):
            self.skipTest("libopus encoder unavailable")
        self.assertTrue(self._run_ffmpeg(["-i", str(opus), "-ar", "96000", "-sample_fmt", "s32", str(flac)]))

        rep = analyze_file(str(flac), self.settings)
        self.assertEqual(rep.diagnosis.verdict, Verdict.LOSSY_TRANSCODE)
        self.assertLessEqual(rep.spectrum.cutoff_hz, 20800.0)

    def test_noise_shaped_16bit_dither_detection(self) -> None:
        # 24-bit/44.1kHz WAV with quiet pause + 16-bit noise-shaped dither hump at 17.5-21.5 kHz
        sr = 44100
        dur = 4.0
        n = int(sr * dur)
        rng = np.random.default_rng(123)
        music = _make_rich_signal(sr, duration_sec=dur, max_freq_hz=19500.0, noise_amp=0.0)
        # Create quiet 1.5s intro/outro section so quiet floor is exposed
        env = np.ones(n, dtype=np.float64)
        env[: int(0.8 * sr)] = 0.0
        env[-int(0.8 * sr) :] = 0.0
        music *= env[:, None]

        # Shaped noise concentrated at 17-21.2 kHz (~ -86 dBFS broadband, -118 dBFS in 2-8 kHz)
        white = rng.uniform(-1.0, 1.0, (n, 2))
        sos_hf = butter(4, [17200.0, 21200.0], btype="bandpass", fs=sr, output="sos")
        shaped = sosfilt(sos_hf, white, axis=0) * (10.0 ** (-82.0 / 20.0))
        base_floor = rng.normal(0.0, 10.0 ** (-118.0 / 20.0), (n, 2))

        out = np.clip(music + shaped + base_floor, -0.99, 0.99)
        path = self.dir / "noise_shaped_16_in_24.wav"
        sf.write(path, out, sr, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertEqual(rep.bitdepth.dither_type, "16-bit Noise-Shaped")
        self.assertTrue(rep.bitdepth.dithered_16bit_suspected)
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_HIRES)

    def test_ultrasonic_exciter_seam_detection(self) -> None:
        # Take clean 44.1k -> 96k baseband (cutoff ~20.5 kHz) and inject flat white ultrasonic band >= 23.5 kHz
        sr = 96000
        dur = 4.0
        n = int(sr * dur)
        cd = _make_rich_signal(44100, duration_sec=dur, max_freq_hz=20000.0, noise_amp=0.0)
        base_96 = resample_poly(cd, 320, 147, axis=0, window=("kaiser", 12.0))[:n]

        rng = np.random.default_rng(77)
        t = np.arange(n, dtype=np.float64) / float(sr)
        env = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 1.25 * t)) ** 2
        white = rng.normal(0.0, 1.0, (n, 2))
        sos_exc = butter(6, [23800.0, 38000.0], btype="bandpass", fs=sr, output="sos")
        exc_band = sosfilt(sos_exc, white, axis=0) * (env[:, None] * 0.015)

        fake_exc = np.clip(base_96 + exc_band, -0.99, 0.99)
        path = self.dir / "exciter_fake_96.wav"
        sf.write(path, fake_exc, sr, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertGreaterEqual(rep.forensics.seam_discontinuity_db, 9.0)
        self.assertGreaterEqual(rep.forensics.exciter_score, 45.0)

    def test_temporal_inconsistency_spliced_track(self) -> None:
        # First half genuine 96k (36 kHz harmonics), second half 44.1k brickwall upsampled
        dur_half = 3.0
        gen_half = _make_rich_signal(96000, duration_sec=dur_half, max_freq_hz=36000.0, noise_amp=1e-6)
        cd_half = _make_rich_signal(44100, duration_sec=dur_half, max_freq_hz=19500.0, noise_amp=0.0)
        up_half = resample_poly(cd_half, 320, 147, axis=0, window=("kaiser", 12.0))[: len(gen_half)]

        spliced = np.concatenate([gen_half, up_half], axis=0)
        path = self.dir / "spliced_96k.wav"
        sf.write(path, spliced, 96000, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertTrue(rep.forensics.temporal_inconsistency_detected)
        self.assertGreater(rep.forensics.cutoff_stability_hz, 4000.0)

    def test_r128_lra_isp_and_subband_stereo(self) -> None:
        # Dynamic stereo track (loud + soft sections) at 96kHz
        sr = 48000
        dur = 7.0
        n = int(sr * dur)
        sig = _make_rich_signal(sr, duration_sec=dur, max_freq_hz=21000.0, noise_amp=1e-5)
        t = np.arange(n, dtype=np.float64) / float(sr)
        dyn_env = np.where(t < 3.5, 0.95, 0.25)
        sig *= dyn_env[:, None]
        path = self.dir / "r128_dynamic.wav"
        sf.write(path, sig, sr, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertGreater(rep.dynamics.lra_lu, 3.0)
        self.assertGreaterEqual(rep.dynamics.momentary_max_lufs, rep.dynamics.short_term_max_lufs - 0.5)
        self.assertGreater(rep.forensics.spectral_centroid_hz, 100.0)
        self.assertGreater(rep.forensics.spectral_rolloff_95_hz, rep.forensics.spectral_rolloff_85_hz)
        self.assertTrue(-1.0 <= rep.stereo.low_corr <= 1.0)
        self.assertTrue(-1.0 <= rep.stereo.high_corr <= 1.0)

    def test_strict_policy_hires_with_lossless_44k_content_is_fake(self) -> None:
        # 24-bit/44.1kHz soft-rolled-off lossless upsampled to 24-bit/96kHz FLAC
        sig_44 = _make_rich_signal(44100, duration_sec=3.5, max_freq_hz=20000.0, noise_amp=5e-7)
        up_96 = resample_poly(sig_44, 320, 147, axis=0, window=("kaiser", 14.0))
        path = self.dir / "strict_24_44_in_96.flac"
        sf.write(path, up_96, 96000, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_HIRES)

    def test_strict_policy_hires_with_16bit_tpdf_dither_is_fake(self) -> None:
        # 24-bit/44.1kHz WAV with 16-bit TPDF dither floor (~ -92 dBFS quiet pause)
        sr = 44100
        dur = 4.0
        n = int(sr * dur)
        rng = np.random.default_rng(55)
        music = _make_rich_signal(sr, duration_sec=dur, max_freq_hz=19500.0, noise_amp=0.0)
        env = np.ones(n, dtype=np.float64)
        env[: int(0.8 * sr)] = 0.0
        music *= env[:, None]
        # 16-bit TPDF dither (+/- 1 LSB of 16-bit -> RMS ~ -93 dBFS)
        tpdf = (rng.uniform(-1.0, 1.0, (n, 2)) + rng.uniform(-1.0, 1.0, (n, 2))) / 32768.0
        out = np.clip(music + tpdf, -0.99, 0.99)
        path = self.dir / "strict_16bit_tpdf_in_24.wav"
        sf.write(path, out, sr, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertEqual(rep.bitdepth.dither_type, "16-bit TPDF")
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_HIRES)

    def test_strict_policy_192k_with_96k_content_is_fake(self) -> None:
        sig_96 = _make_rich_signal(96000, duration_sec=3.0, max_freq_hz=38000.0, noise_amp=1e-6)
        up_192 = resample_poly(sig_96, 2, 1, axis=0, window=("kaiser", 14.0))
        path = self.dir / "strict_96_in_192.wav"
        sf.write(path, up_192, 192000, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_HIRES)

    def test_strict_policy_dual_mono_cd_is_fake_spec(self) -> None:
        mono = _make_rich_signal(44100, duration_sec=3.0, max_freq_hz=20000.0)[:, 0]
        dual = np.stack([mono, mono], axis=1)
        path = self.dir / "strict_dual_mono_cd.wav"
        sf.write(path, dual, 44100, subtype="PCM_16")

        rep = analyze_file(str(path), self.settings)
        self.assertTrue(rep.stereo.is_dual_mono)
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_SPEC)


if __name__ == "__main__":
    unittest.main()
