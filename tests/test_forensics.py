"""Comprehensive forensic accuracy tests using synthetic and ffmpeg-encoded audio."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from antifakehires.analyzer.pipeline import analyze_file
from antifakehires.audio_io import extract_metadata, iter_pcm_chunks
from antifakehires.config import resolve_ffmpeg_binaries
from antifakehires.models import AppSettings, Verdict


def _make_rich_signal(
    sr: int,
    duration_sec: float = 4.0,
    max_freq_hz: float = 19000.0,
    noise_amp: float = 1e-6,
    seed: int = 7,
) -> np.ndarray:
    """Create a multi-harmonic stereo musical signal with realistic envelope modulation."""
    rng = np.random.default_rng(seed)
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Dynamic amplitude envelope (beats / crescendos) so temporal correlation is measurable
    env = 0.25 + 0.55 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 1.25 * t)) ** 2
    sig_l = np.zeros(n, dtype=np.float64)
    sig_r = np.zeros(n, dtype=np.float64)

    # Dense harmonic + pseudo-musical tone bed from 110 Hz up to max_freq_hz
    freqs = np.geomspace(110.0, min(max_freq_hz, 0.47 * sr), 42)
    for idx, f in enumerate(freqs):
        # Gentle natural tilt (-0.25 dB per octave-ish) plus slight stereo phase difference
        amp = (0.045 / (1.0 + 0.04 * idx)) * (1.0 if f < 22000 else 0.55)
        ph_l = rng.uniform(0, 2 * np.pi)
        ph_r = ph_l + 0.35
        sig_l += amp * np.sin(2.0 * np.pi * f * t + ph_l)
        sig_r += amp * np.sin(2.0 * np.pi * f * t + ph_r)

    # Add broadband micro-texture up to max_freq_hz via filtered noise
    white_l = rng.normal(0.0, 1.0, n)
    white_r = rng.normal(0.0, 1.0, n)
    # Bandlimit white noise to max_freq_hz in FFT domain
    for arr, out_sig in [(white_l, sig_l), (white_r, sig_r)]:
        sp = np.fft.rfft(arr)
        fr = np.fft.rfftfreq(n, 1.0 / sr)
        mask = (fr >= 300.0) & (fr <= max_freq_hz)
        sp[~mask] = 0.0
        # Gentle high-frequency roll-off
        sp[mask] *= 0.03 * np.exp(-fr[mask] / max(8000.0, max_freq_hz * 0.8))
        out_sig += np.fft.irfft(sp, n=n)

    stereo = np.stack([sig_l * env, sig_r * env], axis=1)
    if noise_amp > 0:
        stereo += rng.normal(0.0, noise_amp, stereo.shape)

    peak = np.max(np.abs(stereo))
    if peak > 0:
        stereo = stereo * (0.85 / peak)
    return stereo


def _quantize_16bit_float(x: np.ndarray) -> np.ndarray:
    q = np.round(np.clip(x, -1.0, 0.999969) * 32768.0) / 32768.0
    return q


class ForensicsTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.settings = AppSettings(fft_size=4096)
        cls.ffmpeg_cmd, _ = resolve_ffmpeg_binaries(cls.settings)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _run_ffmpeg(self, args: list[str]) -> None:
        if not self.ffmpeg_cmd:
            self.skipTest("ffmpeg is not available in PATH")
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
        if proc.returncode != 0:
            self.fail(f"ffmpeg failed: {proc.stderr}")

    def test_genuine_24bit_96k_flac(self) -> None:
        path = self.dir / "genuine_24_96.flac"
        audio = _make_rich_signal(96000, duration_sec=4.0, max_freq_hz=38000.0, noise_amp=5e-7)
        sf.write(path, audio, 96000, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertEqual(rep.diagnosis.verdict, Verdict.AUTHENTIC_HIRES)
        self.assertGreater(rep.spectrum.cutoff_hz, 30000.0)
        self.assertEqual(rep.bitdepth.active_bits, 24)
        self.assertAlmostEqual(rep.bitdepth.estimated_effective_bits, 24.0, delta=0.5)
        self.assertLess(abs(rep.bitrate.kbps_deviation_pct), 15.0)

    def test_zero_padded_16_to_24_wav(self) -> None:
        # 16-bit/44.1kHz signal quantized to 16-bit, zero-padded inside 24-bit/44.1kHz WAV
        path = self.dir / "zeropad_16_in_24_44k.wav"
        cd = _make_rich_signal(44100, duration_sec=4.0, max_freq_hz=20000.0, noise_amp=0.0)
        cd_q16 = _quantize_16bit_float(cd)
        # Write via int32 shifted from 16-bit (bits 16..31 active, bits 8..15 zero) -> PCM_24
        i16 = np.clip(np.round(cd_q16 * 32768.0), -32768, 32767).astype(np.int32)
        i32_msb = i16 << 16
        sf.write(path, i32_msb, 44100, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertEqual(rep.bitdepth.active_bits, 16)
        self.assertEqual(rep.bitdepth.zero_padded_lsb_count, 8)
        self.assertAlmostEqual(rep.bitdepth.estimated_effective_bits, 16.0, delta=0.5)
        self.assertLess(rep.bitdepth.bit_deviation, -7.0)
        self.assertGreaterEqual(rep.diagnosis.fake_score, 55)

    def test_fake_hires_resampled_16_44k_to_24_96k_flac(self) -> None:
        path = self.dir / "fake_resampled_96_24.flac"
        cd = _make_rich_signal(44100, duration_sec=4.0, max_freq_hz=20000.0, noise_amp=0.0)
        cd_q16 = _quantize_16bit_float(cd)
        # Upsample 44.1k -> 96k (320 / 147 exact ratio with studio-grade brickwall stopband)
        up = resample_poly(cd_q16, 320, 147, axis=0, window=("kaiser", 12.0))
        sf.write(path, up, 96000, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_HIRES)
        self.assertLessEqual(rep.spectrum.effective_sr_hz, 48000)
        self.assertLess(rep.bitrate.kbps_deviation_pct, -40.0)

    def test_gain_scaled_16_to_24_wav(self) -> None:
        # 16-bit signal scaled by 0.87 into 24-bit WAV (all 24 bits occupied, but grid is 16-bit!)
        path = self.dir / "scaled_16_to_24.wav"
        cd = _make_rich_signal(44100, duration_sec=4.5, max_freq_hz=19500.0, noise_amp=0.0)
        cd_q16 = _quantize_16bit_float(cd)
        scaled = cd_q16 * 0.87
        sf.write(path, scaled, 44100, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertGreaterEqual(rep.bitdepth.active_bits, 22)
        self.assertTrue(rep.bitdepth.scaled_quantization_detected)
        self.assertIsNotNone(rep.bitdepth.grid_bits_rel)
        self.assertLess(rep.bitdepth.bit_deviation, -6.0)
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_HIRES)

    def test_lossy_128k_mp3_transcode_to_24_96_flac(self) -> None:
        src_wav = self.dir / "src_for_128mp3.wav"
        mp3_path = self.dir / "enc_128.mp3"
        flac_path = self.dir / "transcode_128_to_24_96.flac"

        cd = _make_rich_signal(44100, duration_sec=5.0, max_freq_hz=20500.0, noise_amp=0.0)
        sf.write(src_wav, cd, 44100, subtype="PCM_16")
        self._run_ffmpeg(["-i", str(src_wav), "-b:a", "128k", str(mp3_path)])
        self._run_ffmpeg(["-i", str(mp3_path), "-ar", "96000", "-sample_fmt", "s32", str(flac_path)])

        rep = analyze_file(str(flac_path), self.settings)
        self.assertEqual(rep.diagnosis.verdict, Verdict.LOSSY_TRANSCODE)
        self.assertTrue(rep.bitrate.is_lossy_source)
        self.assertGreaterEqual(rep.bitrate.estimated_kbps, 90.0)
        self.assertLessEqual(rep.bitrate.estimated_kbps, 175.0)
        self.assertLess(rep.bitrate.kbps_deviation_pct, -75.0)

    def test_lossy_192k_mp3_transcode_to_16_44_flac(self) -> None:
        src_wav = self.dir / "src_for_192mp3.wav"
        mp3_path = self.dir / "enc_192.mp3"
        flac_path = self.dir / "transcode_192_to_16_44.flac"

        cd = _make_rich_signal(44100, duration_sec=5.0, max_freq_hz=20500.0, noise_amp=0.0)
        sf.write(src_wav, cd, 44100, subtype="PCM_16")
        self._run_ffmpeg(["-i", str(src_wav), "-b:a", "192k", str(mp3_path)])
        self._run_ffmpeg(["-i", str(mp3_path), str(flac_path)])

        rep = analyze_file(str(flac_path), self.settings)
        self.assertEqual(rep.diagnosis.verdict, Verdict.LOSSY_TRANSCODE)
        self.assertGreaterEqual(rep.bitrate.estimated_kbps, 140.0)
        self.assertLessEqual(rep.bitrate.estimated_kbps, 240.0)

    def test_genuine_cd_16_44_flac(self) -> None:
        path = self.dir / "genuine_cd.flac"
        cd = _make_rich_signal(44100, duration_sec=4.0, max_freq_hz=20500.0, noise_amp=1e-5)
        sf.write(path, cd, 44100, subtype="PCM_16")

        rep = analyze_file(str(path), self.settings)
        self.assertEqual(rep.diagnosis.verdict, Verdict.AUTHENTIC_CD)
        self.assertAlmostEqual(rep.bitdepth.bit_deviation, 0.0, delta=0.5)
        self.assertLess(abs(rep.bitrate.kbps_deviation_pct), 15.0)

    def test_aliased_linear_upsample_96k(self) -> None:
        path = self.dir / "aliased_linear_96k.wav"
        cd = _make_rich_signal(44100, duration_sec=4.0, max_freq_hz=20000.0, noise_amp=0.0)
        t_in = np.arange(len(cd), dtype=np.float64) / 44100.0
        t_out = np.arange(int(len(cd) * 96000 / 44100), dtype=np.float64) / 96000.0
        lin = np.stack(
            [np.interp(t_out, t_in, cd[:, 0]), np.interp(t_out, t_in, cd[:, 1])],
            axis=1,
        )
        sf.write(path, lin, 96000, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertGreaterEqual(rep.spectrum.mirror_aliasing_score, 0.55)
        self.assertEqual(rep.diagnosis.verdict, Verdict.FAKE_HIRES)

    def test_dual_mono_fake_stereo(self) -> None:
        path = self.dir / "dual_mono.wav"
        mono = _make_rich_signal(44100, duration_sec=3.0, max_freq_hz=18000.0)[:, 0]
        dual = np.stack([mono, mono], axis=1)
        sf.write(path, dual, 44100, subtype="PCM_16")

        rep = analyze_file(str(path), self.settings)
        self.assertTrue(rep.stereo.is_dual_mono)
        self.assertGreater(rep.stereo.correlation, 0.9995)

    def test_silent_wav_no_crash(self) -> None:
        path = self.dir / "silent.wav"
        sf.write(path, np.zeros((44100 * 2, 2), dtype=np.float64), 44100, subtype="PCM_24")

        rep = analyze_file(str(path), self.settings)
        self.assertTrue(rep.dynamics.is_silent)
        self.assertEqual(rep.bitdepth.active_bits, 0)

    def test_ffmpeg_s32le_matches_soundfile_int32_msb_alignment(self) -> None:
        if not self.ffmpeg_cmd:
            self.skipTest("ffmpeg not installed")
        wav_path = self.dir / "align_check.wav"
        m4a_path = self.dir / "align_check_alac.m4a"
        cd = _make_rich_signal(44100, duration_sec=1.5, max_freq_hz=16000.0)
        sf.write(wav_path, cd, 44100, subtype="PCM_16")
        self._run_ffmpeg(["-i", str(wav_path), "-c:a", "alac", str(m4a_path)])

        meta_wav = extract_metadata(str(wav_path), self.settings)
        it_wav, _ = iter_pcm_chunks(meta_wav, self.settings)
        int_wav = np.concatenate([ic for ic, _ in it_wav], axis=0)
        or_wav = int(np.bitwise_or.reduce(int_wav.view(np.uint32).ravel()))
        lsb_wav = (or_wav & -or_wav).bit_length() - 1

        meta_alac = extract_metadata(str(m4a_path), self.settings)
        it_alac, _ = iter_pcm_chunks(meta_alac, self.settings)
        int_alac = np.concatenate([ic for ic, _ in it_alac], axis=0)
        or_alac = int(np.bitwise_or.reduce(int_alac.view(np.uint32).ravel()))
        lsb_alac = (or_alac & -or_alac).bit_length() - 1

        self.assertEqual(32 - lsb_wav, 16)
        self.assertEqual(32 - lsb_alac, 16)


if __name__ == "__main__":
    unittest.main()
