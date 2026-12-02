"""Hardware detection, execution plan, and multiprocess pickling tests."""

from __future__ import annotations

import concurrent.futures
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from antifakehires.gui.worker import _run_file_in_process
from antifakehires.hardware import compute_execution_plan, detect_hardware_profile
from antifakehires.models import AppSettings, Verdict
from test_forensics import _make_rich_signal


class HardwareAndPerfTestSuite(unittest.TestCase):
    def test_detect_hardware_and_execution_plan(self) -> None:
        hw = detect_hardware_profile()
        self.assertGreaterEqual(hw.logical_cores, 1)
        self.assertGreaterEqual(hw.physical_cores, 1)
        self.assertGreater(hw.total_ram_gb, 0.5)
        self.assertTrue(len(hw.cpu_name) > 0)

        s = AppSettings(auto_hardware_tuning=True, use_multiprocess=True)
        use_mp_1, w1, fft1, _ = compute_execution_plan(1, s, hw)
        self.assertFalse(use_mp_1)
        self.assertEqual(w1, 1)
        self.assertGreaterEqual(fft1, 1)

        if hw.logical_cores >= 2:
            use_mp_8, w8, fft8, _ = compute_execution_plan(8, s, hw)
            self.assertTrue(use_mp_8)
            self.assertGreaterEqual(w8, 2)
            self.assertGreaterEqual(fft8, 1)

    def test_multiprocess_worker_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            stereo = _make_rich_signal(44100, duration_sec=2.0, max_freq_hz=20500.0, noise_amp=1e-5)
            f1 = d / "mp_1.wav"
            f2 = d / "mp_2.wav"
            sf.write(f1, stereo, 44100, subtype="PCM_16")
            sf.write(f2, stereo, 44100, subtype="PCM_16")

            s_dict = asdict(AppSettings(fft_size=4096))
            with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
                r1, r2 = list(
                    ex.map(
                        _run_file_in_process,
                        [str(f1), str(f2)],
                        [s_dict, s_dict],
                        [2, 2],
                        [False, False],
                    )
                )
            self.assertEqual(r1.diagnosis.verdict, Verdict.AUTHENTIC_CD)
            self.assertEqual(r2.diagnosis.verdict, Verdict.AUTHENTIC_CD)


if __name__ == "__main__":
    unittest.main()
