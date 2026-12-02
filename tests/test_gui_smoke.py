"""Offscreen PySide6 GUI smoke tests covering MainWindow, workers, widgets, settings, and export."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import soundfile as sf
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from antifakehires.exporter import (
    export_for_ai,
    export_for_ai_bundle,
    export_for_analyst,
    export_for_excel,
)
from antifakehires.gui.ai_export_dialog import AiExportDialog
from antifakehires.gui.main_window import MainWindow
from antifakehires.gui.settings_dialog import SettingsDialog


class GuiSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

        # Create 2 synthetic test files
        t = np.arange(44100 * 2, dtype=np.float64) / 44100.0
        sig = 0.4 * np.sin(2.0 * np.pi * 1000.0 * t)
        stereo = np.stack([sig, sig * 0.8], axis=1)
        cls.f1 = cls.dir / "sample_cd.wav"
        cls.f2 = cls.dir / "sample_24_96.flac"
        sf.write(cls.f1, stereo, 44100, subtype="PCM_16")

        t96 = np.arange(96000 * 2, dtype=np.float64) / 96000.0
        s96 = 0.4 * np.sin(2.0 * np.pi * 1000.0 * t96) + 0.1 * np.sin(2.0 * np.pi * 30000.0 * t96)
        sf.write(cls.f2, np.stack([s96, s96], axis=1), 96000, subtype="PCM_24")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_mainwindow_batch_render_settings_and_export(self) -> None:
        win = MainWindow()
        win.resize(1280, 820)
        win.show()

        added = win.add_paths([str(self.dir)])
        self.assertEqual(added, 2)
        self.assertEqual(win.table.rowCount(), 2)

        win.start_analysis()
        # Pump Qt event loop until batch finishes
        for _ in range(300):
            QCoreApplication.processEvents()
            if not win._running:
                break
            import time
            time.sleep(0.02)

        self.assertFalse(win._running)
        self.assertEqual(len(win._reports), 2)
        self.assertIn("[", win.table.item(0, win.COL_HIRES_SCORE).text())
        self.assertIn("HiRes Score:", win.detail_panel.hires_score_label.text())

        # Select both rows and verify detail tabs + widgets render cleanly
        for r in range(2):
            win.table.selectRow(r)
            QCoreApplication.processEvents()
            for tab_idx in range(win.detail_panel.tabs.count()):
                win.detail_panel.tabs.setCurrentIndex(tab_idx)
                QCoreApplication.processEvents()

            pix_spec = QPixmap(win.detail_panel.spectrogram_widget.size())
            win.detail_panel.spectrogram_widget.render(pix_spec)
            self.assertFalse(pix_spec.isNull())

            pix_1d = QPixmap(win.detail_panel.spectrum_widget.size())
            win.detail_panel.spectrum_widget.render(pix_1d)
            self.assertFalse(pix_1d.isNull())

            pix_bp = QPixmap(win.detail_panel.bitplane_widget.size())
            win.detail_panel.bitplane_widget.render(pix_bp)
            self.assertFalse(pix_bp.isNull())

            pix_tm = QPixmap(win.detail_panel.temporal_widget.size())
            win.detail_panel.temporal_widget.render(pix_tm)
            self.assertFalse(pix_tm.isNull())
            self.assertEqual(win.detail_panel.tabs.count(), 5)

        # SettingsDialog instantiation and apply
        dlg = SettingsDialog(win.settings, win)
        dlg.fft_combo.setCurrentIndex(1)
        dlg._on_accept()
        new_settings = dlg.get_settings()
        win.detail_panel.apply_settings(new_settings)

        # Verify 3 export buttons are enabled and run all 3 multi-audience exporters
        self.assertTrue(win.btn_export_excel.isEnabled())
        self.assertTrue(win.btn_export_ai.isEnabled())
        self.assertTrue(win.btn_export_analyst.isEnabled())

        reports = win._ordered_reports()
        xlsx_out = export_for_excel(reports, self.dir / "out_excel.xlsx")
        ai_out = export_for_ai(reports, self.dir / "out_ai.json", settings=win.settings)
        ai_bundle = export_for_ai_bundle(reports * 10, self.dir / "out_ai_split.md", settings=win.settings, max_chars_per_file=5000)
        analyst_out = export_for_analyst(reports, self.dir / "out_analyst.html")
        self.assertTrue(xlsx_out.is_file() and xlsx_out.stat().st_size > 1500)
        self.assertTrue(ai_out.is_file() and ai_out.stat().st_size > 300)
        self.assertTrue(ai_bundle.was_split and len(ai_bundle.files) >= 2)
        self.assertTrue(analyst_out.is_file() and analyst_out.stat().st_size > 5000)

        # Verify AiExportDialog state & live preview updates
        ai_dlg = AiExportDialog(reports * 6, win.settings, win)
        prev1 = ai_dlg.preview_label.text()
        self.assertIn("文字", prev1)
        ai_dlg.detail_combo.setCurrentIndex(2)  # full
        ai_dlg.format_combo.setCurrentIndex(1)  # .json
        ai_dlg.max_chars_spin.setValue(6000)
        QCoreApplication.processEvents()
        prev2 = ai_dlg.preview_label.text()
        self.assertNotEqual(prev1, prev2)
        self.assertIn("分割", prev2)
        ai_dlg.auto_split_chk.setChecked(False)
        self.assertEqual(ai_dlg.selected_max_chars(), 0)

        win.close()


if __name__ == "__main__":
    unittest.main()
