"""Settings modal dialog for analysis, thresholds, display, and ffmpeg paths."""

from __future__ import annotations

import os
import subprocess
from typing import Optional
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..config import resolve_ffmpeg_binaries, sanitize_settings
from ..hardware import detect_hardware_profile
from ..models import AppSettings
from .colormaps import COLORMAP_NAMES


class SettingsDialog(QDialog):
    """Configuration dialog editing AppSettings."""

    def __init__(self, settings: AppSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AntiFakeHiRes 設定")
        self.setMinimumWidth(540)
        self._result_settings = AppSettings(**vars(settings))

        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs)

        # Tab 1: Analysis & Hardware Acceleration
        t_ana = QWidget()
        v_ana = QVBoxLayout(t_ana)

        hw = detect_hardware_profile()
        grp_hw = QGroupBox("検出されたPCハードウェア")
        f_hw = QFormLayout(grp_hw)
        lbl_cpu = QLabel(f"{hw.cpu_name} ({hw.physical_cores}物理コア / {hw.logical_cores}論理スレッド)")
        lbl_ram = QLabel(f"{hw.total_ram_gb:.1f} GB (空き {hw.available_ram_gb:.1f} GB)")
        gpu_str = f"{hw.gpu_name} ({hw.gpu_vram_mb} MB)" if hw.gpu_name else "未検出 / 内蔵グラフィックス"
        accel_str = "CUDA PyTorch 有効" if hw.has_cuda_torch else (
            "Multi-Core PocketFFT + NumPy AVX2" if hw.has_pocketfft else "NumPy CPU"
        )
        lbl_gpu = QLabel(f"{gpu_str}  |  バックエンド: {accel_str}")
        f_hw.addRow("CPU:", lbl_cpu)
        f_hw.addRow("メモリ:", lbl_ram)
        f_hw.addRow("GPU / 高速化:", lbl_gpu)
        v_ana.addWidget(grp_hw)

        f_ana = QFormLayout()
        f_ana.setSpacing(10)

        self.fft_combo = QComboBox()
        for v in (2048, 4096, 8192, 16384):
            self.fft_combo.addItem(f"{v} pt", v)
        idx_fft = self.fft_combo.findData(settings.fft_size)
        self.fft_combo.setCurrentIndex(max(0, idx_fft))
        f_ana.addRow("STFT FFTサイズ:", self.fft_combo)

        self.auto_hw_chk = QCheckBox(
            f"PCフルスペック自動最適化 (バッチ時 最大 {hw.recommended_batch_workers} プロセス並列)"
        )
        self.auto_hw_chk.setChecked(settings.auto_hardware_tuning)
        f_ana.addRow("自動最適化:", self.auto_hw_chk)

        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, max(16, hw.logical_cores))
        self.workers_spin.setValue(settings.worker_threads)
        self.workers_spin.setEnabled(not settings.auto_hardware_tuning)
        self.auto_hw_chk.toggled.connect(lambda on: self.workers_spin.setEnabled(not on))
        f_ana.addRow("手動ワーカー数:", self.workers_spin)

        self.multiprocess_chk = QCheckBox("複数曲の解析にマルチプロセス (GIL回避) を使用する")
        self.multiprocess_chk.setChecked(settings.use_multiprocess)
        f_ana.addRow("並列エンジン:", self.multiprocess_chk)

        self.gpu_chk = QCheckBox("対応GPUがある場合 CUDA FFT アクセラレーションを有効にする")
        self.gpu_chk.setChecked(settings.use_gpu_acceleration)
        f_ana.addRow("GPUアクセラレーション:", self.gpu_chk)

        self.fast_mode_chk = QCheckBox("長時間ファイルは分割サンプリングで高速解析する")
        self.fast_mode_chk.setChecked(settings.fast_mode_for_long_files)
        f_ana.addRow("長時間ファイル最適化:", self.fast_mode_chk)

        self.max_sec_spin = QDoubleSpinBox()
        self.max_sec_spin.setRange(30.0, 7200.0)
        self.max_sec_spin.setSuffix(" 秒")
        self.max_sec_spin.setValue(settings.full_analysis_max_sec)
        f_ana.addRow("全編解析の上限時間:", self.max_sec_spin)

        self.recursive_chk = QCheckBox("フォルダー追加時にサブフォルダーも再帰検索する")
        self.recursive_chk.setChecked(settings.recursive_folder_scan)
        f_ana.addRow("フォルダー検索:", self.recursive_chk)

        v_ana.addLayout(f_ana)
        v_ana.addStretch(1)
        tabs.addTab(t_ana, "解析・ハードウェア")

        # Tab 2: Diagnosis thresholds
        t_diag = QWidget()
        f_diag = QFormLayout(t_diag)
        f_diag.setSpacing(10)

        self.hires_def_combo = QComboBox()
        self.hires_def_combo.addItem("標準 (>48kHz または >16bit)", "standard")
        self.hires_def_combo.addItem("JAS厳格定義 (>=96kHz かつ >=24bit)", "jas")
        idx_hr = self.hires_def_combo.findData(settings.hires_definition)
        self.hires_def_combo.setCurrentIndex(max(0, idx_hr))
        f_diag.addRow("ハイレゾ判定基準:", self.hires_def_combo)

        self.strict_fake_chk = QCheckBox(
            "厳格フェイク判定（自称と中身の乖離が疑われる場合はすべてフェイクとする）"
        )
        self.strict_fake_chk.setChecked(settings.strict_fake_policy)
        f_diag.addRow("判定ポリシー:", self.strict_fake_chk)

        self.fake_thresh_spin = QSpinBox()
        self.fake_thresh_spin.setRange(30, 95)
        self.fake_thresh_spin.setValue(settings.fake_threshold)
        f_diag.addRow("フェイク判定しきい値 (スコア):", self.fake_thresh_spin)

        self.susp_thresh_spin = QSpinBox()
        self.susp_thresh_spin.setRange(10, 80)
        self.susp_thresh_spin.setValue(settings.suspicious_threshold)
        f_diag.addRow("疑惑判定しきい値 (スコア):", self.susp_thresh_spin)

        self.cutoff_offset_spin = QDoubleSpinBox()
        self.cutoff_offset_spin.setRange(3.0, 30.0)
        self.cutoff_offset_spin.setDecimals(1)
        self.cutoff_offset_spin.setSuffix(" dB")
        self.cutoff_offset_spin.setValue(settings.cutoff_floor_offset_db)
        f_diag.addRow("カットオフ検出感度 (フロア比):", self.cutoff_offset_spin)

        tabs.addTab(t_diag, "診断しきい値")

        # Tab 3: Display & External tools
        t_disp = QWidget()
        v_disp = QVBoxLayout(t_disp)

        grp_ui = QGroupBox("グラフ既定表示")
        f_ui = QFormLayout(grp_ui)
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(COLORMAP_NAMES)
        self.cmap_combo.setCurrentText(settings.default_colormap)
        f_ui.addRow("スペクトログラム配色:", self.cmap_combo)

        self.scale_combo = QComboBox()
        self.scale_combo.addItems(["Linear", "Log"])
        self.scale_combo.setCurrentText(settings.default_freq_scale)
        f_ui.addRow("周波数スケール:", self.scale_combo)

        self.db_floor_spin = QDoubleSpinBox()
        self.db_floor_spin.setRange(-160.0, -60.0)
        self.db_floor_spin.setSingleStep(5.0)
        self.db_floor_spin.setSuffix(" dB")
        self.db_floor_spin.setValue(settings.default_db_floor)
        f_ui.addRow("dB表示下限:", self.db_floor_spin)

        self.guides_chk = QCheckBox("16k / 22.05k / Cutoff 基準線を既定表示")
        self.guides_chk.setChecked(settings.show_guide_lines)
        f_ui.addRow("ガイド線:", self.guides_chk)
        v_disp.addWidget(grp_ui)

        grp_ext = QGroupBox("外部デコーダ (ffmpeg / ffprobe)")
        f_ext = QFormLayout(grp_ext)
        self.ffmpeg_edit = QLineEdit(settings.ffmpeg_path)
        self.ffmpeg_edit.setPlaceholderText("空欄の場合はシステムPATHから自動検出")
        btn_ff_browse = QPushButton("参照...")
        btn_ff_browse.clicked.connect(lambda: self._browse_exe(self.ffmpeg_edit, "ffmpeg"))
        row_ff = QHBoxLayout()
        row_ff.addWidget(self.ffmpeg_edit)
        row_ff.addWidget(btn_ff_browse)
        f_ext.addRow("ffmpeg パス:", row_ff)

        self.ffprobe_edit = QLineEdit(settings.ffprobe_path)
        self.ffprobe_edit.setPlaceholderText("空欄の場合はシステムPATHから自動検出")
        btn_fp_browse = QPushButton("参照...")
        btn_fp_browse.clicked.connect(lambda: self._browse_exe(self.ffprobe_edit, "ffprobe"))
        row_fp = QHBoxLayout()
        row_fp.addWidget(self.ffprobe_edit)
        row_fp.addWidget(btn_fp_browse)
        f_ext.addRow("ffprobe パス:", row_fp)

        btn_test_ff = QPushButton("ffmpeg / ffprobe 動作テスト")
        btn_test_ff.clicked.connect(self._test_ffmpeg)
        f_ext.addRow("", btn_test_ff)
        v_disp.addWidget(grp_ext)

        grp_ai = QGroupBox("for AI エクスポート既定設定")
        f_ai = QFormLayout(grp_ai)
        self.ai_detail_combo = QComboBox()
        self.ai_detail_combo.addItem("コンパクト（推奨・トークン節約）", "compact")
        self.ai_detail_combo.addItem("フェイク・要確認のみ抽出", "flagged_only")
        self.ai_detail_combo.addItem("フル詳細（全データ）", "full")
        idx_aid = self.ai_detail_combo.findData(settings.ai_export_detail_level)
        self.ai_detail_combo.setCurrentIndex(max(0, idx_aid))
        f_ai.addRow("既定の情報量:", self.ai_detail_combo)

        self.ai_max_chars_spin = QSpinBox()
        self.ai_max_chars_spin.setRange(0, 500000)
        self.ai_max_chars_spin.setSingleStep(5000)
        self.ai_max_chars_spin.setSpecialValueText("分割なし (0)")
        self.ai_max_chars_spin.setSuffix(" 文字")
        self.ai_max_chars_spin.setValue(settings.ai_max_chars_per_file)
        f_ai.addRow("自動分割上限:", self.ai_max_chars_spin)
        v_disp.addWidget(grp_ai)

        v_disp.addStretch(1)

        tabs.addTab(t_disp, "表示・外部ツール")

        # Dialog Buttons
        btn_row = QHBoxLayout()
        btn_reset = QPushButton("既定値に戻す")
        btn_reset.clicked.connect(self._reset_defaults)
        btn_cancel = QPushButton("キャンセル")
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton("保存")
        btn_save.setObjectName("primaryBtn")
        btn_save.clicked.connect(self._on_accept)

        btn_row.addWidget(btn_reset)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save)
        root.addLayout(btn_row)

    def _browse_exe(self, target_edit: QLineEdit, title: str) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, f"{title} 実行ファイルを選択", "", "Executables (*.exe);;All Files (*)"
        )
        if path:
            target_edit.setText(path)

    def _test_ffmpeg(self) -> None:
        tmp = self._build_settings()
        ff, fp = resolve_ffmpeg_binaries(tmp)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        lines = []
        for label, exe in [("ffmpeg", ff), ("ffprobe", fp)]:
            if not exe:
                lines.append(f"{label}: 未検出")
                continue
            try:
                out = subprocess.run(
                    [exe, "-version"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5,
                    creationflags=flags,
                )
                first = (out.stdout or "").splitlines()[0] if out.stdout else "OK"
                lines.append(f"{label}: {exe}\n  -> {first}")
            except Exception as exc:
                lines.append(f"{label}: エラー ({exc})")
        QMessageBox.information(self, "外部ツール確認", "\n\n".join(lines))

    def _reset_defaults(self) -> None:
        d = AppSettings()
        self.fft_combo.setCurrentIndex(max(0, self.fft_combo.findData(d.fft_size)))
        self.auto_hw_chk.setChecked(d.auto_hardware_tuning)
        self.workers_spin.setValue(d.worker_threads)
        self.multiprocess_chk.setChecked(d.use_multiprocess)
        self.gpu_chk.setChecked(d.use_gpu_acceleration)
        self.fast_mode_chk.setChecked(d.fast_mode_for_long_files)
        self.max_sec_spin.setValue(d.full_analysis_max_sec)
        self.recursive_chk.setChecked(d.recursive_folder_scan)
        self.hires_def_combo.setCurrentIndex(max(0, self.hires_def_combo.findData(d.hires_definition)))
        self.strict_fake_chk.setChecked(d.strict_fake_policy)
        self.fake_thresh_spin.setValue(d.fake_threshold)
        self.susp_thresh_spin.setValue(d.suspicious_threshold)
        self.cutoff_offset_spin.setValue(d.cutoff_floor_offset_db)
        self.cmap_combo.setCurrentText(d.default_colormap)
        self.scale_combo.setCurrentText(d.default_freq_scale)
        self.db_floor_spin.setValue(d.default_db_floor)
        self.guides_chk.setChecked(d.show_guide_lines)
        self.ai_detail_combo.setCurrentIndex(max(0, self.ai_detail_combo.findData(d.ai_export_detail_level)))
        self.ai_max_chars_spin.setValue(d.ai_max_chars_per_file)
        self.ffmpeg_edit.setText(d.ffmpeg_path)
        self.ffprobe_edit.setText(d.ffprobe_path)

    def _build_settings(self) -> AppSettings:
        s = AppSettings(
            fft_size=int(self.fft_combo.currentData()),
            worker_threads=int(self.workers_spin.value()),
            auto_hardware_tuning=self.auto_hw_chk.isChecked(),
            use_multiprocess=self.multiprocess_chk.isChecked(),
            use_gpu_acceleration=self.gpu_chk.isChecked(),
            fast_mode_for_long_files=self.fast_mode_chk.isChecked(),
            full_analysis_max_sec=float(self.max_sec_spin.value()),
            recursive_folder_scan=self.recursive_chk.isChecked(),
            hires_definition=str(self.hires_def_combo.currentData()),
            strict_fake_policy=self.strict_fake_chk.isChecked(),
            fake_threshold=int(self.fake_thresh_spin.value()),
            suspicious_threshold=int(self.susp_thresh_spin.value()),
            cutoff_floor_offset_db=float(self.cutoff_offset_spin.value()),
            default_colormap=self.cmap_combo.currentText(),
            default_db_floor=float(self.db_floor_spin.value()),
            default_freq_scale=self.scale_combo.currentText(),
            show_guide_lines=self.guides_chk.isChecked(),
            ai_export_detail_level=str(self.ai_detail_combo.currentData()),
            ai_max_chars_per_file=int(self.ai_max_chars_spin.value()),
            ffmpeg_path=self.ffmpeg_edit.text().strip(),
            ffprobe_path=self.ffprobe_edit.text().strip(),
        )
        return sanitize_settings(s)

    def _on_accept(self) -> None:
        self._result_settings = self._build_settings()
        self.accept()

    def get_settings(self) -> AppSettings:
        return self._result_settings
