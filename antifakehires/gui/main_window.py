"""Main application window for AntiFakeHiRes."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QAction, QColor, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ..analyzer.hires_score import hires_grade_color
from ..audio_io import SUPPORTED_EXTENSIONS, collect_audio_files
from ..config import load_settings, save_settings
from ..exporter import export_for_ai_bundle, export_for_analyst, export_for_excel
from ..hardware import compute_execution_plan, detect_hardware_profile
from ..models import AnalysisReport, AppSettings, Verdict
from .ai_export_dialog import AiExportDialog
from .detail_panel import DetailPanel
from .settings_dialog import SettingsDialog
from .worker import BatchAnalysisCoordinator


class NumericTableWidgetItem(QTableWidgetItem):
    """QTableWidgetItem sorting by numeric UserRole+1 value when present."""

    def __lt__(self, other: QTableWidgetItem) -> bool:
        a = self.data(Qt.ItemDataRole.UserRole + 1)
        b = other.data(Qt.ItemDataRole.UserRole + 1)
        if a is not None and b is not None:
            return float(a) < float(b)
        return super().__lt__(other)


class MainWindow(QMainWindow):
    """Primary desktop window managing file queue, batch workers, results list, and detail views."""

    COL_VERDICT = 0
    COL_NAME = 1
    COL_FORMAT = 2
    COL_KBPS = 3
    COL_BIT = 4
    COL_BW = 5
    COL_HIRES_SCORE = 6
    COL_SCORE = 7

    def __init__(self, initial_paths: Optional[List[str]] = None) -> None:
        super().__init__()
        self.setWindowTitle("AntiFakeHiRes - 音源詳細解析・フェイクハイレゾ診断ツール")
        self.resize(1440, 920)
        self.setAcceptDrops(True)

        self.settings: AppSettings = load_settings()
        self.hw_profile = detect_hardware_profile()
        self.thread_pool = QThreadPool.globalInstance()
        self.thread_pool.setMaxThreadCount(self.settings.worker_threads)

        self._file_order: List[str] = []
        self._reports: Dict[str, AnalysisReport] = {}
        self._errors: Dict[str, str] = {}
        self._statuses: Dict[str, str] = {}
        self._cancel_event = threading.Event()
        self._active_tasks = 0
        self._batch_total = 0
        self._batch_done = 0
        self._running = False
        self._coordinator: Optional[BatchAnalysisCoordinator] = None

        self._build_toolbar()
        self._build_central_ui()
        self._build_status_bar()
        self._refresh_summary_counts()
        self._update_controls_state()

        if initial_paths:
            self.add_paths(initial_paths)

    def _build_toolbar(self) -> None:
        tb = QToolBar("MainToolbar")
        tb.setMovable(False)
        self.addToolBar(tb)

        self.btn_add_files = QPushButton("＋ ファイル追加")
        self.btn_add_files.clicked.connect(self._on_add_files)
        tb.addWidget(self.btn_add_files)

        self.btn_add_folder = QPushButton("＋ フォルダー追加")
        self.btn_add_folder.clicked.connect(self._on_add_folder)
        tb.addWidget(self.btn_add_folder)

        tb.addSeparator()

        self.btn_start = QPushButton("▶ 解析開始")
        self.btn_start.setObjectName("primaryBtn")
        self.btn_start.clicked.connect(self.start_analysis)
        tb.addWidget(self.btn_start)

        self.btn_stop = QPushButton("■ 中止")
        self.btn_stop.setObjectName("dangerBtn")
        self.btn_stop.clicked.connect(self.stop_analysis)
        tb.addWidget(self.btn_stop)

        tb.addSeparator()

        self.btn_remove = QPushButton("選択削除")
        self.btn_remove.clicked.connect(self._on_remove_selected)
        tb.addWidget(self.btn_remove)

        self.btn_clear = QPushButton("リストクリア")
        self.btn_clear.clicked.connect(self._on_clear_all)
        tb.addWidget(self.btn_clear)

        tb.addSeparator()

        self.btn_export_excel = QPushButton("📊 for Excel")
        self.btn_export_excel.setToolTip("Excel管理用データテーブル (.xlsx / .csv) で出力")
        self.btn_export_excel.clicked.connect(lambda: self._on_export_excel())
        tb.addWidget(self.btn_export_excel)

        self.btn_export_ai = QPushButton("🤖 for AI")
        self.btn_export_ai.setToolTip("AIが解釈しやすい構造化JSON / Markdown形式で出力")
        self.btn_export_ai.clicked.connect(lambda: self._on_export_ai())
        tb.addWidget(self.btn_export_ai)

        self.btn_export_analyst = QPushButton("🎛 for Analyst")
        self.btn_export_analyst.setToolTip("音楽専門家向け視覚レポート (.html / .md) で出力")
        self.btn_export_analyst.clicked.connect(lambda: self._on_export_analyst())
        tb.addWidget(self.btn_export_analyst)

        spacer = QWidget()
        spacer.setSizePolicy(
            spacer.sizePolicy().horizontalPolicy().Expanding,
            spacer.sizePolicy().verticalPolicy().Preferred,
        )
        tb.addWidget(spacer)

        self.btn_settings = QPushButton("⚙ 設定")
        self.btn_settings.clicked.connect(self._on_open_settings)
        tb.addWidget(self.btn_settings)

    def _build_central_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # Filter & Summary bar
        top_bar = QHBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("ファイル名 / コーデックで検索... (ファイルやフォルダーをここにドラッグ＆ドロップ可能)")
        self.search_edit.textChanged.connect(self._apply_filter)
        top_bar.addWidget(self.search_edit, 2)

        top_bar.addWidget(QLabel("診断フィルタ:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItem("すべて表示", "ALL")
        for v in Verdict:
            self.filter_combo.addItem(v.label_ja, v.value)
        self.filter_combo.addItem("未解析 / 解析中 / エラー", "PENDING_OR_ERR")
        self.filter_combo.currentIndexChanged.connect(self._apply_filter)
        top_bar.addWidget(self.filter_combo)

        self.summary_label = QLabel()
        self.summary_label.setStyleSheet("color: #cbd5e1; font-weight: 600; padding-left: 8px;")
        top_bar.addWidget(self.summary_label)
        root.addLayout(top_bar)

        # Vertical splitter: File list table (top) + 4-tab DetailPanel (bottom)
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            [
                "診断結果",
                "ファイル名",
                "形式 / 公称仕様",
                "kbps (実測 / 公称 / 乖離)",
                "bit (実測 / 公称 / 乖離)",
                "実効帯域 / 相当SR",
                "HiRes Score",
                "フェイク度",
            ]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_table_context_menu)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)

        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(self.COL_VERDICT, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_NAME, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(self.COL_FORMAT, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_KBPS, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_BIT, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_BW, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_HIRES_SCORE, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(self.COL_SCORE, QHeaderView.ResizeMode.ResizeToContents)

        splitter.addWidget(self.table)

        self.detail_panel = DetailPanel(self.settings)
        splitter.addWidget(self.detail_panel)
        splitter.setSizes([310, 520])
        root.addWidget(splitter, 1)

    def _build_status_bar(self) -> None:
        sb = QStatusBar()
        self.setStatusBar(sb)
        self.status_text = QLabel("準備完了 — 音声ファイルまたはフォルダーを追加してください。")
        sb.addWidget(self.status_text, 1)

        self.hw_label = QLabel(self.hw_profile.summary_line)
        self.hw_label.setStyleSheet("color: #64748b; font-size: 11px; padding-right: 8px;")
        sb.addPermanentWidget(self.hw_label)

        self.batch_progress = QProgressBar()
        self.batch_progress.setFixedWidth(240)
        self.batch_progress.setRange(0, 100)
        self.batch_progress.setValue(0)
        sb.addPermanentWidget(self.batch_progress)

    # Drag & Drop
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        paths = [u.toLocalFile() for u in urls if u.isLocalFile()]
        if paths:
            added = self.add_paths(paths)
            if added > 0 and not self._running:
                self.status_text.setText(f"{added} 件の音源を追加しました。「解析開始」で解析できます。")

    # Queue Management
    def add_paths(self, raw_paths: List[str]) -> int:
        files = collect_audio_files(raw_paths, recursive=self.settings.recursive_folder_scan)
        existing = {p.lower() for p in self._file_order}
        added = 0
        was_sorting = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)

        for fp in files:
            if fp.lower() in existing:
                continue
            existing.add(fp.lower())
            self._file_order.append(fp)
            self._statuses[fp] = "待機中"
            self._insert_pending_row(fp)
            added += 1

        self.table.setSortingEnabled(was_sorting)
        self._refresh_summary_counts()
        self._update_controls_state()
        self._apply_filter()
        return added

    def _insert_pending_row(self, file_path: str) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        p = Path(file_path)

        it_v = NumericTableWidgetItem("待機中")
        it_v.setData(Qt.ItemDataRole.UserRole, file_path)
        it_v.setData(Qt.ItemDataRole.UserRole + 1, -1.0)
        it_v.setForeground(QColor("#94a3b8"))

        it_n = QTableWidgetItem(p.name)
        it_n.setToolTip(file_path)
        it_n.setData(Qt.ItemDataRole.UserRole, file_path)

        self.table.setItem(row, self.COL_VERDICT, it_v)
        self.table.setItem(row, self.COL_NAME, it_n)
        for c in range(2, 7):
            it = NumericTableWidgetItem("--")
            it.setData(Qt.ItemDataRole.UserRole, file_path)
            it.setData(Qt.ItemDataRole.UserRole + 1, -1.0)
            self.table.setItem(row, c, it)

    def _find_row_by_path(self, file_path: str) -> int:
        for r in range(self.table.rowCount()):
            item = self.table.item(r, self.COL_NAME)
            if item and item.data(Qt.ItemDataRole.UserRole) == file_path:
                return r
        return -1

    def _on_add_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "音源ファイルを選択",
            "",
            f"Audio Files ({exts});;All Files (*)",
        )
        if files:
            added = self.add_paths(files)
            self.status_text.setText(f"{added} 件のファイルを追加しました。")

    def _on_add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "音源フォルダーを選択")
        if folder:
            added = self.add_paths([folder])
            self.status_text.setText(f"フォルダーから {added} 件の音源を追加しました。")

    def _on_remove_selected(self) -> None:
        if self._running:
            return
        selected_rows = sorted(
            {idx.row() for idx in self.table.selectionModel().selectedRows()}, reverse=True
        )
        for r in selected_rows:
            it = self.table.item(r, self.COL_NAME)
            if not it:
                continue
            fp = it.data(Qt.ItemDataRole.UserRole)
            self.table.removeRow(r)
            if fp in self._file_order:
                self._file_order.remove(fp)
            self._reports.pop(fp, None)
            self._errors.pop(fp, None)
            self._statuses.pop(fp, None)
        if not self._table_has_selection():
            self.detail_panel.set_report(None)
        self._refresh_summary_counts()
        self._update_controls_state()

    def _on_clear_all(self) -> None:
        if self._running:
            return
        self.table.setRowCount(0)
        self._file_order.clear()
        self._reports.clear()
        self._errors.clear()
        self._statuses.clear()
        self.detail_panel.set_report(None)
        self.batch_progress.setValue(0)
        self.status_text.setText("リストをクリアしました。")
        self._refresh_summary_counts()
        self._update_controls_state()

    def _table_has_selection(self) -> bool:
        return len(self.table.selectionModel().selectedRows()) > 0

    # Analysis Execution
    def start_analysis(self, only_paths: Optional[List[str]] = None) -> None:
        if self._running:
            return
        targets = only_paths if only_paths is not None else [
            fp for fp in self._file_order if fp not in self._reports
        ]
        if not targets:
            targets = list(self._file_order)
        if not targets:
            return

        self._cancel_event.clear()
        self._running = True
        self._batch_total = len(targets)
        self._batch_done = 0
        self._active_tasks = len(targets)
        self.batch_progress.setValue(0)

        use_mp, workers, fft_w, use_cuda = compute_execution_plan(
            len(targets), self.settings, self.hw_profile
        )
        mode_str = (
            f"並列プロセス x{workers} (FFTスレッド x{fft_w})"
            if use_mp
            else f"マルチコアFFT x{fft_w}"
        )
        self.status_text.setText(f"解析開始: {len(targets)} 件 [{mode_str}]")
        self._update_controls_state()

        for fp in targets:
            self._reports.pop(fp, None)
            self._errors.pop(fp, None)
            self._statuses[fp] = "待機中"
            self._set_row_status(fp, "待機中", "#94a3b8")

        coord = BatchAnalysisCoordinator(targets, self.settings, self._cancel_event, self)
        coord.started.connect(self._on_task_started)
        coord.progress.connect(self._on_task_progress)
        coord.finished.connect(self._on_task_finished)
        coord.failed.connect(self._on_task_failed)
        coord.cancelled.connect(self._on_task_cancelled)
        coord.batch_done.connect(self._on_batch_done)
        self._coordinator = coord
        coord.start()

    def _on_batch_done(self) -> None:
        self._coordinator = None
        if self._running:
            self._active_tasks = 0
            self._running = False
            self._update_controls_state()

    def stop_analysis(self) -> None:
        if not self._running:
            return
        self._cancel_event.set()
        self.status_text.setText("解析を中止しています...")

    def _set_row_status(self, file_path: str, text: str, color_hex: str) -> None:
        r = self._find_row_by_path(file_path)
        if r >= 0:
            it = self.table.item(r, self.COL_VERDICT)
            if it:
                it.setText(text)
                it.setForeground(QColor(color_hex))

    def _on_task_started(self, file_path: str) -> None:
        self._statuses[file_path] = "解析中 (0%)"
        self._set_row_status(file_path, "解析中 (0%)", "#38bdf8")
        self.status_text.setText(f"解析中: {Path(file_path).name}")

    def _on_task_progress(self, file_path: str, prog: float) -> None:
        pct = int(round(prog * 100))
        self._statuses[file_path] = f"解析中 ({pct}%)"
        self._set_row_status(file_path, f"解析中 ({pct}%)", "#38bdf8")

    def _on_task_finished(self, file_path: str, report: AnalysisReport) -> None:
        self._reports[file_path] = report
        self._statuses[file_path] = "完了"
        self._populate_report_row(file_path, report)
        self._advance_batch(file_path)

        # If this row is currently selected, update DetailPanel immediately
        selected = self.table.selectionModel().selectedRows()
        if selected:
            sel_item = self.table.item(selected[0].row(), self.COL_NAME)
            if sel_item and sel_item.data(Qt.ItemDataRole.UserRole) == file_path:
                self.detail_panel.set_report(report)

    def _on_task_failed(self, file_path: str, err: str) -> None:
        self._errors[file_path] = err
        self._statuses[file_path] = "エラー"
        r = self._find_row_by_path(file_path)
        if r >= 0:
            it = self.table.item(r, self.COL_VERDICT)
            if it:
                it.setText("エラー")
                it.setToolTip(err)
                it.setForeground(QColor("#ef4444"))
        self._advance_batch(file_path)

    def _on_task_cancelled(self, file_path: str) -> None:
        self._statuses[file_path] = "中止"
        self._set_row_status(file_path, "中止", "#94a3b8")
        self._advance_batch(file_path)

    def _advance_batch(self, _file_path: str) -> None:
        self._batch_done += 1
        self._active_tasks = max(0, self._active_tasks - 1)
        pct = int(round((self._batch_done / max(1, self._batch_total)) * 100))
        self.batch_progress.setValue(pct)
        self._refresh_summary_counts()
        self._apply_filter()

        if self._active_tasks == 0:
            self._running = False
            if self._cancel_event.is_set():
                self.status_text.setText(f"解析を中止しました（完了 {self._batch_done}/{self._batch_total} 件）")
            else:
                self.status_text.setText(f"解析完了: {self._batch_total} 件（エラー {len(self._errors)} 件）")
            self._update_controls_state()

            # Auto-select first completed row if nothing selected
            if not self._table_has_selection() and self.table.rowCount() > 0:
                self.table.selectRow(0)

    def closeEvent(self, event) -> None:
        if self._coordinator is not None and self._coordinator.isRunning():
            self._cancel_event.set()
            self._coordinator.wait(3000)
        super().closeEvent(event)

    def _populate_report_row(self, file_path: str, report: AnalysisReport) -> None:
        r = self._find_row_by_path(file_path)
        if r < 0:
            return
        was_sorting = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)

        m = report.metadata
        s = report.spectrum
        b = report.bitdepth
        br = report.bitrate
        dg = report.diagnosis

        # 0: Verdict
        it_v = NumericTableWidgetItem(dg.verdict.label_ja)
        it_v.setData(Qt.ItemDataRole.UserRole, file_path)
        it_v.setData(Qt.ItemDataRole.UserRole + 1, float(dg.fake_score))
        it_v.setForeground(QColor(dg.verdict.color_hex))
        self.table.setItem(r, self.COL_VERDICT, it_v)

        # 1: File Name
        it_n = QTableWidgetItem(m.file_name)
        it_n.setData(Qt.ItemDataRole.UserRole, file_path)
        it_n.setToolTip(file_path)
        self.table.setItem(r, self.COL_NAME, it_n)

        # 2: Format / Nominal
        fmt_str = (
            f"{m.container_format} ({m.codec_name}) | "
            f"{m.sample_rate_hz/1000.0:.1f}kHz / {m.reported_bit_depth}bit / {m.channels}ch"
        )
        it_f = NumericTableWidgetItem(fmt_str)
        it_f.setData(Qt.ItemDataRole.UserRole, file_path)
        it_f.setData(Qt.ItemDataRole.UserRole + 1, float(m.sample_rate_hz))
        self.table.setItem(r, self.COL_FORMAT, it_f)

        # 3: kbps
        kbps_str = f"{br.estimated_kbps:.0f} / {br.reported_kbps:.0f} ({br.kbps_deviation_pct:+.1f}%)"
        it_k = NumericTableWidgetItem(kbps_str)
        it_k.setData(Qt.ItemDataRole.UserRole, file_path)
        it_k.setData(Qt.ItemDataRole.UserRole + 1, float(br.kbps_deviation_pct))
        if br.kbps_deviation_pct <= -35:
            it_k.setForeground(QColor("#ef4444"))
        elif br.kbps_deviation_pct <= -15:
            it_k.setForeground(QColor("#f59e0b"))
        else:
            it_k.setForeground(QColor("#22c55e"))
        self.table.setItem(r, self.COL_KBPS, it_k)

        # 4: bit
        bit_str = f"{b.estimated_effective_bits:.1f} / {b.reported_bits} ({b.bit_deviation:+.1f} bit)"
        it_b = NumericTableWidgetItem(bit_str)
        it_b.setData(Qt.ItemDataRole.UserRole, file_path)
        it_b.setData(Qt.ItemDataRole.UserRole + 1, float(b.bit_deviation))
        if b.bit_deviation <= -4:
            it_b.setForeground(QColor("#ef4444"))
        elif b.bit_deviation <= -1.5:
            it_b.setForeground(QColor("#f59e0b"))
        else:
            it_b.setForeground(QColor("#22c55e"))
        self.table.setItem(r, self.COL_BIT, it_b)

        # 5: Bandwidth / Effective SR
        bw_str = f"{s.cutoff_hz/1000.0:.2f} kHz (相当 {s.effective_sr_hz/1000.0:.1f} kHz)"
        it_bw = NumericTableWidgetItem(bw_str)
        it_bw.setData(Qt.ItemDataRole.UserRole, file_path)
        it_bw.setData(Qt.ItemDataRole.UserRole + 1, float(s.cutoff_hz))
        self.table.setItem(r, self.COL_BW, it_bw)

        # 6: HiRes Score (10000-pt)
        it_hs = NumericTableWidgetItem(f"{dg.hires_score:,} [{dg.hires_grade}]")
        it_hs.setData(Qt.ItemDataRole.UserRole, file_path)
        it_hs.setData(Qt.ItemDataRole.UserRole + 1, float(dg.hires_score))
        it_hs.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        it_hs.setForeground(QColor(hires_grade_color(dg.hires_grade)))
        self.table.setItem(r, self.COL_HIRES_SCORE, it_hs)

        # 7: Fake score
        it_s = NumericTableWidgetItem(f"{dg.fake_score} %")
        it_s.setData(Qt.ItemDataRole.UserRole, file_path)
        it_s.setData(Qt.ItemDataRole.UserRole + 1, float(dg.fake_score))
        it_s.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        it_s.setForeground(QColor(dg.verdict.color_hex))
        self.table.setItem(r, self.COL_SCORE, it_s)

        self.table.setSortingEnabled(was_sorting)

    def _on_selection_changed(self) -> None:
        selected = self.table.selectionModel().selectedRows()
        if not selected:
            self.detail_panel.set_report(None)
            return
        row = selected[0].row()
        it = self.table.item(row, self.COL_NAME)
        if not it:
            return
        fp = it.data(Qt.ItemDataRole.UserRole)
        report = self._reports.get(fp)
        self.detail_panel.set_report(report)
        if fp in self._errors:
            self.status_text.setText(f"エラー ({Path(fp).name}): {self._errors[fp]}")

    def _apply_filter(self) -> None:
        q = self.search_edit.text().strip().lower()
        mode = self.filter_combo.currentData()

        for r in range(self.table.rowCount()):
            it_name = self.table.item(r, self.COL_NAME)
            it_fmt = self.table.item(r, self.COL_FORMAT)
            if not it_name:
                continue
            fp = it_name.data(Qt.ItemDataRole.UserRole)
            name_txt = it_name.text().lower()
            fmt_txt = (it_fmt.text().lower() if it_fmt else "")

            text_ok = (not q) or (q in name_txt) or (q in fmt_txt)
            report = self._reports.get(fp)

            if mode == "ALL":
                verdict_ok = True
            elif mode == "PENDING_OR_ERR":
                verdict_ok = report is None
            else:
                verdict_ok = report is not None and report.diagnosis.verdict.value == mode

            self.table.setRowHidden(r, not (text_ok and verdict_ok))

    def _refresh_summary_counts(self) -> None:
        total = len(self._file_order)
        auth = sum(
            1
            for rep in self._reports.values()
            if rep.diagnosis.verdict in (Verdict.AUTHENTIC_HIRES, Verdict.LIKELY_HIRES, Verdict.AUTHENTIC_CD)
        )
        susp = sum(
            1 for rep in self._reports.values() if rep.diagnosis.verdict == Verdict.SUSPICIOUS
        )
        fake = sum(
            1
            for rep in self._reports.values()
            if rep.diagnosis.verdict in (Verdict.FAKE_HIRES, Verdict.FAKE_SPEC, Verdict.LOSSY_TRANSCODE)
        )
        errs = len(self._errors)
        if self._reports:
            avg_hs = sum(rep.diagnosis.hires_score for rep in self._reports.values()) / len(self._reports)
            hs_part = f"  |  平均HiRes: {avg_hs:,.0f}/10,000"
        else:
            hs_part = ""
        self.summary_label.setText(
            f"総数: {total}  |  真正: {auth}  |  要確認: {susp}  |  フェイク/トランスコード: {fake}  |  エラー: {errs}{hs_part}"
        )

    def _update_controls_state(self) -> None:
        has_files = len(self._file_order) > 0
        has_reports = len(self._reports) > 0
        self.btn_add_files.setEnabled(not self._running)
        self.btn_add_folder.setEnabled(not self._running)
        self.btn_start.setEnabled(has_files and not self._running)
        self.btn_stop.setEnabled(self._running)
        self.btn_remove.setEnabled(has_files and not self._running)
        self.btn_clear.setEnabled(has_files and not self._running)
        self.btn_export_excel.setEnabled(has_reports)
        self.btn_export_ai.setEnabled(has_reports)
        self.btn_export_analyst.setEnabled(has_reports)
        self.btn_settings.setEnabled(not self._running)

    def _selected_report_paths(self) -> List[str]:
        paths: List[str] = []
        seen = set()
        for idx in self.table.selectionModel().selectedRows():
            it = self.table.item(idx.row(), self.COL_NAME)
            if it:
                fp = it.data(Qt.ItemDataRole.UserRole)
                if fp in self._reports and fp not in seen:
                    seen.add(fp)
                    paths.append(fp)
        return paths

    def _ordered_reports(self, only_paths: Optional[List[str]] = None) -> List[AnalysisReport]:
        if only_paths is not None:
            allowed = set(only_paths)
            return [self._reports[fp] for fp in self._file_order if fp in allowed and fp in self._reports]
        return [self._reports[fp] for fp in self._file_order if fp in self._reports]

    def _on_table_context_menu(self, pos) -> None:
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        it = self.table.item(row, self.COL_NAME)
        if not it:
            return
        fp = it.data(Qt.ItemDataRole.UserRole)

        menu = QMenu(self)
        act_open = QAction("格納フォルダーを開く", self)
        act_open.triggered.connect(lambda: self._open_containing_folder(fp))
        menu.addAction(act_open)

        act_reanalyze = QAction("このファイルを再解析", self)
        act_reanalyze.setEnabled(not self._running)
        act_reanalyze.triggered.connect(lambda: self.start_analysis([fp]))
        menu.addAction(act_reanalyze)

        sel_paths = self._selected_report_paths()
        if not sel_paths and fp in self._reports:
            sel_paths = [fp]
        if sel_paths:
            export_sub = menu.addMenu("選択音源をエクスポート")
            act_ex_xl = QAction("📊 for Excel (.xlsx / .csv)...", self)
            act_ex_xl.triggered.connect(lambda: self._on_export_excel(sel_paths))
            export_sub.addAction(act_ex_xl)

            act_ex_ai = QAction("🤖 for AI (.md / .json / .jsonl)...", self)
            act_ex_ai.triggered.connect(lambda: self._on_export_ai(sel_paths))
            export_sub.addAction(act_ex_ai)

            act_ex_an = QAction("🎛 for Analyst (.html / .md)...", self)
            act_ex_an.triggered.connect(lambda: self._on_export_analyst(sel_paths))
            export_sub.addAction(act_ex_an)

        act_del = QAction("リストから削除", self)
        act_del.setEnabled(not self._running)
        act_del.triggered.connect(self._on_remove_selected)
        menu.addAction(act_del)

        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _open_containing_folder(self, file_path: str) -> None:
        p = Path(file_path)
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            os.startfile(str(p.parent))  # pragma: no cover

    def _on_export_excel(self, only_paths: Optional[List[str]] = None) -> None:
        ordered = self._ordered_reports(only_paths)
        if not ordered:
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "for Excel エクスポート",
            "antifakehires_excel.xlsx",
            "Excel Workbook (*.xlsx);;CSV UTF-8 BOM (*.csv)",
        )
        if out_path:
            export_for_excel(ordered, out_path)
            self.status_text.setText(f"for Excel 出力完了: {out_path}")
            QMessageBox.information(self, "出力完了 (for Excel)", f"Excel向けレポートを保存しました:\n{out_path}")

    def _on_export_ai(self, only_paths: Optional[List[str]] = None) -> None:
        ordered = self._ordered_reports(only_paths)
        if not ordered:
            return
        dlg = AiExportDialog(ordered, self.settings, self)
        if not dlg.exec():
            return

        ext = dlg.selected_format_ext()
        detail_level = dlg.selected_detail_level()
        max_chars = dlg.selected_max_chars()

        self.settings.ai_export_detail_level = detail_level
        self.settings.ai_max_chars_per_file = max_chars
        save_settings(self.settings)

        filter_map = {
            ".md": ("AI Markdown (*.md);;AI Compact JSON (*.json);;AI JSON Lines (*.jsonl)", "AI Markdown (*.md)"),
            ".json": ("AI Markdown (*.md);;AI Compact JSON (*.json);;AI JSON Lines (*.jsonl)", "AI Compact JSON (*.json)"),
            ".jsonl": ("AI Markdown (*.md);;AI Compact JSON (*.json);;AI JSON Lines (*.jsonl)", "AI JSON Lines (*.jsonl)"),
        }
        filters, selected_filter = filter_map.get(
            ext, ("AI Markdown (*.md);;AI Compact JSON (*.json);;AI JSON Lines (*.jsonl)", "AI Markdown (*.md)")
        )
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "for AI エクスポート",
            f"antifakehires_ai{ext}",
            filters,
            selected_filter,
        )
        if out_path:
            res = export_for_ai_bundle(
                ordered,
                out_path,
                settings=self.settings,
                detail_level=detail_level,
                max_chars_per_file=max_chars,
            )
            if res.was_split:
                paths_txt = "\n".join(f"• {p}" for p in res.files)
                self.status_text.setText(
                    f"for AI 分割出力完了 ({len(res.files)} ファイル / 約 {res.estimated_tokens:,} トークン)"
                )
                QMessageBox.information(
                    self,
                    "出力完了 (for AI / 自動分割)",
                    f"文字数上限に基づき {len(res.files)} ファイルへ自動分割して保存しました\n"
                    f"（合計 約 {res.total_chars:,} 文字 / 約 {res.estimated_tokens:,} トークン）:\n\n"
                    f"{paths_txt}\n\n"
                    f"AIへは Part 1 から順番にアップロードしてください。",
                )
            else:
                self.status_text.setText(f"for AI 出力完了: {res.files[0]}")
                QMessageBox.information(
                    self,
                    "出力完了 (for AI)",
                    f"AI向けデータを保存しました\n"
                    f"（約 {res.total_chars:,} 文字 / 約 {res.estimated_tokens:,} トークン）:\n{res.files[0]}",
                )

    def _on_export_analyst(self, only_paths: Optional[List[str]] = None) -> None:
        ordered = self._ordered_reports(only_paths)
        if not ordered:
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "for Analyst エクスポート",
            "antifakehires_analyst.html",
            "Analyst HTML Dossier (*.html);;Analyst Markdown Report (*.md)",
        )
        if out_path:
            export_for_analyst(ordered, out_path)
            self.status_text.setText(f"for Analyst 出力完了: {out_path}")
            QMessageBox.information(self, "出力完了 (for Analyst)", f"専門家向け鑑定レポートを保存しました:\n{out_path}")

    def _on_open_settings(self) -> None:
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            self.settings = dlg.get_settings()
            save_settings(self.settings)
            self.thread_pool.setMaxThreadCount(self.settings.worker_threads)
            self.detail_panel.apply_settings(self.settings)
            self.status_text.setText("設定を保存しました。")
