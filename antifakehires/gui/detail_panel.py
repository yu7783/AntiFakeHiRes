"""4-tab forensic detail panel showing verdict, KPIs, spectrogram, spectrum, and bit depth."""

from __future__ import annotations

from typing import List, Optional, Tuple
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..analyzer.hires_score import HIRES_PILLAR_LABELS_JA, HIRES_PILLAR_MAX, hires_grade_color
from ..models import AnalysisReport, AppSettings
from .colormaps import COLORMAP_NAMES
from .widgets.bitplane_widget import BitPlaneWidget
from .widgets.spectrogram_widget import SpectrogramWidget
from .widgets.spectrum_widget import SpectrumWidget
from .widgets.temporal_widget import TemporalConsistencyWidget


def _make_kv_table(headers: Tuple[str, str]) -> QTableWidget:
    tbl = QTableWidget(0, 2)
    tbl.setHorizontalHeaderLabels(list(headers))
    tbl.verticalHeader().setVisible(False)
    tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    tbl.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
    tbl.setAlternatingRowColors(True)
    tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    return tbl


def _fill_kv_table(tbl: QTableWidget, rows: List[Tuple[str, str]]) -> None:
    tbl.setRowCount(len(rows))
    for i, (k, v) in enumerate(rows):
        k_item = QTableWidgetItem(k)
        k_item.setForeground(QColor("#94a3b8"))
        v_item = QTableWidgetItem(v)
        tbl.setItem(i, 0, k_item)
        tbl.setItem(i, 1, v_item)


class MetricCard(QFrame):
    """Compact KPI summary card."""

    def __init__(self, title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("metricCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(3)

        self.title_lbl = QLabel(title)
        self.title_lbl.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600;")
        self.value_lbl = QLabel("--")
        self.value_lbl.setStyleSheet("color: #f8fafc; font-size: 18px; font-weight: 700;")
        self.sub_lbl = QLabel("--")
        self.sub_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        self.sub_lbl.setWordWrap(True)

        lay.addWidget(self.title_lbl)
        lay.addWidget(self.value_lbl)
        lay.addWidget(self.sub_lbl)

    def set_values(self, main_text: str, sub_text: str, accent_hex: str = "#f8fafc") -> None:
        self.value_lbl.setText(main_text)
        self.value_lbl.setStyleSheet(f"color: {accent_hex}; font-size: 18px; font-weight: 700;")
        self.sub_lbl.setText(sub_text)


class DetailPanel(QWidget):
    """Tabbed inspection panel bound to the selected AnalysisReport."""

    def __init__(self, settings: AppSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self._report: Optional[AnalysisReport] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        self._build_summary_tab()
        self._build_spectrogram_tab()
        self._build_spectrum_tab()
        self._build_bitdepth_tab()
        self._build_advanced_tab()

    def apply_settings(self, settings: AppSettings) -> None:
        self._settings = settings
        self.cmap_combo.setCurrentText(settings.default_colormap)
        self.db_floor_combo.setCurrentText(f"{int(settings.default_db_floor)} dB")
        is_log = settings.default_freq_scale == "Log"
        self.spec_scale_combo.setCurrentIndex(1 if is_log else 0)
        self.spectrum_scale_combo.setCurrentIndex(1 if is_log else 0)
        self.guides_chk.setChecked(settings.show_guide_lines)
        self.spectrogram_widget.set_options(
            colormap=settings.default_colormap,
            db_floor=settings.default_db_floor,
            log_scale=is_log,
            show_guides=settings.show_guide_lines,
        )
        self.spectrum_widget.set_options(log_scale=is_log)

    def _build_summary_tab(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        # Verdict Banner
        self.verdict_banner = QFrame()
        self.verdict_banner.setObjectName("verdictBanner")
        vb_lay = QHBoxLayout(self.verdict_banner)
        vb_lay.setContentsMargins(14, 12, 14, 12)

        left_vb = QVBoxLayout()
        self.verdict_title = QLabel("ファイルを選択してください")
        self.verdict_title.setStyleSheet("font-size: 18px; font-weight: 700; color: #f8fafc;")
        self.verdict_desc = QLabel("左/上のリストから解析済み音源をクリックすると詳細が表示されます。")
        self.verdict_desc.setWordWrap(True)
        self.verdict_desc.setStyleSheet("color: #cbd5e1;")
        left_vb.addWidget(self.verdict_title)
        left_vb.addWidget(self.verdict_desc)

        right_vb = QVBoxLayout()
        right_vb.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.hires_score_label = QLabel("HiRes Score: -- / 10,000 [--]")
        self.hires_score_label.setStyleSheet("font-weight: 700; font-size: 14px; color: #38bdf8;")
        self.hires_score_bar = QProgressBar()
        self.hires_score_bar.setRange(0, 10000)
        self.hires_score_bar.setValue(0)
        self.hires_score_bar.setTextVisible(False)
        self.hires_score_bar.setFixedSize(200, 10)
        right_vb.addWidget(self.hires_score_label)
        right_vb.addWidget(self.hires_score_bar)

        self.score_label = QLabel("フェイク度: -- / 100")
        self.score_label.setStyleSheet("font-weight: 700; font-size: 13px; margin-top: 4px;")
        self.score_bar = QProgressBar()
        self.score_bar.setRange(0, 100)
        self.score_bar.setValue(0)
        self.score_bar.setFixedWidth(200)
        right_vb.addWidget(self.score_label)
        right_vb.addWidget(self.score_bar)

        vb_lay.addLayout(left_vb, 1)
        vb_lay.addLayout(right_vb)
        lay.addWidget(self.verdict_banner)

        # 4 KPI Cards
        cards_grid = QGridLayout()
        cards_grid.setSpacing(8)
        self.card_kbps = MetricCard("実効 kbps 推定 / 乖離度")
        self.card_bits = MetricCard("実効 bit 推定 / 乖離度")
        self.card_bw = MetricCard("実効周波数帯域 / 相当SR")
        self.card_dyn = MetricCard("ダイナミクス / ステレオ位相")
        cards_grid.addWidget(self.card_kbps, 0, 0)
        cards_grid.addWidget(self.card_bits, 0, 1)
        cards_grid.addWidget(self.card_bw, 0, 2)
        cards_grid.addWidget(self.card_dyn, 0, 3)
        lay.addLayout(cards_grid)

        # 6-pillar HiRes Score Breakdown
        self.hires_pillars_frame = QFrame()
        self.hires_pillars_frame.setObjectName("metricCard")
        hp_outer = QVBoxLayout(self.hires_pillars_frame)
        hp_outer.setContentsMargins(12, 8, 12, 8)
        hp_outer.setSpacing(6)
        hp_head = QLabel("HiRes Score 内訳 (10,000点満点・厳格評価)")
        hp_head.setStyleSheet("font-weight: 700; color: #38bdf8; font-size: 12px;")
        hp_outer.addWidget(hp_head)

        hp_grid = QGridLayout()
        hp_grid.setHorizontalSpacing(14)
        hp_grid.setVerticalSpacing(6)
        self._pillar_bars = {}
        self._pillar_val_lbls = {}
        for idx, (pkey, pmax) in enumerate(HIRES_PILLAR_MAX.items()):
            r_i, c_i = divmod(idx, 3)
            cell_w = QWidget()
            cell_lay = QVBoxLayout(cell_w)
            cell_lay.setContentsMargins(0, 0, 0, 0)
            cell_lay.setSpacing(2)
            row_top = QHBoxLayout()
            row_top.setContentsMargins(0, 0, 0, 0)
            lbl_k = QLabel(HIRES_PILLAR_LABELS_JA.get(pkey, pkey))
            lbl_k.setStyleSheet("color: #cbd5e1; font-size: 11px;")
            lbl_v = QLabel(f"-- / {pmax:,}")
            lbl_v.setStyleSheet("color: #94a3b8; font-size: 11px; font-weight: 600;")
            row_top.addWidget(lbl_k)
            row_top.addStretch(1)
            row_top.addWidget(lbl_v)
            bar = QProgressBar()
            bar.setRange(0, pmax)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(7)
            cell_lay.addLayout(row_top)
            cell_lay.addWidget(bar)
            hp_grid.addWidget(cell_w, r_i, c_i)
            self._pillar_bars[pkey] = bar
            self._pillar_val_lbls[pkey] = lbl_v

        hp_outer.addLayout(hp_grid)
        lay.addWidget(self.hires_pillars_frame)

        # Diagnostic Findings Table
        f_lbl = QLabel("診断根拠・フォレンジック所見")
        f_lbl.setStyleSheet("font-weight: 700; color: #38bdf8; margin-top: 4px;")
        lay.addWidget(f_lbl)

        self.findings_table = QTableWidget(0, 4)
        self.findings_table.setHorizontalHeaderLabels(["重要度", "項目", "診断ポイント", "詳細"])
        self.findings_table.verticalHeader().setVisible(False)
        self.findings_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.findings_table.setWordWrap(True)
        self.findings_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.findings_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.findings_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.findings_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.findings_table.setMinimumHeight(170)
        lay.addWidget(self.findings_table)

        # Metadata Table
        m_lbl = QLabel("ファイル情報・メタデータ")
        m_lbl.setStyleSheet("font-weight: 700; color: #38bdf8; margin-top: 4px;")
        lay.addWidget(m_lbl)

        self.meta_table = _make_kv_table(("プロパティ", "値"))
        self.meta_table.setMinimumHeight(180)
        lay.addWidget(self.meta_table)

        scroll.setWidget(container)
        self.tabs.addTab(scroll, "診断サマリー")

    def _build_spectrogram_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("カラーマップ:"))
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(COLORMAP_NAMES)
        self.cmap_combo.setCurrentText(self._settings.default_colormap)
        ctrl.addWidget(self.cmap_combo)

        ctrl.addWidget(QLabel("周波数軸:"))
        self.spec_scale_combo = QComboBox()
        self.spec_scale_combo.addItems(["Linear (線形)", "Log (対数)"])
        self.spec_scale_combo.setCurrentIndex(1 if self._settings.default_freq_scale == "Log" else 0)
        ctrl.addWidget(self.spec_scale_combo)

        ctrl.addWidget(QLabel("ダイナミックレンジ下限:"))
        self.db_floor_combo = QComboBox()
        self.db_floor_combo.addItems(["-96 dB", "-110 dB", "-120 dB", "-140 dB"])
        self.db_floor_combo.setCurrentText(f"{int(self._settings.default_db_floor)} dB")
        ctrl.addWidget(self.db_floor_combo)

        self.guides_chk = QCheckBox("基準線を表示 (16k / 22.05k / Cutoff)")
        self.guides_chk.setChecked(self._settings.show_guide_lines)
        ctrl.addWidget(self.guides_chk)

        ctrl.addStretch(1)
        self.save_spec_btn = QPushButton("PNG保存")
        ctrl.addWidget(self.save_spec_btn)
        lay.addLayout(ctrl)

        self.spectrogram_widget = SpectrogramWidget()
        self.spectrogram_widget.set_options(
            colormap=self._settings.default_colormap,
            db_floor=self._settings.default_db_floor,
            log_scale=(self._settings.default_freq_scale == "Log"),
            show_guides=self._settings.show_guide_lines,
        )
        lay.addWidget(self.spectrogram_widget, 1)

        self.cmap_combo.currentTextChanged.connect(
            lambda txt: self.spectrogram_widget.set_options(colormap=txt)
        )
        self.spec_scale_combo.currentIndexChanged.connect(
            lambda idx: self.spectrogram_widget.set_options(log_scale=(idx == 1))
        )
        self.db_floor_combo.currentTextChanged.connect(
            lambda txt: self.spectrogram_widget.set_options(
                db_floor=float(txt.replace(" dB", ""))
            )
        )
        self.guides_chk.toggled.connect(
            lambda chk: self.spectrogram_widget.set_options(show_guides=chk)
        )
        self.save_spec_btn.clicked.connect(self._on_save_spectrogram_png)

        self.tabs.addTab(w, "スペクトログラム")

    def _build_spectrum_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        ctrl = QHBoxLayout()
        ctrl.addWidget(QLabel("周波数軸:"))
        self.spectrum_scale_combo = QComboBox()
        self.spectrum_scale_combo.addItems(["Linear (線形)", "Log (対数)"])
        self.spectrum_scale_combo.setCurrentIndex(1 if self._settings.default_freq_scale == "Log" else 0)
        ctrl.addWidget(self.spectrum_scale_combo)

        self.chk_peak = QCheckBox("Peak (最大値)")
        self.chk_peak.setChecked(True)
        self.chk_peak.setStyleSheet("color: #f59e0b;")
        self.chk_p95 = QCheckBox("95th Percentile")
        self.chk_p95.setChecked(True)
        self.chk_p95.setStyleSheet("color: #38bdf8;")
        self.chk_avg = QCheckBox("Average (平均)")
        self.chk_avg.setChecked(True)
        self.chk_avg.setStyleSheet("color: #22c55e;")

        ctrl.addWidget(self.chk_peak)
        ctrl.addWidget(self.chk_p95)
        ctrl.addWidget(self.chk_avg)
        ctrl.addStretch(1)
        lay.addLayout(ctrl)

        self.spectrum_widget = SpectrumWidget()
        self.spectrum_widget.set_options(log_scale=(self._settings.default_freq_scale == "Log"))
        lay.addWidget(self.spectrum_widget, 2)

        self.band_table = _make_kv_table(("スペクトラム・超高域指標", "測定値"))
        self.band_table.setMaximumHeight(220)
        lay.addWidget(self.band_table, 1)

        self.spectrum_scale_combo.currentIndexChanged.connect(
            lambda idx: self.spectrum_widget.set_options(log_scale=(idx == 1))
        )
        self.chk_peak.toggled.connect(lambda v: self.spectrum_widget.set_options(show_peak=v))
        self.chk_p95.toggled.connect(lambda v: self.spectrum_widget.set_options(show_p95=v))
        self.chk_avg.toggled.connect(lambda v: self.spectrum_widget.set_options(show_avg=v))

        self.tabs.addTab(w, "周波数スペクトラム")

    def _build_bitdepth_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        lbl_bp = QLabel("PCM ビット平面アクティビティ（ゼロパディング / ビット利用分布）")
        lbl_bp.setStyleSheet("font-weight: 700; color: #38bdf8;")
        lay.addWidget(lbl_bp)

        self.bitplane_widget = BitPlaneWidget()
        lay.addWidget(self.bitplane_widget, 1)

        tables_row = QHBoxLayout()
        self.bit_detail_table = _make_kv_table(("ビット深度フォレンジック指標", "値"))
        self.dyn_detail_table = _make_kv_table(("ダイナミクス・ラウドネス・位相", "値"))
        tables_row.addWidget(self.bit_detail_table)
        tables_row.addWidget(self.dyn_detail_table)
        lay.addLayout(tables_row, 1)

        self.tabs.addTab(w, "ビット深度・ダイナミクス")

    def _build_advanced_tab(self) -> None:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        cards = QHBoxLayout()
        self.adv_card_codec = MetricCard("コーデック指紋 / Swiss-Cheese")
        self.adv_card_exciter = MetricCard("エキサイタ / リサンプリング / ディザ")
        self.adv_card_r128 = MetricCard("EBU R128 / 帯域位相")
        cards.addWidget(self.adv_card_codec)
        cards.addWidget(self.adv_card_exciter)
        cards.addWidget(self.adv_card_r128)
        lay.addLayout(cards)

        lbl_tm = QLabel("時間セグメント別 実効カットオフ一貫性（部分アップサンプリング / スプライス検証）")
        lbl_tm.setStyleSheet("font-weight: 700; color: #38bdf8;")
        lay.addWidget(lbl_tm)

        self.temporal_widget = TemporalConsistencyWidget()
        lay.addWidget(self.temporal_widget, 1)

        self.adv_table = _make_kv_table(("高度フォレンジック指標", "測定値"))
        lay.addWidget(self.adv_table, 1)

        self.tabs.addTab(w, "高度フォレンジック")

    def _on_save_spectrogram_png(self) -> None:
        if self._report is None:
            return
        default_name = f"{self._report.metadata.file_name}_spectrogram.png"
        out_path, _ = QFileDialog.getSaveFileName(
            self, "スペクトログラムをPNG保存", default_name, "PNG Images (*.png)"
        )
        if out_path:
            ok = self.spectrogram_widget.export_png(out_path)
            if ok:
                QMessageBox.information(self, "保存完了", f"保存しました:\n{out_path}")

    def set_report(self, report: Optional[AnalysisReport]) -> None:
        self._report = report
        if report is None:
            self.verdict_title.setText("ファイルを選択してください")
            self.verdict_desc.setText("解析済み音源を選択すると詳細なフォレンジック結果が表示されます。")
            self.hires_score_label.setText("HiRes Score: -- / 10,000 [--]")
            self.hires_score_bar.setValue(0)
            for pkey, pmax in HIRES_PILLAR_MAX.items():
                self._pillar_bars[pkey].setValue(0)
                self._pillar_val_lbls[pkey].setText(f"-- / {pmax:,}")
            self.score_label.setText("フェイク度: -- / 100")
            self.score_bar.setValue(0)
            self.card_kbps.set_values("--", "--")
            self.card_bits.set_values("--", "--")
            self.card_bw.set_values("--", "--")
            self.card_dyn.set_values("--", "--")
            self.findings_table.setRowCount(0)
            self.meta_table.setRowCount(0)
            self.spectrogram_widget.set_data(None)
            self.spectrum_widget.set_data(None)
            self.bitplane_widget.set_data(None)
            self.temporal_widget.set_data(None)
            self.adv_card_codec.set_values("--", "--")
            self.adv_card_exciter.set_values("--", "--")
            self.adv_card_r128.set_values("--", "--")
            self.adv_table.setRowCount(0)
            self.band_table.setRowCount(0)
            self.bit_detail_table.setRowCount(0)
            self.dyn_detail_table.setRowCount(0)
            return

        m = report.metadata
        s = report.spectrum
        b = report.bitdepth
        br = report.bitrate
        d = report.dynamics
        st = report.stereo
        dg = report.diagnosis

        # Banner
        col = dg.verdict.color_hex
        self.verdict_title.setText(f"[{dg.verdict.label_ja}]  {m.file_name}")
        self.verdict_title.setStyleSheet(f"font-size: 17px; font-weight: 700; color: {col};")
        self.verdict_desc.setText(dg.summary)
        self.verdict_banner.setStyleSheet(
            f"QFrame#verdictBanner {{ background-color: #181d27; border: 1px solid {col}; border-radius: 8px; }}"
        )
        hs_col = hires_grade_color(dg.hires_grade)
        self.hires_score_label.setText(
            f"HiRes Score: {dg.hires_score:,} / 10,000 [{dg.hires_grade}]"
        )
        self.hires_score_label.setStyleSheet(f"font-weight: 700; font-size: 14px; color: {hs_col};")
        self.hires_score_bar.setValue(dg.hires_score)
        self.hires_score_bar.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {hs_col}; border-radius: 4px; }}"
        )
        for pkey, pmax in HIRES_PILLAR_MAX.items():
            pval = int(dg.hires_score_breakdown.get(pkey, 0))
            self._pillar_bars[pkey].setValue(max(0, min(pmax, pval)))
            self._pillar_val_lbls[pkey].setText(f"{pval:,} / {pmax:,}")

        self.score_label.setText(f"フェイク度: {dg.fake_score} / 100 (信頼度: {dg.confidence})")
        self.score_bar.setValue(dg.fake_score)
        self.score_bar.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {col}; border-radius: 4px; }}"
        )

        # KPI Cards
        kbps_col = "#ef4444" if br.kbps_deviation_pct <= -35 else ("#f59e0b" if br.kbps_deviation_pct <= -15 else "#22c55e")
        self.card_kbps.set_values(
            f"{br.estimated_kbps:.0f} kbps",
            f"公称: {br.reported_kbps:.0f} kbps  |  乖離: {br.kbps_deviation:+.0f} kbps ({br.kbps_deviation_pct:+.1f}%)",
            kbps_col,
        )

        bit_col = "#ef4444" if b.bit_deviation <= -4 else ("#f59e0b" if b.bit_deviation <= -1.5 else "#22c55e")
        self.card_bits.set_values(
            f"{b.estimated_effective_bits:.1f} bit",
            f"公称: {b.reported_bits} bit  |  乖離: {b.bit_deviation:+.1f} bit ({b.bit_deviation_pct:+.1f}%)\n動的ENOB: {b.dynamic_enob:.1f} bit",
            bit_col,
        )

        bw_col = "#ef4444" if s.sr_deviation_pct <= -40 else ("#f59e0b" if s.sr_deviation_pct <= -15 else "#38bdf8")
        self.card_bw.set_values(
            f"{s.cutoff_hz/1000.0:.2f} kHz",
            f"相当SR: {s.effective_sr_hz/1000.0:.1f} kHz (公称 {m.sample_rate_hz/1000.0:.1f} kHz, {s.sr_deviation_pct:+.1f}%)",
            bw_col,
        )

        dyn_col = "#f59e0b" if (d.clipped_runs >= 5 or st.is_dual_mono) else "#e2e8f0"
        self.card_dyn.set_values(
            f"DR {d.dr_score_db:.1f} dB / {d.approx_lufs:.1f} LUFS",
            f"TruePeak: {d.true_peak_dbtp:.2f} dBTP  |  L/R相関: {st.correlation:.3f}",
            dyn_col,
        )

        # Findings Table
        sev_colors = {
            "ALERT": "#ef4444",
            "WARN": "#f59e0b",
            "OK": "#22c55e",
            "INFO": "#38bdf8",
        }
        self.findings_table.setRowCount(len(dg.findings))
        for i, f in enumerate(dg.findings):
            it_sev = QTableWidgetItem(f.severity)
            it_sev.setForeground(QColor(sev_colors.get(f.severity, "#e5e7eb")))
            it_sev.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.findings_table.setItem(i, 0, it_sev)
            self.findings_table.setItem(i, 1, QTableWidgetItem(f.category))
            self.findings_table.setItem(i, 2, QTableWidgetItem(f.title))
            self.findings_table.setItem(i, 3, QTableWidgetItem(f.detail))
        self.findings_table.resizeRowsToContents()

        # Metadata Table
        size_mb = m.file_size_bytes / (1024.0 * 1024.0)
        meta_rows = [
            ("ファイルパス", m.file_path),
            ("コンテナ / コーデック", f"{m.container_format} / {m.codec_long_name}"),
            ("ファイルサイズ / 長さ", f"{size_mb:.2f} MB / {m.duration_sec:.2f} 秒 (解析対象 {report.analyzed_duration_sec:.1f} 秒)"),
            ("公称仕様", f"{m.sample_rate_hz:,} Hz / {m.reported_bit_depth} bit / {m.channels} ch ({m.channel_layout})"),
            ("公称ビットレート / 非圧縮PCM比", f"{m.reported_kbps:.1f} kbps (非圧縮PCM換算 {m.nominal_pcm_kbps:.1f} kbps)"),
            ("エンコーダ / ツール", m.encoder_tool or "記載なし"),
            ("解析所要時間", f"{report.analysis_time_sec:.2f} 秒 ({'高速サンプリング' if report.used_fast_sampling else '全編解析'})"),
        ]
        for tk, tv in list(m.tags.items())[:12]:
            meta_rows.append((f"Tag: {tk}", tv))
        _fill_kv_table(self.meta_table, meta_rows)

        # Charts
        self.spectrogram_widget.set_data(s)
        self.spectrum_widget.set_data(s)
        self.bitplane_widget.set_data(b)
        fore = report.forensics
        self.temporal_widget.set_data(fore, s.nyquist_hz)

        # Advanced Forensics Cards & Table
        codec_col = "#a855f7" if fore.lossy_fingerprint_score >= 52 else "#22c55e"
        self.adv_card_codec.set_values(
            fore.suspected_codec,
            f"指紋スコア: {fore.lossy_fingerprint_score:.0f}/100 | Swiss-Cheese: {fore.swiss_cheese_score:.1f}/100",
            codec_col,
        )
        exc_col = "#ef4444" if fore.exciter_suspected else ("#f59e0b" if b.dithered_16bit_suspected else "#38bdf8")
        self.adv_card_exciter.set_values(
            f"エキサイタ {fore.exciter_score:.0f}/100 ({b.dither_type})",
            f"遷移幅: {fore.transition_width_hz:,.0f} Hz | シーム段差: {fore.seam_discontinuity_db:.1f} dB",
            exc_col,
        )
        r128_col = "#f59e0b" if (d.isp_overshoot_db >= 1.0 or st.hf_stereo_collapse_db >= 10.0) else "#e2e8f0"
        self.adv_card_r128.set_values(
            f"LRA {d.lra_lu:.1f} LU / ISP +{d.isp_overshoot_db:.2f} dB",
            f"ST-Max: {d.short_term_max_lufs:.1f} LUFS | 高域ステレオ崩壊: {st.hf_stereo_collapse_db:.1f} dB",
            r128_col,
        )

        adv_rows = [
            ("推定元コーデック / 指紋スコア", f"{fore.suspected_codec} ({fore.lossy_fingerprint_score:.1f} / 100)"),
            ("Swiss-Cheese 高域サブバンド欠損スコア", f"{fore.swiss_cheese_score:.1f} / 100"),
            ("フィルタ通過帯域 / 阻止帯域 / 遷移幅", f"{fore.passband_edge_hz:,.0f} Hz -> {fore.stopband_start_hz:,.0f} Hz (遷移幅 {fore.transition_width_hz:,.0f} Hz)"),
            ("Opus 20kHz崖 / 44.1k→48k崖", f"20k崖 {fore.opus_20k_cliff_db:.1f} dB / 22k崖 {fore.cd44_22k_cliff_db:.1f} dB ({'44.1k→48kリサンプル検出' if fore.resampled_44k_to_48k_detected else '通常'})"),
            ("静かな曲・アコースティック救済", f"適用 ({fore.soft_acoustic_reason})" if fore.is_soft_acoustic_profile else "対象外"),
            ("22kHz付近 シーム段差 / フラットネス急変", f"{fore.seam_discontinuity_db:.1f} dB / {fore.ultrasonic_flatness_jump:+.3f} (可聴 {fore.audible_spectral_flatness:.3f} -> 超高域 {fore.ultrasonic_spectral_flatness:.3f})"),
            ("人工超高域エキサイタスコア", f"{fore.exciter_score:.1f} / 100 ({'疑惑あり' if fore.exciter_suspected else '正常'})"),
            ("ディザ / ノイズシェーピング分類", f"{b.dither_type} (Mode-Step推定: {f'{b.mode_step_bits:.2f} bit' if b.mode_step_bits is not None else 'N/A'})"),
            ("スペクトル重心 / ロールオフ (85% / 95%)", f"{fore.spectral_centroid_hz:,.0f} Hz / {fore.spectral_rolloff_85_hz:,.0f} Hz / {fore.spectral_rolloff_95_hz:,.0f} Hz"),
            ("トランジェント プリリンギング比 (>5kHz)", f"{fore.transient_pre_ring_ratio:.3f}"),
            ("時間セグメント帯域一貫性", f"カットオフ標準偏差 {fore.cutoff_stability_hz:,.0f} Hz / 超高域率 {fore.ultrasonic_active_ratio_pct:.0f}% ({'不整合検出' if fore.temporal_inconsistency_detected else '一貫'})"),
            ("EBU R128 Momentary / Short-Term Max / LRA", f"{d.momentary_max_lufs:.2f} / {d.short_term_max_lufs:.2f} LUFS / LRA {d.lra_lu:.2f} LU"),
            ("ISP (インターサンプルピーク) 超過", f"+{d.isp_overshoot_db:.2f} dB (Sample {d.sample_peak_dbfs:.2f} vs TruePeak {d.true_peak_dbtp:.2f})"),
            ("3帯域 L/R相関 (Low / Mid / High)", f"Low {st.low_corr:.3f} / Mid {st.mid_corr:.3f} / High {st.high_corr:.3f}"),
            ("高域 (12-18kHz) ステレオ崩壊度", f"{st.hf_stereo_collapse_db:+.2f} dB"),
        ]
        _fill_kv_table(self.adv_table, adv_rows)

        # Band & Ultrasonic Table
        spec_rows = [
            ("FFTサイズ / 非無音フレーム数", f"{s.fft_size} pt / {s.non_silent_frames:,} frames"),
            ("可聴基準レベル (1-10kHz P95)", f"{s.audible_ref_db:.1f} dBFS"),
            ("高域ノイズフロア (P95ベース)", f"{s.high_freq_floor_db:.1f} dBFS"),
            ("実測カットオフ周波数", f"{s.cutoff_hz:,.1f} Hz (相当SR {s.effective_sr_hz:,} Hz)"),
            ("ブリックウォール傾き", f"{s.brickwall_slope_db_per_khz:.1f} dB/kHz ({'急峻あり' if s.has_sharp_brickwall else '自然減衰'})"),
            ("22.5kHz以上 エネルギー (平均 / P95)", f"{s.ultrasonic_energy_dbfs:.1f} / {s.ultrasonic_p95_dbfs:.1f} dBFS (SNR {s.ultrasonic_snr_db:.1f} dB)"),
            ("超高域・可聴高域 時間相関係数", f"r = {s.ultrasonic_temporal_corr:.3f}"),
            ("ミラーエイリアシングスコア", f"{s.mirror_aliasing_score:.3f} (0.55以上で折り返し疑い)"),
            ("24kHz以上 ノイズシェーピング傾き", f"{s.ultrasonic_noise_shaping_slope_db_per_oct:+.2f} dB/oct"),
            ("ロスィスペクトル欠損率 / SFB21段差", f"{s.spectral_hole_ratio*100:.1f}% / {s.sfb21_drop_db:.1f} dB"),
        ]
        for bk, bv in s.band_energy_dbfs.items():
            spec_rows.append((f"帯域平均: {bk}", f"{bv:.1f} dBFS"))
        _fill_kv_table(self.band_table, spec_rows)

        # Bit Depth Table
        bit_rows = [
            ("サマリ", b.bit_depth_summary),
            ("公称ビット深度", f"{b.reported_bits} bit (整数PCM直接検証: {'可' if b.has_exact_int_pcm else '不可'})"),
            ("アクティブビット数 (ORマスク)", f"{b.active_bits} bit (下位ゼロパディング {b.zero_padded_lsb_count} bit)"),
            ("量子化グリッド推定 (FS換算 / ピーク基準)", f"{b.grid_bits_fs:.2f} / {b.grid_bits_rel:.2f} bit" if b.grid_bits_fs is not None else "該当なし / 十分な精度"),
            ("ゲインスケーリング量子化検出", "検出あり" if b.scaled_quantization_detected else "なし"),
            ("16bit TPDFディザ疑い", "あり" if b.dithered_16bit_suspected else "なし"),
            ("ノイズフロア / 動的ENOB", f"{b.noise_floor_dbfs:.1f} dBFS / {b.dynamic_enob:.2f} bit"),
            ("最終推定実効ビット深度", f"{b.estimated_effective_bits:.1f} bit (乖離 {b.bit_deviation:+.1f} bit / {b.bit_deviation_pct:+.1f}%)"),
            ("実効kbps根拠", br.bitrate_basis),
        ]
        _fill_kv_table(self.bit_detail_table, bit_rows)

        # Dynamics & Stereo Table
        dc_str = ", ".join(f"ch{idx}:{v:+.4f}%" for idx, v in enumerate(d.dc_offset_pct))
        dyn_rows = [
            ("サンプルピーク / True Peak", f"{d.sample_peak_dbfs:.2f} dBFS / {d.true_peak_dbtp:.2f} dBTP"),
            ("統合RMS / 近似統合LUFS", f"{d.integrated_rms_dbfs:.2f} dBFS / {d.approx_lufs:.2f} LUFS"),
            ("クレストファクタ / DRスコア", f"{d.crest_factor_db:.2f} dB / DR {d.dr_score_db:.2f}"),
            ("クリッピング", f"{d.clipped_samples:,} samples ({d.clipped_ratio_pct:.4f}%), 連続箇所 {d.clipped_runs}"),
            ("DCオフセット", dc_str),
            ("L/R相関係数", f"{st.correlation:.5f} ({'デュアルモノ疑い' if st.is_dual_mono else '通常ステレオ/モノ'})"),
            ("Mid / Side RMS", f"Mid {st.mid_rms_dbfs:.2f} dBFS / Side {st.side_rms_dbfs:.2f} dBFS (M-S差 {st.mid_side_diff_db:.1f} dB)"),
            ("L/Rレベルバランス / ステレオ幅", f"{st.lr_balance_db:+.2f} dB / {st.stereo_width:.3f}"),
        ]
        _fill_kv_table(self.dyn_detail_table, dyn_rows)
