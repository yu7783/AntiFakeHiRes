"""Options dialog for size-controlled, multi-part AI export and clipboard copy."""

from __future__ import annotations

from typing import List, Optional

from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..exporters.ai_exporter import estimate_tokens, preview_ai_export
from ..models import AnalysisReport, AppSettings, Verdict

_FLAGGED_VERDICTS = (
    Verdict.FAKE_HIRES,
    Verdict.FAKE_SPEC,
    Verdict.LOSSY_TRANSCODE,
    Verdict.SUSPICIOUS,
)


class AiExportDialog(QDialog):
    """Configure AI export format, detail level, auto-splitting, and live token estimate."""

    def __init__(
        self,
        reports: List[AnalysisReport],
        settings: AppSettings,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("for AI エクスポート設定")
        self.setMinimumWidth(520)

        self._reports = list(reports)
        self._settings = settings
        self._last_chunks: List[str] = []
        self._last_chars = 0
        self._last_tokens = 0

        total_n = len(self._reports)
        flagged_n = sum(1 for r in self._reports if r.diagnosis.verdict in _FLAGGED_VERDICTS)

        root = QVBoxLayout(self)
        root.setSpacing(12)

        lbl_scope = QLabel(
            f"対象音源: <b>{total_n}</b> 曲（うちフェイク/要確認: <b>{flagged_n}</b> 曲）"
        )
        root.addWidget(lbl_scope)

        form = QFormLayout()
        form.setSpacing(10)

        self.format_combo = QComboBox()
        self.format_combo.addItem("AI Markdown (.md) — チャット貼付向け・最軽量", ".md")
        self.format_combo.addItem("Compact JSON (.json) — 構造化解析向け", ".json")
        self.format_combo.addItem("JSON Lines (.jsonl) — 1行1曲・大量曲向け", ".jsonl")
        form.addRow("出力形式:", self.format_combo)

        self.detail_combo = QComboBox()
        self.detail_combo.addItem("コンパクト（推奨・トークン節約）", "compact")
        self.detail_combo.addItem("フェイク・要確認のみ抽出（大量曲向け）", "flagged_only")
        self.detail_combo.addItem("フル詳細（全メタデータ・全曲線）", "full")
        idx_d = self.detail_combo.findData(settings.ai_export_detail_level)
        self.detail_combo.setCurrentIndex(max(0, idx_d))
        form.addRow("情報量:", self.detail_combo)

        split_row = QVBoxLayout()
        split_row.setSpacing(6)
        self.auto_split_chk = QCheckBox(
            "1ファイルの上限文字数を超えたら自動で複数ファイルに分割する"
        )
        auto_split_on = settings.ai_max_chars_per_file > 0
        self.auto_split_chk.setChecked(auto_split_on)
        split_row.addWidget(self.auto_split_chk)

        spin_row = QHBoxLayout()
        lbl_max = QLabel("1ファイル上限:")
        self.max_chars_spin = QSpinBox()
        self.max_chars_spin.setRange(4000, 500000)
        self.max_chars_spin.setSingleStep(5000)
        self.max_chars_spin.setSuffix(" 文字")
        self.max_chars_spin.setValue(
            settings.ai_max_chars_per_file if settings.ai_max_chars_per_file > 0 else 40000
        )
        self.max_chars_spin.setEnabled(auto_split_on)
        spin_row.addWidget(lbl_max)
        spin_row.addWidget(self.max_chars_spin)
        spin_row.addStretch(1)
        split_row.addLayout(spin_row)
        form.addRow("自動分割:", split_row)

        root.addLayout(form)

        grp_prev = QGroupBox("出力サイズ・トークン試算")
        v_prev = QVBoxLayout(grp_prev)
        self.preview_label = QLabel("")
        self.preview_label.setWordWrap(True)
        self.hint_label = QLabel("")
        self.hint_label.setWordWrap(True)
        v_prev.addWidget(self.preview_label)
        v_prev.addWidget(self.hint_label)
        root.addWidget(grp_prev)

        btn_row = QHBoxLayout()
        self.btn_copy = QPushButton("📋 クリップボードにコピー")
        self.btn_copy.clicked.connect(self._on_copy_clipboard)
        self.btn_cancel = QPushButton("キャンセル")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_save = QPushButton("ファイルに保存...")
        self.btn_save.setObjectName("primaryBtn")
        self.btn_save.clicked.connect(self.accept)

        btn_row.addWidget(self.btn_copy)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_save)
        root.addLayout(btn_row)

        self.format_combo.currentIndexChanged.connect(self._update_preview)
        self.detail_combo.currentIndexChanged.connect(self._update_preview)
        self.auto_split_chk.toggled.connect(self._on_split_toggled)
        self.max_chars_spin.valueChanged.connect(self._update_preview)

        self._update_preview()

    def _on_split_toggled(self, checked: bool) -> None:
        self.max_chars_spin.setEnabled(checked)
        self._update_preview()

    def selected_format_ext(self) -> str:
        return str(self.format_combo.currentData())

    def selected_detail_level(self) -> str:
        return str(self.detail_combo.currentData())

    def selected_max_chars(self) -> int:
        if not self.auto_split_chk.isChecked():
            return 0
        return int(self.max_chars_spin.value())

    def _update_preview(self) -> None:
        chunks, total_chars, total_tokens = preview_ai_export(
            self._reports,
            format_ext=self.selected_format_ext(),
            settings=self._settings,
            detail_level=self.selected_detail_level(),
            max_chars_per_file=self.selected_max_chars(),
        )
        self._last_chunks = chunks
        self._last_chars = total_chars
        self._last_tokens = total_tokens

        n_files = len(chunks)
        if n_files <= 1:
            self.preview_label.setText(
                f"推定出力: <b>約 {total_chars:,} 文字</b> / <b>約 {total_tokens:,} トークン</b>（<b>1 ファイル</b>）"
            )
            if total_chars > 60000:
                self.hint_label.setText(
                    "<span style='color:#f59e0b;'>⚠ 出力が長いため一部AIで貼り付け/読込上限を超える場合があります。「自動分割」や「フェイク・要確認のみ抽出」を推奨します。</span>"
                )
            else:
                self.hint_label.setText(
                    "<span style='color:#22c55e;'>✓ AIチャット（ChatGPT / Claude / Gemini 等）にそのまま読み込ませやすいサイズです。</span>"
                )
        else:
            p1_chars = len(chunks[0])
            p1_tok = estimate_tokens(chunks[0])
            self.preview_label.setText(
                f"推定出力: 合計 <b>約 {total_chars:,} 文字</b> / <b>約 {total_tokens:,} トークン</b>"
                f"（<b>{n_files} ファイルに自動分割</b>、Part1: 約 {p1_chars:,} 文字 / 約 {p1_tok:,} トークン）"
            )
            self.hint_label.setText(
                "<span style='color:#38bdf8;'>ℹ 保存時は _part1_of_N ... の連番ファイルに出力されます。AIへは Part 1 から順にアップロードしてください。</span>"
            )

    def _on_copy_clipboard(self) -> None:
        if not self._last_chunks:
            self._update_preview()
        cb = QApplication.clipboard()
        if len(self._last_chunks) == 1:
            cb.setText(self._last_chunks[0])
            QMessageBox.information(
                self,
                "コピー完了",
                f"AI向けレポート全体をクリップボードにコピーしました。\n"
                f"（約 {self._last_chars:,} 文字 / 約 {self._last_tokens:,} トークン）",
            )
        else:
            p1 = self._last_chunks[0]
            cb.setText(p1)
            QMessageBox.information(
                self,
                "Part 1 をコピーしました",
                f"出力が {len(self._last_chunks)} パートに分割されているため、先頭パート（Part 1/{len(self._last_chunks)}）をクリップボードにコピーしました。\n"
                f"（約 {len(p1):,} 文字 / 約 {estimate_tokens(p1):,} トークン）\n\n"
                f"全パートをまとめて扱う場合は「ファイルに保存...」をご利用ください。",
            )
