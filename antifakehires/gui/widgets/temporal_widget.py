"""Temporal cutoff & ultrasonic consistency timeline chart widget."""

from __future__ import annotations

from typing import Optional
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from ...models import AdvancedForensicsMetrics


class TemporalConsistencyWidget(QWidget):
    """Plots per-segment effective cutoff frequency and ultrasonic activity over time."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(180)
        self._forensics: Optional[AdvancedForensicsMetrics] = None
        self._nyquist_hz: float = 48000.0

    def set_data(
        self,
        forensics: Optional[AdvancedForensicsMetrics],
        nyquist_hz: float = 48000.0,
    ) -> None:
        self._forensics = forensics
        self._nyquist_hz = max(8000.0, float(nyquist_hz))
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#101319"))

        f = self._forensics
        if f is None or not f.segment_times_sec:
            p.setPen(QColor("#64748b"))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "解析を実行すると時間セグメント別の帯域一貫性グラフが表示されます",
            )
            return

        left_m, top_m, right_m, bottom_m = 56, 26, 20, 30
        plot = QRect(
            left_m,
            top_m,
            max(40, self.width() - left_m - right_m),
            max(40, self.height() - top_m - bottom_m),
        )

        nyq = self._nyquist_hz
        font = QFont(self.font())
        font.setPointSize(8)
        p.setFont(font)

        # Horizontal grid
        step = 5000 if nyq <= 50000 else 10000
        for freq in range(0, int(nyq) + 1, step):
            y = int(plot.bottom() - (freq / nyq) * plot.height())
            p.setPen(QPen(QColor("#1f2937"), 1))
            p.drawLine(plot.left(), y, plot.right(), y)
            p.setPen(QColor("#94a3b8"))
            p.drawText(4, y - 7, left_m - 10, 14, Qt.AlignmentFlag.AlignRight, f"{freq/1000:.0f}k")

        # 22.05 kHz CD boundary
        if nyq > 22500.0:
            y_cd = int(plot.bottom() - (22050.0 / nyq) * plot.height())
            p.setPen(QPen(QColor(249, 115, 22, 180), 1, Qt.PenStyle.DashLine))
            p.drawLine(plot.left(), y_cd, plot.right(), y_cd)
            p.setPen(QColor("#fdba74"))
            p.drawText(plot.left() + 6, y_cd - 3, "22.05k (CD上限)")

        n_seg = len(f.segment_times_sec)
        slot_w = plot.width() / float(max(1, n_seg))

        # RMS bar backdrop + Cutoff polyline
        path = QPainterPath()
        pts = []
        for idx in range(n_seg):
            cx = plot.left() + (idx + 0.5) * slot_w
            cut = min(nyq, max(0.0, f.segment_cutoffs_hz[idx]))
            cy = plot.bottom() - (cut / nyq) * plot.height()
            pts.append((cx, cy, cut, f.segment_times_sec[idx]))

            # Subtle RMS energy bar at bottom
            rms = f.segment_rms_db[idx] if idx < len(f.segment_rms_db) else -100.0
            rms_frac = max(0.03, min(0.30, ((rms + 90.0) / 90.0) * 0.30))
            bh = rms_frac * plot.height()
            p.fillRect(
                int(cx - slot_w * 0.28),
                int(plot.bottom() - bh),
                int(max(4.0, slot_w * 0.56)),
                int(bh),
                QColor(56, 189, 248, 36),
            )

            if idx == 0:
                path.moveTo(cx, cy)
            else:
                path.lineTo(cx, cy)

            mm, ss = divmod(int(round(f.segment_times_sec[idx])), 60)
            p.setPen(QColor("#94a3b8"))
            p.drawText(
                int(cx - 22),
                plot.bottom() + 4,
                44,
                18,
                Qt.AlignmentFlag.AlignCenter,
                f"{mm:02d}:{ss:02d}",
            )

        line_col = QColor("#ef4444") if f.temporal_inconsistency_detected else QColor("#38bdf8")
        p.setPen(QPen(line_col, 2.0))
        p.drawPath(path)

        for cx, cy, cut, _ in pts:
            dot_col = QColor("#f59e0b") if (nyq > 24000 and cut <= 23000) else line_col
            p.setBrush(dot_col)
            p.setPen(QPen(QColor("#0f172a"), 1))
            p.drawEllipse(int(cx - 4), int(cy - 4), 8, 8)

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#334155"), 1))
        p.drawRect(plot)

        status_txt = (
            f"⚠ 時間帯域不整合を検出 (標準偏差 {f.cutoff_stability_hz:,.0f} Hz / 超高域率 {f.ultrasonic_active_ratio_pct:.0f}%)"
            if f.temporal_inconsistency_detected
            else f"時間帯域安定 (標準偏差 {f.cutoff_stability_hz:,.0f} Hz / 超高域率 {f.ultrasonic_active_ratio_pct:.0f}%)"
        )
        p.setPen(QColor("#fca5a5") if f.temporal_inconsistency_detected else QColor("#86efac"))
        p.drawText(plot.left(), 6, plot.width(), 16, Qt.AlignmentFlag.AlignLeft, status_txt)
