"""Interactive 1D Frequency Spectrum curve widget (Peak / 95th Percentile / Average)."""

from __future__ import annotations

from typing import Optional
import numpy as np
from PySide6.QtCore import QPointF, QRect, Qt
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from ...models import SpectrumMetrics


class SpectrumWidget(QWidget):
    """Frequency-response & ultrasonic floor analyzer chart."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(250)

        self._spec: Optional[SpectrumMetrics] = None
        self._log_scale = False
        self._show_peak = True
        self._show_p95 = True
        self._show_avg = True
        self._db_min = -140.0
        self._db_max = 0.0
        self._hover_pos: Optional[QPointF] = None

    def set_data(self, spec: Optional[SpectrumMetrics]) -> None:
        self._spec = spec
        self.update()

    def set_options(
        self,
        log_scale: Optional[bool] = None,
        show_peak: Optional[bool] = None,
        show_p95: Optional[bool] = None,
        show_avg: Optional[bool] = None,
    ) -> None:
        if log_scale is not None:
            self._log_scale = log_scale
        if show_peak is not None:
            self._show_peak = show_peak
        if show_p95 is not None:
            self._show_p95 = show_p95
        if show_avg is not None:
            self._show_avg = show_avg
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._hover_pos = event.position()
        self.update()

    def leaveEvent(self, event) -> None:
        self._hover_pos = None
        self.update()

    def _freq_to_x(self, f: float, rect: QRect, nyq: float) -> float:
        if self._log_scale:
            f_clamped = max(20.0, min(nyq, f))
            r = (np.log10(f_clamped) - np.log10(20.0)) / max(1e-6, np.log10(nyq) - np.log10(20.0))
        else:
            r = np.clip(f / max(1.0, nyq), 0.0, 1.0)
        return rect.left() + r * rect.width()

    def _x_to_freq(self, x: float, rect: QRect, nyq: float) -> float:
        r = np.clip((x - rect.left()) / max(1.0, float(rect.width())), 0.0, 1.0)
        if self._log_scale:
            return float(10.0 ** (np.log10(20.0) + r * (np.log10(nyq) - np.log10(20.0))))
        return float(r * nyq)

    def _db_to_y(self, db: float, rect: QRect) -> float:
        r = np.clip((db - self._db_min) / (self._db_max - self._db_min), 0.0, 1.0)
        return rect.bottom() - r * rect.height()

    def _draw_curve(
        self,
        p: QPainter,
        freqs: np.ndarray,
        vals: np.ndarray,
        rect: QRect,
        nyq: float,
        color: QColor,
        width: float = 1.5,
    ) -> None:
        # Downsample points to pixel columns for fast smooth rendering
        n_pts = min(len(freqs), max(200, rect.width()))
        if self._log_scale:
            f_grid = np.geomspace(20.0, max(100.0, nyq), n_pts)
        else:
            f_grid = np.linspace(0.0, nyq, n_pts)
        y_vals = np.interp(f_grid, freqs, vals)

        path = QPainterPath()
        for i in range(len(f_grid)):
            x = self._freq_to_x(float(f_grid[i]), rect, nyq)
            y = self._db_to_y(float(y_vals[i]), rect)
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        p.setPen(QPen(color, width))
        p.drawPath(path)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#101319"))

        if self._spec is None or len(self._spec.freqs_hz) == 0:
            p.setPen(QColor("#64748b"))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "解析を実行すると周波数スペクトラムが表示されます",
            )
            return

        left_m, top_m, right_m, bottom_m = 56, 20, 20, 32
        plot = QRect(
            left_m,
            top_m,
            max(40, self.width() - left_m - right_m),
            max(40, self.height() - top_m - bottom_m),
        )
        nyq = max(1000.0, self._spec.nyquist_hz)

        # Shade ultrasonic zone (> 22.05 kHz)
        if nyq > 22050.0:
            x_u = int(self._freq_to_x(22050.0, plot, nyq))
            p.fillRect(
                QRect(x_u, plot.top(), max(0, plot.right() - x_u), plot.height()),
                QColor(56, 189, 248, 16),
            )

        font = QFont(self.font())
        font.setPointSize(9)
        p.setFont(font)

        # Horizontal dB grid
        for db in range(0, -141, -20):
            y = int(self._db_to_y(float(db), plot))
            p.setPen(QPen(QColor("#1f2937"), 1))
            p.drawLine(plot.left(), y, plot.right(), y)
            p.setPen(QColor("#94a3b8"))
            p.drawText(4, y - 7, left_m - 10, 14, Qt.AlignmentFlag.AlignRight, f"{db} dB")

        # Vertical frequency grid
        if self._log_scale:
            ticks = [f for f in [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 48000, 96000] if f <= nyq]
        else:
            step = 2000 if nyq <= 25000 else (5000 if nyq <= 50000 else 10000)
            ticks = list(range(0, int(nyq) + 1, step))

        for f in ticks:
            x = int(self._freq_to_x(float(f), plot, nyq))
            p.setPen(QPen(QColor("#1f2937"), 1))
            p.drawLine(x, plot.top(), x, plot.bottom())
            p.setPen(QColor("#94a3b8"))
            lbl = f"{f/1000:.0f}k" if f >= 1000 else f"{f}"
            p.drawText(x - 22, plot.bottom() + 4, 44, 18, Qt.AlignmentFlag.AlignCenter, lbl)

        # Reference vertical markers
        for f_ref, col, lbl in [
            (16000.0, QColor(148, 163, 184, 120), "16k"),
            (20000.0, QColor(250, 204, 21, 140), "20k"),
            (22050.0, QColor(249, 115, 22, 180), "22.05k"),
            (24000.0, QColor(56, 189, 248, 160), "24k"),
        ]:
            if f_ref < nyq * 0.98:
                xr = int(self._freq_to_x(f_ref, plot, nyq))
                p.setPen(QPen(col, 1, Qt.PenStyle.DashLine))
                p.drawLine(xr, plot.top(), xr, plot.bottom())

        if self._spec.cutoff_hz > 0:
            xc = int(self._freq_to_x(self._spec.cutoff_hz, plot, nyq))
            p.setPen(QPen(QColor("#ef4444"), 1.5, Qt.PenStyle.SolidLine))
            p.drawLine(xc, plot.top(), xc, plot.bottom())
            p.setPen(QColor("#fca5a5"))
            p.drawText(min(plot.right() - 105, xc + 4), plot.top() + 14, f"Cutoff {self._spec.cutoff_hz/1000.0:.2f}k")

        # Curves
        freqs = self._spec.freqs_hz
        if self._show_peak:
            self._draw_curve(p, freqs, self._spec.peak_db, plot, nyq, QColor("#f59e0b"), 1.3)
        if self._show_p95:
            self._draw_curve(p, freqs, self._spec.p95_db, plot, nyq, QColor("#38bdf8"), 1.8)
        if self._show_avg:
            self._draw_curve(p, freqs, self._spec.avg_db, plot, nyq, QColor("#22c55e"), 1.4)

        p.setPen(QPen(QColor("#334155"), 1))
        p.drawRect(plot)

        # Hover readout
        if self._hover_pos is not None and plot.contains(self._hover_pos.toPoint()):
            hx = self._hover_pos.x()
            f_h = self._x_to_freq(hx, plot, nyq)
            pk = float(np.interp(f_h, freqs, self._spec.peak_db))
            p95 = float(np.interp(f_h, freqs, self._spec.p95_db))
            avg = float(np.interp(f_h, freqs, self._spec.avg_db))

            p.setPen(QPen(QColor(255, 255, 255, 140), 1, Qt.PenStyle.DashLine))
            p.drawLine(int(hx), plot.top(), int(hx), plot.bottom())

            txt = f" {f_h:,.0f} Hz | Peak {pk:.1f} | P95 {p95:.1f} | Avg {avg:.1f} dBFS "
            bw, bh = 340, 22
            bx = min(plot.right() - bw - 4, max(plot.left() + 4, int(hx) + 10))
            by = plot.top() + 8
            p.fillRect(bx, by, bw, bh, QColor(15, 23, 42, 230))
            p.setPen(QColor("#38bdf8"))
            p.drawRect(bx, by, bw, bh)
            p.setPen(QColor("#f8fafc"))
            p.drawText(bx + 4, by, bw - 8, bh, Qt.AlignmentFlag.AlignVCenter, txt)
