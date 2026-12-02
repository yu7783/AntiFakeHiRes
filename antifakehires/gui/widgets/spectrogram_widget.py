"""Interactive 2D Spectrogram widget with linear/log frequency axis, dB colorbar, and crosshair."""

from __future__ import annotations

from typing import Optional
import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from ..colormaps import COLORMAP_LUTS, apply_colormap
from ...models import SpectrumMetrics


class SpectrogramWidget(QWidget):
    """High-speed spectrogram canvas with guide overlays and hover readout."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(260)

        self._spec: Optional[SpectrumMetrics] = None
        self._colormap = "Inferno"
        self._db_floor = -120.0
        self._db_ceil = 0.0
        self._log_scale = False
        self._show_guides = True

        self._qimg: Optional[QImage] = None
        self._img_buf: Optional[np.ndarray] = None
        self._cb_img: Optional[QImage] = None
        self._cb_buf: Optional[np.ndarray] = None
        self._plot_rect = QRect()
        self._hover_pos: Optional[QPointF] = None

    def set_data(self, spec: Optional[SpectrumMetrics]) -> None:
        self._spec = spec
        self._rebuild_image()
        self.update()

    def set_options(
        self,
        colormap: Optional[str] = None,
        db_floor: Optional[float] = None,
        log_scale: Optional[bool] = None,
        show_guides: Optional[bool] = None,
    ) -> None:
        rebuild = False
        if colormap is not None and colormap != self._colormap:
            self._colormap = colormap
            rebuild = True
        if db_floor is not None and db_floor != self._db_floor:
            self._db_floor = float(db_floor)
            rebuild = True
        if log_scale is not None and log_scale != self._log_scale:
            self._log_scale = bool(log_scale)
            rebuild = True
        if show_guides is not None:
            self._show_guides = bool(show_guides)
        if rebuild:
            self._rebuild_image()
        self.update()

    def _rebuild_image(self) -> None:
        if self._spec is None or self._spec.spec_matrix_db.size == 0:
            self._qimg = None
            self._img_buf = None
            return

        mat = self._spec.spec_matrix_db  # shape (F_rows, T_cols), ascending freq
        freqs = self._spec.spec_freqs_hz

        if self._log_scale and len(freqs) > 4:
            # Resample onto log frequency grid (20 Hz .. nyquist)
            f_min = max(20.0, float(freqs[1]) if len(freqs) > 1 else 20.0)
            f_max = max(f_min * 2.0, float(freqs[-1]))
            log_grid = np.geomspace(f_min, f_max, len(freqs))
            resamp = np.empty_like(mat)
            for col in range(mat.shape[1]):
                resamp[:, col] = np.interp(log_grid, freqs, mat[:, col])
            mat_oriented = resamp[::-1, :]
        else:
            mat_oriented = mat[::-1, :]

        span = max(10.0, self._db_ceil - self._db_floor)
        norm = np.clip((mat_oriented - self._db_floor) / span, 0.0, 1.0)
        rgba = np.ascontiguousarray(apply_colormap(norm, self._colormap))
        self._img_buf = rgba
        h, w, _ = rgba.shape
        self._qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888)

        # Colorbar vertical gradient
        lut = COLORMAP_LUTS.get(self._colormap, COLORMAP_LUTS["Inferno"])
        cb = np.ascontiguousarray(lut[::-1, :][:, None, :].repeat(16, axis=1))
        self._cb_buf = cb
        self._cb_img = QImage(cb.data, 16, 256, 16 * 4, QImage.Format.Format_RGBA8888)

    def _freq_to_y(self, freq_hz: float, rect: QRect) -> float:
        if self._spec is None:
            return float(rect.bottom())
        nyq = max(1000.0, self._spec.nyquist_hz)
        if self._log_scale:
            f_min = max(20.0, float(self._spec.spec_freqs_hz[1]) if len(self._spec.spec_freqs_hz) > 1 else 20.0)
            f = max(f_min, min(nyq, freq_hz))
            ratio = (np.log10(f) - np.log10(f_min)) / max(1e-6, np.log10(nyq) - np.log10(f_min))
        else:
            ratio = np.clip(freq_hz / nyq, 0.0, 1.0)
        return rect.bottom() - ratio * rect.height()

    def _y_to_freq(self, y: float, rect: QRect) -> float:
        if self._spec is None or rect.height() <= 0:
            return 0.0
        nyq = max(1000.0, self._spec.nyquist_hz)
        ratio = np.clip((rect.bottom() - y) / float(rect.height()), 0.0, 1.0)
        if self._log_scale:
            f_min = max(20.0, float(self._spec.spec_freqs_hz[1]) if len(self._spec.spec_freqs_hz) > 1 else 20.0)
            return float(10.0 ** (np.log10(f_min) + ratio * (np.log10(nyq) - np.log10(f_min))))
        return float(ratio * nyq)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._hover_pos = event.position()
        self.update()

    def leaveEvent(self, event) -> None:
        self._hover_pos = None
        self.update()

    def export_png(self, path: str) -> bool:
        pix = self.grab()
        return pix.save(path, "PNG")

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#101319"))

        if self._spec is None or self._qimg is None:
            p.setPen(QColor("#64748b"))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "音源を選択して解析するとスペクトログラムが表示されます",
            )
            return

        left_m, top_m, right_m, bottom_m = 62, 16, 68, 34
        plot = QRect(
            left_m,
            top_m,
            max(40, self.width() - left_m - right_m),
            max(40, self.height() - top_m - bottom_m),
        )
        self._plot_rect = plot

        # Draw spectrogram image
        p.drawImage(QRectF(plot), self._qimg)
        p.setPen(QPen(QColor("#334155"), 1))
        p.drawRect(plot)

        nyq = self._spec.nyquist_hz
        font = QFont(self.font())
        font.setPointSize(9)
        p.setFont(font)

        # Y-axis frequency ticks
        if self._log_scale:
            candidates = [50, 100, 200, 500, 1000, 2000, 5000, 10000, 16000, 22050, 48000, 96000]
            ticks = [f for f in candidates if 25 <= f <= nyq * 0.98]
        else:
            step = 2000 if nyq <= 25000 else (5000 if nyq <= 50000 else 10000)
            ticks = list(range(0, int(nyq) + 1, step))

        for f in ticks:
            y = self._freq_to_y(float(f), plot)
            p.setPen(QPen(QColor(255, 255, 255, 35), 1, Qt.PenStyle.DotLine))
            p.drawLine(plot.left(), int(y), plot.right(), int(y))
            p.setPen(QColor("#94a3b8"))
            label = f"{f/1000:.1f}k" if f >= 1000 else f"{f}"
            p.drawText(
                4,
                int(y) - 8,
                left_m - 10,
                16,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

        # Guide lines (16k, 20k, 22.05k, 24k, detected cutoff)
        if self._show_guides:
            guides = [
                (16000.0, QColor(148, 163, 184, 130), "16k"),
                (20000.0, QColor(250, 204, 21, 160), "20k"),
                (22050.0, QColor(249, 115, 22, 190), "22.05k (CD)"),
                (24000.0, QColor(56, 189, 248, 170), "24k (48k)"),
            ]
            for freq_g, col_g, lbl_g in guides:
                if freq_g < nyq * 0.97:
                    yg = self._freq_to_y(freq_g, plot)
                    p.setPen(QPen(col_g, 1, Qt.PenStyle.DashLine))
                    p.drawLine(plot.left(), int(yg), plot.right(), int(yg))
                    p.setPen(col_g)
                    p.drawText(plot.left() + 6, int(yg) - 3, lbl_g)

            if self._spec.cutoff_hz > 0:
                yc = self._freq_to_y(self._spec.cutoff_hz, plot)
                p.setPen(QPen(QColor("#ef4444"), 1.5, Qt.PenStyle.SolidLine))
                p.drawLine(plot.left(), int(yc), plot.right(), int(yc))
                p.setPen(QColor("#fca5a5"))
                p.drawText(
                    plot.right() - 140,
                    int(yc) - 4,
                    134,
                    14,
                    Qt.AlignmentFlag.AlignRight,
                    f"Cutoff {self._spec.cutoff_hz/1000.0:.2f} kHz",
                )

        # X-axis time ticks
        dur = float(self._spec.spec_times_sec[-1]) if len(self._spec.spec_times_sec) > 0 else 0.0
        if dur > 0:
            n_ticks = 6
            for i in range(n_ticks + 1):
                frac = i / float(n_ticks)
                x = int(plot.left() + frac * plot.width())
                t = frac * dur
                mm, ss = divmod(int(round(t)), 60)
                p.setPen(QColor("#94a3b8"))
                p.drawText(
                    x - 24,
                    plot.bottom() + 4,
                    48,
                    20,
                    Qt.AlignmentFlag.AlignCenter,
                    f"{mm:02d}:{ss:02d}",
                )

        # Colorbar on the right
        cb_rect = QRect(plot.right() + 12, plot.top(), 14, plot.height())
        if self._cb_img is not None:
            p.drawImage(QRectF(cb_rect), self._cb_img)
            p.setPen(QPen(QColor("#334155"), 1))
            p.drawRect(cb_rect)
        for frac, db_val in [(0.0, self._db_ceil), (0.5, 0.5 * (self._db_ceil + self._db_floor)), (1.0, self._db_floor)]:
            y_cb = int(cb_rect.top() + frac * cb_rect.height())
            p.setPen(QColor("#94a3b8"))
            p.drawText(cb_rect.right() + 4, y_cb - 7, 42, 14, Qt.AlignmentFlag.AlignLeft, f"{db_val:.0f}")

        # Interactive crosshair readout
        if self._hover_pos is not None and plot.contains(self._hover_pos.toPoint()):
            hx = self._hover_pos.x()
            hy = self._hover_pos.y()
            p.setPen(QPen(QColor(255, 255, 255, 160), 1, Qt.PenStyle.DashLine))
            p.drawLine(int(hx), plot.top(), int(hx), plot.bottom())
            p.drawLine(plot.left(), int(hy), plot.right(), int(hy))

            t_frac = np.clip((hx - plot.left()) / max(1.0, float(plot.width())), 0.0, 1.0)
            hover_t = t_frac * dur
            hover_f = self._y_to_freq(hy, plot)

            # Lookup nearest dB cell
            mat = self._spec.spec_matrix_db
            col_idx = int(np.clip(round(t_frac * (mat.shape[1] - 1)), 0, mat.shape[1] - 1))
            row_idx = int(np.searchsorted(self._spec.spec_freqs_hz, hover_f))
            row_idx = int(np.clip(row_idx, 0, mat.shape[0] - 1))
            level_db = float(mat[row_idx, col_idx])

            mm, ss = divmod(int(hover_t), 60)
            ms = int((hover_t - int(hover_t)) * 10)
            info = f" {mm:02d}:{ss:02d}.{ms} | {hover_f:,.0f} Hz | {level_db:.1f} dBFS "
            box_w = 235
            box_h = 22
            bx = min(plot.right() - box_w - 4, max(plot.left() + 4, int(hx) + 10))
            by = max(plot.top() + 4, int(hy) - 26)
            p.fillRect(bx, by, box_w, box_h, QColor(15, 23, 42, 225))
            p.setPen(QColor("#38bdf8"))
            p.drawRect(bx, by, box_w, box_h)
            p.setPen(QColor("#f8fafc"))
            p.drawText(bx + 4, by, box_w - 8, box_h, Qt.AlignmentFlag.AlignVCenter, info)
