"""32-bit PCM bit-plane activity visualizer widget."""

from __future__ import annotations

from typing import Optional
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from ...models import BitDepthMetrics


class BitPlaneWidget(QWidget):
    """Bar chart showing per-bit probability of '1' and transition rate across bit planes."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(190)
        self._bitdepth: Optional[BitDepthMetrics] = None

    def set_data(self, bitdepth: Optional[BitDepthMetrics]) -> None:
        self._bitdepth = bitdepth
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#101319"))

        if self._bitdepth is None:
            p.setPen(QColor("#64748b"))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "解析を実行するとビット平面解析が表示されます",
            )
            return

        bd = self._bitdepth
        if not bd.has_exact_int_pcm:
            p.setPen(QColor("#94a3b8"))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "非整数PCM（不可逆圧縮 / 浮動小数点 / DSD）のためビット平面マスクは参考値（動的ENOBを参照）",
            )
            return

        n_bits = max(24, min(32, bd.reported_bits if bd.reported_bits >= 24 else 24))
        left_m, top_m, right_m, bottom_m = 44, 24, 16, 38
        plot = QRect(
            left_m,
            top_m,
            max(40, self.width() - left_m - right_m),
            max(40, self.height() - top_m - bottom_m),
        )

        font = QFont(self.font())
        font.setPointSize(8)
        p.setFont(font)

        # Grid 0%, 50%, 100%
        for frac, lbl in [(0.0, "0%"), (0.5, "50%"), (1.0, "100%")]:
            y = int(plot.bottom() - frac * plot.height())
            p.setPen(QPen(QColor("#1f2937"), 1))
            p.drawLine(plot.left(), y, plot.right(), y)
            p.setPen(QColor("#94a3b8"))
            p.drawText(4, y - 7, left_m - 8, 14, Qt.AlignmentFlag.AlignRight, lbl)

        bar_slot = plot.width() / float(n_bits)
        bar_w = max(4.0, bar_slot * 0.68)

        for b_idx in range(n_bits):
            p1 = bd.bit_p1[b_idx] if b_idx < len(bd.bit_p1) else 0.0
            tr = bd.bit_transition_rate[b_idx] if b_idx < len(bd.bit_transition_rate) else 0.0
            bit_num = b_idx + 1  # 1=MSB .. 24/32=LSB
            is_active = bit_num <= bd.active_bits
            is_in_reported = bit_num <= bd.reported_bits

            x = plot.left() + b_idx * bar_slot + (bar_slot - bar_w) * 0.5
            if not is_active and is_in_reported:
                # Zero-padded dead bit
                color = QColor("#ef4444")
                h = 4.0
            elif bit_num <= 16:
                color = QColor("#38bdf8")
                h = max(2.0, min(1.0, max(p1, tr)) * plot.height())
            else:
                color = QColor("#22c55e")
                h = max(2.0, min(1.0, max(p1, tr)) * plot.height())

            y = plot.bottom() - h
            p.fillRect(int(round(x)), int(round(y)), int(round(bar_w)), int(round(h)), color)

            if not is_active and is_in_reported:
                p.setPen(QColor("#fca5a5"))
                p.drawText(
                    int(x) - 2,
                    int(plot.bottom() - 18),
                    int(bar_w) + 4,
                    12,
                    Qt.AlignmentFlag.AlignCenter,
                    "0",
                )

            p.setPen(QColor("#cbd5e1") if is_in_reported else QColor("#475569"))
            p.drawText(
                int(plot.left() + b_idx * bar_slot),
                plot.bottom() + 4,
                int(bar_slot),
                16,
                Qt.AlignmentFlag.AlignCenter,
                str(bit_num),
            )

        p.setPen(QPen(QColor("#334155"), 1))
        p.drawRect(plot)

        # Legend
        p.setPen(QColor("#38bdf8"))
        p.drawText(plot.left(), 6, 150, 14, Qt.AlignmentFlag.AlignLeft, "■ Bit 1-16 (上位ビット)")
        p.setPen(QColor("#22c55e"))
        p.drawText(plot.left() + 145, 6, 170, 14, Qt.AlignmentFlag.AlignLeft, "■ Bit 17+ (ハイレゾ領域)")
        p.setPen(QColor("#ef4444"))
        p.drawText(plot.left() + 315, 6, 170, 14, Qt.AlignmentFlag.AlignLeft, "■ ゼロパディング (未使用)")
        p.setPen(QColor("#94a3b8"))
        p.drawText(plot.left(), plot.bottom() + 20, plot.width(), 16, Qt.AlignmentFlag.AlignCenter, "ビット位置 (1 = MSB, 右側 = LSB)")
