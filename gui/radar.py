"""Animated "listening" radar widget used by the decoder GUI. Purely
cosmetic/feedback - reacts to two kinds of external events fed in by
DecoderWindow/CaptureWorker: ``pulse_noise(level)`` (any incoming audio
above a small noise floor) and ``pulse_frame()`` (an acoustic frame was
actually detected) - per the spec, "green dots (when frame is detected
or any noise is made)"."""

from __future__ import annotations

import math
import random

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QConicalGradient, QPainter, QPen
from PySide6.QtWidgets import QWidget

from gui.common import COLOR_ACCENT_DARK, COLOR_SUCCESS

_SPOKE_ANGLES = (0, 60, 120, 180, 240, 300, 30, 210)


class RadarWidget(QWidget):
    def __init__(self, parent=None, size: int = 250):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._sweep_deg = 0.0
        self._blips: list[dict] = []
        self._level = 0.0

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(40)

    # ------------------------------------------------------------------
    def pulse_noise(self, level: float) -> None:
        self._level = max(self._level * 0.7, min(1.0, level * 6.0))
        if level > 0.008:
            self._blips.append(
                {
                    "angle": random.uniform(0, 360),
                    "radius": random.uniform(0.25, 0.92),
                    "intensity": min(1.0, level * 8.0),
                    "age": 0.0,
                    "lifespan": 0.9,
                    "kind": "noise",
                }
            )

    def pulse_frame(self) -> None:
        self._blips.append(
            {
                "angle": random.uniform(0, 360),
                "radius": 0.08,
                "intensity": 1.0,
                "age": 0.0,
                "lifespan": 1.8,
                "kind": "frame",
            }
        )

    # ------------------------------------------------------------------
    def _tick(self) -> None:
        self._sweep_deg = (self._sweep_deg + 3.2) % 360
        self._level *= 0.9
        for blip in self._blips:
            blip["age"] += 0.04
        self._blips = [b for b in self._blips if b["age"] < b["lifespan"]]
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0
        outer_r = min(w, h) / 2.0 - 6

        line_pen = QPen(QColor(COLOR_ACCENT_DARK))
        line_pen.setWidthF(1.1)
        dashed_pen = QPen(QColor(COLOR_ACCENT_DARK))
        dashed_pen.setWidthF(1.0)
        dashed_pen.setStyle(Qt.DashLine)

        painter.setPen(line_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), outer_r, outer_r)

        painter.setPen(dashed_pen)
        painter.drawEllipse(QPointF(cx, cy), outer_r * 0.66, outer_r * 0.66)
        painter.drawEllipse(QPointF(cx, cy), outer_r * 0.33, outer_r * 0.33)

        painter.setPen(line_pen)
        for angle_deg in _SPOKE_ANGLES:
            rad = math.radians(angle_deg)
            x = cx + outer_r * math.cos(rad)
            y = cy + outer_r * math.sin(rad)
            painter.drawLine(QPointF(cx, cy), QPointF(x, y))

        # Rotating sweep wedge.
        gradient = QConicalGradient(QPointF(cx, cy), -self._sweep_deg)
        base = QColor(COLOR_SUCCESS)
        c0 = QColor(base)
        c0.setAlpha(160)
        c_fade = QColor(base)
        c_fade.setAlpha(0)
        gradient.setColorAt(0.0, c0)
        gradient.setColorAt(0.12, c_fade)
        gradient.setColorAt(1.0, c_fade)
        painter.setPen(Qt.NoPen)
        painter.setBrush(gradient)
        painter.drawEllipse(QPointF(cx, cy), outer_r, outer_r)

        # Ambient activity glow at center (driven by raw input level).
        if self._level > 0.01:
            glow = QColor(COLOR_SUCCESS)
            glow.setAlphaF(min(0.55, self._level))
            painter.setBrush(glow)
            painter.setPen(Qt.NoPen)
            r = 6 + 10 * self._level
            painter.drawEllipse(QPointF(cx, cy), r, r)

        # Blips (noise + detected frames).
        for blip in self._blips:
            progress = blip["age"] / blip["lifespan"]
            fade = max(0.0, 1.0 - progress)
            rad = math.radians(blip["angle"])
            r = blip["radius"] * outer_r * (1.0 if blip["kind"] == "noise" else min(1.0, 0.3 + progress))
            x = cx + r * math.cos(rad)
            y = cy + r * math.sin(rad)
            dot_color = QColor(COLOR_SUCCESS)
            dot_color.setAlphaF(max(0.0, fade * blip["intensity"]))
            painter.setPen(Qt.NoPen)
            painter.setBrush(dot_color)
            size = 4 if blip["kind"] == "noise" else 8 - 3 * progress
            painter.drawEllipse(QPointF(x, y), size, size)
            if blip["kind"] == "frame":
                ring_color = QColor(COLOR_SUCCESS)
                ring_color.setAlphaF(max(0.0, fade * 0.8))
                ring_pen = QPen(ring_color)
                ring_pen.setWidthF(2.0)
                painter.setPen(ring_pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(QPointF(cx, cy), outer_r * min(1.0, progress * 1.2), outer_r * min(1.0, progress * 1.2))

        painter.end()
