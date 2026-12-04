"""Shared visual building blocks for the SonoCode GUIs (encoder_ui.py /
decoder_ui.py): color palette, the header/bottom bars, and a frameless,
draggable window base class. Both front-ends import from here so the two
windows look and behave consistently - there is exactly one
implementation of "what a SonoCode window's chrome looks like"."""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, QPoint, QRectF
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Palette (as specified: header, background, bottom bar) plus a small set
# of derived/complementary accent colors used consistently across both
# windows for buttons, the terminal mini-window, success/fail states, etc.
# ---------------------------------------------------------------------------
COLOR_HEADER = "#FF8200"
COLOR_BACKGROUND = "#FFE4C9"
COLOR_BOTTOM = "#171717"

COLOR_HEADER_TEXT = "#FFFFFF"
COLOR_HEADER_TEXT_SHADOW = "#B85700"
COLOR_ACCENT_DARK = "#7A3E00"       # deep brown - primary text on the cream background
COLOR_ACCENT = "#FF8200"            # same as header, used for focus rings / primary buttons
COLOR_ACCENT_HOVER = "#E67600"
COLOR_ACCENT_PRESSED = "#CC6900"
COLOR_PANEL = "#FFFFFF"             # card backgrounds sitting on the cream background
COLOR_PANEL_BORDER = "#F0C79A"
COLOR_SUCCESS = "#2ECC71"
COLOR_FAIL = "#E74C3C"
COLOR_WARNING = "#F1C40F"
COLOR_TERMINAL_BG = "#101010"
COLOR_TERMINAL_TEXT = "#39FF6A"
COLOR_TERMINAL_FAIL = "#FF5C5C"
COLOR_BOTTOM_TEXT = "#B5B5B5"
COLOR_BOTTOM_TEXT_DIM = "#6E6E6E"

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGO_PATH = os.path.join(_PROJECT_ROOT, "Logo", "logo.png")

HEADER_HEIGHT = 68
BOTTOM_HEIGHT = 34


def load_rounded_logo(size: int = 44, radius: int = 10) -> QPixmap:
    """The logo asset has an opaque square background (no alpha channel),
    so it is masked into a small rounded-rect "badge" here rather than
    dropped directly onto the orange header (which would otherwise show a
    harsh square edge)."""
    source = QPixmap(LOGO_PATH)
    if source.isNull():
        blank = QPixmap(size, size)
        blank.fill(Qt.transparent)
        return blank
    scaled = source.scaled(size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    # Center-crop to an exact square.
    x = max(0, (scaled.width() - size) // 2)
    y = max(0, (scaled.height() - size) // 2)
    scaled = scaled.copy(x, y, size, size)

    rounded = QPixmap(size, size)
    rounded.fill(Qt.transparent)
    painter = QPainter(rounded)
    painter.setRenderHint(QPainter.Antialiasing)
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, size, size), radius, radius)
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, scaled)
    painter.end()
    return rounded


def stylised_font(point_size: int, italic: bool = True, bold: bool = True) -> QFont:
    """The header wordmark font: a slightly italic, clearly legible
    display face. Prefers a few common "stylised but readable" faces and
    falls back gracefully if none are installed."""
    font = QFont("Segoe UI Semibold")
    font.setStyleHint(QFont.Cursive if False else QFont.SansSerif)
    font.setItalic(italic)
    font.setBold(bold)
    font.setPointSize(point_size)
    font.setLetterSpacing(QFont.PercentageSpacing, 102)
    return font


def terminal_font(point_size: int = 11) -> QFont:
    font = QFont("Lucida Console")
    if point_size:
        font.setPointSize(point_size)
    font.setStyleHint(QFont.Monospace)
    return font


class StatusDot(QWidget):
    """A small filled circle used for the Online/Offline indicator."""

    def __init__(self, color: str = COLOR_SUCCESS, diameter: int = 10, parent=None):
        super().__init__(parent)
        self._color = QColor(color)
        self._diameter = diameter
        self.setFixedSize(diameter, diameter)

    def set_color(self, color: str) -> None:
        self._color = QColor(color)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(self._color)
        painter.drawEllipse(0, 0, self._diameter, self._diameter)


class PowerButton(QPushButton):
    """The header's circular power-off / quit button."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(34, 34)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Quit")
        self.setStyleSheet(
            f"""
            QPushButton {{
                background-color: rgba(0, 0, 0, 40);
                border: 2px solid {COLOR_HEADER_TEXT};
                border-radius: 17px;
                color: {COLOR_HEADER_TEXT};
                font-size: 15px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: rgba(0, 0, 0, 90);
            }}
            QPushButton:pressed {{
                background-color: rgba(0, 0, 0, 140);
            }}
            """
        )
        self.setText("\u23FB")  # power symbol


class SmallIconButton(QPushButton):
    """A compact square icon-glyph button (browse-file, copy-to-clipboard,
    etc.) styled consistently across both windows."""

    def __init__(self, glyph: str, tooltip: str = "", parent=None):
        super().__init__(glyph, parent)
        self.setFixedSize(36, 36)
        self.setCursor(Qt.PointingHandCursor)
        if tooltip:
            self.setToolTip(tooltip)
        self.setStyleSheet(
            f"""
            QPushButton {{
                background-color: {COLOR_PANEL};
                border: 1px solid {COLOR_PANEL_BORDER};
                border-radius: 8px;
                font-size: 15px;
            }}
            QPushButton:hover {{
                background-color: #FFF3E4;
                border: 1px solid {COLOR_ACCENT};
            }}
            QPushButton:pressed {{
                background-color: #FFE4C9;
            }}
            """
        )


def line_edit_style() -> str:
    return f"""
        QLineEdit, QPlainTextEdit {{
            background-color: {COLOR_PANEL};
            border: 1px solid {COLOR_PANEL_BORDER};
            border-radius: 8px;
            padding: 6px 10px;
            color: {COLOR_ACCENT_DARK};
            font-size: 12px;
            selection-background-color: {COLOR_ACCENT};
        }}
        QLineEdit:focus, QPlainTextEdit:focus {{
            border: 1px solid {COLOR_ACCENT};
        }}
        QLineEdit:read-only {{
            color: #9C7A55;
        }}
    """


def primary_button_style() -> str:
    return f"""
        QPushButton {{
            background-color: {COLOR_ACCENT};
            color: white;
            border: none;
            border-radius: 9px;
            padding: 10px 22px;
            font-size: 13px;
            font-weight: 600;
        }}
        QPushButton:hover {{
            background-color: {COLOR_ACCENT_HOVER};
        }}
        QPushButton:pressed {{
            background-color: {COLOR_ACCENT_PRESSED};
        }}
        QPushButton:disabled {{
            background-color: #E0B98C;
            color: #FFF2E4;
        }}
    """


def field_label_style() -> str:
    return f"color: {COLOR_ACCENT_DARK}; font-size: 11px; font-weight: 600; background: transparent;"


class InfoCard(QFrame):
    """One "Input" / "Output" specification card on the encoder's right
    column: filename, duration, sample rate, channels, modulation."""

    ROWS = ("Filename", "Duration", "Sample rate", "Channel", "Modulation")

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setStyleSheet(
            f"""
            QFrame {{
                background-color: {COLOR_PANEL};
                border: 1px solid {COLOR_PANEL_BORDER};
                border-radius: 10px;
            }}
            """
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 10, 14, 10)
        outer.setSpacing(4)

        title_label = QLabel(title)
        title_label.setStyleSheet(f"color: {COLOR_ACCENT}; font-size: 12px; font-weight: 700; border: none;")
        outer.addWidget(title_label)

        self._value_labels: dict[str, QLabel] = {}
        for row_name in self.ROWS:
            row = QHBoxLayout()
            row.setSpacing(6)
            name_label = QLabel(row_name + ":")
            name_label.setStyleSheet(f"color: {COLOR_ACCENT_DARK}; font-size: 10px; border: none;")
            name_label.setFixedWidth(78)
            value_label = QLabel("\u2014")
            value_label.setStyleSheet("color: #4A4A4A; font-size: 10px; border: none;")
            value_label.setWordWrap(True)
            row.addWidget(name_label)
            row.addWidget(value_label, 1)
            outer.addLayout(row)
            self._value_labels[row_name] = value_label

    def set_value(self, row_name: str, value: str) -> None:
        self._value_labels[row_name].setText(value)

    def set_values(self, **kwargs: str) -> None:
        for key, value in kwargs.items():
            row_name = key.replace("_", " ").title().replace("Sample Rate", "Sample rate")
            if row_name in self._value_labels:
                self._value_labels[row_name].setText(value)

    def reset(self) -> None:
        for label in self._value_labels.values():
            label.setText("\u2014")


class HeaderBar(QFrame):
    """Logo + "SonoCode" wordmark + power button. Also doubles as the
    drag handle for the frameless window it sits in (see FramelessWindow)."""

    def __init__(self, subtitle: str, on_quit, parent=None):
        super().__init__(parent)
        self.setFixedHeight(HEADER_HEIGHT)
        self.setStyleSheet(f"background-color: {COLOR_HEADER};")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 10, 14, 10)
        layout.setSpacing(12)

        logo_label = QLabel()
        logo_label.setPixmap(load_rounded_logo(46, 11))
        logo_label.setFixedSize(46, 46)
        layout.addWidget(logo_label)

        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title = QLabel("SonoCode")
        title.setFont(stylised_font(21))
        title.setStyleSheet(f"color: {COLOR_HEADER_TEXT}; background: transparent;")
        sub = QLabel(subtitle)
        sub.setStyleSheet(f"color: rgba(255,255,255,190); background: transparent; font-size: 10px; letter-spacing: 1px;")
        title_box.addWidget(title)
        title_box.addWidget(sub)
        layout.addLayout(title_box)

        layout.addStretch(1)

        self.power_button = PowerButton()
        self.power_button.clicked.connect(on_quit)
        layout.addWidget(self.power_button)


class BottomBar(QFrame):
    """Error counter (left), Online/Offline status (center-left) and
    version string (right)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(BOTTOM_HEIGHT)
        self.setStyleSheet(f"background-color: {COLOR_BOTTOM};")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(8)

        self._error_count = 0
        warn_icon = QLabel("\u26A0")
        warn_icon.setStyleSheet(f"color: {COLOR_WARNING}; font-size: 13px; background: transparent;")
        self.error_label = QLabel("0")
        self.error_label.setStyleSheet(f"color: {COLOR_BOTTOM_TEXT}; font-size: 11px; background: transparent;")
        layout.addWidget(warn_icon)
        layout.addWidget(self.error_label)

        layout.addSpacing(18)

        self.status_dot = StatusDot(COLOR_SUCCESS, 9)
        self.status_label = QLabel("Status: Online")
        self.status_label.setStyleSheet(f"color: {COLOR_BOTTOM_TEXT}; font-size: 11px; background: transparent;")
        layout.addWidget(self.status_dot)
        layout.addWidget(self.status_label)

        layout.addStretch(1)

        version_label = QLabel("Ver 1.0.0 Alpha")
        version_label.setStyleSheet(f"color: {COLOR_BOTTOM_TEXT_DIM}; font-size: 11px; background: transparent;")
        layout.addWidget(version_label)

    def bump_error_count(self) -> None:
        self._error_count += 1
        self.error_label.setText(str(self._error_count))

    def set_online(self, online: bool) -> None:
        if online:
            self.status_dot.set_color(COLOR_SUCCESS)
            self.status_label.setText("Status: Online")
        else:
            self.status_dot.set_color(COLOR_FAIL)
            self.status_label.setText("Status: Offline")


class FramelessWindow(QMainWindow):
    """Fixed-size, frameless top-level window with a draggable header
    (drag-to-move, since there is no OS titlebar) - the shared chrome
    base class for EncoderWindow and DecoderWindow."""

    def __init__(self, width: int, height: int):
        super().__init__()
        self.setWindowFlag(Qt.FramelessWindowHint)
        self.setFixedSize(width, height)
        self.setWindowIcon(QIcon(LOGO_PATH))
        self._drag_offset: QPoint | None = None

        central = QWidget()
        central.setStyleSheet(f"background-color: {COLOR_BACKGROUND};")
        self.root_layout = QVBoxLayout(central)
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.root_layout.setSpacing(0)
        self.setCentralWidget(central)

    def install_drag(self, drag_widget: QWidget) -> None:
        drag_widget.mousePressEvent = self._drag_press  # type: ignore[method-assign]
        drag_widget.mouseMoveEvent = self._drag_move  # type: ignore[method-assign]
        drag_widget.mouseReleaseEvent = self._drag_release  # type: ignore[method-assign]

    def _drag_press(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def _drag_move(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)

    def _drag_release(self, event) -> None:  # noqa: ARG002
        self._drag_offset = None
