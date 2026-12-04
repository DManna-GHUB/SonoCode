"""SonoCode Encoder GUI window. Wraps transmitter.encode_message - the
same encode implementation used by transmitter/transmitter.py's CLI - so
there is exactly one encode implementation, only the front-end differs."""

from __future__ import annotations

import os
import sys
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import soundfile as sf  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QDoubleValidator  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from common import constants  # noqa: E402
from transmitter import transmitter as tx  # noqa: E402

from gui.common import (  # noqa: E402
    COLOR_ACCENT_DARK,
    COLOR_FAIL,
    COLOR_SUCCESS,
    FramelessWindow,
    HeaderBar,
    BottomBar,
    InfoCard,
    SmallIconButton,
    field_label_style,
    line_edit_style,
    primary_button_style,
)

DEFAULT_OUTPUT_PATH = os.path.join(_PROJECT_ROOT, "music.wav")


def _short_name(name: str, max_len: int = 30) -> str:
    if len(name) <= max_len:
        return name
    stem, ext = os.path.splitext(name)
    keep = max_len - len(ext) - 3
    if keep < 4:
        return name[: max_len - 3] + "..."
    return f"{stem[:keep]}...{ext}"


def _labeled_field(label_text: str, widget: QWidget) -> QVBoxLayout:
    box = QVBoxLayout()
    box.setSpacing(3)
    label = QLabel(label_text)
    label.setStyleSheet(field_label_style())
    box.addWidget(label)
    box.addWidget(widget)
    return box


class EncoderWindow(FramelessWindow):
    def __init__(self):
        super().__init__(960, 640)
        self.setWindowTitle("SonoCode - Encoder")

        self._source_path: Optional[str] = None
        self._source_info: Optional[sf._SoundFileInfo] = None  # type: ignore[name-defined]

        self.header = HeaderBar("ENCODER", self.close)
        self.install_drag(self.header)
        self.root_layout.addWidget(self.header)

        content = QWidget()
        content_layout = QHBoxLayout(content)
        content_layout.setContentsMargins(22, 20, 22, 16)
        content_layout.setSpacing(20)
        content_layout.addLayout(self._build_left_panel(), 3)
        content_layout.addLayout(self._build_right_panel(), 2)
        self.root_layout.addWidget(content, 1)

        self.bottom = BottomBar()
        self.root_layout.addWidget(self.bottom)

    # ------------------------------------------------------------------
    # Layout construction
    # ------------------------------------------------------------------
    def _build_left_panel(self) -> QVBoxLayout:
        panel = QVBoxLayout()
        panel.setSpacing(14)

        # Row 1: FSK amplitude / Music gain
        row1 = QHBoxLayout()
        row1.setSpacing(12)
        self.fsk_field = QLineEdit("1.0")
        self.fsk_field.setValidator(QDoubleValidator(0.0001, 1.0, 4))
        self.fsk_field.setStyleSheet(line_edit_style())
        self.gain_field = QLineEdit("0.8")
        self.gain_field.setValidator(QDoubleValidator(0.0, 1000.0, 4))
        self.gain_field.setStyleSheet(line_edit_style())
        row1.addLayout(_labeled_field("FSK Amplitude", self.fsk_field))
        row1.addLayout(_labeled_field("Music Gain", self.gain_field))
        panel.addLayout(row1)

        # Row 2: source file
        file_row = QHBoxLayout()
        file_row.setSpacing(8)
        self.file_field = QLineEdit()
        self.file_field.setPlaceholderText("Choose a source audio file...")
        self.file_field.setReadOnly(True)
        self.file_field.setStyleSheet(line_edit_style())
        browse_btn = SmallIconButton("\U0001F4C1", "Choose source file")
        browse_btn.clicked.connect(self._on_browse)
        file_row.addLayout(_labeled_field("Source File", self.file_field), 1)
        file_col = QVBoxLayout()
        file_col.setSpacing(3)
        file_col.addWidget(QLabel(""))
        file_col.addWidget(browse_btn)
        file_row.addLayout(file_col)
        panel.addLayout(file_row)

        # Enter text + copy button
        text_row = QHBoxLayout()
        text_row.setSpacing(8)
        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText("Enter text...")
        self.text_edit.setStyleSheet(line_edit_style())
        self.text_edit.setFixedHeight(120)
        copy_btn = SmallIconButton("\U0001F4CB", "Copy text to clipboard")
        copy_btn.clicked.connect(self._on_copy_text)
        text_col = QVBoxLayout()
        text_col.setSpacing(3)
        text_col.addWidget(QLabel(""))
        text_col.addWidget(copy_btn)
        text_col.addStretch(1)
        text_row.addLayout(_labeled_field("Enter Text", self.text_edit), 1)
        text_row.addLayout(text_col)
        panel.addLayout(text_row)

        self.max_payload_label = QLabel("")
        self.max_payload_label.setStyleSheet(f"color: {COLOR_ACCENT_DARK}; font-size: 11px; font-weight: 600;")
        self.max_payload_label.setVisible(False)
        panel.addWidget(self.max_payload_label)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("font-size: 11px;")
        panel.addWidget(self.status_label)

        panel.addStretch(1)

        # Row 3: timestamp + Encode
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(12)
        self.timestamp_field = QLineEdit("3.0")
        self.timestamp_field.setValidator(QDoubleValidator(0.0, 1e9, 4))
        self.timestamp_field.setStyleSheet(line_edit_style())
        self.timestamp_field.setFixedWidth(120)
        bottom_row.addLayout(_labeled_field("Timestamp (s)", self.timestamp_field))
        bottom_row.addStretch(1)
        self.encode_btn = QPushButton("Encode")
        self.encode_btn.setCursor(Qt.PointingHandCursor)
        self.encode_btn.setStyleSheet(primary_button_style())
        self.encode_btn.clicked.connect(self._on_encode)
        bottom_row.addWidget(self.encode_btn)
        panel.addLayout(bottom_row)

        return panel

    def _build_right_panel(self) -> QVBoxLayout:
        panel = QVBoxLayout()
        panel.setSpacing(16)
        self.input_card = InfoCard("Input")
        self.output_card = InfoCard("Output")
        panel.addWidget(self.input_card, 1)
        panel.addWidget(self.output_card, 1)
        return panel

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _on_browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose source audio file", "",
            "Audio Files (*.wav *.flac *.mp3 *.ogg *.aiff);;All Files (*)",
        )
        if not path:
            return
        try:
            info = sf.info(path)
        except Exception as exc:  # noqa: BLE001
            self._show_error(f"Could not read audio file: {exc}")
            return

        self._source_path = path
        self._source_info = info
        self.file_field.setText(path)
        duration_s = info.frames / info.samplerate
        self.input_card.set_value("Filename", _short_name(os.path.basename(path)))
        self.input_card.set_value("Duration", f"{duration_s:.3f} s")
        self.input_card.set_value("Sample rate", f"{info.samplerate} Hz")
        self.input_card.set_value("Channel", str(info.channels))
        self.input_card.set_value("Modulation", "None")
        self.output_card.reset()
        self.max_payload_label.setVisible(False)
        self.status_label.setText("")

    def _on_copy_text(self) -> None:
        QApplication.clipboard().setText(self.text_edit.toPlainText())
        self._flash_status("Text copied to clipboard.", COLOR_SUCCESS)

    def _on_encode(self) -> None:
        if self._source_path is None or self._source_info is None:
            self._show_error("Choose a source audio file first.")
            return

        try:
            fsk_amplitude = float(self.fsk_field.text())
            music_gain = float(self.gain_field.text())
            timestamp_s = float(self.timestamp_field.text())
        except ValueError:
            self._show_error("FSK Amplitude, Music Gain, and Timestamp must all be numbers.")
            return

        if not (0.0 < fsk_amplitude <= 1.0):
            self._show_error("FSK Amplitude must be in the range (0, 1].")
            return

        duration_s = self._source_info.frames / self._source_info.samplerate
        available_s = duration_s - timestamp_s
        if available_s > 0:
            max_payload = tx.compute_max_payload(available_s, interleaving_enabled=True)
            self.max_payload_label.setText(f"Max Payload: {max_payload} bytes")
            self.max_payload_label.setVisible(True)
        else:
            max_payload = 0
            self.max_payload_label.setText("Max Payload: 0 bytes (invalid timestamp)")
            self.max_payload_label.setVisible(True)

        payload = self.text_edit.toPlainText().encode("utf-8")

        self.encode_btn.setEnabled(False)
        self.encode_btn.setText("Encoding...")
        QApplication.processEvents()
        try:
            result = tx.encode_message(
                self._source_path, timestamp_s, payload, fsk_amplitude, music_gain,
                interleaving_enabled=True,
            )
            tx.write_wav_file(DEFAULT_OUTPUT_PATH, result.mixed, result.sample_rate, "PCM_24")
        except (ValueError, RuntimeError) as exc:
            self._show_error(str(exc))
            return
        finally:
            self.encode_btn.setEnabled(True)
            self.encode_btn.setText("Encode")

        self.output_card.set_value("Filename", _short_name(os.path.basename(DEFAULT_OUTPUT_PATH)))
        self.output_card.set_value("Duration", f"{result.output_duration_s:.3f} s")
        self.output_card.set_value("Sample rate", f"{result.sample_rate} Hz")
        self.output_card.set_value("Channel", "2")
        self.output_card.set_value("Modulation", "4-FSK")

        clip_note = " (gain auto-reduced to avoid clipping)" if result.clipped else ""
        self._flash_status(f"Encoded successfully -> {os.path.basename(DEFAULT_OUTPUT_PATH)}{clip_note}", COLOR_SUCCESS)

    # ------------------------------------------------------------------
    def _show_error(self, message: str) -> None:
        self.bottom.bump_error_count()
        self._flash_status(message, COLOR_FAIL)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("SonoCode - Encoder")
        box.setText(message)
        box.exec()

    def _flash_status(self, message: str, color: str) -> None:
        self.status_label.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: 600;")
        self.status_label.setText(message)


def main() -> None:
    app = QApplication(sys.argv)
    window = EncoderWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
