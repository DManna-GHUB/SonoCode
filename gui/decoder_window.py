"""SonoCode Decoder GUI window. Wraps receiver.receiver.LiveFrameSearch +
receiver.capture (the exact same live-microphone pipeline used by
receiver/receiver.py's CLI ``run_live``) in a background QThread so the
GUI stays responsive - there is exactly one demodulation/live-search
implementation, only the front-end (prints vs. Qt signals) differs."""

from __future__ import annotations

import os
import queue
import sys
import threading
from typing import Optional

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402
from PySide6.QtCore import QObject, Qt, QThread, Signal  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from common import constants  # noqa: E402
from receiver import capture  # noqa: E402
from receiver.receiver import DecodeOutcome, LiveFrameSearch  # noqa: E402
from receiver.fsk_demodulator import ReceiverConfig  # noqa: E402

from gui.common import (  # noqa: E402
    COLOR_FAIL,
    COLOR_SUCCESS,
    COLOR_TERMINAL_BG,
    COLOR_TERMINAL_FAIL,
    COLOR_TERMINAL_TEXT,
    BottomBar,
    FramelessWindow,
    HeaderBar,
    SmallIconButton,
    field_label_style,
    line_edit_style,
    terminal_font,
)
from gui.radar import RadarWidget


# ---------------------------------------------------------------------------
# Background capture worker - runs the LIVE MICROPHONE pipeline on a
# dedicated QThread so the audio callback/processing loop never blocks
# the Qt event loop.
# ---------------------------------------------------------------------------
class CaptureWorker(QObject):
    level_changed = Signal(float)
    frame_detected = Signal(float)
    result_ready = Signal(object)
    ready = Signal(object)          # capture.CaptureFormat
    fatal_error = Signal(str)

    def __init__(
        self,
        device_selector: Optional[str] = None,
        wasapi_shared: bool = False,
        block_ms: float = 50.0,
        search_hop_s: float = 0.5,
        ambiguous_threshold_db: float = 3.0,
    ):
        super().__init__()
        self.device_selector = device_selector
        self.wasapi_shared = wasapi_shared
        self.block_ms = block_ms
        self.search_hop_s = search_hop_s
        self.ambiguous_threshold_db = ambiguous_threshold_db
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            config = ReceiverConfig(
                sample_rate=constants.SAMPLE_RATE,
                symbol_duration_ms=constants.SYMBOL_DURATION * 1000.0,
                carriers_hz=constants.CARRIERS_HZ,
            )
            config.validate()

            devices = capture.list_input_devices()
            if self.device_selector:
                device = capture.find_device_by_selector(devices, self.device_selector)
                if device is None:
                    raise RuntimeError(f"No input device matches '{self.device_selector}'.")
            else:
                device = capture.find_preferred_device(devices)
                if device is None:
                    raise RuntimeError(
                        "Could not automatically find the Maono PM421 (may enumerate as "
                        "'USB Mic' / 'USB Condenser Microphone'). Available devices:\n"
                        + capture.format_device_list(devices)
                    )

            fmt = capture.resolve_capture_format(
                device, desired_samplerate=config.sample_rate, desired_channels=1,
                dtype="float32", prefer_exclusive=not self.wasapi_shared,
            )
            self.ready.emit(fmt)

            blocksize = max(1, int(round(config.sample_rate * (self.block_ms / 1000.0))))
            search = LiveFrameSearch(config, None, self.ambiguous_threshold_db, search_hop_s=self.search_hop_s)
            audio_queue: "queue.Queue" = queue.Queue()

            def _callback(indata, frames, time_info, status):  # noqa: ARG001
                audio_queue.put(indata[:, 0].copy())

            stream = capture.open_input_stream(fmt, blocksize=blocksize, callback=_callback)
            with stream:
                while not self._stop_event.is_set():
                    try:
                        chunk = audio_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if chunk.size:
                        rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
                        self.level_changed.emit(rms)
                    for event in search.feed(chunk):
                        if event.kind == "frame_detected":
                            self.frame_detected.emit(event.frame_start_global_sample / config.sample_rate)
                        else:
                            self.result_ready.emit(event.outcome)
        except Exception as exc:  # noqa: BLE001
            self.fatal_error.emit(str(exc))


def _format_result_lines(outcome: DecodeOutcome) -> tuple[list[str], bool]:
    """Mirrors receiver.receiver.print_live_result's decision tree, but
    returns terminal-panel lines instead of printing - the ONE set of
    live-result semantics, just rendered differently."""
    if not outcome.header_valid:
        return ["Header      FAIL"], False
    if outcome.fec_status != "PASS":
        return ["Header      PASS", "FEC         FAIL"], False
    if outcome.crc_status != "PASS":
        return ["Header      PASS", "FEC         PASS", "CRC32       FAIL"], False
    return ["Header      PASS", "FEC         PASS", "CRC32       PASS", "SUCCESS!"], True


class DecoderWindow(FramelessWindow):
    def __init__(self):
        super().__init__(980, 640)
        self.setWindowTitle("SonoCode - Decoder")

        self._thread: Optional[QThread] = None
        self._worker: Optional[CaptureWorker] = None

        self.header = HeaderBar("DECODER", self._on_quit)
        self.install_drag(self.header)
        self.root_layout.addWidget(self.header)

        content = QWidget()
        content_layout = QHBoxLayout(content)
        content_layout.setContentsMargins(24, 22, 24, 16)
        content_layout.setSpacing(24)
        content_layout.addLayout(self._build_left_panel(), 2)
        content_layout.addLayout(self._build_right_panel(), 3)
        self.root_layout.addWidget(content, 1)

        self.bottom = BottomBar()
        self.root_layout.addWidget(self.bottom)

        self._start_capture()

    # ------------------------------------------------------------------
    def _build_left_panel(self) -> QVBoxLayout:
        panel = QVBoxLayout()
        panel.setAlignment(Qt.AlignHCenter)
        panel.addStretch(1)

        self.radar = RadarWidget(size=250)
        radar_row = QHBoxLayout()
        radar_row.addStretch(1)
        radar_row.addWidget(self.radar)
        radar_row.addStretch(1)
        panel.addLayout(radar_row)

        self.listening_label = QLabel("Listening...")
        self.listening_label.setAlignment(Qt.AlignHCenter)
        self.listening_label.setFont(terminal_font(15))
        self.listening_label.setStyleSheet(f"color: {COLOR_SUCCESS}; margin-top: 10px;")
        panel.addWidget(self.listening_label)

        self.device_label = QLabel("")
        self.device_label.setAlignment(Qt.AlignHCenter)
        self.device_label.setWordWrap(True)
        self.device_label.setStyleSheet("color: #7A3E00; font-size: 10px; margin-top: 4px;")
        panel.addWidget(self.device_label)

        panel.addStretch(2)
        return panel

    def _build_right_panel(self) -> QVBoxLayout:
        panel = QVBoxLayout()
        panel.setSpacing(16)

        terminal_label = QLabel("Terminal")
        terminal_label.setStyleSheet(field_label_style())
        panel.addWidget(terminal_label)

        self.terminal = QPlainTextEdit()
        self.terminal.setReadOnly(True)
        self.terminal.setFont(terminal_font(11))
        self.terminal.setStyleSheet(
            f"""
            QPlainTextEdit {{
                background-color: {COLOR_TERMINAL_BG};
                color: {COLOR_TERMINAL_TEXT};
                border-radius: 10px;
                border: 1px solid #2A2A2A;
                padding: 10px;
            }}
            """
        )
        panel.addWidget(self.terminal, 3)

        text_label = QLabel("Encoded Text")
        text_label.setStyleSheet(field_label_style())
        panel.addWidget(text_label)

        self.decoded_text_field = QPlainTextEdit()
        self.decoded_text_field.setReadOnly(True)
        self.decoded_text_field.setPlaceholderText("Decoded text will appear here...")
        self.decoded_text_field.setStyleSheet(line_edit_style())
        self.decoded_text_field.setFixedHeight(90)
        panel.addWidget(self.decoded_text_field)

        copy_row = QHBoxLayout()
        copy_row.addStretch(1)
        self.copy_button = QPushButton("\U0001F4CB  Copy to clipboard")
        self.copy_button.setCursor(Qt.PointingHandCursor)
        self.copy_button.setEnabled(False)
        self.copy_button.setStyleSheet(
            """
            QPushButton {
                background: transparent;
                color: #7A3E00;
                border: none;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover { color: #FF8200; }
            QPushButton:disabled { color: #C9A57C; }
            """
        )
        self.copy_button.clicked.connect(self._on_copy_decoded_text)
        copy_row.addWidget(self.copy_button)
        panel.addLayout(copy_row)

        return panel

    # ------------------------------------------------------------------
    # Capture lifecycle
    # ------------------------------------------------------------------
    def _start_capture(self) -> None:
        self._thread = QThread(self)
        self._worker = CaptureWorker()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.level_changed.connect(self.radar.pulse_noise)
        self._worker.frame_detected.connect(self._on_frame_detected)
        self._worker.result_ready.connect(self._on_result)
        self._worker.ready.connect(self._on_capture_ready)
        self._worker.fatal_error.connect(self._on_fatal_error)
        self._thread.start()

    def _on_capture_ready(self, fmt) -> None:
        self.bottom.set_online(True)
        self.listening_label.setText("Listening...")
        self.device_label.setText(f"[{fmt.device.index}] {fmt.device.name}  ({fmt.actual_samplerate} Hz)")
        self._log(f"Input device : {fmt.device.name}")
        self._log(f"Sample rate  : requested {fmt.requested_samplerate} Hz / actual {fmt.actual_samplerate} Hz")
        self._log("Status       : LISTENING...")

    def _on_frame_detected(self, start_s: float) -> None:
        self.radar.pulse_frame()
        self.listening_label.setText("Frame detected...")
        self._log(f"\nFRAME DETECTED @ {start_s:.3f}s")

    def _on_result(self, outcome: DecodeOutcome) -> None:
        lines, success = _format_result_lines(outcome)
        for line in lines:
            self._log(line, fail=(not success and "FAIL" in line))
        if success:
            text = outcome.decoded_text if outcome.decoded_text is not None else str(outcome.decoded_bytes)
            self.decoded_text_field.setPlainText(text)
            self.copy_button.setEnabled(True)
        self.listening_label.setText("Listening...")

    def _on_fatal_error(self, message: str) -> None:
        self.bottom.bump_error_count()
        self.bottom.set_online(False)
        self.listening_label.setText("STOPPED")
        self._log(f"\nERROR: {message}", fail=True)

    def _on_copy_decoded_text(self) -> None:
        QApplication.clipboard().setText(self.decoded_text_field.toPlainText())

    # ------------------------------------------------------------------
    def _log(self, text: str, fail: bool = False) -> None:
        if fail:
            self.terminal.appendHtml(f'<span style="color:{COLOR_TERMINAL_FAIL};">{text}</span>')
        else:
            self.terminal.appendPlainText(text)
        self.terminal.verticalScrollBar().setValue(self.terminal.verticalScrollBar().maximum())

    def _on_quit(self) -> None:
        self.close()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._worker is not None:
            self._worker.stop()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(3000)
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    window = DecoderWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
