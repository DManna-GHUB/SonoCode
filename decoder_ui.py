#!/usr/bin/env python3
"""SonoCode Decoder - GUI entry point.

    python decoder_ui.py

Launches the graphical decoder window (see gui/decoder_window.py), which
runs the exact same live-microphone pipeline (receiver.receiver.LiveFrameSearch
+ receiver.capture) as the CLI's normal mode (`python receiver/receiver.py`)
on a background thread - there is exactly one demodulation implementation,
only the front-end differs.
"""

from gui.decoder_window import main

if __name__ == "__main__":
    main()
