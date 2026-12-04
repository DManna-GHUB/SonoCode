#!/usr/bin/env python3
"""SonoCode Encoder - GUI entry point.

    python encoder_ui.py

Launches the graphical encoder window (see gui/encoder_window.py). Uses
the exact same encode implementation (transmitter.transmitter.encode_message)
as the interactive CLI in transmitter/transmitter.py - there is exactly
one encode implementation, only the front-end differs.
"""

from gui.encoder_window import main

if __name__ == "__main__":
    main()
