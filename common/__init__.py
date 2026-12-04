"""Shared configuration and protocol definitions for Audio Encryptor OVA.

This package holds everything the transmitter and receiver BOTH need to
agree on: physical-layer constants (``constants.py``) and the binary frame
protocol / capacity math (``protocol.py``). Nothing here talks to audio
hardware or files; it is pure configuration and pure functions.
"""
