"""Transmitter-side modules for Audio Encryptor OVA.

    crc.py            - CRC32 checksum primitive.
    fec.py            - Hamming(7,4) forward error correction codec.
    interleaver.py    - deterministic block interleaver/deinterleaver.
    fsk_modulator.py  - thin bit-string -> waveform wrapper around the
                        validated fsk_transmitter.py physical layer.
    framing.py        - assembles PREAMBLE+SYNC+HEADER+PAYLOAD into the
                        bit stream handed to the modulator; capacity math.
    transmitter.py    - interactive end-user CLI entry point.
    fsk_transmitter.py - the original, validated 4-FSK physical-layer
                        waveform generator (unchanged; reused, not
                        duplicated, by fsk_modulator.py).
"""
