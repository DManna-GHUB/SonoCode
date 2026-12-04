"""Receiver-side modules for Audio Encryptor OVA.

    fsk_demodulator.py - the original, validated 4-FSK physical-layer
                        symbol detector + coarse/fine synchronization
                        (unchanged; reused, not duplicated, by the rest
                        of this package).
    filters.py         - thin re-exports of the band-pass/energy-envelope
                        helpers from fsk_demodulator.py.
    synchronizer.py    - NEW automatic preamble-based frame locator, built
                        on top of fsk_demodulator.py's coarse+fine sync.
    deinterleaver.py   - thin re-export of transmitter/interleaver.py's
                        deinterleave() (no duplicate implementation).
    fec_decoder.py     - thin re-export of transmitter/fec.py's decode()
                        (no duplicate implementation).
    capture.py         - documents the (not-yet-implemented) live
                        microphone capture path; this project is
                        offline/WAV-file based only.
    receiver.py        - automatic end-user CLI entry point.
"""
