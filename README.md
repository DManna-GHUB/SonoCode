<h1 align="center">SonoCode v1.0.0</h1>

<h3 align="center">Over-the-Air Acoustic Data Communication System</h3>

<p align="center">
  <img src="Logo/logo.png" alt="SonoCode Logo" width="120">
</p>

<p align="center">
  <strong>Transforming ordinary audio into an acoustic data channel.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.0.0-orange">
  <img src="https://img.shields.io/badge/status-Experimental%20Prototype-blue">
  <img src="https://img.shields.io/badge/language-Python-yellow">
  <img src="https://img.shields.io/badge/platform-Windows-0078D6">
  <img src="https://img.shields.io/badge/modulation-4--FSK-green">
</p>

---


## 1. Project Overview

**SonoCode** is an experimental Over-the-Air (OTA) acoustic data communication system that explores the transmission of digital information through sound waves.

The system embeds a digitally modulated data signal into an existing music track, reproduces the combined waveform through a speaker, and captures it using a microphone. The receiving software then processes the recorded acoustic signal to recover the transmitted information.

SonoCode uses **Four-Level Frequency Shift Keying (4-FSK)** to represent digital information through four distinct high-frequency carriers. The communication process integrates digital signal processing, audio engineering, synchronization, error detection, and real-time microphone-based reception.

### Core Objectives

- Develop an acoustic communication system using ordinary audio playback and recording hardware.
- Embed digital information into existing music without replacing the original audio.
- Implement a custom 4-FSK modulation and demodulation pipeline.
- Investigate the frequency response and limitations of consumer audio hardware.
- Develop a live microphone-based receiver for acoustic data recovery.
- Explore synchronization, error detection, and error-control techniques in an acoustic channel.

---

## 2. System Architecture

SonoCode consists of two principal software modules: an **Encoder (Transmitter)** and a **Decoder (Receiver)**.

### Transmitter

The transmitter converts the input information into a modulated audio waveform and combines it with a selected music track.

**Processing pipeline:**

```text
Text / Binary Payload
        |
        v
Data Preparation
        |
        v
Frame Generation
        |
        v
CRC32 / Error Control
        |
        v
Interleaving
        |
        v
4-FSK Modulation
        |
        v
Music Overlay & Audio Mixing
        |
        v
96 kHz WAV Generation
        |
        v
DAC → Loudspeaker
```

### Acoustic Channel

The generated audio signal is reproduced through a speaker and propagates through the surrounding air. The receiving microphone captures the combined acoustic waveform.

### Receiver

The receiver continuously monitors the selected microphone input, detects incoming transmissions, demodulates the carrier frequencies, and reconstructs the original payload.

**Processing pipeline:**

```text
Loudspeaker → Acoustic Channel → Microphone
                                      |
                                      v
                              Audio Acquisition
                                      |
                                      v
                              Signal Processing
                                      |
                                      v
                            Preamble Detection
                                      |
                                      v
                            4-FSK Demodulation
                                      |
                                      v
                               Deinterleaving
                                      |
                                      v
                              FEC Decoding
                                      |
                                      v
                              CRC32 Verification
                                      |
                                      v
                              Payload Recovery
                                      |
                                      v
                                Text Output
```

---

## 3. Modulation & Frequency Configuration

SonoCode employs **4-FSK (Four-Level Frequency Shift Keying)**. Each symbol represents two bits and is transmitted using one of four predefined carrier frequencies.

### Final Carrier Mapping

| Binary Symbol | Carrier Frequency |
| :-----------: | ----------------: |
|      `00`     |         18,000 Hz |
|      `01`     |         18,500 Hz |
|      `10`     |         19,000 Hz |
|      `11`     |         19,500 Hz |

The adjacent carriers are separated by 500 Hz.

### Physical-Layer Parameters

| Parameter               | Configuration |
| ----------------------- | ------------- |
| Modulation              | 4-FSK         |
| Sampling Rate           | 96,000 Hz     |
| Nyquist Frequency       | 48,000 Hz     |
| Carrier Band            | 18.0–19.5 kHz |
| Carrier Spacing         | 500 Hz        |
| Symbol Duration         | 100 ms        |
| Symbol Rate             | 10 symbols/s  |
| Bits per Symbol         | 2             |
| Theoretical Raw Bitrate | 20 bits/s     |

The theoretical raw bitrate does not represent the final application payload throughput. Synchronization, framing, CRC, and error-control overhead reduce the amount of useful data transmitted per unit time.

### Frequency Selection & Calibration

The final carrier band was selected through experimental frequency-response measurements and physical transmission tests.

The acoustic hardware exhibited unequal responses across the four frequencies. Measurements from the selected configuration were:

| Frequency | Measured Level |
| --------- | -------------: |
| 18.0 kHz  |     −67.2 dBFS |
| 18.5 kHz  |     −63.4 dBFS |
| 19.0 kHz  |     −64.5 dBFS |
| 19.5 kHz  |     −72.0 dBFS |

Using 18.5 kHz as the reference carrier, the measured relative differences and corresponding compensation values were:

| Frequency | Relative Level | Equalization |
| --------- | -------------: | -----------: |
| 18.0 kHz  |        −3.8 dB |      +3.8 dB |
| 18.5 kHz  |         0.0 dB |      +0.0 dB |
| 19.0 kHz  |        −1.1 dB |      +1.1 dB |
| 19.5 kHz  |        −8.6 dB |      +8.6 dB |

Frequency-dependent equalization was incorporated to compensate for the unequal carrier response and improve detection consistency.

*Note: These are experimental calibration measurements from the tested hardware configuration, not universal speaker or microphone specifications.*

---

## 4. Communication Protocol & Error Control

The communication pipeline incorporates framing and error-control mechanisms to improve data recovery over an acoustic channel.

The protocol architecture includes:

- **Preamble and Synchronization:** Help the receiver identify an incoming transmission and establish symbol timing.
- **Frame Structure:** Organizes the transmitted information into identifiable data frames.
- **CRC32:** Provides an integrity check to detect corrupted data.
- **Forward Error Correction (FEC):** Introduces redundancy to support recovery from transmission errors.
- **Interleaving:** Rearranges encoded data to help distribute burst errors across the error-correction sequence.

The receiver performs the corresponding decoding and verification operations before accepting recovered data.

---

## 5. Audio Generation & Music Overlay

The transmitter accepts a source music file and a text payload. The text is converted into UTF-8 bytes, processed by the communication pipeline, and converted into an FSK waveform.

The generated signal is digitally mixed with the original music at a user-selected timestamp.

The encoder supports source-audio processing using formats such as WAV and FLAC, while the generated combined output is exported as a full-length WAV file.

The resulting waveform retains the original music outside the embedded transmission interval.

### Example

```text
Source Audio: Original Music Track

0 s          3 s                 7.8 s
|-------------|--------------------|-------------------|
 Original     Music + FSK         Original Music
 Music        Embedded Data       Continues
```

The final audio is generated at a 96 kHz sampling rate to preserve the high-frequency modulation waveform.

---

## 6. Hardware Implementation

The experimental setup uses consumer audio equipment connected through an acoustic transmission channel.

### Transmitting Hardware

| Component            | Function                           |
| -------------------- | ---------------------------------- |
| HP Omen 16 Laptop    | Data encoding and audio generation |
| Audiocular DAC Spark | Digital-to-analog audio conversion |
| Tribit XSound Go     | Acoustic signal transmission       |

### Receiving Hardware

| Component                            | Function                                 |
| ------------------------------------ | ---------------------------------------- |
| Maono PM421 USB Condenser Microphone | Acoustic signal acquisition              |
| Microphone Stand                     | Stable microphone positioning            |
| HP Omen 16 Laptop                    | Real-time signal processing and decoding |

### Hardware Specifications

**Processing Laptop**

- Intel Core i7-14650HX
- NVIDIA GeForce RTX 4060 8 GB
- 16 GB DDR5 RAM

**Audio Interface**

- Audiocular DAC Spark
- CX31993 DAC chipset

**Transmitting Speaker**

- Tribit XSound Go
- Wired AUX input

**Receiving Microphone**

- Maono PM421 USB condenser microphone

### Physical Signal Path

```text
HP Omen 16
     |
     v
Audiocular DAC Spark
     |
     v
Tribit XSound Go
     |
     v
   AIR
     |
     v
Maono PM421
     |
     v
HP Omen 16
```

The transmitter and receiver communicate through the acoustic environment rather than a direct digital connection.

---

## 7. Software Architecture

SonoCode is implemented in Python and operates on Windows.

The application is organized into modular components separating the transmitter, receiver, shared protocol logic, graphical interfaces, diagnostics, and automated tests.

### Principal Software Components

| Module         | Responsibility                                                                      |
| -------------- | ----------------------------------------------------------------------------------- |
| `transmitter/` | Data preparation, framing, CRC, FEC, interleaving, modulation, and audio generation |
| `receiver/`    | Microphone capture, filtering, synchronization, demodulation, and decoding          |
| `common/`      | Shared constants and communication protocol definitions                             |
| `gui/`         | Encoder and Decoder graphical interface components                                  |
| `diagnostics/` | Diagnostic and testing utilities                                                    |
| `tests/`       | Automated software and protocol tests                                               |

---

## Application Interface

SonoCode provides two dedicated graphical interfaces for controlling the transmission and reception processes.

### Encoder Interface

The Encoder GUI allows the user to select a source audio file, enter the text payload, configure FSK amplitude and music gain, specify the embedding timestamp, and initiate the encoding process.

![SonoCode Encoder Interface](docs/images/encoder_UI.jpeg)

### Decoder Interface

The Decoder GUI provides real-time microphone monitoring, audio acquisition status, receiver diagnostics, and a dedicated interface for displaying recovered text.

![SonoCode Decoder Interface](docs/images/decoder_UI.jpeg)

---

## Hardware Implementation

The experimental setup uses a loudspeaker for acoustic transmission and a USB condenser microphone for receiving the modulated audio signal.

### Complete Experimental Setup

The complete SonoCode hardware arrangement used during over-the-air acoustic transmission experiments.

![Complete SonoCode Hardware Setup](docs/images/Full_Stack.jpeg)

### Microphone Assembly

The receiving microphone is mounted using a dedicated stand and shock-mount arrangement to provide stable positioning during acoustic signal acquisition.

![SonoCode Microphone Assembly](docs/images/Hardware_UI.jpeg)

### Receiving Microphone

Close-up view of the Maono PM421 USB condenser microphone used to capture the transmitted high-frequency acoustic signal.

![Maono PM421 Receiving Microphone](docs/images/Mic.jpeg)

---

## Live Demonstration

A practical demonstration of SonoCode is publicly available on Instagram, showcasing the experimental hardware arrangement and operation of the acoustic data communication system.

<p align="center">

[![Watch SonoCode Demonstration](https://img.shields.io/badge/Instagram-Watch%20Project%20Demonstration-E4405F?style=for-the-badge&logo=instagram&logoColor=white)](https://www.instagram.com/reel/DdvmZgegLji/?bqrl=bGU3dDV6anh1MnVw)

</p>

**Demonstration:** [SonoCode — Over-the-Air Audio Encoder and Decoder](https://www.instagram.com/reel/DdvmZgegLji/?bqrl=bGU3dDV6anh1MnVw)

The demonstration provides a visual overview of the Encoder and Decoder interfaces, physical audio hardware, and experimental acoustic transmission process.

---

## 8. Experimental Testing & Debugging

SonoCode was developed through iterative testing, frequency measurements, acoustic experiments, and software debugging.

Initial carrier configurations produced inconsistent reception, particularly at higher frequencies. Experimental frequency-response measurements were used to select the final 18.0–19.5 kHz carrier band.

Further testing identified unequal carrier strengths, requiring frequency-dependent equalization. Audio gain, microphone sensitivity, sample-rate configuration, synchronization, and demodulation parameters were also investigated.

The final carrier configuration achieved successful acoustic decoding in multiple recorded test runs.

In the successful R2 and R3 tests, the receiver recovered:

| Metric            | Result |
| ----------------- | -----: |
| Correct Symbols   |  12/12 |
| Correct Bits      |  24/24 |
| Symbol Accuracy   |   100% |
| Bit Accuracy      |   100% |
| Ambiguous Symbols |      0 |

These results demonstrate successful recovery of the tested sequence under those specific experimental conditions; they do not represent guaranteed performance under every acoustic environment.

---

## 9. Repository Structure

```text
SonoCode/
│
├── Logo/
│   └── logo.png
│
├── common/
│   ├── __init__.py
│   ├── constants.py
│   └── protocol.py
│
├── diagnostics/
│
├── gui/
│   ├── __init__.py
│   ├── common.py
│   ├── decoder_window.py
│   ├── encoder_window.py
│   └── radar.py
│
├── receiver/
│   ├── __init__.py
│   ├── capture.py
│   ├── deinterleaver.py
│   ├── fec_decoder.py
│   ├── filters.py
│   ├── fsk_demodulator.py
│   ├── receiver.py
│   └── synchronizer.py
│
├── tests/
│
├── transmitter/
│   ├── __init__.py
│   ├── crc.py
│   ├── fec.py
│   ├── framing.py
│   ├── fsk_modulator.py
│   ├── interleaver.py
│   ├── fsk_transmitter.py
│   └── transmitter.py
│
├── conftest.py
├── decoder_ui.py
├── encoder_ui.py
├── requirements.txt
└── .gitignore
```

---

## 10. Installation & Execution

### Requirements

- Windows 10 or later operating system
- Python installation (3.11 or later)
- Compatible audio playback device with High frequency range >20kHz
- USB condenser microphone supporting the configured capture format
- Git
- Audio DAC with 3.5mm Output&#x20;

### Clone the Repository

```bash
git clone https://github.com/DManna-GHUB/SonoCode.git
cd SonoCode
```

### Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\activate
```

### Install Dependencies

```powershell
pip install -r requirements.txt
```

### Launch the Encoder

```powershell
python encoder_ui.py
```

### Launch the Decoder

```powershell
python decoder_ui.py
```

The Encoder is used to generate the music-embedded transmission file. The Decoder is used to monitor the microphone input and recover incoming data.

---

## 11. Limitations & Future Development

SonoCode is an experimental acoustic communication prototype. Its performance depends on the frequency response of the playback and recording hardware, acoustic distance, microphone gain, speaker output level, and surrounding noise.

The selected high-frequency carriers are near the upper limit of typical human hearing; they should not be described as universally inaudible or ultrasonic.

Potential future improvements include:

- Increasing effective payload throughput.
- Improving synchronization and detection under noisy conditions.
- Expanding acoustic range and operating reliability.
- Evaluating additional speaker and microphone combinations.
- Developing more robust automatic gain and calibration procedures.
- Extending the user interface and payload handling.
- Exploring transmission of arbitrary binary files and other data files.

---

## 12. Project Information

| Attribute          | Details                                                         |
| ------------------ | --------------------------------------------------------------- |
| Project            | SonoCode                                                        |
| Version            | 1.0.0                                                           |
| Category           | Acoustic Data Communication                                     |
| Modulation         | 4-FSK                                                           |
| Implementation     | Python                                                          |
| Platform           | Windows                                                         |
| Development Status | Experimental Prototype                                          |
| Repository         | [DManna-GHUB/SonoCode](https://github.com/DManna-GHUB/SonoCode) |

---

<p align="center">

**SonoCode — Turning ordinary music into an acoustic data channel.**

Developed as an independent engineering project exploring acoustic communication, digital modulation, and real-time audio signal processing.

</p>
