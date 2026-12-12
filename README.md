# KIMS Sensor Suite

Software for the KIMS firefighter sensor system. Combines RGB, thermal, and radar data to provide real-time scene monitoring and sensor fusion.

## Features

- **RGB imaging:** Arducam IMX519 camera with autofocus.
- **Thermal imaging:** FLIR Lepton 3.5 capture.
- **Radar:** IWRL6432 radar data acquisition and processing.
- **Sensor fusion:** Time-synchronized camera frames, image alignment, and fusion.
- **Live display:** Local display and browser-based video streaming.
- **Recording and replay:** Record sensor data and replay captures on a desktop without camera hardware.

## Build

Requires a C++20 compiler, OpenCV 4, and `pkg-config`.

For live hardware capture, also requires:
- Raspberry Pi `libcamera` development libraries.
- The [FLIR Lepton library](https://github.com/FLIR/Lepton).

## Repository Structure

- `IMX519.*`, `FLIRLepton35.*` — Camera interfaces.
- `radar.*` — Radar acquisition and processing.
- `cameras.cpp`, `capture_clock.*` — Camera synchronization.
- `fusion.cpp`, `thermal.cpp` — Image processing and sensor fusion.
- `record.cpp`, `replay.cpp` — Recording and replay.
- `display.cpp`, `stream.cpp` — Display and streaming.
- `config/` — Sensor and camera calibration files.
