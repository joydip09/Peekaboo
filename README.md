Peekaboo ESP32-CAM firmware
============================

Current target
--------------
- Board: AI Thinker ESP32-CAM (`esp32cam`)
- MCU: ESP32-D0WD-V3, dual-core, 240 MHz
- Flash: 4 MB
- PSRAM: approximately 4 MB
- Camera: OV2640, sensor PID 0x0026
- USB-UART: FTDI FT232R at `/dev/ttyUSB0`
- Framework: Arduino

Implemented
-----------
- PlatformIO environment changed from the mismatched ESP32-S3 target to `[env:esp32cam]`.
- Temporary hardware probe replaced with the streaming firmware in `src/main.cpp`.
- AI-Thinker camera pinout configured for the verified OV2640.
- JPEG capture uses PSRAM frame buffers when PSRAM is available.
- Firmware serves an MJPEG stream at `/stream` and a simple viewer at `/`.
- ESP32 performs camera capture and transport only; no image processing or object detection is included.
- Wi-Fi credentials are kept in the ignored local file `include/secrets.h`.
- If station mode cannot connect, the firmware starts an access point and prints its IP and stream URL.

Verified work
-------------
- `pio run -e esp32cam`: successful.
- `pio run -e esp32cam -t upload`: successful to `/dev/ttyUSB0`.
- Fresh serial output at 115200 confirmed camera initialization, OV2640 PID 0x0026, PSRAM, access-point startup, and the stream URL.

Before station-mode use
-----------------------
1. Edit `include/secrets.h` with the 2.4 GHz Wi-Fi SSID and password.
2. Run `pio run -e esp32cam -t upload`.
3. Open the printed `http://<assigned-ip>/stream` URL.

Python MJPEG client
-------------------
The host-side OpenCV client is `python/peekaboo_stream.py`. A project-local
virtual environment is in `python/.venv/` and is gitignored. Install its
requirements with:

    python3 -m venv python/.venv
    python/.venv/bin/pip install -r python/requirements.txt

Run the preview with:

    python/.venv/bin/python python/peekaboo_stream.py http://<assigned-ip>/stream

The client reconnects after dropped connections, discards corrupted JPEGs,
bounds its input buffer, reports measured FPS, and exits on `q` or Escape.
Use `MjpegStream.iter_frames()` for frame metadata or `MjpegStream.frames()`
when a detector or tracker should consume decoded BGR frames without opening a
preview window.

PC detection pipeline
---------------------
`python/detection_pipeline.py` adds modular PC-side detection. The ESP32-CAM
still performs capture and transport only. Face detection uses the OpenCV
frontal-face cascade. Cup detection uses the open-source Ultralytics YOLO Nano
model (`yolo11n.pt`, COCO cup class). The first cup-mode run downloads the
small model weights if they are not already present.

Run the combined face/cup preview with:

    python/.venv/bin/python python/detection_pipeline.py http://<assigned-ip>/stream

The separate `Peekaboo controls` window provides runtime controls:

- `Mode 0=face 1=cup 2=both`: target selection/mode
- `Confidence %`: live cup detector confidence threshold
- `Overlays 0/1`: show or hide boxes, labels, and crosshairs
- `Save snapshot`: save the next annotated frame under `snapshots/`
- `Torch %`: reserved control slider; transport is disabled until a controller callback is wired

Keyboard controls:

- `r`: select a custom ROI
- `x`: clear the ROI tracker
- `q` or Escape: exit

Each detection draws a box, label, confidence, center crosshair, and center
coordinates. Cup detections use persistent Ultralytics `track()` IDs. The
console reports target offsets `(dx, dy)` relative to the frame center.

Custom ROI tracking
-------------------
Press `r` in the preview, then drag a box around a pen or any custom target and
press Enter. The ROI is tracked with OpenCV CSRT, independent of the detector
classes. Its centroid is reported frame-to-frame with these statuses:

- `DETECTED`: ROI was just selected
- `TRACKED`: CSRT updated the ROI successfully
- `LOST`: CSRT failed to update it; press `r` to select again

Press `x` to clear the ROI. The window also supports `f` (face), `c` (cup), `b`
(both), and `q`/Escape (quit). `DetectionPipeline.track(frame, mode)` is
independent of the OpenCV window and can feed a tracker or other vision
consumer directly.

The local `include/secrets.h` file must never be committed.
