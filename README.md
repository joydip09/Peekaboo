Peekaboo ESP32-CAM + PC tracker
================================

Hardware
--------
- Board: AI Thinker ESP32-CAM, verified OV2640, approximately 4 MB PSRAM
- PlatformIO environment: `[env:esp32cam]`
- USB-UART: FTDI FT232R on `/dev/ttyUSB0`
- Framework: Arduino

Setup and configuration
-----------------------
1. Edit local Wi-Fi credentials in `include/secrets.h`. This file is gitignored.
2. Create/install the PC environment:

       python3 -m venv python/.venv
       python/.venv/bin/pip install -r python/requirements.txt

3. The PC packages use CPU-only PyTorch, OpenCV contrib for CSRT, and
   Ultralytics YOLO Nano. The first cup run downloads `yolo11n.pt`.

Flash the ESP32-CAM
-------------------
From the project directory:

    pio run -e esp32cam
    pio run -e esp32cam -t upload

The port is fixed in `platformio.ini` as `/dev/ttyUSB0`. Monitor at 115200:

    pio device monitor -p /dev/ttyUSB0 -b 115200

The serial log prints the assigned IP and stream URL. GPIO0 did not need to be
held manually with the verified FT232R adapter.

Run the PC pipeline
-------------------

    python/.venv/bin/python python/detection_pipeline.py \
        http://<assigned-ip>/stream

The ESP32 performs capture and MJPEG transport only. Face detection, cup
tracking, and custom pen/ROI tracking run on the PC.

Controls
--------
The `Peekaboo controls` window provides:

- Mode: face, cup, or both
- Confidence: live YOLO cup threshold; the default is 0.50
- Overlays: show/hide boxes, labels, and crosshairs
- Save snapshot: saves the next annotated frame under `snapshots/`
- Torch: sends `/torch?level=0..100` to the ESP32 flash LED on GPIO4

Preview keys:

- `r`: drag-select a custom target such as a pen, then press Enter
- `x`: clear the CSRT ROI tracker
- `q` or Escape: quit

ROI status is `DETECTED`, `TRACKED`, or `LOST`, with centroid and frame-center
offset printed to the console. Cup detections use persistent YOLO tracker IDs.

Performance audit
-----------------
Measured against the live board at 640x480, current firmware settings
`FRAMESIZE_VGA`, `jpeg_quality=10`, two PSRAM frame buffers, and
`CAMERA_GRAB_LATEST`:

- 125 decoded frames in 8.03 s: 15.57 FPS
- Average JPEG: 17,032 bytes; range 16,115-17,560 bytes
- Network rate: approximately 2.14 Mbit/s
- Stream decode alone: approximately 8.5% of one CPU core
- OpenCV Haar face detection: approximately 9.55 FPS on this PC
- YOLO Nano cup tracking: approximately 21.97 FPS on this PC
- Face + cup tracking sequentially: approximately 6.77 FPS

There is no explicit PC frame queue. `MjpegStream` reads and decodes in the
same loop as detection, while the ESP32 has two camera buffers and a blocking
single-client TCP stream. At combined detection throughput below the camera
rate, TCP buffering can make the displayed image stale even without a Python
queue. For lowest latency, use a producer thread with a queue of size one and
drop old frames before detection.

Recommended OV2640 settings
---------------------------
JPEG quality uses the usual ESP32 convention: lower number means better
quality and larger frames.

- Smooth face/cup tracking: `FRAMESIZE_QVGA` (320x240), `jpeg_quality=12..15`,
  `fb_count=2`, PSRAM buffers. This reduces bandwidth and detector CPU load.
- General-purpose balance: `FRAMESIZE_VGA` (640x480), `jpeg_quality=12..15`.
  Use this when the face or cup is small in the image.
- Pen/custom ROI: start with VGA for spatial detail. If motion latency matters
  more than detail, use QVGA and select a sufficiently large ROI.
- Current `VGA/quality=10` is clear but bandwidth-heavy. It measured well on
  this network but leaves the PC detector slower than the incoming stream.

Common fixes
------------

- No stream: verify the serial `Stream URL`, use `/stream` rather than `/`,
  and ensure the PC and ESP32 are on the same 2.4 GHz network.
- Stale video: lower to QVGA, raise JPEG quality number, reduce detector work,
  or implement the size-one latest-frame queue described above.
- False faces: keep the face mode selected, use the default stricter cascade
  settings, improve lighting, and avoid very low cup confidence values.
- False cups: increase the Confidence slider above 0.50 or switch to face mode.
  COCO YOLO does not contain a pen class; use `r` for pens.
- CSRT unavailable: install from `python/requirements.txt`; it requires
  `opencv-contrib-python`, not only `opencv-python`.
- Torch does not illuminate: test
  `http://<assigned-ip>/torch?level=100`; a successful JSON response confirms
  the control path. GPIO4 is the verified AI-Thinker flash-LED pin.
- Upload failure: check that `/dev/ttyUSB0` exists, close serial monitors, and
  use the FT232R adapter's boot/reset wiring or hold GPIO0 low during upload.
