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

The face display now uses multi-angle detection: frontal Haar, the OpenCV
profile-face cascade, and profile detection on a horizontally flipped frame for
the opposite side. Overlapping results are deduplicated, then a lightweight IoU
face tracker assigns stable IDs, smooths bounding boxes, and holds tracks for
four missed frames. This keeps tracking more continuous while turning your
head sideways.

The ESP32 performs capture and MJPEG transport only. Face detection, cup
tracking, custom pen/ROI tracking, and smoking cues run on the PC.

Smoking mode
------------
Select `smoking` in the mode control or run:

    python/.venv/bin/python python/detection_pipeline.py \
        http://<assigned-ip>/stream --mode smoking

The PC tracks faces with stable IDs and searches a clipped context region around
the mouth, hand-to-mouth area, and upper torso. A custom fine-tuned YOLO model
can be supplied without changing ESP32 firmware:

    ... --mode smoking --smoking-model models/smoking.pt

The custom model should use labels such as `cigarette`, `smoke`, or
`smoking_cue`.
`.pt` and `.onnx` files are accepted by Ultralytics. Place downloaded weights
in the gitignored project directory:

    /home/joydip/Electronics/Peekaboo/models/

For example:

    /home/joydip/Electronics/Peekaboo/models/best.onnx
    /home/joydip/Electronics/Peekaboo/models/smoking.pt

Start smoking mode with one of those files:

    python/.venv/bin/python python/detection_pipeline.py \
        http://<assigned-ip>/stream --mode smoking \
        --smoking-model models/best.onnx

the component prints `smoking_model_loaded=... classes=...` so the class map is
visible before inference. Results are structured as `SmokingDetection` records
with label, bounding box, confidence, score, face ID, and optional model track
ID.

If the configured file is absent, the component emits a clear runtime warning
and uses an OpenCV temporal motion/low-detail plume heuristic. This fallback is
only a visual cue and is not a definitive smoking classifier; it cannot
reliably identify a cigarette in a static frame. Existing cup and custom
pen/ROI modes remain unchanged.

Smoking state debounce
----------------------
Smoking evidence is aggregated independently for each tracked face. The
stateful controller requires 5 evidence frames before raising `smoking_flag`.
It holds the flag through brief gaps and clears it after 20 consecutive
no-evidence frames. These conservative defaults reduce triggers from ordinary
hand/object movement. Changes are logged once as
`smoking_flag_change face_id=... smoking_flag=...`; the latest aggregate result
is available as `DetectionPipeline.last_smoking_result.smoking_flag`, with
per-face counters in `.states`.

Reference implementations and model sources
--------------------------------------------
The integration follows the reference pattern of loading a custom Ultralytics
model and applying it to live OpenCV frames. The reference project expects a
local `best.onnx` file; model sources include YOLOv11 cigarette weights in
PyTorch and ONNX formats. See:

- https://github.com/alihassanml/Smoking-detection-yolo11
- https://huggingface.co/Enos-123/smoking-detection
- https://www.camthink.ai/developer-center/models/smoking-detection-yolov11/

Controls
--------
The `Peekaboo controls` window provides:

- Mode: face, cup, both, or smoking
- Confidence: live YOLO and smoking-model threshold; the default is 0.50
- Overlays: show/hide boxes, labels, and crosshairs
- Save snapshot: saves the next annotated frame
- Smoking enabled / paused toggles
- Smoking hits and cooldown trackbars for debounce sensitivity
- Reset smoking flag and Snapshot on Quit toggles
- Torch: sends `/torch?level=0..100` to the ESP32 flash LED on GPIO4

When the debounced smoking flag becomes true, the live frame receives a
prominent red `QUIT SMOKING` banner. With Snapshot on Quit enabled, one JPEG is
saved on each false-to-true transition. Manual snapshots remain available.

Preview keys:

- `s`: enable/disable smoking detection
- `p`: pause/resume smoking evaluation
- `z`: reset the smoking flag/debounce state
- `[` / `]`: decrease/increase required smoking hits
- `r`: drag-select a custom target such as a pen, then press Enter
- `x`: clear the CSRT ROI tracker
- `q` or Escape: quit

Snapshots are written under `snapshots/` by default, at:

`/home/joydip/Electronics/Peekaboo/snapshots/`

The console prints the absolute path as `snapshot_saved=...`. Use
`--snapshot-dir /absolute/path` to choose another location.

Threshold tuning
----------------
The conservative defaults are:

- Model confidence: `0.55`
- Required evidence hits: `5`
- Clear cooldown: `20` no-evidence frames
- OpenCV fallback motion threshold: `0.06`

For fewer false triggers, raise the Confidence trackbar, raise Smoking hits,
or raise the fallback motion threshold in `SmokingDetector(...,
motion_threshold=0.06)`. For more sensitivity, lower them one at a time. Keep
at least 5 hits and 20 cooldown frames for ordinary hand/object movement unless
you have validated a custom model on your camera view. The control-panel
trackbars change confidence, hits, and cooldown while the stream is running.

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
  the control path. The firmware now services `/torch` while `/stream` remains
  connected. GPIO4 is the verified AI-Thinker flash-LED pin.
- Upload failure: check that `/dev/ttyUSB0` exists, close serial monitors, and
  use the FT232R adapter's boot/reset wiring or hold GPIO0 low during upload.
