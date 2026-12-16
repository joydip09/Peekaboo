Peekaboo ESP32-CAM smoking-detection system
============================================

Peekaboo is a local, real-time smoking-detection system. The AI Thinker
ESP32-CAM captures OV2640 JPEG frames and transports them over HTTP; the PC
runs all face detection, face tracking, cigarette/smoke cue detection, smoking
state logic, rendering, and snapshot handling. The ESP32 firmware is not an AI
inference device.

This README is the setup and operator guide. For the complete technical
context, read these documents in order:

1. `docs/ARCHITECTURE.md` — boundaries, data flow, modules, failure handling.
2. `docs/OPERATIONS.md` — installation, flashing, running, controls, and tuning.
3. `docs/VALIDATION.md` — physical tests, labels, metrics, and benchmark rules.
4. `TODO.md` — roadmap status and work that remains unverified.

Hardware
--------
- Board: AI Thinker ESP32-CAM, verified OV2640, approximately 4 MB PSRAM
- PlatformIO environment: `[env:esp32cam]`
- USB-UART: FTDI FT232R on `/dev/ttyUSB0` in the verified setup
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

Phase 2 face backends
---------------------
Haar remains the default for compatibility. YuNet is available through the
OpenCV Zoo model at:

    models/face_detection_yunet_2023mar.onnx

Run the pipeline with YuNet for comparison:

    python/.venv/bin/python python/detection_pipeline.py \
        http://<assigned-ip>/stream --mode face \
        --face-backend yunet \
        --yunet-model models/face_detection_yunet_2023mar.onnx

Both backends use the same Kalman-assisted face tracker and association layer.
The live 30-frame comparison on the current OV2640 stream was:

- Haar: 10.81 detector FPS, 92.54 ms mean detection time, 4 detections
- YuNet: 83.68 detector FPS, 11.95 ms mean detection time, 7 detections

These are speed/count observations from one unlabeled scene, not an accuracy
claim. Profile/frontal recall, false positives, and ID-switch rates still need
labelled footage.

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

Smoking evidence is kept in separate channels: custom-model object evidence,
OpenCV motion evidence, and a contextual behavior score for repeated object
evidence at the mouth region. The controller uses weighted, time-decaying
evidence accumulation and clears on a time cooldown as well as frame gaps.
The current `models/best.onnx` reports one class, `Smooking`; it can provide a
smoking cue, but cannot by itself prove that cigarette and smoke are separate
classes.

Phase 3 pipeline configuration and performance
-----------------------------------------------
The PC pipeline now loads `config.yaml` from the project directory. It contains
the stream URL, model paths, confidence values, stream timeouts, and detector
intervals. Command-line options override the corresponding YAML values:

    python/.venv/bin/python python/detection_pipeline.py \
        --config config.yaml --mode smoking

Face, cup, and custom-model smoking inference intervals default to `1`, which
preserves the previous every-frame behavior. For a faster but less frequently
updated detector, set an interval such as:

    intervals:
      face: 2
      cup: 2
      smoking: 2

Face tracking continues on skipped face-detection frames, and the smoking
controller continues to accumulate/decay state. Use interval values greater
than one only after checking small-cigarette and fast-motion behavior in the
intended scene.

Rendering is isolated in `python/rendering.py`; YAML loading is isolated in
`python/config.py`. The detector/tracker/smoking APIs remain in their existing
modules, so the ESP32 firmware and existing preview controls are unchanged.

Verified Phase 3 measurements on the live stream with YuNet, 30 processed
frames, CPU PyTorch:

- interval 1: 28.05 pipeline FPS, 1.069 s total
- interval 3: 125.63 pipeline FPS, 0.239 s total

The interval-3 result is a detector-load experiment, not an accuracy result;
the tracker is carrying predictions between detector calls. A direct
`models/best.onnx` ONNX Runtime benchmark measured 27.26 ms/inference on CPU.
The RTX 4050 is present, but the installed PyTorch is `2.15.0+cpu`. The
optional `onnxruntime-gpu` package exposed CUDA but could not initialize it
because `libcublasLt.so.13`/CUDA 13 runtime libraries were absent, so no valid
CUDA timing or GPU-vs-CPU accuracy comparison is claimed. The model remained on
CPU during that test.

For labelled evaluation, `python/evaluation.py` provides frame-aligned
precision, recall, true/false-positive counts, false negatives, and false
positives per frame. It requires annotated boxes; no accuracy is inferred from
unlabeled live video.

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

Baseline before Phase 1 used synchronous acquisition and processing:

- 60 frames in 6.513 s: 9.21 wall FPS
- Face processing throughput: 17.04 FPS
- No queue drops were measurable because acquisition stopped during processing

Phase 1 now uses a background reader and size-one latest-frame buffer:

- 60 processed frames in 5.727 s: 10.48 processing-loop FPS
- Camera decoded 94 frames: 16.41 capture FPS
- Face processing throughput: 18.21 FPS
- Mean processed-frame age: 0.48 ms; maximum: 22.65 ms
- 34 frames were intentionally dropped as stale while keeping the newest frame
- Invalid JPEG frames: 0; reconnects: 0

`MjpegStream.start()` owns acquisition, `read_latest()` skips stale frames, and
`stop()` joins the reader. `StreamStats` exposes decoded frames, invalid frames,
reconnects, received bytes, and intentionally dropped frames. The preview and
control-panel pipeline display/report capture FPS, processing FPS, frame age,
processing time, and drop/reconnect counters.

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
- Stale video: the PC now drops stale frames with the latest-frame buffer;
  lower to QVGA or raise JPEG quality number if processing still cannot keep up.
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
