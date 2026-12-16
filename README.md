Peekaboo ESP32-CAM smoking-detection system
============================================

Peekaboo is a local, real-time smoking-detection system. The AI Thinker
ESP32-CAM captures OV2640 JPEG frames and transports them over HTTP; the PC
runs all face detection, face tracking, cigarette/smoke cue detection, smoking
state logic, rendering, and snapshot handling. The ESP32 firmware is not an AI
inference device.

> **Current modes:** `face` and `smoking`. Cup detection/tracking and the
> `cup`/`both` modes have been discontinued. Retained historical details below
> are marked and are not current setup or runtime instructions.

## Index

- [Quick setup](#quick-setup)
- [Optional Python profiles](#optional-python-profiles)
- [Hardware](#hardware)
- [Flash the ESP32-CAM](#flash-the-esp32-cam)
- [Run the PC pipeline](#run-the-pc-pipeline)
- [Face backends](#phase-2-face-backends)
- [Smoking mode](#smoking-mode)
- [Pipeline configuration](#phase-3-pipeline-configuration-and-performance)
- [Browser control panel](#local-graphical-control-panel)
- [CPU benchmark](#controlled-cpu-benchmark)
- [CUDA installation and benchmark](#cuda-installation-and-benchmark)
- [Direct command-line controls](#direct-command-line-controls)
- [Threshold tuning](#threshold-tuning)
- [Performance audit](#performance-audit)
- [Recommended camera settings](#recommended-ov2640-settings)
- [Troubleshooting](#common-fixes)
- [Architecture](docs/ARCHITECTURE.md) · [Operations](docs/OPERATIONS.md) ·
  [Validation](docs/VALIDATION.md) · [TODO](TODO.md)

Hardware
--------
- Board: AI Thinker ESP32-CAM, verified OV2640, approximately 4 MB PSRAM
- PlatformIO environment: `[env:esp32cam]`
- USB-UART: FTDI FT232R on `/dev/ttyUSB0` in the verified setup
- Framework: Arduino

Quick setup
-----------
Follow these steps for a clean Linux/macOS setup. The detector dependencies
stay isolated in the project virtual environment `python/.venv`; do not install
them into system Python. The model weights and Wi-Fi header are local files and
are intentionally excluded from Git.

1. Clone the project and enter its directory:

       git clone https://github.com/joydip09/Peekaboo.git
       cd Peekaboo

   If you already have a checkout, just `cd` to its root. Create the local
   asset directories (safe to repeat):

       mkdir -p include models

2. Create your local firmware credentials header:

       nano include/secrets.h

   Add this template, replacing every placeholder with your own credentials:

       #pragma once
       #define WIFI_SSID "your-2.4GHz-network"
       #define WIFI_PASSWORD "replace-with-your-wifi-password"
       #define WIFI_AP_PASSWORD "replace-with-an-8-character-or-longer-password"

   `WIFI_SSID` and `WIFI_PASSWORD` are for the 2.4 GHz Wi-Fi network. The
   firmware uses `WIFI_AP_PASSWORD` if it cannot join that network. Keep the
   real values only in this ignored file; never paste credentials into Git,
   issues, or documentation.

3. Create and populate the isolated Python environment:

       python3 --version
       python3 -m venv python/.venv
       python/.venv/bin/python -m pip install --upgrade pip
       python/.venv/bin/python -m pip install -r python/requirements.txt

   Python 3.12 is the verified version. These are the standard CPU packages;
   the optional NVIDIA/CUDA profile is described in
   [CUDA installation and benchmark](#cuda-installation-and-benchmark).

4. Download the models into the `models/` directory. The configured YuNet face
   backend and smoking model expect these exact filenames:

       curl --fail --location \
         --output models/face_detection_yunet_2023mar.onnx \
         "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx?download=true"
       curl --fail --location \
         --output models/best.onnx \
         "https://raw.githubusercontent.com/alihassanml/Smoking-detection-yolo11/main/best.onnx"

   These are third-party model files, not project source. Check their licenses
   and validate the smoking model for your camera and environment. The
   `models/` directory is gitignored. If you use different filenames, update
   `models.yunet_model` or `models.smoking_model` in `config.yaml`; use
   `face_backend: haar` if you do not want YuNet.

5. Install PlatformIO Core or the VS Code PlatformIO extension if you need to
   build and flash the camera. From the project root:

       pio run -e esp32cam
       pio run -e esp32cam -t upload
       pio device monitor -p /dev/ttyUSB0 -b 115200

   The serial output gives the camera IP and stream URL. If your serial port
   differs, update `upload_port` in `platformio.ini`.

6. Launch the browser control panel using the isolated interpreter:

       python/.venv/bin/python python/control_panel.py

   In the page, enter `http://<camera-ip>/stream`, save the configuration, and
   choose **Save and start**. The first run may take a little time while the
   model initializes. For a face-only test, select `face`; smoking mode uses
   the configured smoking model.

> **Discontinued setup note:** Earlier releases downloaded `yolo11n.pt` for
> cup detection. The cup detector and its model are no longer part of the
> current runtime.

Optional Python profiles
------------------------
Keep these optional packages in `python/.venv` too.

For development tests and linting:

    python/.venv/bin/python -m pip install -r python/requirements-test.txt
    env PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
      python/.venv/bin/python -m pytest -q python/tests
    python/.venv/bin/ruff check python

Run a synthetic CPU stress pass with:

    python/.venv/bin/python python/stress_test.py --frames 20000

For the verified Linux RTX 4050/CUDA 13.2 profile, install these after the
standard CPU packages. This replaces the CPU inference wheels only inside the
virtual environment; do not install CUDA packages system-wide:

    python/.venv/bin/python -m pip uninstall -y onnxruntime onnxruntime-gpu
    python/.venv/bin/python -m pip install -r python/requirements-cuda.txt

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

The ESP32 performs capture and MJPEG transport only. Face detection, custom
pen/ROI tracking, and smoking cues run on the PC.

> **Discontinued historical note:** Earlier versions also ran cup tracking on
> the PC. Cup detection/tracking has since been removed.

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
reliably identify a cigarette in a static frame. The custom pen/ROI workflow
remains available.

> **Discontinued historical note:** The previous guide stated that existing
> cup and custom pen/ROI modes remained unchanged. Cup detection and its mode
> were subsequently discontinued; the custom pen/ROI workflow remains.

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
intervals, and snapshot directory. Command-line options override the
corresponding YAML values:

    python/.venv/bin/python python/detection_pipeline.py \
        --config config.yaml --mode smoking

Face and custom-model smoking inference intervals default to `1`, which
preserves the previous every-frame behavior. For a faster but less frequently
updated detector, set an interval such as:

    intervals:
      face: 2
      smoking: 2

> **Discontinued historical configuration:** Older versions also accepted a
> cup interval, as in this former example. It is not accepted by the current
> configuration.
>
>     intervals:
>       face: 2
>       cup: 2
>       smoking: 2

Face tracking continues on skipped face-detection frames, and the smoking
controller continues to decay state on every processed frame. Cached smoking
detections stay visible between model calls, but are not counted as new
evidence; hit and missed-frame counts advance only when inference runs. This
avoids multiplying one prediction into several smoking hits. Use interval
values greater than one only after checking small-cigarette and fast-motion
behavior in the intended scene.

### Local graphical control panel

Start the browser-based local launcher from the project root:

```text
python/.venv/bin/python python/control_panel.py
```

It opens `http://127.0.0.1:8765/`, where you can edit and validate camera,
model, confidence, interval, timeout, and snapshot settings, then start or stop
the existing pipeline. Live mode/confidence, overlays, smoking controls,
snapshot capture, and camera torch can also be changed there. The annotated
preview, ROI selection, and target cycling are integrated into the same page;
the browser-launched pipeline does not open OpenCV windows. The page also shows
recent pipeline output, snapshots, and smoking-event history. It binds only to
localhost; ESP32 firmware setup and flashing remain separate.
Use **Apply live controls** to send the current selections to the running
pipeline.

`detection_pipeline.py` now orchestrates the PC runtime. Shared records and
box geometry live in `python/detection_types.py`, face/object inference in
`python/detectors.py`, face/ROI tracking in `python/tracking.py`, smoking
evidence in `python/smoking_detector.py`, rendering in
`python/rendering.py`, and YAML loading in `python/config.py`. The existing
pipeline imports remain available for compatibility; the ESP32 firmware and
native OpenCV preview remain available for direct command-line pipeline runs.

### Controlled CPU benchmark

Before/after measurements used the same 640x480 snapshot repeated for 30
frames, a fixed face box, 5 warm-up frames, the CPU ONNX Runtime backend, and
`models/best.onnx`. They measure pipeline throughput, not camera/network
latency or detection accuracy. CPU utilization is process CPU time as a
percentage of one logical core; peak RSS is resident memory.

| Smoking interval | Before: mean / p95 latency, FPS | After: mean / p95 latency, FPS | CPU utilization (before / after) | Peak RSS (before / after) |
|---|---:|---:|---:|---:|
| 1 | 35.27 / 41.43 ms, 28.36 FPS | 37.11 / 45.62 ms, 26.95 FPS | 829% / 833% | 443.6 / 442.7 MiB |
| 3 | 12.31 / 39.30 ms, 81.22 FPS | 12.09 / 38.81 ms, 82.71 FPS | 831% / 832% | 449.0 / 448.8 MiB |

These short runs show no material CPU speedup from the module split or result
handling changes; the small differences are within run-to-run variation.
Interval 3 runs the model on one in every three processed frames, improving
throughput while making cue updates less frequent. This is a throughput
trade-off, not evidence of unchanged detection accuracy. A separate direct
ONNX CPU measurement after the changes was 33.49 ms mean / 36.89 ms p95 on a
384x288 crop; it is not directly comparable to the prior 27.26 ms measurement
because the benchmark setup differed.

### CUDA installation and benchmark

The optional `python/requirements-cuda.txt` profile was installed in
`python/.venv` and verified on Python 3.12.3, NVIDIA driver 595.112.07
(CUDA 13.2), and an RTX 4050 Laptop GPU. It installs PyTorch
`2.15.0+cu132`, ONNX Runtime GPU `1.32.0`, and the matching CUDA/cuDNN
user-space libraries. The CPU-only `requirements.txt` remains unchanged.

Five warm-ups and 30 timed inferences used the same local snapshot. CPU load is
process CPU time as a percentage of one logical core. GPU utilization and
memory are sampled through NVML; short inference bursts make utilization
samples coarse. Results are inference-throughput tests, not accuracy tests.

| Backend/workload | CPU: mean / p95, FPS, CPU load | CUDA: mean / p95, FPS, CPU load | CUDA GPU utilization / peak memory |
|---|---:|---:|---:|
| ONNX `best.onnx`, preprocessed 640x640 tensor | 26.44 / 27.60 ms, 37.81 FPS, 799% | 4.16 / 4.59 ms, 240.44 FPS, 102% | 12.2% mean (19% max) / 622.5 MiB |
| **Discontinued cup workload:** PyTorch `yolo11n.pt`, 640x480 `predict()` | 41.32 / 42.72 ms, 24.20 FPS, 799% | 4.92 / 5.47 ms, 203.20 FPS, 100% | 0.7% mean (2% max) / 588.5 MiB |

These are not accuracy comparisons, and the two workload rows are not directly
comparable because the ONNX row times the preprocessed model input while the
PyTorch row includes the Ultralytics prediction path. Both GPU sessions were
confirmed active: PyTorch reported CUDA 13.2 and ONNX Runtime selected
`CUDAExecutionProvider`; an ONNX inference completed successfully. No
labelled-data accuracy or live-camera latency claim is made. At the time of
this historical benchmark, the default cup detector resolved to `cuda:0`, and
the smoking ONNX path reported `CUDAExecutionProvider`. Cup inference is no
longer part of the application.

#### Phase 5 recorded-frame validation

A final sustained comparison used one local 640x480 JPEG, the smoking
`best.onnx` model, confidence 0.55, 10 warm-ups, and a five-second timed loop
per backend through the same Ultralytics `predict()` path. The ONNX session
reported `CPUExecutionProvider` for CPU and
`CUDAExecutionProvider` (with CPU fallback available) for CUDA.

| Backend | Mean / p95 latency | Throughput | Process CPU load | GPU utilization |
|---|---:|---:|---:|---:|
| CPU | 36.95 / 50.10 ms | 27.06 FPS | 826.1% | 0% sampled |
| CUDA | 4.19 / 4.90 ms | 238.37 FPS | 102.5% | 55.1% mean, 63% max |

CPU load is process CPU time as a percentage of one logical core. NVML sampled
device-wide memory at 100 ms: the CUDA run peaked at 640.5 MiB from a 382.6 MiB
pre-run baseline (about 257.9 MiB increase). The GPU is shared, so this is not
an isolated per-process allocation measurement. This recorded-frame benchmark
includes preprocessing and postprocessing and is not directly comparable to
the earlier raw 640x640 tensor benchmark. It measures latency, not accuracy.

The 20,000-frame synthetic CPU stress run processed two stable face tracks with
the OpenCV smoking fallback at 2,868.89 FPS. Traced Python heap was 0.18 MiB at
the midpoint and end (0.30 MiB peak); process RSS peaked at 303.27 MiB including
runtime/import overhead. This checks bounded software state, not live-camera
soak behavior or smoking accuracy.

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

Direct command-line controls
----------------------------
When `detection_pipeline.py` is launched directly, its native preview uses
separate `Detection controls` and `Camera controls` windows. The browser
launcher instead keeps the preview and ROI/target controls in its page.
Detection settings include:

- Mode: face or smoking
- Smoking confidence: live custom smoking-model threshold; the default is 0.55
- Overlays: show/hide boxes, labels, and crosshairs
- Save snapshot: saves the next annotated frame
- Smoking enabled / paused toggles
- Smoking hits and cooldown trackbars for debounce sensitivity
- Reset smoking flag and Snapshot on Quit toggles

> **Discontinued historical controls:** Earlier versions listed `cup` and
> `both` modes and exposed a general YOLO confidence slider. The current
> launcher and pipeline offer only face/smoking modes and a smoking confidence
> control.

The camera window contains the torch slider. HTTP torch changes are sent by a
bounded background worker, so a slow camera response does not stall inference.
Model paths and the face backend are chosen through `config.yaml` or CLI
overrides and are shown in the preview status line.

When the debounced smoking flag becomes true, the live frame receives a
red `SMOKING FLAG ACTIVE` badge. Face/object labels show stable IDs and detector
confidence separately from the smoking evidence score in the status panel.
With Snapshot on Quit enabled, one uniquely named JPEG is saved on each
false-to-true transition. Manual snapshots remain available.

Preview keys:

- `t`: cycle the selected face/object/ROI target; the selected box is highlighted
- `h`: show/hide the latest smoking state-change events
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
Smoking flag start/clear transitions are appended to
`smoking_events.jsonl` in that directory. Each record includes a UTC timestamp,
face ID, evidence-channel scores, cue labels/confidences/boxes, and the snapshot
path when one was saved. Press `h` in the preview to review the last five
events, including events loaded from an earlier run.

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

> **Discontinued historical benchmarks:** The following measurements were
> from the removed cup detector and face-plus-cup pipeline:
>
> - YOLO Nano cup tracking: approximately 21.97 FPS on this PC
> - Face + cup tracking sequentially: approximately 6.77 FPS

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

> **Discontinued historical tuning advice:** The first two recommendations
> below originally referred to cup tracking. Cup-specific tuning is no longer
> applicable; use the current face/smoking pipeline and validate image detail
> for the intended scene.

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
- False faces: use face mode, keep the default stricter cascade settings, and
  improve lighting.

> **Discontinued historical fixes:** Older versions advised increasing the
> confidence slider for false cup detections and using the COCO detector for
> cups. That detector and advice are no longer applicable. The former guide
> also noted that COCO YOLO had no pen class and advised using `r` for pens.
- CSRT unavailable: install from `python/requirements.txt`; it requires
  `opencv-contrib-python`, not only `opencv-python`.
- Torch does not illuminate: test
  `http://<assigned-ip>/torch?level=100`; a successful JSON response confirms
  the control path. The firmware now services `/torch` while `/stream` remains
  connected. GPIO4 is the verified AI-Thinker flash-LED pin.
- Upload failure: check that `/dev/ttyUSB0` exists, close serial monitors, and
  use the FT232R adapter's boot/reset wiring or hold GPIO0 low during upload.
