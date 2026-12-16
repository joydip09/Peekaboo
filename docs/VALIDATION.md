# Validation and benchmarking

Peekaboo makes a strict distinction between engineering measurements and model
accuracy. FPS, latency, detector counts, and a successful live run do not prove
precision or recall.

## Automated checks

Run from the repository root:

```text
python/.venv/bin/pip install -r python/requirements-test.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    python/.venv/bin/python -m pytest -q python/tests
python/.venv/bin/ruff check python

python/.venv/bin/python -m py_compile \
    python/config.py \
    python/rendering.py \
    python/peekaboo_stream.py \
    python/detection_pipeline.py \
    python/smoking_detector.py \
    python/evaluation.py

python/.venv/bin/pip check
pio run -e esp32cam
python/.venv/bin/python python/stress_test.py --frames 20000
git diff --check
```

CI runs the pytest suite, Ruff, and the ESP32-CAM PlatformIO compile. Optional
local-model tests skip cleanly when ignored YuNet weights are unavailable. The
tests cover split-JPEG parsing, invalid frames, reconnection, blocked-reader
shutdown, crossing face IDs, smoking-state transitions, configuration
validation, detector failure recovery, overlays, intervals, and evaluation
helpers.
The local model-equipped run passed all 55 tests; the model-free run passed 53
and skipped the two optional YuNet asset tests.

The bounded synthetic stress command feeds 20,000 320x240 frames through the
CPU pipeline using two fixed face tracks and the OpenCV smoking fallback. The
measured run completed in 6.971 seconds (2,868.89 FPS); traced Python heap was
0.18 MiB at midpoint and end, with 0.30 MiB peak. Process RSS peaked at 303.27
MiB including imported libraries. The test confirmed the face and smoking
state stores stayed at two tracks. This is a software stress test, not a
physical camera soak or accuracy result.

## Physical smoke/face test matrix

Run each scenario long enough to observe both detections and state clearing.
Record the camera URL, backend, model, config, lighting, resolution, and
intervals.

Face scenarios:

- frontal face;
- left profile, right profile, and partial turns;
- close and distant face;
- temporary occlusion;
- bright, dim, and backlit scenes;
- more than one person entering and leaving.

Smoking and negative scenarios:

- empty scene;
- stationary face with no smoking;
- hand near face;
- talking;
- eating;
- drinking;
- unrelated object near the mouth;
- visible cigarette use;
- smoke with no clearly visible cigarette;
- smoking while turning sideways;
- multiple people, only one of whom is smoking.

For each scenario record:

- face detected or missed;
- face ID continuity and ID switches;
- cue detected or missed;
- `smoking_flag` transition time;
- false trigger or missed trigger;
- snapshot path if a transition occurred;
- stream reconnects, invalid frames, and dropped frames.

## Labelled evaluation

Use frame-aligned annotations when making accuracy claims. At minimum, each
labelled frame needs:

- face boxes;
- cigarette boxes when visible;
- smoke boxes when visible;
- smoking/non-smoking state;
- frame identifier matching the captured frame.

`python/evaluation.py` evaluates box detections against labelled boxes and
reports true positives, false positives, false negatives, precision, recall,
and false positives per frame. It does not create labels and cannot infer
accuracy from a live unlabeled stream.

The evaluation should be split by condition instead of reporting only one
aggregate number: frontal/profile, lighting, distance, occlusion, positive
smoking, and negative hand/object movement.

## Performance measurements

Measure at least:

- capture FPS;
- processed FPS;
- frame age at processing;
- detector latency;
- end-to-end loop time;
- stale-frame drops;
- invalid JPEGs and reconnects;
- process CPU time and maximum resident memory;
- GPU utilization and GPU memory when CUDA is actually active.

A valid GPU measurement must confirm the active execution provider. A command
that requests CUDA but falls back to CPU is not a CUDA benchmark. The optional
CUDA profile in `python/requirements-cuda.txt` pairs PyTorch CUDA 13.2 with
ONNX Runtime GPU 1.32.0; it was verified on the RTX 4050 with successful
PyTorch CUDA operations and ONNX Runtime inference through
`CUDAExecutionProvider`.

The current 30-run tests measured 4.16 ms mean ONNX model execution on CUDA
versus 26.44 ms on CPU, and 4.92 ms mean PyTorch YOLO11n `predict()` on CUDA
versus 41.32 ms on CPU. Inputs and timed code paths differ between the ONNX and
PyTorch tests; compare CPU and CUDA only within each row. GPU utilization is
sampled and may under-report short bursts. These measurements do not establish
accuracy or live-stream performance.

When comparing detector intervals, compare the same camera scene and report
both detector frequency and tracker output. A higher processed FPS caused by
skipping inference is a throughput result, not an accuracy improvement.

The current controlled CPU comparison repeats one 640x480 snapshot with a
fixed face box (5 warm-up and 30 measured frames) and reports mean/p95 pipeline
latency, FPS, process CPU time, and peak RSS. It excludes stream acquisition,
rendering, and ground-truth accuracy. Cached smoking detections are rendered
between intervals but count as evidence only on fresh inference frames.

A Phase 5 recorded-frame comparison used one local 640x480 JPEG through the
same Ultralytics `best.onnx` `predict()` path for CPU and CUDA, with confidence
0.55, 10 warm-ups, and a five-second timed loop per backend:

| Backend | Mean / p95 latency | Throughput | Process CPU load | GPU utilization |
|---|---:|---:|---:|---:|
| CPU | 36.95 / 50.10 ms | 27.06 FPS | 826.1% | 0% sampled |
| CUDA | 4.19 / 4.90 ms | 238.37 FPS | 102.5% | 55.1% mean, 63% max |

ONNX Runtime reported `CPUExecutionProvider` and
`CUDAExecutionProvider` (with CPU fallback available), respectively. CPU load
is process CPU time as a percentage of one logical core. NVML observed 640.5
MiB device-wide memory in the CUDA run from a 382.6 MiB baseline; this shared
device measurement is not process-isolated. The final predictor benchmark
includes preprocessing and postprocessing and should not be compared directly
to the earlier raw-tensor model benchmark.

For CUDA, verify the session's active execution provider instead of relying on
the provider list: ONNX Runtime may fall back to CPU when CUDA libraries fail
to load. The Phase 4 live preview smoke test loaded `models/best.onnx` and
reported `CUDAExecutionProvider`. Its first processed 640x480 frame took about
3.72 seconds including model/runtime startup; this is a cold-start observation,
not a steady-state latency benchmark. GPU utilization and memory were not
sampled for that run.

The preview loop was exercised against the configured ESP32 stream with YuNet
and the smoking ONNX model. It rendered a live face track and status overlays;
the sampled scene did not produce a smoking flag, so no positive event/snapshot
transition was observed. HighGUI calls were stubbed to make the one-frame
integration run non-interactive; manual visual review of the windows remains
necessary.

## Evidence and interpretation

A live run that produces zero smoking cues can mean either a correct negative or
a missed positive. A live run that produces a smoking flag can mean either a
correct positive or a false trigger. Only ground truth resolves the difference.

Likewise, a stable face ID on one scene does not establish a low ID-switch rate.
Count switches across labelled sequences with multiple faces and temporary
occlusions.

## Reporting template

```text
Date/time:
Commit or working-tree revision:
Firmware build:
Board/IP:
Stream resolution/JPEG quality:
PC Python environment:
Face backend/model:
Smoking model:
Config file and interval values:
Scenario:
Frames captured / processed:
Capture FPS / processed FPS:
Mean and max frame age:
Detector latency:
Dropped / invalid / reconnect counts:
Face misses / ID switches:
Cue TP / FP / FN:
Smoking state false triggers / misses:
Snapshots:
Notes:
```
