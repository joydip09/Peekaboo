# Validation and benchmarking

Peekaboo makes a strict distinction between engineering measurements and model
accuracy. FPS, latency, detector counts, and a successful live run do not prove
precision or recall.

## Automated checks

Run from the repository root:

```text
PYTHONPATH=. python/.venv/bin/python -m unittest discover \
    -s python/tests -p 'test_*.py'

python/.venv/bin/python -m py_compile \
    python/config.py \
    python/rendering.py \
    python/peekaboo_stream.py \
    python/detection_pipeline.py \
    python/smoking_detector.py \
    python/evaluation.py

python/.venv/bin/pip check
git diff --check
```

The tests cover stream buffering, MJPEG-related behavior, face detection and
tracking, multi-angle behavior, smoking-state transitions, overlays, config
loading, detector intervals, and labelled evaluation helpers.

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

For CUDA, verify the session's active execution provider instead of relying on
the provider list: ONNX Runtime may fall back to CPU when CUDA libraries fail
to load. On the current RTX 4050 environment, CUDA initialization fails due to
missing CUDA 13/cuDNN 9 libraries, so GPU utilization and memory are not
reported as benchmark results.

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
