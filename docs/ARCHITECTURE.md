# Peekaboo architecture

This document explains the system as it exists in the repository. It is the
technical map for contributors; `README.md` is the operator guide.

> **Discontinued feature notice:** The current application has only `face` and
> `smoking` modes. Cup detection/tracking, its model configuration, and the
> `cup`/`both` runtime modes have been removed. Cup-specific sections below are
> retained as historical documentation and are not descriptions of the current
> implementation.

## System boundary

Peekaboo has two deliberately separate halves:

1. The AI Thinker ESP32-CAM captures OV2640 JPEG frames and serves them over
   HTTP as an MJPEG stream.
2. The PC downloads, decodes, tracks, classifies, renders, and optionally saves
   frames.

The ESP32 does not run face, cup, cigarette, smoke, or smoking classification.
The PC does not control camera capture directly. The only runtime control
currently sent back to the board is the flash torch level.

Keeping this boundary is an architectural invariant. PC-side detector changes
must not require firmware changes, and firmware changes must preserve the
existing `/stream` and `/torch` behavior.

## End-to-end data flow

```text
OV2640 camera
    |
    | JPEG frames, HTTP multipart MJPEG
    v
ESP32-CAM HTTP server
    |  GET /stream
    v
MjpegStream._reader_loop()
    | validates JPEG markers and decodes BGR with cv2.imdecode
    v
LatestFrameBuffer (capacity 1)
    | read_latest() returns newest StreamFrame and drops stale work
    v
DetectionPipeline.track(frame, mode)
    |
    +-- FaceDetector.detect()
    |       Haar frontal/profile/flipped-profile OR YuNet
    |       |
    |       +-- FaceTrackManager: Kalman prediction, association, smoothing
    |
    +-- CupDetector.track() [DISCONTINUED historical branch]
    |       Ultralytics YOLO + ByteTrack persistence
    |
    +-- SmokingDetector.update() [smoking mode]
            face-context ROI -> custom YOLO cue or OpenCV fallback
            -> object/motion/behavior evidence
            -> per-face time-decaying SmokingStateController
    |
    v
rendering.py + OpenCV control window
    | boxes, IDs, status, metrics, QUIT SMOKING banner
    +-- snapshots/
    +-- HTTP /torch?level=...
```

`StreamFrame` contains the decoded BGR image, a monotonic capture timestamp,
and a sequence number. `Detection` contains a label, confidence, source-frame
bounding box, and optional tracking ID. Coordinates stay in source-frame pixel
space throughout the pipeline.

## Repository map

```text
src/main.cpp                    ESP32 firmware: camera, Wi-Fi, HTTP, torch
include/secrets.h               local Wi-Fi/AP values; never commit credentials
platformio.ini                  PlatformIO board/environment definition
config.yaml                     central PC runtime configuration

python/peekaboo_stream.py       MJPEG parser, decoder, reconnects, frame buffer
python/detection_pipeline.py    mode orchestration, preview controls, runtime
python/control_panel.py         localhost web launcher, config and runtime controls
python/detection_types.py       shared detection records and box geometry
python/detectors.py             Haar/YuNet face detection
python/tracking.py              Kalman face tracks and interactive ROI tracker
python/smoking_detector.py      smoking ROI, cue model, fallback, state machine
python/config.py                typed YAML loading and safe defaults
python/rendering.py             detection labels, status, selection and ROI overlays
python/event_history.py         bounded recent view and JSONL smoking event log
python/evaluation.py            labelled box matching and metrics
python/requirements-cuda.txt   optional CUDA 13.2 Python environment profile
python/requirements-test.txt   lightweight pytest and Ruff dependencies
python/stress_test.py          bounded synthetic CPU pipeline stress runner
ruff.toml                      Python lint rules used locally and in CI
.github/workflows/ci.yml       pytest, Ruff, and PlatformIO compile jobs
python/tests/                   unit tests for stream, detection, tracking, state
models/                         local model files; ignored by Git
snapshots/                      generated JPEGs; ignored by Git
README.md                       setup and operator guide
TODO.md                         roadmap and verified outstanding work
docs/                           contributor and validation documentation
```

## Firmware responsibilities

`src/main.cpp` configures the AI Thinker pinout, OV2640 JPEG capture, two PSRAM
frame buffers when PSRAM is available, `FRAMESIZE_VGA`, JPEG quality `10`, and
`CAMERA_GRAB_LATEST`. It also:

- connects to configured 2.4 GHz Wi-Fi, or starts an access point when station
  credentials are absent/unreachable;
- serves `/` with a minimal stream page;
- serves `/stream` as multipart MJPEG;
- serves `/torch?level=0..100` as JSON;
- services torch requests while a stream connection is active;
- retries Wi-Fi after disconnection;
- reinitializes the camera after repeated capture failures.

The serial log is the authoritative source for the current IP address. Do not
assume the address in `config.yaml` is still valid after a reboot or reconnect.

## PC stream ingestion

`MjpegStream` owns a daemon reader thread. It finds JPEG SOI/EOI markers,
rejects undecodable frames, bounds its byte buffer, and reconnects after socket
or camera failures. `LatestFrameBuffer` intentionally stores only the newest
frame. This prevents a slow detector from processing old frames and increasing
latency indefinitely.

Important API choices:

- `start()` starts acquisition and is idempotent.
- `read_latest(after_sequence=..., timeout=...)` returns a `StreamFrame`.
- `iter_latest()` yields newest frames only.
- `iter_frames()` yields decoded frames while handling reconnects.
- `stats` is a property containing decoded, invalid, reconnect, byte, and drop
  counters.
- `stop()` wakes and joins the reader thread.

## Detection and tracking

### Face detection

`FaceDetector` supports two backends:

- `haar` is the compatibility default. It runs frontal, profile, and
  horizontally flipped profile cascades, then deduplicates overlaps.
- `yunet` uses OpenCV `FaceDetectorYN` and the local YuNet ONNX file. A missing
  or invalid YuNet model warns and falls back to Haar.

Face detector scores are not interchangeable probabilities: Haar weights are a
normalized heuristic, while YuNet produces a neural detector score.

### Face tracking

`FaceTrackManager` owns stable face IDs. It associates detections using IoU,
center distance, and predicted position, smooths boxes, and uses a Kalman
prediction during short detector gaps. A detector interval greater than one
causes the tracker to advance on skipped frames rather than running a new face
inference.

A face ID is an application-level identity for the current scene. It is not a
biometric identity and is not guaranteed to survive a long disappearance or a
complete re-entry.

### Cup detection (DISCONTINUED)

> This section documents the former implementation only. `CupDetector` has
> been removed from the current source tree.

`CupDetector` lazily loads the configured Ultralytics model and restricts COCO
inference to the cup class. `track()` uses persistent ByteTrack IDs. Cup
inference can be interval-limited; the last cup result is reused between model
calls.

The general COCO model does not detect pens. Use the custom CSRT ROI workflow
for a pen or another object.

## Smoking pipeline

`SmokingDetector` receives tracked faces rather than searching the whole frame.
For each face it computes a clipped context region covering the mouth,
hand-to-mouth area, and upper torso. The crop is a NumPy view into the decoded
frame; it is not intentionally copied before inference.

With a configured `.pt` or `.onnx` model, detections are normalized to cue
labels including `cigarette`, `smoke`, `smoking`, `smooking`, and related names.
The supplied `models/best.onnx` currently reports one class, `Smooking`; this is
therefore treated as a generic smoking cue, not proof of separate cigarette and
smoke classes.

Without usable custom weights, the module uses a conservative OpenCV temporal
motion/plume heuristic. This is a cue source, not a reliable smoking classifier.

Evidence is kept in three channels:

- `object_score`: custom-model cue in the face context;
- `motion_score`: temporal visual change/plume evidence;
- `behavior_score`: repeated cue in a mouth-related context.

`SmokingStateController` weights these channels, accumulates evidence with time
decay, requires hits and a threshold to trigger, and clears after frame/time
cooldowns. State is maintained per tracked face. A state transition is logged
once as `smoking_flag_change ...`.

When a configured detector interval skips a custom-model inference, its last
boxes may remain visible but are not counted as new evidence. Time-based decay
continues on every processed frame; hit and missed-frame counters advance only
on fresh observations. If model inference fails, the model is disabled with a
warning and the existing OpenCV fallback is used.

## Rendering and controls

`rendering.py` has no detector ownership. It draws confidence-labelled
detections, selected-target highlights, ROI status, the smoking state badge,
and system/performance status. Smoking state transitions are appended to
`smoking_events.jsonl` by `event_history.py`; the preview keeps only a bounded
tail in memory. Torch HTTP control is sent by a latest-value background worker
so slow responses do not block frame processing. `ControlPanel` remains in
`detection_pipeline.py` because it owns runtime settings and callbacks.

Keyboard controls:

- `t`: cycle the selected target
- `h`: toggle recent smoking event history
- `s`: enable/disable smoking evaluation
- `p`: pause/resume smoking evaluation
- `z`: reset smoking state
- `[` / `]`: decrease/increase required smoking hits
- `r`: select a CSRT ROI; press Enter to accept
- `x`: clear the ROI
- `q` or Escape: exit

## Configuration and precedence

`config.yaml` is loaded from the current working directory unless `--config` is
provided. Relative model paths are resolved relative to the current working
directory, so run commands from the repository root.

Precedence is:

1. hard-coded safe defaults in `python/config.py`;
2. values in the selected YAML file;
3. explicit command-line options.

The YAML file currently controls:

- `mode`;
- `models.face_backend`, `yunet_model`, `smoking_model`,
  `smoking_confidence`;
- `intervals.face`, `intervals.smoking`;
- `stream.url`, connection timeout, read timeout, and reconnect delay.

> **Discontinued historical configuration:** Older YAML files also had
> `models.cup_model`, `models.cup_confidence`, and `intervals.cup`. These keys
> are no longer active; the current parser accepts only `face` and `smoking`
> modes.

Intervals default to one. Increasing them is a performance trade-off: the
tracker and smoking state continue, but new detector boxes arrive less often.
Validate small or fast-moving cigarettes before adopting larger intervals.

## Failure boundaries

A detector failure is not supposed to kill the stream reader or preview:

- YuNet construction falls back to Haar.
- Face inference failure produces no new face detections while tracking can
  continue. A YuNet runtime error switches the active backend to Haar and emits
  a warning.
- **Discontinued historical behavior:** Cup inference failure disabled cup
  results for the former running pipeline.
- Custom smoking-model inference failure disables that model with a warning
  and switches to the OpenCV fallback; a fallback failure disables cues for
  the running pipeline with a warning.
- Stream failures reconnect internally.

Warnings should remain visible. Do not hide a model or hardware failure by
silently reporting a successful detection result.
