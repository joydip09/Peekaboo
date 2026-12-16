# Peekaboo — Development TODO

Status is maintained from verified implementation and test results. Items that
still require dedicated data, soak, or hardware testing remain unchecked.

**Project Objective:** Improve Peekaboo as a local, real-time smoking detection system using ESP32-CAM for video acquisition and a local computer for image processing.

**Current detection modes:** The application supports `face` and `smoking`.
Cup detection/tracking, cup-model configuration, and the `cup`/`both` modes are
discontinued. Historical references are retained and labeled in the docs.

**Development Philosophy:** Preserve the existing architecture and core functionality. Improve what already exists before introducing new features. Prioritize detection accuracy, processing speed, low latency, stability, and usability.

---

## Phase 1 — Fix Existing Problems & Performance

**Goal:** Address current setbacks and make the existing system smoother and more reliable.

### Video Streaming

- [x] Fix FPS calculation in both preview loops.
- [x] Implement latest-frame buffering to prevent frame backlog.
- [x] Separate camera frame acquisition from image processing.
- [x] Prevent outdated frames from entering the detection pipeline.
- [x] Improve MJPEG reconnection handling.
- [x] Reset incomplete JPEG buffers after reconnection.
- [x] Improve stream timeout and error handling.
- [x] Check for unnecessary image copying and optimize memory usage where the current APIs permit.

### Processing Performance

- [ ] Measure individual detection and processing times.
- [x] Display camera FPS and processing FPS separately.
- [x] Measure end-to-end frame latency.
- [x] Measure frame age and dropped frames.
- [x] Optimize face and object detection frequency with configurable intervals.
- [x] Avoid running expensive detection algorithms on every frame when a configured interval permits it.
- [x] Keep tracking active between detection updates.
- [x] Benchmark CPU versus CUDA inference on RTX 4050.
- [ ] Optimize YOLO inference settings and input resolution.

### ESP32-CAM Firmware

- [x] Improve HTTP request handling.
- [x] Improve simultaneous streaming and torch control.
- [x] Add Wi-Fi reconnection handling.
- [x] Improve camera recovery after capture failures.
- [ ] Check long-running memory stability.
- [x] Verify firmware compatibility and dependency versions.

---

## Phase 2 — Improve Smoking Detection Accuracy

**Goal:** Make smoking detection more dependable and reduce incorrect detections.

Phase 2 implementation is complete for detector/tracker/decision-logic changes.
Accuracy claims remain blocked on labelled frontal/profile and smoking footage.

### Face Detection

- [x] Evaluate the current Haar cascade detector.
- [x] Test OpenCV YuNet as an alternative.
- [x] Compare detector processing speed; accuracy comparison awaits labels.
- [ ] Improve detection under different lighting conditions.
- [x] Improve detection when faces are partially turned.
- [x] Optimize face detection frequency with the Phase 3 interval configuration.

### Face Tracking

- [x] Improve face ID persistence.
- [x] Reduce ID switching when multiple faces move.
- [x] Improve tracking during temporary occlusion.
- [x] Evaluate Kalman filtering.
- [ ] Evaluate Hungarian assignment or ByteTrack.
- [ ] Improve handling of lost and reacquired faces.

### Cigarette and Smoke Detection

- [x] Evaluate the existing custom YOLO smoking model.
- [ ] Inspect the quality and diversity of training data.
- [x] Improve cigarette detection near the face and mouth.
- [x] Evaluate smoke detection separately from cigarette detection.
- [x] Improve detection confidence filtering.
- [x] Reduce false detections caused by unrelated objects.
- [ ] Evaluate different YOLO model sizes.
- [ ] Improve detection of small cigarettes at different distances.

### Smoking Decision Logic

- [x] Separate motion evidence from actual cigarette/smoke detection.
- [x] Improve the relationship between face tracking and smoking detection.
- [x] Replace frame-only thresholds with time-based evidence accumulation.
- [x] Implement confidence-based smoking state transitions.
- [x] Improve detection persistence and clearing logic.
- [x] Handle temporary face or cigarette detection loss.
- [x] Reduce false positives caused by talking, eating, and hand movement.
- [x] Implement a label-based precision, recall, and false-positive evaluator.
- [ ] Evaluate detection against labelled test footage supplied by the user.
- [ ] Measure precision, recall, and false-positive rate on labelled footage.

---

## Phase 3 — Optimize the Existing Detection Pipeline

**Goal:** Make the existing functionality more efficient without sacrificing detection quality.

### Pipeline Optimization

- [x] Refactor `detection_pipeline.py` into `detection_types.py`, `detectors.py`, `tracking.py`, `smoking_detector.py`, `rendering.py`, and `config.py`.
- [x] Keep detection, tracking, smoking logic, and rendering separated at module boundaries.
- [x] Preserve decoded BGR frames through the pipeline without new conversion/copy steps.
- [x] Keep ROI extraction clipped to face context regions.
- [x] Avoid repeating detector inference on skipped interval frames.
- [x] Do not count cached smoking detections as fresh evidence on skipped frames.
- [x] Introduce configurable detection intervals.
- [x] Preserve safe detector fallback behavior without stopping the pipeline.

### Hardware Acceleration

- [x] Benchmark the current CPU pipeline before and after the Phase 3 changes.
- [x] Benchmark YOLO on CUDA (RTX 4050; CUDA 13.2 PyTorch and ONNX Runtime GPU verified).
- [ ] Optimize GPU memory usage (requires a working CUDA inference backend).
- [x] Evaluate ONNX Runtime with CUDA; CUDAExecutionProvider inference verified on the RTX 4050.
- [ ] Compare inference performance across model sizes.
- [ ] Select the best configuration for the RTX 4050.

### Configuration

- [x] Introduce a centralized YAML configuration file.
- [x] Move detection thresholds into configuration.
- [ ] Make camera resolution configurable.
- [ ] Make JPEG quality configurable.
- [x] Make YOLO confidence configurable.
- [x] Make tracking parameters configurable where existing constructors expose them.
- [x] Make smoking detection thresholds configurable where existing constructors expose them.

---

## Phase 4 — Improve Existing Features & UI

**Goal:** Make Peekaboo easier to monitor and operate.

### Detection Visualization

- [x] Improve face bounding-box visualization.
- [x] Display stable face IDs.
- [x] Display cigarette/smoke detection results.
- [x] Distinguish detection confidence from smoking classification.
- [x] Improve ROI visualization.
- [x] Highlight the currently selected target.
- [x] Improve the overall preview layout.

### Control Interface

- [x] Improve camera control responsiveness.
- [x] Prevent HTTP requests from blocking the detection loop.
- [x] Organize camera controls and detection controls.
- [x] Add a local browser launcher for pipeline configuration, start/stop,
      live controls, snapshots, and event history.
- [x] Show the annotated detection preview and ROI/target controls in the
      browser without opening native OpenCV windows.
- [ ] Add an in-preview model/configuration picker; startup selection remains
      via YAML/CLI.
- [x] Allow detection features to be enabled or disabled independently.
- [x] Display system status and connection state.
- [x] Display processing performance statistics.

### Detection History

- [x] Improve snapshot management.
- [x] Save smoking detection events with timestamps.
- [x] Store relevant detection confidence and evidence.
- [x] Implement basic event history.
- [x] Allow reviewing saved detection events.

---

## Phase 5 — Testing, Reliability & Final Optimization

**Goal:** Ensure Peekaboo works consistently over extended periods and produces trustworthy results.

### Testing

- [x] Test MJPEG parsing and reconnection with synthetic JPEG/response cases.
- [x] Test face ID continuity through crossing synthetic tracks.
- [x] Test smoking-state transitions with synthetic evidence sequences.
- [x] Test configuration validation and transient detector failure recovery.
- [ ] Test smoking detection under different lighting conditions.
- [ ] Test detection at different distances.
- [ ] Test talking, eating, and other potential false-positive scenarios.
- [x] Test temporary occlusion with synthetic missed-frame sequences.
- [x] Run a 20,000-frame synthetic CPU pipeline stress test.
- [x] Test stream recovery after a simulated connection interruption.
- [x] Introduce automated tests using pytest.
- [ ] Validate the physical camera through a long-duration soak/network interruption.

### Benchmarking

- [x] Establish a baseline before optimization.
- [x] Compare FPS before and after each major change.
- [x] Compare end-to-end latency.
- [x] Compare CPU and GPU utilization on the RTX 4050.
- [ ] Compare smoking detection precision and recall.
- [ ] Compare false-positive and false-negative rates.
- [x] Document the highest-throughput measured configuration and its accuracy caveat.

### Final Reliability

- [x] Close active MJPEG responses during shutdown and verify bounded synthetic state.
- [x] Improve exception handling.
- [x] Ensure clean shutdown of threads and camera connections.
- [x] Verify bounded state over a 20,000-frame synthetic run.
- [ ] Verify stable operation over an extended physical-camera session.
- [x] Update README with verified performance results.
- [x] Document installation and configuration.

---

## Final Project Targets

1. Low-latency, smooth video preview.
2. Reliable ESP32-CAM streaming.
3. Stable face detection and tracking.
4. Reliable cigarette and smoke detection.
5. More accurate smoking classification.
6. Fewer false positives and false negatives.
7. Efficient CPU/GPU utilization.
8. Responsive and informative UI.
9. Stable long-running local operation.

**Core principle:** Peekaboo should remain a dedicated local smoking detection system. Every optimization and new feature must contribute directly to its detection accuracy, speed, reliability, or usability. Avoid unnecessary architectural complexity and unrelated functionality.
