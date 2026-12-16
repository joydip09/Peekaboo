# Operating Peekaboo

This is the shortest reliable path from a fresh checkout to a live test.

## 1. Prerequisites

Hardware:

- AI Thinker ESP32-CAM with OV2640;
- USB-UART adapter connected to the board;
- stable 5 V power;
- PC and camera on the same network, or the PC connected to the camera AP.

Software:

- Python 3.12 or a compatible Python 3 environment;
- PlatformIO CLI for firmware work;
- a browser for the local dashboard (OpenCV GUI support is only needed for
  direct command-line preview windows);
- an available `/dev/ttyUSB*` or `/dev/ttyACM*` serial device.

The verified development machine used `/dev/ttyUSB0`, an FT232R adapter, an
RTX 4050, and Linux. Paths and serial names can differ on another machine.

## 2. Create local secrets

Copy or edit `include/secrets.h` locally. Keep Wi-Fi credentials out of Git.
The firmware expects the configured station SSID/password and an AP password
for fallback mode. The repository's `.gitignore` excludes the secrets file.

Do not paste real credentials into issues, documentation, test output, or
commits.

## 3. Install the PC environment

From the repository root:

```text
python3 -m venv python/.venv
python/.venv/bin/pip install -r python/requirements.txt
```

The normal requirements intentionally use CPU-only PyTorch. On Linux/NVIDIA,
the optional CUDA 13.2 profile targets the verified RTX 4050 setup:

```text
python/.venv/bin/pip uninstall -y onnxruntime onnxruntime-gpu
python/.venv/bin/pip install -r python/requirements-cuda.txt
```

This replaces the CPU-only torch and ONNX Runtime packages only inside
`python/.venv`; it does not install system-wide CUDA libraries. `opencv-contrib`
is required because the custom ROI tracker uses CSRT. Ultralytics remains
available for inference with a locally supplied custom smoking model.

> **Discontinued setup note:** Earlier releases used Ultralytics to download
> `yolo11n.pt` for cup detection. Cup detection and that model are no longer
> part of the current application.

Optional model files are local and ignored:

```text
models/face_detection_yunet_2023mar.onnx
models/best.onnx
models/yolo-or-other-custom-model.pt
```

The current smoking model is `models/best.onnx`. A `.pt` file is not required
when that ONNX file is available.

## 4. Build and flash the board

```text
pio run -e esp32cam
pio run -e esp32cam -t upload
pio device monitor -p /dev/ttyUSB0 -b 115200
```

If upload fails, close serial monitors and check the adapter wiring. Some
adapters require GPIO0 low during reset/upload. The firmware prints its chip,
flash, PSRAM, camera PID, Wi-Fi mode, IP address, stream URL, and web URL.

The board can either join the configured station network or start an AP after
station connection failure. Use the IP printed in the serial log; it may change
between boots.

## 5. Verify the camera before running vision

Replace the address with the printed address:

```text
curl -I http://192.168.10.93/
curl -v http://192.168.10.93/torch?level=50
curl -v http://192.168.10.93/torch?level=0
```

A torch response should contain JSON like:

```json
{"torch_level":50}
```

The stream endpoint is:

```text
http://192.168.10.93/stream
```

The root page is only a simple browser preview. The PC pipeline uses `/stream`.

## 6. Run the PC pipeline

Run from the repository root so YAML and model paths resolve correctly:

```text
python/.venv/bin/python python/detection_pipeline.py \
    http://192.168.10.93/stream
```

The active modes are `face` and `smoking`; the configuration's default is
`smoking`.

```text
# Face detection and tracking
python/.venv/bin/python python/detection_pipeline.py \
    http://192.168.10.93/stream --mode face

# Face-context smoking cues and debounced smoking state
python/.venv/bin/python python/detection_pipeline.py \
    http://192.168.10.93/stream --mode smoking \
    --smoking-model models/best.onnx
```

When no URL is supplied, the URL in `config.yaml` is used. Command-line values
override YAML values. `--help` shows all supported options.

> **Discontinued historical commands:** The former `both` default and these
> `cup`/`both` examples are retained for context only. They are rejected by
> the current pipeline:
>
> ```text
> # Former default mode: both
> # COCO cup detection/tracking
> python/.venv/bin/python python/detection_pipeline.py \
>     http://192.168.10.93/stream --mode cup
>
> # Former face-plus-cup mode
> python/.venv/bin/python python/detection_pipeline.py \
>     http://192.168.10.93/stream --mode both
> ```

## Local graphical launcher

For a browser-based configuration and runtime panel, run from the project root:

```text
python/.venv/bin/python python/control_panel.py
```

The launcher binds to `127.0.0.1:8765` and opens the browser. Edit the existing
`config.yaml` settings for the stream, models, mode, confidence, detector
intervals, timeouts, and snapshot directory, then save and start the pipeline.
Settings are validated before the config file is atomically replaced. The
dashboard can send live mode/confidence, overlay, smoking, snapshot, and torch
controls, and displays recent process output, snapshots, and smoking events.
Use **Apply live controls** to send the current selections.
The annotated preview, ROI selection, and target cycling are integrated into
the same page; the dashboard-launched pipeline runs without OpenCV windows.
Direct command-line pipeline runs still use the native OpenCV preview. Use
`--port` to choose another local port or `--no-browser` to suppress automatic
browser opening.

## 7. Choose Haar or YuNet

Haar is the default and includes frontal/profile cascade detection. YuNet needs
the OpenCV Zoo file:

```text
python/.venv/bin/python python/detection_pipeline.py \
    http://192.168.10.93/stream --mode face \
    --face-backend yunet \
    --yunet-model models/face_detection_yunet_2023mar.onnx
```

If YuNet cannot load, the program warns and uses Haar. Compare profile turns,
lighting, distance, occlusion, false detections, and ID changes. A speed
comparison alone is not an accuracy comparison.

## 8. Use and tune the preview

The preview opens separate `Detection controls` and `Camera controls` windows.
Detection settings include mode, confidence, overlays, snapshots, smoking
enable/pause, hit count, cooldown, reset, and snapshot-on-flag. Camera controls
contains the torch slider; HTTP changes are queued on a bounded worker so a
slow response cannot block inference. Model paths and the face backend remain
selected through `config.yaml` or CLI overrides and are shown in the status
line.

Press `t` to cycle the selected detection/ROI target and `h` to toggle the
latest smoking state-change history. The status panel reports stream state,
capture/processing FPS, frame age, dropped/invalid frames, stable face IDs,
detection confidence, and smoking evidence scores.

Snapshots are saved under:

```text
snapshots/
```

The console prints `snapshot_saved=...`. Use `--snapshot-dir` for another
location:

```text
python/.venv/bin/python python/detection_pipeline.py \
    http://192.168.10.93/stream --mode smoking \
    --snapshot-dir /tmp/peekaboo-snapshots
```

Smoking flag start/clear transitions are appended to
`smoking_events.jsonl` in the snapshot directory. Each JSONL event includes a
UTC timestamp, face ID, evidence scores, associated cue detections, and the
snapshot path when one was saved. The `h` overlay displays the latest five
events, including entries loaded from previous runs.

Do not tune against one positive scene. Test negatives first: empty scene,
hand movement, talking, eating, drinking, and unrelated objects. Then test
actual cigarette use, smoke without a clear cigarette, profiles, occlusion,
and lighting changes.

## 9. Configure intervals

`config.yaml` defaults to detector interval one:

```yaml
intervals:
  face: 1
  smoking: 1
```

> **Discontinued historical configuration:** Older versions also accepted
> `intervals.cup`; it is shown below only to preserve the old configuration
> reference and is not accepted by the current parser.
>
> ```yaml
> intervals:
>   face: 1
>   cup: 1
>   smoking: 1
> ```

A value of two runs that detector every other processed frame. Face tracking
continues between face detections. Custom smoking detections are reused between
model calls while the state controller continues to process evidence. Larger
values can reduce CPU load but can miss small, fast cues; validate before using
in production.

## 10. Stop cleanly

Press `q` or Escape in the preview. The pipeline stops the reader thread and
closes OpenCV windows. If a process is stuck, stop it before reflashing or
opening another preview so the network and camera are not being unnecessarily
held open.
