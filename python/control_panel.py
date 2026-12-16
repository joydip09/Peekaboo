"""Local browser launcher and control panel for the Peekaboo pipeline."""

from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import webbrowser
from typing import Any
from urllib.parse import unquote, urlsplit

import yaml

try:
    from .config import PipelineConfig, load_config
except ImportError:
    from config import PipelineConfig, load_config


ROOT = Path(__file__).resolve().parents[1]
MAX_REQUEST_BYTES = 64 * 1024

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Peekaboo Control Panel</title>
<style>
:root{font:15px system-ui,sans-serif;color:#e8edf2;background:#101820}
body{max-width:1100px;margin:2rem auto;padding:0 1rem}
h1,h2{margin:.4rem 0 1rem}p,small{color:#b5c2cc}
section{background:#1b2833;border:1px solid #344652;border-radius:10px;padding:1rem;margin:1rem 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:.8rem}
label{display:flex;flex-direction:column;gap:.3rem;color:#cbd6de}
input,select,button{font:inherit;border-radius:6px;border:1px solid #526574;padding:.55rem;background:#111b23;color:#f4f7f9}
input[type=checkbox]{align-self:flex-start;width:18px;height:18px}
.check{flex-direction:row;align-items:center;margin:.5rem 0}
button{cursor:pointer;background:#246b8e;border-color:#3689ae}
button.secondary{background:#344652}button.danger{background:#893f46}
button:disabled{opacity:.55;cursor:wait}
.actions{display:flex;gap:.6rem;flex-wrap:wrap;margin-top:1rem}
#message{min-height:1.5rem;color:#ffc96b}
#state{font-weight:700;color:#9be2ae}
pre{white-space:pre-wrap;max-height:240px;overflow:auto;background:#111b23;padding:.75rem;border-radius:6px}
.events{padding-left:1.2rem}.events li{margin:.45rem 0}
.snapshots{display:flex;gap:.7rem;overflow:auto}.snapshots a{color:#b5c2cc}
.snapshots img{display:block;width:150px;height:100px;object-fit:cover;border-radius:5px}
details{margin-top:.7rem}footer{color:#9baab4;margin:2rem 0}
.preview-shell{position:relative;width:100%;max-width:960px;aspect-ratio:4/3;margin:0 auto;background:#080e13}
#previewImage{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}
#previewCanvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
#previewCanvas.selecting{pointer-events:auto;cursor:crosshair;touch-action:none}
</style>
</head>
<body>
<h1>Peekaboo</h1>
<p>Configure and launch local detection. The annotated preview and ROI tools stay in this browser.</p>
<section>
  <h2>Pipeline configuration</h2>
  <div class="grid">
    <label>Camera MJPEG URL<input data-config="stream.url" type="url" required></label>
    <label>Mode<select data-config="mode"><option>face</option><option>smoking</option></select></label>
    <label>Face detector<select data-config="models.face_backend"><option>haar</option><option>yunet</option></select></label>
    <label>YuNet model path<input data-config="models.yunet_model" required></label>
    <label>Smoking model path (blank uses fallback)<input data-config="models.smoking_model"></label>
    <label>Smoking confidence<input data-config="models.smoking_confidence" type="number" min="0" max="1" step="0.01" required></label>
    <label>Face detector interval<input data-config="intervals.face" type="number" min="1" step="1" required></label>
    <label>Smoking detector interval<input data-config="intervals.smoking" type="number" min="1" step="1" required></label>
    <label>Connection timeout (seconds)<input data-config="stream.connect_timeout" type="number" min="0.01" step="0.1" required></label>
    <label>Read timeout (seconds)<input data-config="stream.read_timeout" type="number" min="0.01" step="0.1" required></label>
    <label>Reconnect delay (seconds)<input data-config="stream.reconnect_delay" type="number" min="0" step="0.1" required></label>
    <label>Snapshot directory<input data-config="snapshots.directory" required></label>
  </div>
  <div class="actions">
    <button id="saveConfig" class="secondary">Save configuration</button>
    <button id="start">Save and start</button>
    <button id="stop" class="danger">Stop pipeline</button>
  </div>
  <small>Saved settings take effect the next time the pipeline starts. Paths are relative to the project root unless absolute.</small>
</section>
<section>
  <h2>Detection preview</h2>
  <p id="previewState">Start the pipeline to view the live preview.</p>
  <div class="preview-shell">
    <img id="previewImage" alt="Annotated detection preview">
    <canvas id="previewCanvas" aria-label="Draw a region of interest"></canvas>
  </div>
  <div class="actions">
    <button id="selectRoi" class="secondary">Select ROI</button>
    <button id="clearRoi" class="secondary">Clear ROI</button>
    <button id="nextTarget" class="secondary">Next target</button>
  </div>
  <small>Choose Select ROI, then drag a rectangle over the preview. Stop the pipeline to close it.</small>
</section>
<section>
  <h2>Live controls</h2>
  <div class="grid">
    <label>Live mode<select id="liveMode"><option>face</option><option>smoking</option></select></label>
    <label>Smoking confidence<input id="liveSmokingConfidence" type="number" min="0.01" max="0.99" step="0.01"></label>
    <label class="check"><input id="overlays" type="checkbox"> Show overlays</label>
    <label class="check"><input id="smokingEnabled" type="checkbox"> Smoking detection enabled</label>
    <label class="check"><input id="smokingPaused" type="checkbox"> Pause smoking evaluation</label>
    <label>Smoking required hits<input id="smokingHits" type="number" min="1" max="10" step="1"></label>
    <label>Smoking cooldown frames<input id="smokingCooldown" type="number" min="1" max="60" step="1"></label>
    <label class="check"><input id="snapshotOnFlag" type="checkbox"> Save snapshot when flag starts</label>
    <label>Camera torch %<input id="torchLevel" type="range" min="0" max="100" step="1"></label>
  </div>
  <div class="actions">
    <button id="applyLive" class="secondary">Apply live controls</button>
    <button id="saveSnapshot" class="secondary">Save snapshot now</button>
    <button id="resetSmoking" class="secondary">Reset smoking flag</button>
  </div>
  <small>Changes apply while the pipeline is running. ROI selection and target cycling use the preview above.</small>
</section>
<section>
  <h2>Runtime status</h2>
  <p id="state">Checking…</p>
  <p id="performance">No performance sample yet.</p>
  <details><summary>Recent pipeline output</summary><pre id="logs"></pre></details>
</section>
<section>
  <h2>Smoking event history</h2>
  <ul id="events" class="events"><li>No events yet.</li></ul>
</section>
<section>
  <h2>Recent snapshots</h2>
  <div id="snapshots" class="snapshots"><small>No snapshots yet.</small></div>
</section>
<p id="message" role="status"></p>
<footer>Local-only control panel. ESP32 firmware setup and flashing remain in the existing PlatformIO workflow.</footer>
<script>
const $ = id => document.getElementById(id);
const configFields = [...document.querySelectorAll("[data-config]")];
function setNested(target, path, value) {
  const keys = path.split(".");
  let node = target;
  for (const key of keys.slice(0, -1)) node = node[key] ||= {};
  node[keys.at(-1)] = value;
}
function nested(source, path) {
  return path.split(".").reduce((node, key) => node?.[key], source);
}
function showMessage(text, bad=false) {
  $("message").textContent = text;
  $("message").style.color = bad ? "#ff9696" : "#ffc96b";
}
async function request(path, body) {
  const options = body === undefined ? {} : {
    method: "POST", headers: {"Content-Type":"application/json"},
    body: JSON.stringify(body)
  };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}
async function loadConfig() {
  const data = await request("/api/config");
  for (const field of configFields) {
    const value = nested(data, field.dataset.config);
    field.value = value ?? "";
  }
  setLiveControls({
    mode: data.mode, smoking_confidence: data.models.smoking_confidence, overlays: true,
    smoking_enabled: true, smoking_paused: false, smoking_min_hits: 5,
    smoking_clear_frames: 20, snapshot_on_quit_smoking: true, torch_level: 0
  });
}
function readConfigForm() {
  const data = {};
  for (const field of configFields) {
    let value = field.value;
    if (field.type === "number") value = Number(value);
    if (field.dataset.config === "models.smoking_model" && !value.trim()) value = null;
    setNested(data, field.dataset.config, value);
  }
  return data;
}
async function saveConfig() {
  const data = await request("/api/config", readConfigForm());
  showMessage(`Saved ${data.config_path}`);
}
function readLiveControls() {
  return {
    mode: $("liveMode").value,
    smoking_confidence: Number($("liveSmokingConfidence").value),
    overlays: $("overlays").checked,
    smoking_enabled: $("smokingEnabled").checked,
    smoking_paused: $("smokingPaused").checked,
    smoking_min_hits: Number($("smokingHits").value),
    smoking_clear_frames: Number($("smokingCooldown").value),
    snapshot_on_quit_smoking: $("snapshotOnFlag").checked,
    torch_level: Number($("torchLevel").value)
  };
}
function setLiveControls(data) {
  $("liveMode").value = data.mode;
  $("liveSmokingConfidence").value = data.smoking_confidence;
  $("overlays").checked = data.overlays;
  $("smokingEnabled").checked = data.smoking_enabled;
  $("smokingPaused").checked = data.smoking_paused;
  $("smokingHits").value = data.smoking_min_hits;
  $("smokingCooldown").value = data.smoking_clear_frames;
  $("snapshotOnFlag").checked = data.snapshot_on_quit_smoking;
  $("torchLevel").value = data.torch_level;
}
let liveControlsDirty = false;
for (const field of [
  $("liveMode"), $("liveSmokingConfidence"), $("overlays"), $("smokingEnabled"),
  $("smokingPaused"), $("smokingHits"), $("smokingCooldown"), $("snapshotOnFlag"),
  $("torchLevel")
]) {
  field.addEventListener("input", () => { liveControlsDirty = true; });
  field.addEventListener("change", () => { liveControlsDirty = true; });
}
function renderStatus(data) {
  $("state").textContent = data.running
    ? `Pipeline running (PID ${data.pid})`
    : data.returncode === null ? "Pipeline stopped" : `Pipeline stopped (exit ${data.returncode})`;
  $("selectRoi").disabled = !data.running;
  $("clearRoi").disabled = !data.running;
  $("nextTarget").disabled = !data.running;
  const preview = $("previewImage");
  if (!preview.dataset.resizeHandlerInstalled) {
    preview.addEventListener("load", () => {
      if (preview.naturalWidth && preview.naturalHeight) {
        preview.parentElement.style.aspectRatio =
          `${preview.naturalWidth} / ${preview.naturalHeight}`;
        resizePreviewCanvas();
      }
    });
    preview.dataset.resizeHandlerInstalled = "true";
  }
  if (data.running && data.preview_url) {
    $("previewState").textContent = "Live annotated preview";
    if (preview.dataset.previewUrl !== data.preview_url) {
      preview.dataset.previewUrl = data.preview_url;
      preview.src = data.preview_url;
    }
  } else {
    $("previewState").textContent = data.running
      ? "Starting browser preview…"
      : "Start the pipeline to view the live preview.";
    preview.removeAttribute("src");
    delete preview.dataset.previewUrl;
  }
  $("performance").textContent = data.performance
    ? Object.entries(data.performance).map(([key,value]) => `${key}: ${value}`).join(" | ")
    : "Waiting for performance data…";
  $("logs").textContent = data.logs.join("");
  if (!liveControlsDirty && data.live_controls && Object.keys(data.live_controls).length) {
    setLiveControls({...readLiveControls(), ...data.live_controls});
  }
  const events = $("events");
  events.replaceChildren();
  if (!data.events.length) {
    const empty = document.createElement("li");
    empty.textContent = "No events yet.";
    events.append(empty);
  }
  for (const item of data.events) {
    const li = document.createElement("li");
    const when = item.timestamp || "unknown time";
    li.textContent = `${when} — ${item.transition || "state"}; face ${item.face_id ?? "?"}; evidence ${(Number(item.accumulated_score) || 0).toFixed(2)}`;
    if (item.snapshot) {
      const link = document.createElement("a");
      link.href = `/media/${encodeURIComponent(item.snapshot.split(/[\\/]/).pop())}`;
      link.textContent = " snapshot";
      li.append(link);
    }
    events.append(li);
  }
  const snapshots = $("snapshots");
  snapshots.replaceChildren();
  if (!data.snapshots.length) {
    const empty = document.createElement("small");
    empty.textContent = "No snapshots yet.";
    snapshots.append(empty);
  }
  for (const name of data.snapshots) {
    const link = document.createElement("a");
    link.href = `/media/${encodeURIComponent(name)}`;
    link.target = "_blank";
    const image = document.createElement("img");
    image.src = link.href;
    image.alt = name;
    link.append(image, document.createTextNode(name));
    snapshots.append(link);
  }
}
async function refresh() {
  try { renderStatus(await request("/api/status")); }
  catch (error) { showMessage(error.message, true); }
}
async function action(button, callback) {
  button.disabled = true;
  try { await callback(); }
  catch (error) { showMessage(error.message, true); }
  finally { button.disabled = false; await refresh(); }
}
const previewCanvas = $("previewCanvas");
const previewContext = previewCanvas.getContext("2d");
let roiDrawing = false;
let roiStart = null;
let roiCurrent = null;
function resizePreviewCanvas() {
  const rect = previewCanvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  previewCanvas.width = Math.max(1, Math.round(rect.width * ratio));
  previewCanvas.height = Math.max(1, Math.round(rect.height * ratio));
  previewContext.setTransform(ratio, 0, 0, ratio, 0, 0);
}
function previewPoint(event) {
  const rect = previewCanvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(rect.width, event.clientX - rect.left)),
    y: Math.max(0, Math.min(rect.height, event.clientY - rect.top))
  };
}
function drawRoiSelection(point) {
  const rect = previewCanvas.getBoundingClientRect();
  previewContext.clearRect(0, 0, rect.width, rect.height);
  if (!roiStart || !point) return;
  const left = Math.min(roiStart.x, point.x);
  const top = Math.min(roiStart.y, point.y);
  const width = Math.abs(point.x - roiStart.x);
  const height = Math.abs(point.y - roiStart.y);
  previewContext.fillStyle = "rgba(80, 190, 255, .18)";
  previewContext.strokeStyle = "#50beff";
  previewContext.lineWidth = 2;
  previewContext.fillRect(left, top, width, height);
  previewContext.strokeRect(left, top, width, height);
}
function setRoiDrawing(enabled) {
  roiDrawing = enabled;
  roiStart = null;
  roiCurrent = null;
  previewCanvas.classList.toggle("selecting", enabled);
  const rect = previewCanvas.getBoundingClientRect();
  previewContext.clearRect(0, 0, rect.width, rect.height);
  $("selectRoi").textContent = enabled ? "Cancel ROI selection" : "Select ROI";
  showMessage(enabled ? "Drag a rectangle over the preview." : "");
}
previewCanvas.addEventListener("pointerdown", event => {
  if (!roiDrawing) return;
  event.preventDefault();
  roiStart = previewPoint(event);
  roiCurrent = roiStart;
  previewCanvas.setPointerCapture(event.pointerId);
  drawRoiSelection(roiCurrent);
});
previewCanvas.addEventListener("pointermove", event => {
  if (!roiDrawing || !roiStart) return;
  roiCurrent = previewPoint(event);
  drawRoiSelection(roiCurrent);
});
previewCanvas.addEventListener("pointerup", event => {
  if (!roiDrawing || !roiStart) return;
  roiCurrent = previewPoint(event);
  const rect = previewCanvas.getBoundingClientRect();
  const left = Math.min(roiStart.x, roiCurrent.x) / rect.width;
  const top = Math.min(roiStart.y, roiCurrent.y) / rect.height;
  const width = Math.abs(roiCurrent.x - roiStart.x) / rect.width;
  const height = Math.abs(roiCurrent.y - roiStart.y) / rect.height;
  setRoiDrawing(false);
  if (width <= 0 || height <= 0) {
    showMessage("Draw a non-empty ROI rectangle.", true);
    return;
  }
  action($("selectRoi"), async () => {
    await request("/api/control", {roi_selection:[left, top, width, height]});
    showMessage("ROI selected.");
  });
});
previewCanvas.addEventListener("pointercancel", () => setRoiDrawing(false));
window.addEventListener("resize", resizePreviewCanvas);
resizePreviewCanvas();
$("selectRoi").onclick = () => setRoiDrawing(!roiDrawing);
$("clearRoi").onclick = () => action($("clearRoi"), async () => {
  const data = await request("/api/control", {roi_clear:true});
  showMessage(data.message);
});
$("nextTarget").onclick = () => action($("nextTarget"), async () => {
  const data = await request("/api/control", {target_cycle:true});
  showMessage(data.message);
});
$("saveConfig").onclick = () => action($("saveConfig"), saveConfig);
$("start").onclick = () => action($("start"), async () => {
  await saveConfig();
  const data = await request("/api/start", {});
  liveControlsDirty = false;
  showMessage(data.message);
});
$("stop").onclick = () => action($("stop"), async () => {
  const data = await request("/api/stop", {});
  showMessage(data.message);
});
$("applyLive").onclick = () => action($("applyLive"), async () => {
  const controls = readLiveControls();
  const data = await request("/api/control", controls);
  liveControlsDirty = JSON.stringify(readLiveControls()) !== JSON.stringify(controls);
  showMessage(data.message);
});
$("saveSnapshot").onclick = () => action($("saveSnapshot"), async () => {
  const data = await request("/api/control", {save_snapshot:true});
  showMessage(data.message);
});
$("resetSmoking").onclick = () => action($("resetSmoking"), async () => {
  const data = await request("/api/control", {smoking_reset:true});
  showMessage(data.message);
});
(async () => {
  try { await loadConfig(); await refresh(); setInterval(refresh, 2000); }
  catch (error) { showMessage(error.message, true); }
})();
</script>
</body>
</html>"""


def _section(document: dict[str, Any], name: str) -> dict[str, Any]:
    value = document.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{name}' must be a mapping")
    return value


def _read_document(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return value


def _form_config(config: PipelineConfig) -> dict[str, Any]:
    return {
        "mode": config.mode,
        "stream": {
            "url": config.stream.url,
            "connect_timeout": config.stream.connect_timeout,
            "read_timeout": config.stream.read_timeout,
            "reconnect_delay": config.stream.reconnect_delay,
        },
        "models": {
            "face_backend": config.face_backend,
            "yunet_model": config.yunet_model,
            "smoking_model": config.smoking_model,
            "smoking_confidence": config.smoking_confidence,
        },
        "intervals": {
            "face": config.face_detection_interval,
            "smoking": config.smoking_detection_interval,
        },
        "snapshots": {"directory": config.snapshot_dir},
    }


def _number(value: Any, field: str, *, minimum: float, maximum: float | None = None) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be numeric")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be numeric") from error
    if not math.isfinite(parsed) or parsed < minimum or (
        maximum is not None and parsed > maximum
    ):
        bounds = f"{minimum} to {maximum}" if maximum is not None else f"at least {minimum}"
        raise ValueError(f"{field} must be {bounds}")
    return parsed


def _normalize_control_command(command: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "mode", "smoking_confidence", "overlays", "save_snapshot", "smoking_enabled",
        "smoking_paused", "smoking_min_hits", "smoking_clear_frames",
        "smoking_reset", "snapshot_on_quit_smoking", "torch_level",
        "roi_selection", "roi_clear", "target_cycle",
    }
    unknown = set(command) - allowed
    if unknown:
        raise ValueError(f"Unknown live control(s): {', '.join(sorted(unknown))}")
    normalized: dict[str, Any] = {}
    if "mode" in command:
        mode = command["mode"]
        if not isinstance(mode, str) or mode not in {"face", "smoking"}:
            raise ValueError("mode must be face or smoking")
        normalized["mode"] = mode
    if "smoking_confidence" in command:
        normalized["smoking_confidence"] = _number(
            command["smoking_confidence"], "smoking_confidence", minimum=0.01, maximum=0.99
        )
    if "roi_selection" in command:
        selection = command["roi_selection"]
        if not isinstance(selection, (list, tuple)) or len(selection) != 4:
            raise ValueError("roi_selection must contain four normalized numbers")
        values = [
            _number(value, f"roi_selection[{index}]", minimum=0, maximum=1)
            for index, value in enumerate(selection)
        ]
        x, y, width, height = values
        if width <= 0 or height <= 0 or x + width > 1 or y + height > 1:
            raise ValueError("roi_selection must fit inside the preview")
        normalized["roi_selection"] = values
    for name in (
        "overlays", "save_snapshot", "smoking_enabled", "smoking_paused",
        "smoking_reset", "snapshot_on_quit_smoking", "roi_clear", "target_cycle",
    ):
        if name in command:
            if type(command[name]) is not bool:
                raise ValueError(f"{name} must be a boolean")
            normalized[name] = command[name]
    for name, minimum, maximum in (
        ("smoking_min_hits", 1, 10),
        ("smoking_clear_frames", 1, 60),
        ("torch_level", 0, 100),
    ):
        if name in command:
            value = command[name]
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
            normalized[name] = value
    if not normalized:
        raise ValueError("At least one live control is required")
    return normalized


class PipelineProcess:
    def __init__(self, root: Path, config_path: Path) -> None:
        self.root = root
        self.config_path = config_path
        self.process: subprocess.Popen[str] | None = None
        self._lock = threading.RLock()
        self._logs: deque[str] = deque(maxlen=80)
        self._performance: dict[str, str] = {}
        self._live_controls: dict[str, Any] = {}
        self._reader: threading.Thread | None = None
        self._preview_url: str | None = None

    def config(self) -> dict[str, Any]:
        return _form_config(load_config(self.config_path))

    def save_config(self, document: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._is_running():
                raise RuntimeError("Stop the pipeline before saving configuration")
            if not isinstance(document, dict):
                raise ValueError("Configuration must be a JSON object")
            stream = _section(document, "stream")
            models = _section(document, "models")
            intervals = _section(document, "intervals")
            snapshots = _section(document, "snapshots")
            if document.get("mode") not in {"face", "smoking"}:
                raise ValueError("mode must be face or smoking")

            raw = _read_document(self.config_path)
            raw["mode"] = document["mode"]
            for section_name, incoming in (
                ("stream", stream),
                ("models", models),
                ("intervals", intervals),
                ("snapshots", snapshots),
            ):
                existing = _section(raw, section_name)
                existing.update(incoming)
                raw[section_name] = existing
            raw["models"].pop("cup_model", None)
            raw["models"].pop("cup_confidence", None)
            raw["intervals"].pop("cup", None)

            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            original_mode = (
                self.config_path.stat().st_mode & 0o777
                if self.config_path.exists()
                else 0o644
            )
            temp_name = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.config_path.parent,
                    prefix=f".{self.config_path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    temp_name = handle.name
                    yaml.safe_dump(raw, handle, sort_keys=False, allow_unicode=True)
                os.chmod(temp_name, original_mode)
                validated = load_config(temp_name)
                os.replace(temp_name, self.config_path)
            finally:
                if temp_name is not None and os.path.exists(temp_name):
                    os.unlink(temp_name)
            return _form_config(validated)

    def _is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self) -> int:
        with self._lock:
            if self._is_running():
                raise RuntimeError("The pipeline is already running")
            config = load_config(self.config_path)
            command = [
                sys.executable,
                "-u",
                str(self.root / "python" / "detection_pipeline.py"),
                "--config",
                str(self.config_path),
                "--snapshot-dir",
                config.snapshot_dir,
                "--control-stdin",
                "--web-preview",
            ]
            process = subprocess.Popen(
                command,
                cwd=self.root,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            self.process = process
            self._logs.clear()
            self._performance.clear()
            self._preview_url = None
            self._live_controls = {
                "mode": config.mode,
                "smoking_confidence": config.smoking_confidence,
                "overlays": True,
                "smoking_enabled": True,
                "smoking_paused": False,
                "smoking_min_hits": 5,
                "smoking_clear_frames": 20,
                "snapshot_on_quit_smoking": True,
                "torch_level": 0,
            }
            self._reader = threading.Thread(
                target=self._read_output,
                args=(process,),
                name="peekaboo-pipeline-log",
                daemon=True,
            )
            self._reader.start()
            return process.pid

    def _read_output(self, process: subprocess.Popen[str]) -> None:
        if process.stdout is None:
            return
        for line in process.stdout:
            with self._lock:
                self._logs.append(line)
                if line.startswith("preview_url="):
                    self._preview_url = line.partition("=")[2].strip()
                if line.startswith("performance "):
                    values = {}
                    for item in line.split()[1:]:
                        if "=" in item:
                            key, value = item.split("=", 1)
                            values[key] = value
                    self._performance = values

    def send_control(self, command: dict[str, Any]) -> None:
        normalized = _normalize_control_command(command)
        with self._lock:
            process = self.process
            if process is None or process.poll() is not None or process.stdin is None:
                raise RuntimeError("Start the pipeline before sending live controls")
            try:
                process.stdin.write(json.dumps(normalized, allow_nan=False) + "\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                raise RuntimeError(f"Could not send controls to the pipeline: {error}") from error
            for name, value in normalized.items():
                if name not in {
                    "save_snapshot",
                    "smoking_reset",
                    "roi_selection",
                    "roi_clear",
                    "target_cycle",
                }:
                    self._live_controls[name] = value

    def stop(self) -> str:
        with self._lock:
            process = self.process
            if process is None or process.poll() is not None:
                return "Pipeline is already stopped"
        message = "Pipeline stopped"
        try:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2.0)
                message = "Pipeline killed after graceful shutdown timed out"
            else:
                message = "Pipeline terminated after graceful shutdown timed out"
        except ProcessLookupError:
            pass
        if process.stdin is not None:
            process.stdin.close()
        return message

    def status(self) -> dict[str, Any]:
        with self._lock:
            process = self.process
            running = process is not None and process.poll() is None
            return {
                "running": running,
                "pid": process.pid if running and process is not None else None,
                "returncode": process.returncode if process is not None and not running else None,
                "performance": dict(self._performance),
                "logs": list(self._logs)[-30:],
                "live_controls": dict(self._live_controls),
                "preview_url": self._preview_url if running else None,
            }

    def _snapshot_directory(self) -> Path:
        directory = Path(load_config(self.config_path).snapshot_dir)
        return directory if directory.is_absolute() else self.root / directory

    def snapshots(self) -> list[str]:
        paths = sorted(
            self._snapshot_directory().glob("snapshot_*.jpg"),
            key=lambda path: path.name,
            reverse=True,
        )
        return [path.name for path in paths[:12]]

    def events(self) -> list[dict[str, Any]]:
        path = self._snapshot_directory() / "smoking_events.jsonl"
        if not path.is_file():
            return []
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 64 * 1024))
            lines = handle.read().splitlines()[-20:]
        events = []
        for line in lines:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                events.append(item)
        return list(reversed(events))

    def read_snapshot(self, name: str) -> bytes:
        if Path(name).name != name or not name.startswith("snapshot_") or not name.endswith(".jpg"):
            raise FileNotFoundError(name)
        directory = self._snapshot_directory().resolve()
        path = (directory / name).resolve(strict=True)
        if path.parent != directory:
            raise FileNotFoundError(name)
        return path.read_bytes()


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address: tuple[str, int], process: PipelineProcess) -> None:
        self.process_manager = process
        super().__init__(address, DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def _is_local_host(self) -> bool:
        host = self.headers.get("Host", "").split(":", 1)[0].strip("[]")
        return host in {"127.0.0.1", "localhost"}

    def _send(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, status: int, value: dict[str, Any]) -> None:
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", body)

    def _request_json(self) -> dict[str, Any]:
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Content-Type must be application/json")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise ValueError("Invalid Content-Length") from error
        if length < 1 or length > MAX_REQUEST_BYTES:
            raise ValueError(f"Request body must be between 1 and {MAX_REQUEST_BYTES} bytes")
        try:
            value = json.loads(self.rfile.read(length))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON: {error}") from error
        if not isinstance(value, dict):
            raise ValueError("Request body must be a JSON object")
        return value

    def do_GET(self) -> None:
        if not self._is_local_host():
            self._json(403, {"error": "Only local browser requests are allowed"})
            return
        path = urlsplit(self.path).path
        try:
            if path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
            elif path == "/api/config":
                self._json(200, self.server.process_manager.config())
            elif path == "/api/status":
                status = self.server.process_manager.status()
                status["snapshots"] = self.server.process_manager.snapshots()
                status["events"] = self.server.process_manager.events()
                self._json(200, status)
            elif path.startswith("/media/"):
                name = unquote(path[len("/media/"):])
                self._send(200, "image/jpeg", self.server.process_manager.read_snapshot(name))
            else:
                self._json(404, {"error": "Not found"})
        except (OSError, ValueError) as error:
            self._json(500, {"error": str(error)})

    def do_POST(self) -> None:
        if not self._is_local_host():
            self._json(403, {"error": "Only local browser requests are allowed"})
            return
        path = urlsplit(self.path).path
        try:
            if path == "/api/config":
                result = self.server.process_manager.save_config(self._request_json())
                self._json(200, {"message": "Configuration saved", "config_path": str(self.server.process_manager.config_path), **result})
            elif path == "/api/start":
                pid = self.server.process_manager.start()
                self._json(200, {"message": f"Pipeline started (PID {pid})", "pid": pid})
            elif path == "/api/stop":
                self._json(200, {"message": self.server.process_manager.stop()})
            elif path == "/api/control":
                self.server.process_manager.send_control(self._request_json())
                self._json(202, {"message": "Live control command sent"})
            else:
                self._json(404, {"error": "Not found"})
        except ValueError as error:
            self._json(400, {"error": str(error)})
        except RuntimeError as error:
            self._json(409, {"error": str(error)})
        except (OSError, subprocess.SubprocessError) as error:
            self._json(500, {"error": str(error)})

    def log_message(self, format: str, *args: object) -> None:
        sys.stderr.write(f"control_panel: {format % args}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    config_path = args.config.resolve()
    manager = PipelineProcess(ROOT, config_path)
    manager.config()
    server = DashboardServer(("127.0.0.1", args.port), manager)
    address = f"http://127.0.0.1:{args.port}/"
    print(f"Peekaboo control panel: {address}", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping control panel", flush=True)
    finally:
        manager.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
