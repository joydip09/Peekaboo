"""Centralized YAML configuration for the Peekaboo PC pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class StreamConfig:
    url: str = "http://192.168.10.93/stream"
    connect_timeout: float = 5.0
    read_timeout: float = 5.0
    reconnect_delay: float = 1.0


@dataclass(frozen=True)
class PipelineConfig:
    mode: str = "both"
    face_backend: str = "haar"
    yunet_model: str = "models/face_detection_yunet_2023mar.onnx"
    cup_model: str = "yolo11n.pt"
    cup_confidence: float = 0.50
    smoking_model: str | None = "models/best.onnx"
    smoking_confidence: float = 0.55
    face_detection_interval: int = 1
    cup_detection_interval: int = 1
    smoking_detection_interval: int = 1
    stream: StreamConfig = StreamConfig()


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    return value if isinstance(value, dict) else {}


def load_config(path: str | Path = "config.yaml") -> PipelineConfig:
    config_path = Path(path)
    raw: dict[str, Any] = {}
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"Configuration root must be a mapping: {config_path}")
            raw = loaded
    stream = _section(raw, "stream")
    models = _section(raw, "models")
    intervals = _section(raw, "intervals")
    return PipelineConfig(
        mode=str(raw.get("mode", "both")),
        face_backend=str(models.get("face_backend", "haar")),
        yunet_model=str(models.get("yunet_model", "models/face_detection_yunet_2023mar.onnx")),
        cup_model=str(models.get("cup_model", "yolo11n.pt")),
        cup_confidence=float(models.get("cup_confidence", 0.50)),
        smoking_model=models.get("smoking_model", "models/best.onnx"),
        smoking_confidence=float(models.get("smoking_confidence", 0.55)),
        face_detection_interval=max(1, int(intervals.get("face", 1))),
        cup_detection_interval=max(1, int(intervals.get("cup", 1))),
        smoking_detection_interval=max(1, int(intervals.get("smoking", 1))),
        stream=StreamConfig(
            url=str(stream.get("url", "http://192.168.10.93/stream")),
            connect_timeout=float(stream.get("connect_timeout", 5.0)),
            read_timeout=float(stream.get("read_timeout", 5.0)),
            reconnect_delay=float(stream.get("reconnect_delay", 1.0)),
        ),
    )
