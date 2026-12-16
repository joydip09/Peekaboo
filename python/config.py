"""Centralized YAML configuration for the Peekaboo PC pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{name}' must be a mapping")
    return value


def _number(
    value: Any,
    field: str,
    *,
    minimum: float,
    maximum: float | None = None,
    minimum_exclusive: bool = False,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Configuration value '{field}' must be numeric")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Configuration value '{field}' must be numeric") from error
    below_minimum = parsed <= minimum if minimum_exclusive else parsed < minimum
    if not math.isfinite(parsed) or below_minimum or (
        maximum is not None and parsed > maximum
    ):
        if maximum is not None:
            bounds = f"between {minimum} and {maximum}"
        elif minimum_exclusive:
            bounds = f"greater than {minimum}"
        else:
            bounds = f"at least {minimum}"
        raise ValueError(f"Configuration value '{field}' must be {bounds}")
    return parsed


def _interval(value: Any, field: str) -> int:
    parsed = _number(value, field, minimum=1)
    if not parsed.is_integer():
        raise ValueError(f"Configuration value '{field}' must be a positive integer")
    return int(parsed)


def _required_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Configuration value '{field}' must be a non-empty string")
    return value.strip()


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
    mode = _required_string(raw.get("mode", "both"), "mode")
    if mode not in {"face", "cup", "both", "smoking"}:
        raise ValueError(f"Configuration value 'mode' is unsupported: {mode}")
    face_backend = _required_string(models.get("face_backend", "haar"), "models.face_backend")
    if face_backend not in {"haar", "yunet"}:
        raise ValueError(f"Configuration value 'models.face_backend' is unsupported: {face_backend}")
    stream_url = _required_string(
        stream.get("url", "http://192.168.10.93/stream"), "stream.url"
    )
    parsed_url = urlparse(stream_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("Configuration value 'stream.url' must be an HTTP(S) URL")
    smoking_model = models.get("smoking_model", "models/best.onnx")
    if smoking_model is not None:
        smoking_model = _required_string(smoking_model, "models.smoking_model")
    return PipelineConfig(
        mode=mode,
        face_backend=face_backend,
        yunet_model=_required_string(
            models.get("yunet_model", "models/face_detection_yunet_2023mar.onnx"),
            "models.yunet_model",
        ),
        cup_model=_required_string(models.get("cup_model", "yolo11n.pt"), "models.cup_model"),
        cup_confidence=_number(
            models.get("cup_confidence", 0.50), "models.cup_confidence", minimum=0, maximum=1
        ),
        smoking_model=smoking_model,
        smoking_confidence=_number(
            models.get("smoking_confidence", 0.55),
            "models.smoking_confidence",
            minimum=0,
            maximum=1,
        ),
        face_detection_interval=_interval(intervals.get("face", 1), "intervals.face"),
        cup_detection_interval=_interval(intervals.get("cup", 1), "intervals.cup"),
        smoking_detection_interval=_interval(
            intervals.get("smoking", 1), "intervals.smoking"
        ),
        stream=StreamConfig(
            url=stream_url,
            connect_timeout=_number(
                stream.get("connect_timeout", 5.0), "stream.connect_timeout",
                minimum=0, minimum_exclusive=True,
            ),
            read_timeout=_number(
                stream.get("read_timeout", 5.0), "stream.read_timeout",
                minimum=0, minimum_exclusive=True,
            ),
            reconnect_delay=_number(
                stream.get("reconnect_delay", 1.0), "stream.reconnect_delay", minimum=0,
            ),
        ),
    )
