"""OpenCV rendering helpers kept separate from detector and tracker logic."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def _relative_offset(frame_size: tuple[int, int], center: tuple[int, int]) -> tuple[int, int]:
    width, height = frame_size
    return center[0] - width // 2, center[1] - height // 2


def _draw_crosshair(image: np.ndarray, center: tuple[int, int], color: tuple[int, int, int]) -> None:
    cv2.drawMarker(image, center, color, cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, detections: Iterable) -> list[tuple[str, tuple[int, int], tuple[int, int]]]:
    height, width = frame.shape[:2]
    _draw_crosshair(frame, (width // 2, height // 2), (255, 255, 255))
    targets = []
    colors = {"face": (255, 160, 0), "cup": (0, 210, 0)}
    for detection in detections:
        x, y, box_width, box_height = detection.bbox
        center = detection.center
        offset = _relative_offset((width, height), center)
        color = colors.get(detection.label, (0, 255, 255))
        cv2.rectangle(frame, (x, y), (x + box_width, y + box_height), color, 2)
        _draw_crosshair(frame, center, color)
        prefix = (
            f"{detection.label}#{detection.track_id} "
            if detection.track_id is not None else f"{detection.label} "
        )
        label = prefix + (
            f"{detection.confidence:.2f} ({center[0]},{center[1]}) "
            f"d=({offset[0]},{offset[1]})"
        )
        cv2.putText(frame, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        targets.append((detection.label, center, offset))
    return targets


def draw_quit_smoking_overlay(frame: np.ndarray, smoking_flag: bool) -> None:
    if not smoking_flag:
        return
    height, width = frame.shape[:2]
    banner_height = max(56, min(100, height // 5))
    cv2.rectangle(frame, (0, 0), (width, banner_height), (0, 0, 180), -1)
    cv2.putText(
        frame, "QUIT SMOKING", (max(12, width // 2 - 150), max(42, banner_height - 24)),
        cv2.FONT_HERSHEY_DUPLEX, max(0.8, min(1.5, width / 500.0)),
        (255, 255, 255), 3, cv2.LINE_AA,
    )


def draw_roi(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    status,
    tracker_id: str,
) -> tuple[str, tuple[int, int], tuple[int, int]] | None:
    if bbox is None:
        return None
    height, width = frame.shape[:2]
    x, y, box_width, box_height = bbox
    center = (x + box_width // 2, y + box_height // 2)
    offset = _relative_offset((width, height), center)
    color = (0, 165, 255) if status.value != "LOST" else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x + box_width, y + box_height), color, 2)
    _draw_crosshair(frame, center, color)
    label = f"{tracker_id} {status.value} ({center[0]},{center[1]}) d=({offset[0]},{offset[1]})"
    cv2.putText(frame, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return tracker_id, center, offset
