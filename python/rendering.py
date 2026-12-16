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


SMOKING_LABELS = {
    "cigar",
    "cigarette",
    "smoke",
    "smoking",
    "smoking-cue",
    "smoking_cue",
    "smooking",
}


def draw_detections(
    frame: np.ndarray,
    detections: Iterable,
    selected_target: tuple[str, int | str | None] | None = None,
) -> list[tuple[str, tuple[int, int], tuple[int, int]]]:
    height, width = frame.shape[:2]
    _draw_crosshair(frame, (width // 2, height // 2), (255, 255, 255))
    targets = []
    colors = {
        "face": (255, 160, 0),
        "cup": (0, 210, 0),
        "cigarette": (0, 165, 255),
        "cigar": (0, 165, 255),
        "smoke": (255, 220, 0),
        "smoking": (0, 80, 255),
        "smoking_cue": (0, 80, 255),
        "smoking-cue": (0, 80, 255),
        "smooking": (0, 80, 255),
    }
    for detection in detections:
        x, y, box_width, box_height = detection.bbox
        center = detection.center
        offset = _relative_offset((width, height), center)
        key = (detection.label, detection.track_id)
        selected = key == selected_target
        color = (0, 220, 255) if selected else colors.get(detection.label, (0, 255, 255))
        thickness = 3 if selected else 2
        cv2.rectangle(frame, (x, y), (x + box_width, y + box_height), color, thickness)
        _draw_crosshair(frame, center, color)
        if detection.label == "face":
            identity = f"FACE ID {detection.track_id}" if detection.track_id is not None else "FACE"
        elif detection.label in SMOKING_LABELS and detection.track_id is not None:
            identity = f"{detection.label.upper()} | FACE {detection.track_id}"
        elif detection.track_id is not None:
            identity = f"{detection.label.upper()} ID {detection.track_id}"
        else:
            identity = detection.label.upper()
        label = f"{identity}  DET {detection.confidence:.2f}"
        if selected:
            label = f"SELECTED  {label}"
        label_y = max(18, y - 8)
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
        )
        label_x = min(max(0, x), max(0, width - text_width - 8))
        cv2.rectangle(
            frame,
            (label_x, max(0, label_y - text_height - 5)),
            (min(width - 1, label_x + text_width + 8), min(height - 1, label_y + baseline)),
            (18, 18, 18),
            -1,
        )
        cv2.putText(
            frame,
            label,
            (label_x + 4, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
        targets.append((detection.label, center, offset))
    return targets


def draw_quit_smoking_overlay(frame: np.ndarray, smoking_flag: bool) -> None:
    if not smoking_flag:
        return
    height, width = frame.shape[:2]
    banner_width = min(width, max(180, width // 3))
    banner_height = min(height, 42)
    x0 = max(0, width - banner_width - 8)
    y0 = 8
    cv2.rectangle(frame, (x0, y0), (width - 1, min(height - 1, y0 + banner_height)), (0, 0, 180), -1)
    cv2.putText(
        frame,
        "SMOKING FLAG ACTIVE",
        (x0 + 8, min(height - 5, y0 + 28)),
        cv2.FONT_HERSHEY_DUPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_roi(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    status,
    tracker_id: str,
    *,
    selected: bool = False,
) -> tuple[str, tuple[int, int], tuple[int, int]] | None:
    if bbox is None:
        return None
    height, width = frame.shape[:2]
    x, y, box_width, box_height = bbox
    center = (x + box_width // 2, y + box_height // 2)
    offset = _relative_offset((width, height), center)
    if status.value == "LOST":
        color = (0, 0, 255)
    elif status.value == "DETECTED":
        color = (0, 220, 0)
    else:
        color = (0, 165, 255)
    if selected:
        color = (0, 220, 255)
    cv2.rectangle(frame, (x, y), (x + box_width, y + box_height), color, 3 if selected else 2)
    _draw_crosshair(frame, center, color)
    label = f"{'SELECTED  ' if selected else ''}{tracker_id} {status.value}"
    cv2.putText(frame, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return tracker_id, center, offset


def draw_status_panel(
    frame: np.ndarray,
    lines: Iterable[str],
    *,
    accent: tuple[int, int, int] = (0, 200, 0),
    accent_line: int = 0,
    history_lines: Iterable[str] = (),
) -> None:
    """Draw compact system status and optional recent-event history."""
    height, width = frame.shape[:2]
    status = list(lines)
    history = list(history_lines)
    if not status and not history:
        return
    status = status[:8]
    history = history[-5:]
    line_height = 21
    panel_lines = len(status) + (len(history) + 1 if history else 0)
    panel_height = min(height, 12 + panel_lines * line_height)
    panel_width = min(width, max(280, min(390, width - 16)))
    x0, y0 = 8, 8
    x1, y1 = min(width, x0 + panel_width), min(height, y0 + panel_height)
    panel = frame[y0:y1, x0:x1]
    if panel.size:
        shade = np.full_like(panel, (16, 20, 24))
        cv2.addWeighted(shade, 0.64, panel, 0.36, 0, panel)
    y = y0 + 20
    for index, line in enumerate(status):
        color = accent if index == accent_line else (235, 240, 240)
        cv2.putText(
            frame, line[:52], (x0 + 9, y), cv2.FONT_HERSHEY_SIMPLEX,
            0.48, color, 1, cv2.LINE_AA,
        )
        y += line_height
    if history:
        cv2.putText(
            frame, "RECENT EVENTS (H TO HIDE)", (x0 + 9, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 210, 255), 1, cv2.LINE_AA,
        )
        y += line_height
        for line in history:
            cv2.putText(
                frame, line[:52], (x0 + 9, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.43, (220, 220, 220), 1, cv2.LINE_AA,
            )
            y += line_height
