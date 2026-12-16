"""PC-side smoking/cigarette cues constrained to detected face context.

This module never changes the ESP32-CAM firmware. It accepts the existing face
 detections and searches only the mouth/upper-torso context for an optional
fine-tuned YOLO model. Without custom weights it uses a deliberately modest
OpenCV temporal smoke/plume heuristic; that fallback is a cue detector, not a
medical or definitive smoking classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import warnings
import logging
import math
import time

import cv2
import numpy as np


LOGGER = logging.getLogger(__name__)

try:
    from .detection_types import Detection
except ImportError:  # Allow direct module execution from the python directory.
    from detection_types import Detection


@dataclass(frozen=True)
class SmokingDetection:
    label: str  # cigarette, smoke, or smoking_cue
    bbox: tuple[int, int, int, int]
    confidence: float
    score: float
    face_id: int
    track_id: int | None = None
    evidence_type: str = "object"


@dataclass(frozen=True)
class SmokingFaceTrack:
    track_id: int
    bbox: tuple[int, int, int, int]
    confidence: float


@dataclass(frozen=True)
class SmokingFrameResult:
    face_tracks: tuple[SmokingFaceTrack, ...]
    detections: tuple[SmokingDetection, ...]
    states: tuple["SmokingState", ...] = ()
    smoking_flag: bool = False


@dataclass(frozen=True)
class SmokingState:
    face_id: int
    smoking_flag: bool
    hits: int
    missed_frames: int
    evidence_score: float
    accumulated_score: float = 0.0
    object_score: float = 0.0
    motion_score: float = 0.0
    behavior_score: float = 0.0
    last_evidence_at: float | None = None
    last_update_at: float | None = None


class SmokingStateController:
    """Debounce smoking evidence independently for each tracked face."""

    def __init__(
        self,
        *,
        min_hits: int = 3,
        clear_after_frames: int = 12,
        trigger_threshold: float = 2.2,
        decay_seconds: float = 2.0,
        clear_after_seconds: float = 3.0,
        on_state_change=None,
    ) -> None:
        if min_hits < 1 or clear_after_frames < 1:
            raise ValueError("min_hits and clear_after_frames must be positive")
        self.min_hits = min_hits
        self.clear_after_frames = clear_after_frames
        self.trigger_threshold = max(0.0, float(trigger_threshold))
        self.decay_seconds = max(0.01, float(decay_seconds))
        self.clear_after_seconds = max(0.01, float(clear_after_seconds))
        self.on_state_change = on_state_change
        self._states: dict[int, SmokingState] = {}

    def update(
        self,
        face_id: int,
        evidence_score: float | None = None,
        *,
        object_score: float = 0.0,
        motion_score: float = 0.0,
        behavior_score: float = 0.0,
        evidence_observed: bool = True,
        now: float | None = None,
    ) -> SmokingState:
        now = time.monotonic() if now is None else float(now)
        previous = self._states.get(face_id, SmokingState(face_id, False, 0, 0, 0.0))
        legacy_evidence = evidence_score is not None and not any(
            (object_score, motion_score, behavior_score)
        )
        if legacy_evidence:
            object_score = float(evidence_score if evidence_score is not None else 0.0)
        object_score = max(0.0, float(object_score))
        motion_score = max(0.0, float(motion_score))
        behavior_score = max(0.0, float(behavior_score))
        weighted_score = (
            0.65 * object_score + 0.20 * motion_score + 0.15 * behavior_score
        )
        has_evidence = weighted_score > 0.0
        decay_origin = previous.last_update_at or previous.last_evidence_at
        elapsed = 0.0 if decay_origin is None else max(0.0, now - decay_origin)
        accumulated = previous.accumulated_score * math.exp(-elapsed / self.decay_seconds)
        if not evidence_observed:
            time_expired = (
                previous.last_evidence_at is not None
                and now - previous.last_evidence_at >= self.clear_after_seconds
            )
            flag = previous.smoking_flag and not time_expired
            hits = previous.hits
            missed = previous.missed_frames
            score = 0.0
            object_score = motion_score = behavior_score = 0.0
            last_evidence_at = previous.last_evidence_at
            if time_expired:
                hits = 0
                accumulated = 0.0
        elif has_evidence:
            accumulated += weighted_score
            hits = previous.hits + 1
            missed = 0
            score = weighted_score
            last_evidence_at = now
            flag = previous.smoking_flag or (
                hits >= self.min_hits
                and (legacy_evidence or accumulated >= self.trigger_threshold)
            )
        else:
            hits = previous.hits if previous.smoking_flag else 0
            missed = previous.missed_frames + 1
            score = 0.0
            time_expired = (
                previous.last_evidence_at is not None
                and now - previous.last_evidence_at >= self.clear_after_seconds
            )
            flag = previous.smoking_flag and missed < self.clear_after_frames and not time_expired
            if not flag:
                hits = 0
                accumulated = 0.0
            last_evidence_at = previous.last_evidence_at

        current = SmokingState(
            face_id, flag, hits, missed, score, accumulated,
            object_score, motion_score, behavior_score, last_evidence_at, now,
        )
        self._states[face_id] = current
        if current.smoking_flag != previous.smoking_flag:
            LOGGER.info(
                "smoking_flag_change face_id=%s smoking_flag=%s hits=%s missed_frames=%s "
                "score=%.3f accumulated=%.3f object=%.3f motion=%.3f behavior=%.3f",
                face_id, current.smoking_flag, current.hits, current.missed_frames,
                current.evidence_score, current.accumulated_score, current.object_score,
                current.motion_score, current.behavior_score,
            )
            if self.on_state_change is not None:
                self.on_state_change((face_id, previous.smoking_flag, current.smoking_flag))
        return current

    def forget(self, active_face_ids: set[int]) -> None:
        for face_id in set(self._states) - active_face_ids:
            self._states.pop(face_id, None)

    def configure(self, *, min_hits: int | None = None, clear_after_frames: int | None = None) -> None:
        if min_hits is not None:
            self.min_hits = max(1, int(min_hits))
        if clear_after_frames is not None:
            self.clear_after_frames = max(1, int(clear_after_frames))

    def reset(self) -> None:
        self._states.clear()


def context_region(
    frame_shape: tuple[int, int], face_bbox: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    """Return clipped face/hand-to-mouth/upper-torso context as x,y,w,h."""

    frame_height, frame_width = frame_shape
    x, y, width, height = face_bbox
    left = max(0, int(round(x - 0.8 * width)))
    top = max(0, int(round(y + 0.3 * height)))
    right = min(frame_width, int(round(x + 1.8 * width)))
    bottom = min(frame_height, int(round(y + 3.2 * height)))
    return left, top, max(1, right - left), max(1, bottom - top)


def _iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


class FaceContextTracker:
    """Assign stable IDs to face detections using IoU association."""

    def __init__(self, iou_threshold: float = 0.25) -> None:
        self.iou_threshold = iou_threshold
        self._next_id = 1
        self._tracks: dict[int, SmokingFaceTrack] = {}

    def update(self, faces: Iterable[Detection]) -> list[SmokingFaceTrack]:
        candidates = list(faces)
        unmatched = set(self._tracks)
        updated: list[SmokingFaceTrack] = []
        for face in candidates:
            best_id = None
            best_iou = self.iou_threshold
            for track_id in unmatched:
                overlap = _iou(face.bbox, self._tracks[track_id].bbox)
                if overlap > best_iou:
                    best_id, best_iou = track_id, overlap
            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
            else:
                unmatched.remove(best_id)
            track = SmokingFaceTrack(best_id, face.bbox, face.confidence)
            self._tracks[best_id] = track
            updated.append(track)
        # Drop faces that disappeared; a later reappearance gets a new ID.
        for track_id in unmatched:
            self._tracks.pop(track_id, None)
        return updated


class SmokingDetector:
    """Custom-model smoking detector with an OpenCV motion/plume fallback."""

    LABELS = {
        "cigarette", "cigar", "smoke", "smoking", "smooking",
        "smoking_cue", "smoking-cue",
    }

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        confidence: float = 0.55,
        motion_threshold: float = 0.06,
        min_hits: int = 5,
        clear_after_frames: int = 20,
        trigger_threshold: float = 1.5,
        decay_seconds: float = 2.0,
        clear_after_seconds: float = 3.0,
        on_state_change=None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.confidence = confidence
        self.motion_threshold = motion_threshold
        self.faces = FaceContextTracker()
        self._previous_gray: dict[int, np.ndarray] = {}
        self._motion_streak: dict[int, int] = {}
        self.last_detections: tuple[SmokingDetection, ...] | None = None
        self.state = SmokingStateController(
            min_hits=min_hits,
            clear_after_frames=clear_after_frames,
            trigger_threshold=trigger_threshold,
            decay_seconds=decay_seconds,
            clear_after_seconds=clear_after_seconds,
            on_state_change=on_state_change,
        )
        self.model = None
        self.class_names: dict[int, str] = {}
        self._motion_kernel = np.ones((3, 3), np.uint8)
        self._model_failure_reported = False
        if self.model_path is None:
            warnings.warn(
                "No smoking model weights configured; using the OpenCV motion/plume fallback.",
                RuntimeWarning,
                stacklevel=2,
            )
        elif not self.model_path.is_file():
            warnings.warn(
                f"Smoking model weights not found at {self.model_path}; using the OpenCV fallback.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise RuntimeError("Install python/requirements.txt for a custom smoking model") from error
            try:
                self.model = YOLO(str(self.model_path))
                names = self.model.names
                self.class_names = {
                    int(index): str(name) for index, name in names.items()
                } if isinstance(names, dict) else {
                    int(index): str(name) for index, name in enumerate(names)
                }
                print(
                    f"smoking_model_loaded={self.model_path} "
                    f"classes={self.class_names}",
                    flush=True,
                )
            except Exception as error:
                warnings.warn(
                    f"Could not load smoking model {self.model_path}: {error}; using the OpenCV fallback.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.model = None

    @property
    def using_custom_model(self) -> bool:
        return self.model is not None

    def configure_debounce(self, *, min_hits: int, clear_after_frames: int) -> None:
        self.state.configure(min_hits=min_hits, clear_after_frames=clear_after_frames)

    def reset_smoking_flag(self) -> None:
        self.state.reset()

    @staticmethod
    def _mouth_region(frame_shape: tuple[int, int], bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        height, width = frame_shape
        x, y, box_width, box_height = bbox
        left = max(0, int(x + 0.05 * box_width))
        top = max(0, int(y + 0.30 * box_height))
        right = min(width, int(x + 0.95 * box_width))
        bottom = min(height, int(y + 1.15 * box_height))
        return left, top, max(1, right - left), max(1, bottom - top)

    def _custom_detections(
        self, frame: np.ndarray, track: SmokingFaceTrack
    ) -> list[SmokingDetection]:
        if self.model is None:
            return []
        x, y, width, height = context_region(frame.shape[:2], track.bbox)
        crop = frame[y : y + height, x : x + width]
        try:
            results = self.model.predict(source=crop, conf=self.confidence, verbose=False)
        except Exception as error:
            if not self._model_failure_reported:
                LOGGER.warning(
                    "Smoking model inference failed; disabling it and using OpenCV fallback: %s",
                    error,
                )
                self._model_failure_reported = True
            self.model = None
            return self._fallback_detections(frame, track)
        output: list[SmokingDetection] = []
        for result in results:
            if result.boxes is None:
                continue
            names = result.names
            for index, row in enumerate(result.boxes.data.cpu().numpy()):
                box, score, cls = row[:4], row[4], row[5]
                label = str(names[int(cls)]).lower().replace(" ", "_")
                if label == "cigar":
                    label = "cigarette"
                if label == "smooking":
                    label = "smoking_cue"
                if label not in self.LABELS:
                    continue
                x0, y0, x1, y1 = (int(round(value)) for value in box)
                output.append(
                    SmokingDetection(
                        label,
                        (x + x0, y + y0, max(1, x1 - x0), max(1, y1 - y0)),
                        float(score),
                        float(score),
                        track.track_id,
                        index,
                    )
                )
        return output

    def _fallback_detections(
        self, frame: np.ndarray, track: SmokingFaceTrack
    ) -> list[SmokingDetection]:
        left, top, width, height = self._mouth_region(frame.shape[:2], track.bbox)
        gray = cv2.cvtColor(frame[top : top + height, left : left + width], cv2.COLOR_BGR2GRAY)
        previous = self._previous_gray.get(track.track_id)
        self._previous_gray[track.track_id] = gray
        if previous is None or previous.shape != gray.shape:
            return []
        diff = cv2.absdiff(gray, previous)
        _, changed = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, self._motion_kernel)
        motion_ratio = float(np.count_nonzero(changed)) / changed.size
        if motion_ratio < self.motion_threshold:
            return []
        score = float(np.clip(motion_ratio * 4.0, 0.0, 0.85))
        bbox = (left, top, width, height)
        return [
            SmokingDetection("smoke", bbox, score, score, track.track_id, None, "motion"),
            SmokingDetection("smoking_cue", bbox, score * 0.75, score * 0.75, track.track_id, None, "motion"),
        ]

    def _behavior_score(
        self, frame_shape: tuple[int, int], track: SmokingFaceTrack,
        detections: Iterable[SmokingDetection],
    ) -> float:
        """Score repeated object evidence located at the mouth region."""
        left, top, width, height = self._mouth_region(frame_shape, track.bbox)
        right, bottom = left + width, top + height
        return max(
            (
                detection.score
                for detection in detections
                if detection.evidence_type == "object"
                and left <= detection.bbox[0] + detection.bbox[2] // 2 <= right
                and top <= detection.bbox[1] + detection.bbox[3] // 2 <= bottom
            ),
            default=0.0,
        )

    def update(
        self,
        frame: np.ndarray,
        faces: Iterable[Detection],
        *,
        run_inference: bool = True,
    ) -> SmokingFrameResult:
        tracks = self.faces.update(faces)
        custom_model_active = self.using_custom_model
        evidence_observed = not (custom_model_active and not run_inference)
        detections: list[SmokingDetection] = []
        active_ids = set()
        for track in tracks:
            active_ids.add(track.track_id)
            if custom_model_active and not run_inference:
                detections.extend(
                    item for item in (self.last_detections or ())
                    if item.face_id == track.track_id
                )
            elif custom_model_active:
                detections.extend(self._custom_detections(frame, track))
            else:
                detections.extend(self._fallback_detections(frame, track))
        if custom_model_active and run_inference and self.using_custom_model:
            self.last_detections = tuple(detections)
        object_by_face: dict[int, float] = {}
        motion_by_face: dict[int, float] = {}
        for detection in detections if evidence_observed else ():
            destination = object_by_face if detection.evidence_type == "object" else motion_by_face
            destination[detection.face_id] = max(destination.get(detection.face_id, 0.0), detection.score)
        behavior_by_face: dict[int, float] = {}
        for track in tracks:
            if evidence_observed:
                if motion_by_face.get(track.track_id, 0.0) > 0.0:
                    self._motion_streak[track.track_id] = self._motion_streak.get(track.track_id, 0) + 1
                else:
                    self._motion_streak[track.track_id] = 0
                behavior_by_face[track.track_id] = self._behavior_score(
                    frame.shape[:2], track, detections
                )
            else:
                behavior_by_face[track.track_id] = 0.0
        states = tuple(
            self.state.update(
                track.track_id,
                object_score=object_by_face.get(track.track_id, 0.0),
                motion_score=motion_by_face.get(track.track_id, 0.0),
                behavior_score=(
                    behavior_by_face.get(track.track_id, 0.0)
                    if self._motion_streak.get(track.track_id, 0) >= 2
                    else 0.0
                ),
                evidence_observed=evidence_observed,
            )
            for track in tracks
        )
        active_ids = {track.track_id for track in tracks}
        self.state.forget(active_ids)
        for old_id in set(self._previous_gray) - active_ids:
            self._previous_gray.pop(old_id, None)
            self._motion_streak.pop(old_id, None)
        return SmokingFrameResult(
            tuple(tracks), tuple(detections), states,
            any(item.smoking_flag for item in states),
        )
