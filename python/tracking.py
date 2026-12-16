"""Face and interactive ROI tracking for the detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

try:
    from .detection_types import Detection, TrackingStatus, bbox_iou
except ImportError:
    from detection_types import Detection, TrackingStatus, bbox_iou


@dataclass
class _FaceTrackState:
    detection: Detection
    missed: int = 0
    kalman: cv2.KalmanFilter | None = None


class FaceTrackManager:
    """Smooth face detections and hold stable IDs across short missed frames."""

    def __init__(
        self,
        *,
        iou_threshold: float = 0.20,
        max_missed: int = 4,
        smoothing: float = 0.65,
        use_kalman: bool = True,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max(0, int(max_missed))
        self.smoothing = float(np.clip(smoothing, 0.0, 1.0))
        self.use_kalman = use_kalman
        self._next_id = 1
        self._tracks: dict[int, _FaceTrackState] = {}

    @staticmethod
    def _new_kalman(bbox: tuple[int, int, int, int]) -> cv2.KalmanFilter:
        x, y, width, height = bbox
        filter_ = cv2.KalmanFilter(8, 4)
        filter_.transitionMatrix = np.eye(8, dtype=np.float32)
        filter_.transitionMatrix[0, 4] = 1.0
        filter_.transitionMatrix[1, 5] = 1.0
        filter_.transitionMatrix[2, 6] = 1.0
        filter_.transitionMatrix[3, 7] = 1.0
        filter_.measurementMatrix = np.zeros((4, 8), dtype=np.float32)
        filter_.measurementMatrix[:, :4] = np.eye(4, dtype=np.float32)
        filter_.processNoiseCov = np.eye(8, dtype=np.float32) * 0.03
        filter_.measurementNoiseCov = np.eye(4, dtype=np.float32) * 0.15
        filter_.errorCovPost = np.eye(8, dtype=np.float32)
        filter_.statePost = np.array(
            [[x + width / 2], [y + height / 2], [width], [height], [0], [0], [0], [0]],
            dtype=np.float32,
        )
        return filter_

    @staticmethod
    def _state_bbox(state_vector: np.ndarray) -> tuple[int, int, int, int]:
        center_x, center_y, width, height = (float(value) for value in state_vector[:4, 0])
        width, height = max(1.0, width), max(1.0, height)
        return (
            int(round(center_x - width / 2)),
            int(round(center_y - height / 2)),
            int(round(width)),
            int(round(height)),
        )

    def _predicted_boxes(self) -> dict[int, tuple[int, int, int, int]]:
        predicted = {}
        for track_id, state in self._tracks.items():
            if state.kalman is not None:
                predicted[track_id] = self._state_bbox(state.kalman.predict())
            else:
                predicted[track_id] = state.detection.bbox
        return predicted

    def update(self, detections: Iterable[Detection]) -> list[Detection]:
        candidates = list(detections)
        unmatched_tracks = set(self._tracks)
        unmatched_candidates = set(range(len(candidates)))
        predicted = self._predicted_boxes()
        output: list[Detection] = []
        pairs = []
        for track_id in unmatched_tracks:
            for index, candidate in enumerate(candidates):
                overlap = bbox_iou(candidate.bbox, predicted[track_id])
                ax, ay, aw, ah = predicted[track_id]
                bx, by, bw, bh = candidate.bbox
                distance = np.hypot(
                    (ax + aw / 2) - (bx + bw / 2),
                    (ay + ah / 2) - (by + bh / 2),
                )
                gate = max(aw, ah, bw, bh) * 1.5
                if overlap >= self.iou_threshold or distance <= gate:
                    cost = (1.0 - overlap) + 0.25 * float(distance / max(gate, 1.0))
                    pairs.append((cost, track_id, index))
        for _, track_id, index in sorted(pairs):
            if track_id not in unmatched_tracks or index not in unmatched_candidates:
                continue
            unmatched_tracks.remove(track_id)
            unmatched_candidates.remove(index)
            candidate = candidates[index]
            state = self._tracks[track_id]
            if state.kalman is not None:
                measurement = np.array(
                    [
                        [candidate.bbox[0] + candidate.bbox[2] / 2],
                        [candidate.bbox[1] + candidate.bbox[3] / 2],
                        [candidate.bbox[2]],
                        [candidate.bbox[3]],
                    ],
                    dtype=np.float32,
                )
                corrected = state.kalman.correct(measurement)
                bbox = self._state_bbox(corrected)
            else:
                old = state.detection.bbox
                alpha = self.smoothing
                bbox = (
                    int(round((1.0 - alpha) * old[0] + alpha * candidate.bbox[0])),
                    int(round((1.0 - alpha) * old[1] + alpha * candidate.bbox[1])),
                    int(round((1.0 - alpha) * old[2] + alpha * candidate.bbox[2])),
                    int(round((1.0 - alpha) * old[3] + alpha * candidate.bbox[3])),
                )
            tracked = Detection(candidate.label, candidate.confidence, bbox, track_id)
            self._tracks[track_id] = _FaceTrackState(tracked, 0, state.kalman)
            output.append(tracked)

        for index in unmatched_candidates:
            candidate = candidates[index]
            track_id = self._next_id
            self._next_id += 1
            kalman = self._new_kalman(candidate.bbox) if self.use_kalman else None
            tracked = Detection(candidate.label, candidate.confidence, candidate.bbox, track_id)
            self._tracks[track_id] = _FaceTrackState(tracked, 0, kalman)
            output.append(tracked)

        for track_id in list(unmatched_tracks):
            state = self._tracks[track_id]
            state.missed += 1
            if state.missed <= self.max_missed:
                bbox = predicted[track_id]
                state.detection = Detection("face", state.detection.confidence, bbox, track_id)
                output.append(state.detection)
            else:
                self._tracks.pop(track_id, None)
        return output


class RoiTracker:
    """Interactive CSRT tracker for pens and other non-COCO targets."""

    def __init__(self, tracker_id: str = "roi-1") -> None:
        self.tracker_id = tracker_id
        self._tracker = None
        self._bbox: tuple[int, int, int, int] | None = None
        self.status = TrackingStatus.LOST
        self._fresh = False

    @staticmethod
    def _new_tracker():
        creator = getattr(cv2, "TrackerCSRT_create", None)
        if creator is not None:
            return creator()
        legacy = getattr(cv2, "legacy", None)
        if legacy is not None and hasattr(legacy, "TrackerCSRT_create"):
            return legacy.TrackerCSRT_create()
        raise RuntimeError(
            "CSRT is unavailable. Install opencv-contrib-python instead of opencv-python."
        )

    @property
    def active(self) -> bool:
        return self._tracker is not None

    @property
    def center(self) -> tuple[int, int] | None:
        if self._bbox is None:
            return None
        x, y, width, height = self._bbox
        return x + width // 2, y + height // 2

    def select(self, frame: np.ndarray, window: str) -> bool:
        x, y, width, height = cv2.selectROI(
            window, frame, fromCenter=False, showCrosshair=True
        )
        return self.select_bbox(frame, (x, y, width, height))

    def select_bbox(
        self, frame: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> bool:
        x, y, width, height = (int(value) for value in bbox)
        frame_height, frame_width = frame.shape[:2]
        x = max(0, min(x, frame_width))
        y = max(0, min(y, frame_height))
        width = max(0, min(width, frame_width - x))
        height = max(0, min(height, frame_height - y))
        if width == 0 or height == 0:
            return False
        self._tracker = self._new_tracker()
        self._bbox = (x, y, width, height)
        self._tracker.init(frame, self._bbox)
        self.status = TrackingStatus.DETECTED
        self._fresh = True
        print(
            f"target={self.tracker_id} status=DETECTED center={self.center} bbox={self._bbox}",
            flush=True,
        )
        return True

    def update(
        self, frame: np.ndarray
    ) -> tuple[tuple[int, int, int, int] | None, TrackingStatus]:
        if self._tracker is None:
            return None, TrackingStatus.LOST
        if self._fresh:
            self._fresh = False
            return self._bbox, TrackingStatus.DETECTED
        ok, box = self._tracker.update(frame)
        if ok:
            self._bbox = tuple(int(round(value)) for value in box)
            self.status = TrackingStatus.TRACKED
        else:
            self.status = TrackingStatus.LOST
        return self._bbox, self.status

    def clear(self) -> None:
        self._tracker = None
        self._bbox = None
        self.status = TrackingStatus.LOST
        self._fresh = False
