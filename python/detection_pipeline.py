"""PC-side face/cup detection for the Peekaboo ESP32-CAM stream.

The ESP32-CAM only captures and transports JPEG frames. All detection runs on
this PC. The detector classes are independent of the preview and can be used
by another consumer through DetectionPipeline.detect().
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen

import cv2
import numpy as np

try:
    from .peekaboo_stream import MjpegStream
    from .config import load_config
    from .rendering import draw_detections, draw_quit_smoking_overlay, draw_roi
except ImportError:  # Allow: python python/detection_pipeline.py
    from peekaboo_stream import MjpegStream
    from config import load_config
    from rendering import draw_detections, draw_quit_smoking_overlay, draw_roi


class Mode(str, Enum):
    FACE = "face"
    CUP = "cup"
    BOTH = "both"
    SMOKING = "smoking"


@dataclass
class ControlState:
    mode: Mode = Mode.BOTH
    confidence: float = 0.50
    overlays: bool = True
    torch_level: int = 0
    save_snapshot: bool = False
    smoking_enabled: bool = True
    smoking_paused: bool = False
    smoking_min_hits: int = 5
    smoking_clear_frames: int = 20
    smoking_reset: bool = False
    snapshot_on_quit_smoking: bool = True


TARGET_OFFSET_CALLBACK_ENABLED = False
TARGET_OFFSET_CALLBACK: Callable[[int, int], None] | None = None
TORCH_CALLBACK_ENABLED = False
TORCH_CALLBACK: Callable[[int], None] | None = None


def send_target_offset(dx: int, dy: int) -> None:
    """Optional external-controller hook; disabled until explicitly enabled."""

    if TARGET_OFFSET_CALLBACK_ENABLED and TARGET_OFFSET_CALLBACK is not None:
        TARGET_OFFSET_CALLBACK(int(dx), int(dy))


def configure_target_offset_callback(
    callback: Callable[[int, int], None] | None, enabled: bool = True
) -> None:
    """Install a future HTTP/WebSocket sender without changing the vision loop."""

    global TARGET_OFFSET_CALLBACK, TARGET_OFFSET_CALLBACK_ENABLED
    TARGET_OFFSET_CALLBACK = callback
    TARGET_OFFSET_CALLBACK_ENABLED = enabled and callback is not None


def set_torch_level(level: int) -> None:
    """Send the torch slider value through the optional controller transport."""

    if TORCH_CALLBACK_ENABLED and TORCH_CALLBACK is not None:
        TORCH_CALLBACK(int(np.clip(level, 0, 100)))


def configure_torch_callback(callback: Callable[[int], None] | None, enabled: bool = True) -> None:
    """Install the future torch HTTP/WebSocket transport."""

    global TORCH_CALLBACK, TORCH_CALLBACK_ENABLED
    TORCH_CALLBACK = callback
    TORCH_CALLBACK_ENABLED = enabled and callback is not None


def http_torch_callback(stream_url: str) -> Callable[[int], None]:
    """Create a small HTTP transport for the ESP32-CAM `/torch` endpoint."""

    parsed = urlparse(stream_url)
    base = f"{parsed.scheme or 'http'}://{parsed.netloc}"

    def send(level: int) -> None:
        try:
            with urlopen(f"{base}/torch?level={int(level)}", timeout=2.0) as response:
                response.read(128)
        except (OSError, URLError) as error:
            print(f"torch_control_error={error}", flush=True)

    return send


class TrackingStatus(str, Enum):
    DETECTED = "DETECTED"
    TRACKED = "TRACKED"
    LOST = "LOST"


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    # x, y, width, height in source-frame pixels.
    bbox: tuple[int, int, int, int]
    track_id: int | str | None = None

    @property
    def center(self) -> tuple[int, int]:
        x, y, width, height = self.bbox
        return x + width // 2, y + height // 2


def relative_offset(
    frame_size: tuple[int, int], center: tuple[int, int]
) -> tuple[int, int]:
    """Return target center offset (dx, dy) from the frame center."""

    width, height = frame_size
    return center[0] - width // 2, center[1] - height // 2


def _flip_bbox(bbox: tuple[int, int, int, int], frame_width: int) -> tuple[int, int, int, int]:
    x, y, width, height = bbox
    return frame_width - x - width, y, width, height


class FaceDetector:
    """OpenCV Haar face detector with a normalized heuristic score.

    Haar cascades do not produce calibrated probabilities. The level weight is
    normalized only for display and ranking; it should not be treated as a
    probability threshold equivalent to a neural detector confidence.
    """

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 8,
        min_size: int = 80,
        profile_min_neighbors: int = 5,
        *,
        backend: str = "haar",
        yunet_model: str | Path | None = None,
        yunet_score_threshold: float = 0.6,
    ) -> None:
        frontal_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        profile_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
        self.cascade = cv2.CascadeClassifier(frontal_path)
        self.profile_cascade = cv2.CascadeClassifier(profile_path)
        if self.cascade.empty():
            raise RuntimeError(f"Could not load face cascade: {frontal_path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.profile_min_neighbors = profile_min_neighbors
        self.min_size = (min_size, min_size)
        self.backend = "haar"
        self.yunet = None
        if backend not in {"haar", "yunet"}:
            raise ValueError("face backend must be 'haar' or 'yunet'")
        if backend == "yunet":
            model_path = Path(yunet_model) if yunet_model else None
            if model_path is not None and model_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
                try:
                    self.yunet = cv2.FaceDetectorYN.create(
                        str(model_path), "", (320, 320), yunet_score_threshold, 0.3, 5000
                    )
                    self.backend = "yunet"
                except cv2.error as error:
                    warnings.warn(f"Could not load YuNet face model: {error}; using Haar", RuntimeWarning)
            else:
                warnings.warn(
                    f"YuNet model unavailable at {model_path}; using Haar face detection",
                    RuntimeWarning,
                )

    def _detect_cascade(
        self,
        cascade: cv2.CascadeClassifier,
        gray: np.ndarray,
        min_neighbors: int,
    ) -> list[Detection]:
        if cascade.empty():
            return []
        rectangles, _, weights = cascade.detectMultiScale3(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=min_neighbors,
            minSize=self.min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
            outputRejectLevels=True,
        )
        detections: list[Detection] = []
        for rectangle, weight in zip(rectangles, weights):
            # Haar weights are not probabilities; clamp a readable score.
            score = float(np.clip((float(weight) + 1.0) / 2.0, 0.0, 1.0))
            x, y, width, height = (int(value) for value in rectangle)
            detections.append(Detection("face", score, (x, y, width, height)))
        return detections

    @staticmethod
    def _deduplicate(detections: Iterable[Detection], iou_threshold: float = 0.45) -> list[Detection]:
        kept: list[Detection] = []
        for candidate in sorted(detections, key=lambda item: item.confidence, reverse=True):
            if all(_bbox_iou(candidate.bbox, prior.bbox) < iou_threshold for prior in kept):
                kept.append(candidate)
        return kept

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self.backend == "yunet" and self.yunet is not None:
            height, width = frame.shape[:2]
            self.yunet.setInputSize((width, height))
            _, faces = self.yunet.detect(frame)
            if faces is None:
                return []
            return [
                Detection(
                    "face",
                    float(row[14]),
                    (int(row[0]), int(row[1]), max(1, int(row[2])), max(1, int(row[3]))),
                )
                for row in faces
            ]
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        detections = self._detect_cascade(self.cascade, gray, self.min_neighbors)
        detections.extend(
            self._detect_cascade(self.profile_cascade, gray, self.profile_min_neighbors)
        )

        # The profile cascade is direction-specific. Detect on a horizontal
        # flip too, then map boxes back into source-frame coordinates.
        flipped = cv2.flip(gray, 1)
        for detection in self._detect_cascade(
            self.profile_cascade, flipped, self.profile_min_neighbors
        ):
            detections.append(
                Detection(
                    detection.label,
                    detection.confidence,
                    _flip_bbox(detection.bbox, frame.shape[1]),
                )
            )
        return self._deduplicate(detections)


def _bbox_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


@dataclass
class _FaceTrackState:
    detection: Detection
    missed: int = 0
    kalman: cv2.KalmanFilter | None = None


class FaceTrackManager:
    """Smooth Haar detections and hold stable IDs across short missed frames."""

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
                overlap = _bbox_iou(candidate.bbox, predicted[track_id])
                ax, ay, aw, ah = predicted[track_id]
                bx, by, bw, bh = candidate.bbox
                distance = np.hypot((ax + aw / 2) - (bx + bw / 2), (ay + ah / 2) - (by + bh / 2))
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
                    [[candidate.bbox[0] + candidate.bbox[2] / 2],
                     [candidate.bbox[1] + candidate.bbox[3] / 2],
                     [candidate.bbox[2]], [candidate.bbox[3]]],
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


class CupDetector:
    """Ultralytics Nano detector restricted to the COCO cup class."""

    COCO_CUP_CLASS = 41

    def __init__(self, model_path: str = "yolo11n.pt", confidence: float = 0.50) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError(
                "Cup detection requires ultralytics. Install python/requirements.txt."
            ) from error
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            classes=[self.COCO_CUP_CLASS],
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = (int(round(value)) for value in box)
                detections.append(
                    Detection(
                        "cup",
                        float(score),
                        (x1, y1, max(1, x2 - x1), max(1, y2 - y1)),
                    )
                )
        return detections

    def track(self, frame: np.ndarray) -> list[Detection]:
        """Track cup detections with Ultralytics' persistent ByteTrack IDs."""

        results = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.confidence,
            classes=[self.COCO_CUP_CLASS],
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            ids = result.boxes.id
            for index, (box, score) in enumerate(
                zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy())
            ):
                x1, y1, x2, y2 = (int(round(value)) for value in box)
                track_id = None if ids is None else int(ids[index].item())
                detections.append(
                    Detection(
                        "cup",
                        float(score),
                        (x1, y1, max(1, x2 - x1), max(1, y2 - y1)),
                        track_id=track_id,
                    )
                )
        return detections


class DetectionPipeline:
    """Select face, cup, or both detectors without coupling to display code."""

    def __init__(
        self,
        *,
        face_detector: FaceDetector | None = None,
        cup_detector: CupDetector | None = None,
        cup_model: str = "yolo11n.pt",
        cup_confidence: float = 0.50,
        smoking_model: str | None = None,
        smoking_confidence: float = 0.55,
        face_backend: str = "haar",
        yunet_model: str | Path | None = None,
        face_detection_interval: int = 1,
        cup_detection_interval: int = 1,
        smoking_detection_interval: int = 1,
    ) -> None:
        self.face_detector = face_detector or FaceDetector(
            backend=face_backend, yunet_model=yunet_model
        )
        self.face_tracker = FaceTrackManager()
        self.cup_detector = cup_detector
        self.cup_model = cup_model
        self.cup_confidence = cup_confidence
        self.smoking_model = smoking_model
        self.smoking_confidence = smoking_confidence
        self.smoking_detector = None
        self.last_smoking_result = None
        self.smoking_enabled = True
        self.smoking_paused = False
        self.smoking_min_hits = 5
        self.smoking_clear_frames = 20
        self.face_detection_interval = max(1, int(face_detection_interval))
        self.cup_detection_interval = max(1, int(cup_detection_interval))
        self.smoking_detection_interval = max(1, int(smoking_detection_interval))
        self._frame_index = 0
        self._last_faces: list[Detection] | None = None
        self._last_cups: list[Detection] | None = None
        self._face_failure_reported = False
        self._cup_failure_reported = False
        self._smoking_failure_reported = False

    def _get_cup_detector(self) -> CupDetector:
        if self.cup_detector is None:
            print(f"Loading cup detector: {self.cup_model}", flush=True)
            self.cup_detector = CupDetector(self.cup_model, self.cup_confidence)
        return self.cup_detector

    def set_confidence(self, confidence: float) -> None:
        self.cup_confidence = float(np.clip(confidence, 0.01, 0.99))
        self.smoking_confidence = self.cup_confidence
        if self.cup_detector is not None:
            self.cup_detector.confidence = self.cup_confidence
        if self.smoking_detector is not None:
            self.smoking_detector.confidence = self.smoking_confidence

    def configure_smoking(
        self, *, enabled: bool, paused: bool, min_hits: int, clear_after_frames: int
    ) -> None:
        self.smoking_enabled = bool(enabled)
        self.smoking_paused = bool(paused)
        self.smoking_min_hits = max(1, int(min_hits))
        self.smoking_clear_frames = max(1, int(clear_after_frames))
        if self.smoking_detector is not None:
            self.smoking_detector.configure_debounce(
                min_hits=min_hits, clear_after_frames=clear_after_frames
            )

    def reset_smoking_flag(self) -> None:
        if self.smoking_detector is not None:
            self.smoking_detector.reset_smoking_flag()
        self.last_smoking_result = None

    def _get_smoking_detector(self):
        if self.smoking_detector is None:
            try:
                from .smoking_detector import SmokingDetector
            except ImportError:
                from smoking_detector import SmokingDetector

            self.smoking_detector = SmokingDetector(
                self.smoking_model, confidence=self.smoking_confidence
            )
        return self.smoking_detector

    def _tracked_faces(self, frame: np.ndarray) -> list[Detection]:
        if self._last_faces is None or (self._frame_index - 1) % self.face_detection_interval == 0:
            try:
                raw_faces = self.face_detector.detect(frame)
            except Exception as error:
                if not self._face_failure_reported:
                    warnings.warn(f"Face detector failed; tracking will continue: {error}", RuntimeWarning)
                    self._face_failure_reported = True
                raw_faces = []
            self._last_faces = self.face_tracker.update(raw_faces)
        else:
            self._last_faces = self.face_tracker.update([])
        return list(self._last_faces)

    def detect(self, frame: np.ndarray, mode: Mode) -> list[Detection]:
        detections: list[Detection] = []
        if mode in (Mode.FACE, Mode.BOTH):
            detections.extend(self._tracked_faces(frame))
        if mode in (Mode.CUP, Mode.BOTH):
            detections.extend(self._get_cup_detector().detect(frame))
        return detections

    def track(self, frame: np.ndarray, mode: Mode) -> list[Detection]:
        """Run detectors while preserving YOLO tracker IDs for cups."""
        self._frame_index += 1
        detections: list[Detection] = []
        if mode in (Mode.FACE, Mode.BOTH):
            detections.extend(self._tracked_faces(frame))
        if mode in (Mode.CUP, Mode.BOTH):
            if self._last_cups is None or (self._frame_index - 1) % self.cup_detection_interval == 0:
                try:
                    self._last_cups = self._get_cup_detector().track(frame)
                except Exception as error:
                    if not self._cup_failure_reported:
                        warnings.warn(f"Cup detector failed; cup detection disabled: {error}", RuntimeWarning)
                        self._cup_failure_reported = True
                    self._last_cups = []
            detections.extend(self._last_cups)
        if mode == Mode.SMOKING:
            smoking = self._get_smoking_detector()
            faces = self._tracked_faces(frame)
            smoking.configure_debounce(
                min_hits=self.smoking_min_hits,
                clear_after_frames=self.smoking_clear_frames,
            )
            if not self.smoking_enabled or self.smoking_paused:
                self.last_smoking_result = None
                return faces
            run_smoking_inference = (
                not smoking.using_custom_model
                or (self._frame_index - 1) % self.smoking_detection_interval == 0
                or smoking.last_detections is None
            )
            try:
                result = smoking.update(frame, faces, run_inference=run_smoking_inference)
            except Exception as error:
                if not self._smoking_failure_reported:
                    warnings.warn(f"Smoking detector failed; smoking cues disabled: {error}", RuntimeWarning)
                    self._smoking_failure_reported = True
                self.last_smoking_result = None
                return faces
            self.last_smoking_result = result
            detections.extend(
                Detection("face", face.confidence, face.bbox, track_id=face.track_id)
                for face in result.face_tracks
            )
            detections.extend(
                Detection(item.label, item.confidence, item.bbox, track_id=item.face_id)
                for item in result.detections
            )
        return detections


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
        """Block for an interactive ROI selection and initialize CSRT."""
        x, y, width, height = cv2.selectROI(window, frame, fromCenter=False, showCrosshair=True)
        if width <= 0 or height <= 0:
            return False
        self._tracker = self._new_tracker()
        self._bbox = (int(x), int(y), int(width), int(height))
        self._tracker.init(frame, self._bbox)
        self.status = TrackingStatus.DETECTED
        self._fresh = True
        print(f"target={self.tracker_id} status=DETECTED center={self.center} bbox={self._bbox}", flush=True)
        return True

    def update(self, frame: np.ndarray) -> tuple[tuple[int, int, int, int] | None, TrackingStatus]:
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


class ControlPanel:
    """OpenCV trackbar panel for runtime vision and camera controls."""

    WINDOW = "Peekaboo controls"

    def __init__(self, state: ControlState) -> None:
        self.state = state
        self._last_torch = state.torch_level
        cv2.namedWindow(self.WINDOW, cv2.WINDOW_NORMAL)
        cv2.createTrackbar("Mode 0=face 1=cup 2=both 3=smoking", self.WINDOW, list(Mode).index(state.mode), len(Mode) - 1, lambda _: None)
        cv2.createTrackbar("Confidence %", self.WINDOW, int(state.confidence * 100), 99, lambda _: None)
        cv2.createTrackbar("Overlays 0/1", self.WINDOW, int(state.overlays), 1, lambda _: None)
        cv2.createTrackbar("Save snapshot", self.WINDOW, 0, 1, lambda _: None)
        cv2.createTrackbar("Smoking enabled 0/1", self.WINDOW, int(state.smoking_enabled), 1, lambda _: None)
        cv2.createTrackbar("Pause smoking 0/1", self.WINDOW, int(state.smoking_paused), 1, lambda _: None)
        cv2.createTrackbar("Smoking hits", self.WINDOW, state.smoking_min_hits, 10, lambda _: None)
        cv2.createTrackbar("Smoking cooldown", self.WINDOW, state.smoking_clear_frames, 60, lambda _: None)
        cv2.createTrackbar("Reset smoking flag", self.WINDOW, 0, 1, lambda _: None)
        cv2.createTrackbar("Snapshot on Quit 0/1", self.WINDOW, int(state.snapshot_on_quit_smoking), 1, lambda _: None)
        cv2.createTrackbar("Torch %", self.WINDOW, state.torch_level, 100, lambda _: None)

    def read(self) -> ControlState:
        mode_index = cv2.getTrackbarPos("Mode 0=face 1=cup 2=both 3=smoking", self.WINDOW)
        confidence = max(0.01, cv2.getTrackbarPos("Confidence %", self.WINDOW) / 100.0)
        torch_level = cv2.getTrackbarPos("Torch %", self.WINDOW)
        self.state.mode = list(Mode)[min(mode_index, len(Mode) - 1)]
        self.state.confidence = confidence
        self.state.overlays = bool(cv2.getTrackbarPos("Overlays 0/1", self.WINDOW))
        self.state.save_snapshot = bool(cv2.getTrackbarPos("Save snapshot", self.WINDOW))
        self.state.smoking_enabled = bool(cv2.getTrackbarPos("Smoking enabled 0/1", self.WINDOW))
        self.state.smoking_paused = bool(cv2.getTrackbarPos("Pause smoking 0/1", self.WINDOW))
        self.state.smoking_min_hits = max(1, cv2.getTrackbarPos("Smoking hits", self.WINDOW))
        self.state.smoking_clear_frames = max(1, cv2.getTrackbarPos("Smoking cooldown", self.WINDOW))
        self.state.smoking_reset = bool(cv2.getTrackbarPos("Reset smoking flag", self.WINDOW))
        self.state.snapshot_on_quit_smoking = bool(cv2.getTrackbarPos("Snapshot on Quit 0/1", self.WINDOW))
        if torch_level != self._last_torch:
            self._last_torch = torch_level
            self.state.torch_level = torch_level
            set_torch_level(torch_level)
        return self.state

    def reset_snapshot_button(self) -> None:
        cv2.setTrackbarPos("Save snapshot", self.WINDOW, 0)
        self.state.save_snapshot = False

    def reset_smoking_button(self) -> None:
        cv2.setTrackbarPos("Reset smoking flag", self.WINDOW, 0)
        self.state.smoking_reset = False

    def close(self) -> None:
        cv2.destroyWindow(self.WINDOW)



def run_preview(
    stream: MjpegStream,
    pipeline: DetectionPipeline,
    mode: Mode = Mode.BOTH,
    snapshot_dir: Path = Path("snapshots"),
) -> None:
    """Run the preview and control panel with runtime-adjustable settings."""

    window = "Peekaboo | r:select ROI x:clear q/ESC:quit"
    state = ControlState(mode=mode, confidence=pipeline.cup_confidence)
    controls = ControlPanel(state)
    roi = RoiTracker()
    last_report = 0.0
    frame_count = 0
    fps_started = time.monotonic()
    fps = 0.0
    capture_fps = 0.0
    last_stats_time = fps_started
    last_decoded_frames = 0
    last_sequence = -1
    last_processing_ms = 0.0
    previous_quit_flag = False

    try:
        stream.start()
        while True:
            packet = stream.read_latest(after_sequence=last_sequence, timeout=1.0)
            if packet is None:
                continue
            last_sequence = packet.sequence
            processing_start = time.monotonic()
            state = controls.read()
            pipeline.set_confidence(state.confidence)
            pipeline.configure_smoking(
                enabled=state.smoking_enabled,
                paused=state.smoking_paused,
                min_hits=state.smoking_min_hits,
                clear_after_frames=state.smoking_clear_frames,
            )
            if state.smoking_reset:
                pipeline.reset_smoking_flag()
                controls.reset_smoking_button()
            frame = packet.image.copy()
            detections = pipeline.track(packet.image, state.mode)
            smoking_result = pipeline.last_smoking_result if state.mode == Mode.SMOKING else None
            smoking_flag = bool(smoking_result and smoking_result.smoking_flag)
            if state.mode != Mode.SMOKING:
                previous_quit_flag = False
            roi_bbox, roi_status = roi.update(packet.image)

            targets: list[tuple[str, tuple[int, int], tuple[int, int]]] = []
            if state.overlays:
                targets.extend(draw_detections(frame, detections))
                roi_target = draw_roi(frame, roi_bbox, roi_status, roi.tracker_id)
                if roi_target is not None:
                    targets.append(roi_target)
            else:
                height, width = frame.shape[:2]
                for detection in detections:
                    targets.append((detection.label, detection.center, relative_offset((width, height), detection.center)))
                if roi_bbox is not None:
                    x, y, box_width, box_height = roi_bbox
                    center = (x + box_width // 2, y + box_height // 2)
                    targets.append((roi.tracker_id, center, relative_offset((width, height), center)))

            draw_quit_smoking_overlay(frame, smoking_flag)

            now = time.monotonic()
            frame_count += 1
            elapsed = now - fps_started
            last_processing_ms = (now - processing_start) * 1000.0
            if elapsed >= 1.0:
                fps = frame_count / max(0.001, elapsed)
                frame_count = 0
                fps_started = now
            stats = stream.stats
            stats_elapsed = now - last_stats_time
            if stats_elapsed >= 1.0:
                capture_fps = (stats.decoded_frames - last_decoded_frames) / stats_elapsed
                last_decoded_frames = stats.decoded_frames
                last_stats_time = now
            cv2.putText(
                frame,
                f"mode: {state.mode.value} conf: {state.confidence:.2f} "
                f"cap: {capture_fps:.1f} proc: {fps:.1f} "
                f"age: {(now - packet.captured_at) * 1000:.0f}ms drop: {stats.dropped_frames}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window, frame)

            if targets:
                _, _, (dx, dy) = targets[0]
                send_target_offset(dx, dy)
            if now - last_report >= 1.0:
                for label, center, offset in targets:
                    print(
                        f"target={label} center=({center[0]},{center[1]}) "
                        f"relative_to_frame_center=({offset[0]},{offset[1]})",
                        flush=True,
                    )
                print(
                    f"performance capture_fps={capture_fps:.2f} "
                    f"processing_fps={fps:.2f} "
                    f"frame_age_ms={(now - packet.captured_at) * 1000:.1f} "
                    f"processing_ms={last_processing_ms:.1f} "
                    f"dropped_frames={stats.dropped_frames} "
                    f"invalid_frames={stats.invalid_frames} "
                    f"reconnects={stats.reconnects}",
                    flush=True,
                )
                last_report = now

            quit_triggered = smoking_flag and not previous_quit_flag
            if state.save_snapshot or (quit_triggered and state.snapshot_on_quit_smoking):
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                filename = snapshot_dir / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}_{packet.sequence}.jpg"
                if cv2.imwrite(str(filename), frame):
                    print(f"snapshot_saved={filename.resolve()}", flush=True)
                if state.save_snapshot:
                    controls.reset_snapshot_button()
            previous_quit_flag = smoking_flag

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                state.smoking_enabled = not state.smoking_enabled
                cv2.setTrackbarPos("Smoking enabled 0/1", controls.WINDOW, int(state.smoking_enabled))
            elif key == ord("p"):
                state.smoking_paused = not state.smoking_paused
                cv2.setTrackbarPos("Pause smoking 0/1", controls.WINDOW, int(state.smoking_paused))
            elif key == ord("z"):
                pipeline.reset_smoking_flag()
                previous_quit_flag = False
            elif key == ord("["):
                state.smoking_min_hits = max(1, state.smoking_min_hits - 1)
                cv2.setTrackbarPos("Smoking hits", controls.WINDOW, state.smoking_min_hits)
            elif key == ord("]"):
                state.smoking_min_hits = min(10, state.smoking_min_hits + 1)
                cv2.setTrackbarPos("Smoking hits", controls.WINDOW, state.smoking_min_hits)
            if key == ord("r"):
                roi.select(packet.image, window)
            elif key == ord("x"):
                roi.clear()
    finally:
        stream.stop()
        controls.close()
        cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?", default=None)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--mode", choices=[mode.value for mode in Mode], default=None)
    parser.add_argument("--model", default=None, help="Ultralytics Nano model path/name")
    parser.add_argument("--smoking-model", default=None, help="Optional fine-tuned smoking/cigarette YOLO weights")
    parser.add_argument("--face-backend", choices=["haar", "yunet"], default=None)
    parser.add_argument(
        "--yunet-model",
        type=Path,
        default=None,
        help="YuNet face model used when --face-backend yunet",
    )
    parser.add_argument("--confidence", type=float, default=None)
    parser.add_argument("--snapshot-dir", type=Path, default=Path("snapshots"))
    args = parser.parse_args()

    config = load_config(args.config)
    url = args.url or config.stream.url
    mode = Mode(args.mode or config.mode)
    cup_model = args.model or config.cup_model
    confidence = args.confidence if args.confidence is not None else config.cup_confidence
    smoking_model = args.smoking_model if args.smoking_model is not None else config.smoking_model
    face_backend = args.face_backend or config.face_backend
    yunet_model = args.yunet_model or Path(config.yunet_model)
    stream = MjpegStream(
        url,
        connect_timeout=config.stream.connect_timeout,
        read_timeout=config.stream.read_timeout,
        reconnect_delay=config.stream.reconnect_delay,
    )
    configure_torch_callback(http_torch_callback(url), enabled=True)
    pipeline = DetectionPipeline(
        cup_model=cup_model,
        cup_confidence=confidence,
        smoking_model=smoking_model,
        smoking_confidence=config.smoking_confidence,
        face_backend=face_backend,
        yunet_model=yunet_model,
        face_detection_interval=config.face_detection_interval,
        cup_detection_interval=config.cup_detection_interval,
        smoking_detection_interval=config.smoking_detection_interval,
    )
    run_preview(stream, pipeline, mode, args.snapshot_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
