from __future__ import annotations

import threading

import cv2
import numpy as np
import pytest

from python.config import load_config
from python.detection_pipeline import Detection, DetectionPipeline, Mode
from python.peekaboo_stream import MjpegStream
from python.smoking_detector import SmokingStateController
from python.tracking import FaceTrackManager


class _MemoryResponse:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = iter(chunks)
        self.closed = False

    def read(self, _size: int) -> bytes:
        return next(self._chunks, b"")

    def close(self) -> None:
        self.closed = True


def _encoded_frame() -> bytes:
    success, encoded = cv2.imencode(
        ".jpg", np.full((24, 32, 3), (12, 80, 190), dtype=np.uint8)
    )
    assert success
    return encoded.tobytes()


def test_mjpeg_parser_handles_split_markers_and_skips_bad_jpeg(monkeypatch):
    invalid = b"\xff\xd8not-a-jpeg\xff\xd9"
    jpeg = _encoded_frame()
    response = _MemoryResponse(
        [
            b"--frame\r\n" + invalid[:3],
            invalid[3:] + jpeg[:1],
            jpeg[1:-1],
            jpeg[-1:],
        ]
    )
    stream = MjpegStream("http://camera.invalid/stream", reconnect_delay=0)
    monkeypatch.setattr(stream, "_open", lambda: response)
    frames = stream.iter_frames()

    try:
        packet = next(frames)
        stats = stream.stats
    finally:
        stream.stop()
        frames.close()

    assert packet.image.shape == (24, 32, 3)
    assert packet.sequence == 1
    assert stats.invalid_frames == 1
    assert stats.decoded_frames == 1
    assert response.closed


def test_mjpeg_parser_reconnects_after_stream_ends(monkeypatch):
    broken = _MemoryResponse([b""])
    recovered = _MemoryResponse([_encoded_frame()])
    responses = iter([broken, recovered])
    stream = MjpegStream("http://camera.invalid/stream", reconnect_delay=0)
    monkeypatch.setattr(stream, "_open", lambda: next(responses))
    frames = stream.iter_frames()

    try:
        packet = next(frames)
        stats = stream.stats
    finally:
        stream.stop()
        frames.close()

    assert packet.sequence == 1
    assert stats.reconnects == 1
    assert stats.decoded_frames == 1
    assert broken.closed
    assert recovered.closed


def test_stop_closes_blocked_response_and_joins_reader(monkeypatch):
    read_started = threading.Event()
    read_released = threading.Event()

    class BlockingResponse:
        closed = False

        def read(self, _size):
            read_started.set()
            read_released.wait(timeout=3)
            return b""

        def close(self):
            self.closed = True
            read_released.set()

    response = BlockingResponse()
    stream = MjpegStream(
        "http://camera.invalid/stream",
        read_timeout=10,
        reconnect_delay=0,
    )
    monkeypatch.setattr(stream, "_open", lambda: response)
    stream.start()
    reader = stream._reader_thread
    assert read_started.wait(timeout=1)

    stream.stop()

    assert reader is not None
    assert not reader.is_alive()
    assert response.closed
    assert stream.stats.reconnects == 0


def test_two_crossing_faces_keep_their_ids():
    tracker = FaceTrackManager(max_missed=2)
    positions = [
        (100, 300),
        (140, 260),
        (180, 220),
        (220, 180),
        (260, 140),
        (300, 100),
    ]
    id_history: dict[int, list[int]] = {}

    for left, right in positions:
        tracks = tracker.update(
            [
                Detection("face", 0.9, (left - 20, 80, 40, 40)),
                Detection("face", 0.9, (right - 20, 80, 40, 40)),
            ]
        )
        for track in tracks:
            id_history.setdefault(int(track.track_id), []).append(track.center[0])

    assert set(id_history) == {1, 2}
    assert len(id_history[1]) == len(positions)
    assert id_history[1][0] < id_history[1][-1]
    assert id_history[2][0] > id_history[2][-1]


def test_smoking_state_raises_and_clears_flag():
    transitions = []
    controller = SmokingStateController(
        min_hits=2,
        clear_after_frames=2,
        trigger_threshold=0.1,
        on_state_change=transitions.append,
    )

    assert not controller.update(7, object_score=0.8, now=1.0).smoking_flag
    assert controller.update(7, object_score=0.8, now=1.1).smoking_flag
    assert controller.update(7, None, now=1.2).smoking_flag
    assert not controller.update(7, None, now=1.3).smoking_flag
    assert transitions == [(7, False, True), (7, True, False)]


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [
        ("mode: unknown\n", "mode"),
        ("models: []\n", "models"),
        ("models:\n  smoking_confidence: 1.1\n", "smoking_confidence"),
        ("mode: cup\n", "mode"),
        ("mode: both\n", "mode"),
        ("intervals:\n  face: 0\n", "intervals.face"),
        ("stream:\n  url: file:///tmp/camera\n", "stream.url"),
        ("stream:\n  read_timeout: 0\n", "stream.read_timeout"),
    ],
)
def test_config_rejects_invalid_values(tmp_path, yaml_text, message):
    path = tmp_path / "config.yaml"
    path.write_text(yaml_text, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_pipeline_recovers_after_face_detector_exception():
    class FailingOnceFaceDetector:
        backend = "test"

        def __init__(self):
            self.calls = 0

        def detect(self, _frame):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("temporary inference failure")
            return [Detection("face", 0.9, (40, 40, 50, 50))]

    detector = FailingOnceFaceDetector()
    pipeline = DetectionPipeline(face_detector=detector)
    frame = np.zeros((160, 200, 3), dtype=np.uint8)
    first = pipeline.track(frame, Mode.FACE)
    first_id = first[0].track_id

    with pytest.warns(RuntimeWarning, match="Face detector failed"):
        during_failure = pipeline.track(frame, Mode.FACE)
    recovered = pipeline.track(frame, Mode.FACE)

    assert during_failure[0].track_id == first_id
    assert recovered[0].track_id == first_id
    assert detector.calls == 3
