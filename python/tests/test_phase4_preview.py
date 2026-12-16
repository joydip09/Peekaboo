import tempfile
import time
import unittest
import warnings
from pathlib import Path
from threading import Event

import numpy as np

from python.detection_pipeline import (
    CameraControlWorker,
    Detection,
    DetectionPipeline,
    Mode,
)
from python.event_history import SmokingEventHistory
from python.rendering import draw_detections, draw_roi, draw_status_panel
from python.detection_types import TrackingStatus


class _FixedFaceDetector:
    backend = "test"

    def detect(self, _frame):
        return [Detection("face", 0.87, (80, 40, 80, 80))]


class Phase4PreviewTests(unittest.TestCase):
    def test_selected_detection_is_highlighted_with_face_id_and_confidence(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        detections = [Detection("face", 0.87, (80, 40, 80, 80), track_id=4)]

        draw_detections(frame, detections, selected_target=("face", 4))

        np.testing.assert_array_equal(frame[40, 80], (0, 220, 255))

    def test_roi_status_and_status_panel_render(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        draw_roi(
            frame,
            (30, 30, 70, 60),
            TrackingStatus.TRACKED,
            "roi-1",
            selected=True,
        )
        before_panel = frame.copy()
        draw_status_panel(frame, ["MODE SMOKING", "PROCESSING 24 FPS"])

        self.assertFalse(np.array_equal(before_panel, frame))
        np.testing.assert_array_equal(before_panel[30, 30], (0, 220, 255))

    def test_event_history_persists_and_loads_a_bounded_recent_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "snapshots" / "smoking_events.jsonl"
            history = SmokingEventHistory(path, visible_limit=2)
            for index in range(3):
                self.assertTrue(history.append({"face_id": index, "smoking_flag": True}))

            restored = SmokingEventHistory(path, visible_limit=2)

            self.assertEqual([item["face_id"] for item in restored.recent()], [1, 2])

    def test_camera_control_submit_does_not_wait_for_network_callback(self):
        callback_started = Event()
        release_callback = Event()

        def delayed_callback(_value):
            callback_started.set()
            release_callback.wait(timeout=1.0)

        worker = CameraControlWorker(delayed_callback)
        try:
            worker.submit(10)
            self.assertTrue(callback_started.wait(timeout=1.0))
            started = time.monotonic()
            worker.submit(90)
            self.assertLess(time.monotonic() - started, 0.1)
        finally:
            release_callback.set()
            worker.close()

    def test_actual_pipeline_tracking_and_rendering_work_together(self):
        pipeline = DetectionPipeline(
            face_detector=_FixedFaceDetector(),
            smoking_model=None,
        )
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            detections = pipeline.track(frame, Mode.SMOKING)

        face = next(item for item in detections if item.label == "face")
        self.assertEqual(face.track_id, 1)
        self.assertEqual(pipeline.last_smoking_result.face_tracks[0].track_id, 1)
        draw_detections(frame, detections, selected_target=("face", 1))
        draw_status_panel(frame, ["MODE SMOKING", "SMOKING MONITORING"])
        self.assertGreater(int(np.count_nonzero(frame)), 0)


if __name__ == "__main__":
    unittest.main()
