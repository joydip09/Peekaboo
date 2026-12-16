import unittest
from unittest.mock import patch

import numpy as np

from python.tracking import RoiTracker


class RoiTrackerTests(unittest.TestCase):
    def test_select_bbox_clips_browser_selection_to_frame(self):
        class FakeTracker:
            def init(self, frame, bbox):
                self.frame = frame
                self.bbox = bbox

        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        tracker = FakeTracker()
        roi = RoiTracker()
        with patch.object(RoiTracker, "_new_tracker", return_value=tracker):
            self.assertTrue(roi.select_bbox(frame, (90, 10, 30, 20)))

        self.assertEqual(tracker.bbox, (90, 10, 10, 20))
        self.assertEqual(roi.center, (95, 20))

    def test_select_bbox_rejects_empty_selection(self):
        frame = np.zeros((80, 100, 3), dtype=np.uint8)
        roi = RoiTracker()
        with patch.object(RoiTracker, "_new_tracker") as new_tracker:
            self.assertFalse(roi.select_bbox(frame, (100, 10, 10, 20)))
        new_tracker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
