import unittest

from python.detection_pipeline import Detection, FaceTrackManager


class FaceTrackManagerTests(unittest.TestCase):
    def test_keeps_id_and_smooths_small_box_motion(self):
        manager = FaceTrackManager(max_missed=2)
        first = manager.update([Detection("face", 0.9, (100, 100, 100, 100))])[0]
        second = manager.update([Detection("face", 0.9, (108, 104, 100, 100))])[0]
        self.assertEqual(first.track_id, second.track_id)
        self.assertLess(second.bbox[0], 108)

    def test_holds_face_for_short_detection_gap(self):
        manager = FaceTrackManager(max_missed=2)
        first = manager.update([Detection("face", 0.9, (100, 100, 100, 100))])[0]
        held = manager.update([])[0]
        self.assertEqual(held.track_id, first.track_id)
        self.assertEqual(held.bbox, first.bbox)

    def test_expires_after_max_missed_frames(self):
        manager = FaceTrackManager(max_missed=1)
        manager.update([Detection("face", 0.9, (100, 100, 100, 100))])
        manager.update([])
        self.assertEqual(manager.update([]), [])


if __name__ == "__main__":
    unittest.main()
