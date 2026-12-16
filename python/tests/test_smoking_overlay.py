import unittest

import numpy as np

from python.detection_pipeline import draw_quit_smoking_overlay


class SmokingOverlayTests(unittest.TestCase):
    def test_draws_prominent_red_overlay_when_flag_is_true(self):
        frame = np.zeros((120, 240, 3), dtype=np.uint8)
        draw_quit_smoking_overlay(frame, True)
        self.assertGreater(int(frame[10, 55, 2]), 150)
        self.assertEqual(int(frame[10, 55, 1]), 0)

    def test_does_not_change_frame_when_flag_is_false(self):
        frame = np.zeros((120, 240, 3), dtype=np.uint8)
        before = frame.copy()
        draw_quit_smoking_overlay(frame, False)
        np.testing.assert_array_equal(frame, before)


if __name__ == "__main__":
    unittest.main()
