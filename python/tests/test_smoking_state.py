import unittest

from python.smoking_detector import SmokingStateController


class SmokingStateControllerTests(unittest.TestCase):
    def test_requires_multiple_hits_before_raising_flag(self):
        events = []
        controller = SmokingStateController(min_hits=3, clear_after_frames=4, on_state_change=events.append)
        self.assertFalse(controller.update(1, 0.8).smoking_flag)
        self.assertFalse(controller.update(1, 0.8).smoking_flag)
        self.assertTrue(controller.update(1, 0.8).smoking_flag)
        self.assertEqual(events, [(1, False, True)])

    def test_holds_across_brief_gaps_and_clears_after_cooldown(self):
        controller = SmokingStateController(min_hits=1, clear_after_frames=4)
        self.assertTrue(controller.update(1, 0.8).smoking_flag)
        self.assertTrue(controller.update(1, None).smoking_flag)
        self.assertTrue(controller.update(1, None).smoking_flag)
        self.assertTrue(controller.update(1, None).smoking_flag)
        self.assertFalse(controller.update(1, None).smoking_flag)

    def test_separate_faces_have_independent_state(self):
        controller = SmokingStateController(min_hits=2)
        controller.update(1, 0.8)
        controller.update(2, 0.8)
        self.assertTrue(controller.update(1, 0.8).smoking_flag)
        self.assertFalse(controller.update(2, None).smoking_flag)


if __name__ == "__main__":
    unittest.main()
