import unittest

from python.smoking_detector import SmokingStateController


class TimeBasedSmokingStateTests(unittest.TestCase):
    def test_accumulated_evidence_triggers_over_time(self):
        controller = SmokingStateController(
            min_hits=2,
            trigger_threshold=1.0,
            decay_seconds=10.0,
            clear_after_seconds=2.0,
        )
        self.assertFalse(controller.update(1, None, object_score=0.8, now=0.0).smoking_flag)
        state = controller.update(1, None, object_score=0.8, now=0.1)
        self.assertTrue(state.smoking_flag)
        self.assertGreater(state.accumulated_score, 1.0)

    def test_flag_clears_after_time_gap_even_before_frame_count(self):
        controller = SmokingStateController(
            min_hits=1,
            trigger_threshold=0.1,
            clear_after_frames=100,
            clear_after_seconds=2.0,
        )
        self.assertTrue(controller.update(1, None, object_score=1.0, now=0.0).smoking_flag)
        self.assertFalse(controller.update(1, None, now=3.0).smoking_flag)

    def test_evidence_channels_are_preserved(self):
        controller = SmokingStateController(min_hits=1, trigger_threshold=0.1)
        state = controller.update(
            1,
            None,
            object_score=0.7,
            motion_score=0.2,
            behavior_score=0.4,
        )
        self.assertEqual(state.object_score, 0.7)
        self.assertEqual(state.motion_score, 0.2)
        self.assertEqual(state.behavior_score, 0.4)


if __name__ == "__main__":
    unittest.main()
