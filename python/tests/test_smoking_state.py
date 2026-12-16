import unittest
import math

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

    def test_accumulated_evidence_decays_once_per_elapsed_interval(self):
        controller = SmokingStateController(
            min_hits=1,
            trigger_threshold=0.1,
            decay_seconds=2.0,
            clear_after_seconds=10.0,
        )
        controller.update(1, object_score=0.8, now=0.0)
        first_decay = controller.update(1, evidence_observed=False, now=1.0)
        second_decay = controller.update(1, evidence_observed=False, now=1.5)
        expected_first = 0.65 * 0.8 * math.exp(-1 / 2.0)
        expected = 0.65 * 0.8 * math.exp(-1.5 / 2.0)
        self.assertAlmostEqual(first_decay.accumulated_score, expected_first)
        self.assertAlmostEqual(second_decay.accumulated_score, expected)


if __name__ == "__main__":
    unittest.main()
