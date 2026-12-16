import unittest

from python.detection_pipeline import Detection
from python.evaluation import evaluate_frames


class EvaluationTests(unittest.TestCase):
    def test_reports_precision_recall_and_false_positives(self):
        truth = [[Detection("cigarette", 1.0, (10, 10, 20, 20))], []]
        predictions = [
            [
                Detection("cigarette", 0.9, (10, 10, 20, 20)),
                Detection("smoke", 0.8, (50, 50, 10, 10)),
            ],
            [Detection("cigarette", 0.7, (10, 10, 20, 20))],
        ]
        result = evaluate_frames(truth, predictions)
        self.assertEqual((result.true_positives, result.false_positives, result.false_negatives), (1, 2, 0))
        self.assertAlmostEqual(result.precision, 1 / 3)
        self.assertAlmostEqual(result.recall, 1.0)
        self.assertAlmostEqual(result.false_positives_per_frame, 1.0)

    def test_rejects_unaligned_frame_lists(self):
        with self.assertRaises(ValueError):
            evaluate_frames([[]], [])


if __name__ == "__main__":
    unittest.main()
