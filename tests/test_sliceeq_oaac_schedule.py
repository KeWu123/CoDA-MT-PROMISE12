import sys
import unittest
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parents[1] / 'code'
sys.path.insert(0, str(CODE_ROOT))

from utils.sliceeq_oaac_schedule import cosine_learning_rate  # noqa: E402


class SliceEqOAACScheduleTest(unittest.TestCase):
    def test_cosine_endpoints_and_midpoint(self):
        self.assertAlmostEqual(cosine_learning_rate(0.01, 0, 30000), 0.01)
        self.assertAlmostEqual(
            cosine_learning_rate(0.01, 15000, 30000), 0.005)
        self.assertAlmostEqual(
            cosine_learning_rate(0.01, 30000, 30000), 0.0)

    def test_cosine_schedule_is_monotonic(self):
        values = [
            cosine_learning_rate(0.01, iteration, 30000)
            for iteration in range(0, 30001, 100)
        ]
        self.assertTrue(all(
            left >= right for left, right in zip(values, values[1:])))

    def test_invalid_schedule_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            cosine_learning_rate(0.0, 0, 30000)
        with self.assertRaises(ValueError):
            cosine_learning_rate(0.01, -1, 30000)
        with self.assertRaises(ValueError):
            cosine_learning_rate(0.01, 0, 0)


if __name__ == '__main__':
    unittest.main()
