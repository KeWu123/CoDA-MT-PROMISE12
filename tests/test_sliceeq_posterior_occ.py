import sys
import unittest
from pathlib import Path

import torch

CODE_ROOT = Path(__file__).resolve().parents[1] / 'code'
sys.path.insert(0, str(CODE_ROOT))

from utils.sliceeq_posterior import (  # noqa: E402
    lcc_projected_posterior,
    posterior_softness,
    profile_weighted_posterior,
)


class SliceEqPosteriorOccupancyTest(unittest.TestCase):
    def test_lcc_projection_preserves_confidence_and_topology(self):
        logits = torch.tensor([[[[2.0, -2.0]], [[-2.0, 2.0]]]])
        mask = torch.tensor([[[0, 1]]])
        posterior = lcc_projected_posterior(logits, mask)
        confidence = torch.softmax(logits, dim=1).max(dim=1).values
        expected_fg = torch.where(mask > 0, confidence, 1.0 - confidence)
        self.assertTrue(torch.allclose(posterior[:, 1], expected_fg))
        self.assertTrue(torch.equal(posterior.argmax(dim=1), mask))
        self.assertFalse(posterior.requires_grad)

    def test_profile_integration_is_exact_weighted_posterior(self):
        stack = torch.tensor([[[[[0.8]], [[0.2]]],
                               [[[0.4]], [[0.6]]],
                               [[[0.1]], [[0.9]]]]])
        weights = torch.tensor([[0.2, 0.3, 0.5]])
        actual = profile_weighted_posterior(stack, weights)
        expected = torch.tensor([[[[0.33]], [[0.67]]]])
        self.assertTrue(torch.allclose(actual, expected))
        self.assertTrue(torch.allclose(
            actual.sum(dim=1), torch.ones_like(actual[:, 0])))

    def test_hard_teacher_reduces_to_original_hard_occupancy(self):
        labels = torch.tensor([[[[0]], [[1]], [[1]]]])
        stack = torch.nn.functional.one_hot(
            labels, num_classes=2).permute(0, 1, 4, 2, 3).float()
        weights = torch.tensor([[0.2, 0.3, 0.5]])
        actual = profile_weighted_posterior(stack, weights)
        expected = torch.tensor([[[[0.2]], [[0.8]]]])
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(float(posterior_softness(stack[:, 1])), 0.0)

    def test_invalid_profile_fails_loudly(self):
        stack = torch.full((1, 3, 2, 1, 1), 0.5)
        with self.assertRaises(ValueError):
            profile_weighted_posterior(
                stack, torch.tensor([[0.2, 0.2, 0.2]]))


if __name__ == '__main__':
    unittest.main()