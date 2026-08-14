import sys
import unittest
from pathlib import Path

import torch


CODE_ROOT = Path(__file__).resolve().parents[1] / 'code'
sys.path.insert(0, str(CODE_ROOT))

from utils.sliceeq_mpoaac import (  # noqa: E402
    moment_preserving_appearance_transform)


class SliceEqMPOAACTest(unittest.TestCase):
    @staticmethod
    def _generator(seed=1339):
        return torch.Generator(device='cpu').manual_seed(seed)

    @staticmethod
    def _moments(images):
        mean = images.mean(dim=(1, 2, 3))
        std = ((images - mean[:, None, None, None]).square().mean(
            dim=(1, 2, 3))).sqrt()
        return mean, std

    def test_transform_is_active_finite_and_moment_preserving(self):
        images = torch.rand((4, 1, 24, 25), generator=self._generator(7))
        transformed, metadata = moment_preserving_appearance_transform(
            images, self._generator())
        source_mean, source_std = self._moments(images)
        target_mean, target_std = self._moments(transformed)
        self.assertEqual(transformed.shape, images.shape)
        self.assertTrue(torch.isfinite(transformed).all())
        self.assertTrue(torch.allclose(
            source_mean, target_mean, atol=2e-6, rtol=2e-6))
        self.assertTrue(torch.allclose(
            source_std, target_std, atol=2e-6, rtol=2e-6))
        self.assertGreater(
            float(metadata['appearance_normalized_absolute_change']), 0.0)

    def test_mapping_remains_strictly_monotonic(self):
        images = torch.linspace(-2.0, 3.0, 100).reshape(1, 1, 10, 10)
        transformed, _ = moment_preserving_appearance_transform(
            images, self._generator())
        self.assertTrue((transformed.flatten()[1:] >
                         transformed.flatten()[:-1]).all())

    def test_constant_images_are_exact_identity(self):
        images = torch.full((2, 1, 8, 9), 3.25)
        transformed, metadata = moment_preserving_appearance_transform(
            images, self._generator())
        self.assertTrue(torch.equal(images, transformed))
        self.assertEqual(
            float(metadata['appearance_active_sample_fraction']), 0.0)

    def test_seed_is_independent_and_reproducible(self):
        images = torch.rand((3, 1, 12, 13), generator=self._generator(5))
        first, _ = moment_preserving_appearance_transform(
            images, self._generator(1339))
        repeated, _ = moment_preserving_appearance_transform(
            images, self._generator(1339))
        different, _ = moment_preserving_appearance_transform(
            images, self._generator(1340))
        self.assertTrue(torch.equal(first, repeated))
        self.assertFalse(torch.equal(first, different))


if __name__ == '__main__':
    unittest.main()
