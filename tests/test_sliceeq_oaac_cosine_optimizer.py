import sys
import unittest
from pathlib import Path

import torch


CODE_ROOT = Path(__file__).resolve().parents[1] / 'code'
sys.path.insert(0, str(CODE_ROOT))

original_argv = list(sys.argv)
try:
    sys.argv = [original_argv[0]]
    import train_sliceeq_occ_oaac_cosine as cosine  # noqa: E402
finally:
    sys.argv = original_argv


class SliceEqOAACCosineOptimizerTest(unittest.TestCase):
    def test_optimizer_applies_expected_step_learning_rates(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = cosine._CosineSGD(
            [parameter], lr=0.01, max_iterations=4)
        observed = []
        for _ in range(4):
            optimizer.zero_grad()
            parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            observed.append(optimizer.last_scheduled_lr)
        expected = [
            cosine.cosine_learning_rate(0.01, iteration, 4)
            for iteration in range(4)
        ]
        for actual, target in zip(observed, expected):
            self.assertAlmostEqual(actual, target)
        self.assertEqual(optimizer.schedule_iteration, 4)

    def test_loaded_optimizer_state_does_not_replace_schedule_base_lr(self):
        source_parameter = torch.nn.Parameter(torch.tensor([1.0]))
        source = torch.optim.SGD([source_parameter], lr=0.123)
        target_parameter = torch.nn.Parameter(torch.tensor([1.0]))
        target = cosine._CosineSGD(
            [target_parameter], lr=0.01, max_iterations=4)
        target.load_state_dict(source.state_dict())
        target_parameter.grad = torch.ones_like(target_parameter)
        target.step()
        self.assertAlmostEqual(target.last_scheduled_lr, 0.01)
        self.assertAlmostEqual(target.param_groups[0]['lr'], 0.01)


if __name__ == '__main__':
    unittest.main()
