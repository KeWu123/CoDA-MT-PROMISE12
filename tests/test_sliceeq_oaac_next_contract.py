from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'code' / 'train_sliceeq_occ_oaac_next.py'
UTILITY = ROOT / 'code' / 'utils' / 'sliceeq_mpoaac.py'
PIPELINE = ROOT / 'run_sliceeq_occ_oaac_next_pair.sh'


class SliceEqOAACNextContractTest(unittest.TestCase):
    def test_only_two_preregistered_experiments_are_supported(self):
        source = TRAIN.read_text(encoding='utf-8')
        self.assertIn("('moment_preserving', 7)", source)
        self.assertIn("('original', 11)", source)
        self.assertIn('EXPECTED_LABEL7_PRETRAINED_SHA256', source)
        self.assertIn('labelnum=flags.labelnum', source)

    def test_optimized_operator_preserves_moments_without_geometry(self):
        source = UTILITY.read_text(encoding='utf-8')
        self.assertIn('source_mean + source_std', source)
        self.assertIn('torch.exp(log_gamma)', source)
        for forbidden in ('interpolate', 'grid_sample', '.clamp(', 'randn'):
            self.assertNotIn(forbidden, source)

    def test_original_parent_and_loss_are_reused(self):
        source = TRAIN.read_text(encoding='utf-8')
        self.assertIn('import train_sliceeq_occ_oaac as oaac', source)
        self.assertIn('training_result = oaac.parent.self_train(', source)
        self.assertNotIn('.backward(', source)
        self.assertNotIn('optimizer.step', source)
        self.assertNotIn('test_single_volume', source)

    def test_pipeline_runs_label7_then_label11_and_tests_best_only(self):
        source = PIPELINE.read_text(encoding='utf-8')
        first = source.index(
            'run_one moment_preserving 7')
        second = source.index('run_one original 11')
        self.assertLess(first, second)
        self.assertIn('unet_best_model.pth', source)
        self.assertIn('--auto_find_checkpoint False', source)
        self.assertNotIn('iter_27000.pth', source)


if __name__ == '__main__':
    unittest.main()
