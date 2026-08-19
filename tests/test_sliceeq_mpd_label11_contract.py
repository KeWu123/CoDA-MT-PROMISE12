from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'code' / 'train_sliceeq_occ_oaac_strong_mpd_label11.py'
RUNNER = ROOT / 'run_sliceeq_occ_oaac_strong_mpd_label11.sh'
UTILITY = ROOT / 'code' / 'utils' / 'sliceeq_mpd.py'


class SliceEqMPDLabel11ContractTest(unittest.TestCase):
    def test_label11_budget_and_method_are_locked(self):
        source = TRAIN.read_text(encoding='utf-8')
        self.assertIn('LABELNUM = 11', source)
        self.assertIn('LABELED_SLICES = 306', source)
        self.assertIn('labeled_case_count=LABELNUM', source)
        self.assertIn('labeled_slice_count=LABELED_SLICES', source)
        self.assertIn('strong.parent.sample_slice_profiles = sampler', source)
        self.assertNotIn("'root_path':", source)
        self.assertNotIn('EXPECTED_PRETRAINED_SHA256', source)

    def test_utility_preserves_label7_defaults_and_supports_label11(self):
        source = UTILITY.read_text(encoding='utf-8')
        self.assertIn('labeled_case_count=7', source)
        self.assertIn('labeled_slice_count=191', source)
        self.assertIn('all_names[:labeled_slice_count]', source)
        self.assertIn('all_names[labeled_slice_count:]', source)

    def test_runner_uses_label11_checkpoint_and_strict_test(self):
        source = RUNNER.read_text(encoding='utf-8')
        self.assertIn('train_sliceeq_occ_oaac_strong_mpd_label11.py', source)
        self.assertIn('--labelnum 11', source)
        self.assertIn('unet_best_model.pth', source)
        self.assertIn('--auto_find_checkpoint False', source)
        self.assertIn('*11_labeled*|*label11*|*11label*', source)


if __name__ == '__main__':
    unittest.main()
