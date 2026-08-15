from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'code' / 'train_sliceeq_occ_oaac_cosine.py'
SCHEDULE = ROOT / 'code' / 'utils' / 'sliceeq_oaac_schedule.py'
PIPELINE = ROOT / 'run_sliceeq_occ_oaac_cosine.sh'


class SliceEqOAACCosineContractTest(unittest.TestCase):
    def test_recipe_is_locked_to_label7(self):
        source = TRAIN.read_text(encoding='utf-8')
        self.assertIn("'labelnum': 7", source)
        self.assertIn("'max_iterations': 30000", source)
        self.assertIn('EXPECTED_PRETRAINED_SHA256', source)
        self.assertNotIn('moment_preserving', source)

    def test_cosine_changes_optimizer_only(self):
        source = TRAIN.read_text(encoding='utf-8')
        self.assertIn('class _CosineSGD(_original_sgd):', source)
        self.assertIn('oaac.parent.self_train(', source)
        self.assertIn('oaac._configure_parent(flags)', source)
        self.assertNotIn('ordered_appearance_transform =', source)
        self.assertNotIn('.backward(', source)
        self.assertNotIn('test_single_volume', source)

    def test_schedule_has_no_restart_or_tunable_floor(self):
        source = SCHEDULE.read_text(encoding='utf-8')
        self.assertIn('math.cos(math.pi * progress)', source)
        self.assertNotIn('restart', source.lower())
        self.assertNotIn('min_lr', source)

    def test_pipeline_tests_validation_selected_checkpoint_only(self):
        source = PIPELINE.read_text(encoding='utf-8')
        self.assertIn('train_sliceeq_occ_oaac_cosine.py', source)
        self.assertIn('unet_best_model.pth', source)
        self.assertIn('--auto_find_checkpoint False', source)
        self.assertNotIn('iter_27000.pth', source)


if __name__ == '__main__':
    unittest.main()
