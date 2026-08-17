from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'code' / 'train_sliceeq_occ_oaac_strong.py'
UTILITY = ROOT / 'code' / 'utils' / 'sliceeq_oaac_strong.py'
PIPELINE = ROOT / 'run_sliceeq_occ_oaac_strong.sh'


class SliceEqOAACStrongPortableContractTest(unittest.TestCase):
    def test_data_path_is_portable_but_recipe_remains_locked(self):
        source = TRAIN.read_text(encoding='utf-8')
        locked_recipe = source.split(
            'locked_recipe = {', 1)[1].split('\n    }', 1)[0]
        self.assertNotIn("'root_path':", locked_recipe)
        for token in (
                "'exp': 'SliceEqOccOAACStrong_PROMISE12'",
                "'max_iterations': 30000", "'batch_size': 24",
                "'labeled_bs': 12", "'labelnum': 7", "'seed': 1337"):
            self.assertIn(token, locked_recipe)
        self.assertIn('strict_split=True', source)
        self.assertIn('check_hdf5=True', source)

    def test_strong_ranges_are_the_only_algorithm_change(self):
        source = UTILITY.read_text(encoding='utf-8')
        for token in (
                'OAAC_SCALE = 1.25',
                'LOG_GAMMA_RANGE = (-0.25, 0.25)',
                'LOG_CONTRAST_RANGE = (-0.1875, 0.1875)',
                'BRIGHTNESS_SPAN_RANGE = (-0.125, 0.125)'):
            self.assertIn(token, source)
        self.assertNotIn('probability', source.lower())

    def test_pipeline_uses_shared_pretrain_and_validation_best_only(self):
        source = PIPELINE.read_text(encoding='utf-8')
        self.assertIn('PRETRAINED_CHECKPOINT', source)
        self.assertIn('train_sliceeq_occ_oaac_strong.py', source)
        self.assertIn('unet_best_model.pth', source)
        self.assertIn('--auto_find_checkpoint False', source)
        self.assertNotIn('iter_29400.pth', source)


if __name__ == '__main__':
    unittest.main()
