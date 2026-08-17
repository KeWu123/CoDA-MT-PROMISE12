from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'code' / 'train_sliceeq_occ_oaac_strong_label11.py'
PIPELINE = ROOT / 'run_sliceeq_occ_oaac_strong_label11.sh'


class SliceEqOAACStrongLabel11ContractTest(unittest.TestCase):
    def test_label11_entry_reuses_the_exact_strong_method(self):
        source = TRAIN.read_text(encoding='utf-8')
        self.assertIn(
            'import train_sliceeq_occ_oaac_strong as strong', source)
        self.assertNotIn('def ordered_appearance_transform', source)
        self.assertIn('strong._configure_parent(flags)', source)
        self.assertIn('strong._run_cuda_smoke', source)
        self.assertIn('strong.parent.self_train(', source)

    def test_only_label_budget_and_experiment_identity_change(self):
        source = TRAIN.read_text(encoding='utf-8')
        locked_recipe = source.split(
            'locked_recipe = {', 1)[1].split('\n    }', 1)[0]
        for token in (
                "'labelnum': 11", "'max_iterations': 30000",
                "'batch_size': 24", "'labeled_bs': 12",
                "'base_lr': 0.01", "'seed': 1337"):
            self.assertIn(token, locked_recipe)
        self.assertIn('labelnum=11', source)
        self.assertIn("'11_labeled'", source)
        self.assertNotIn('EXPECTED_PRETRAINED_SHA256', source)

    def test_pipeline_uses_label11_pretrain_and_validation_best(self):
        source = PIPELINE.read_text(encoding='utf-8')
        self.assertIn('train_sliceeq_occ_oaac_strong_label11.py', source)
        self.assertIn('--labelnum 11', source)
        self.assertIn('unet_best_model.pth', source)
        self.assertIn('--auto_find_checkpoint False', source)
        self.assertNotIn('iter_29400.pth', source)


if __name__ == '__main__':
    unittest.main()
