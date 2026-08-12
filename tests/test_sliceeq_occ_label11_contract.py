import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = ROOT / 'code' / 'utils' / 'promise12_preflight.py'
TRAIN = ROOT / 'code' / 'train_sliceeq_occ_label11.py'
TEST = ROOT / 'code' / 'test_sliceeq_occ_label11.py'
PRETRAIN = ROOT / 'code' / 'pretrain_sliceeq_occ_label11.py'
TRAIN_SH = ROOT / 'run_sliceeq_occ_label11.sh'
PRETRAIN_SH = ROOT / 'run_sliceeq_occ_label11_pretrain.sh'


class SliceEqOccLabel11ContractTest(unittest.TestCase):
    def test_preflight_supports_locked_7_and_11_budgets(self):
        tree = ast.parse(PREFLIGHT.read_text(encoding='utf-8'))
        assignments = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
        }
        self.assertEqual(assignments['LABELED_SLICE_COUNTS'],
                         {7: 191, 11: 306})

    def test_label11_launchers_lock_identity(self):
        train_source = TRAIN.read_text(encoding='utf-8')
        test_source = TEST.read_text(encoding='utf-8')
        self.assertIn("sys.argv.extend(['--labelnum', '11'])", train_source)
        self.assertIn("sys.argv.extend(['--labelnum', '11'])", test_source)
        self.assertIn('--pretrained_checkpoint', train_source)
        self.assertIn('--checkpoint_path', test_source)

    def test_pretrain_recipe_is_locked_to_11_and_10000(self):
        source = PRETRAIN.read_text(encoding='utf-8')
        runner = PRETRAIN_SH.read_text(encoding='utf-8')
        base = (ROOT / 'code' / 'train_coda.py').read_text(encoding='utf-8')
        self.assertIn('flags.labelnum = 11', source)
        self.assertIn('default=10000', source)
        self.assertIn("'net': model.state_dict()", base)
        self.assertIn('--pre_iterations 10000', runner)
        self.assertIn('cd "${ROOT}/code"', runner)

    def test_shell_runner_rejects_ambiguous_pretrain(self):
        source = TRAIN_SH.read_text(encoding='utf-8')
        self.assertIn('*11_labeled*|*label11*|*11label*', source)
        self.assertIn('--max_iterations 30000', source)
        self.assertIn('--batch_size 24', source)
        self.assertIn('--labeled_bs 12', source)
        self.assertIn('--seed 1337', source)
        self.assertIn('cd "${ROOT}/code"', source)


if __name__ == '__main__':
    unittest.main()