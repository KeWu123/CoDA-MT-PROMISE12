import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'code' / 'train_sliceeq_occ_ablation.py'
RUNNER = ROOT / 'run_sliceeq_occ_ablation.sh'
DOC = ROOT / 'docs' / 'SLICEEQ_OCC_ABLATIONS.md'


class SliceEqOccAblationContractTest(unittest.TestCase):
    def test_ablation_choices_are_locked(self):
        tree = ast.parse(TRAIN.read_text(encoding='utf-8'))
        source = TRAIN.read_text(encoding='utf-8')
        self.assertIn("choices=['full', 'no_labeled_reacq', 'hard_targets', 'image_only']", source)
        self.assertIn("flags.occ_ablation == 'hard_targets'", source)
        self.assertIn("flags.occ_ablation == 'image_only'", source)
        self.assertIn("flags.occ_ablation == 'no_labeled_reacq'", source)
        self.assertIsNotNone(tree)

    def test_runner_uses_shared_label7_protocol(self):
        source = RUNNER.read_text(encoding='utf-8')
        self.assertIn('OCC_ABLATION="${OCC_ABLATION:-hard_targets}"', source)
        self.assertIn('--labelnum 7', source)
        self.assertIn('--max_iterations 30000', source)
        self.assertIn('*7_labeled*|*label7*|*7label*', source)
        self.assertIn('cd "${ROOT}/code"', source)

    def test_document_names_required_runs(self):
        source = DOC.read_text(encoding='utf-8')
        for name in ('hard_targets', 'image_only', 'no_labeled_reacq'):
            self.assertIn(name, source)


if __name__ == '__main__':
    unittest.main()