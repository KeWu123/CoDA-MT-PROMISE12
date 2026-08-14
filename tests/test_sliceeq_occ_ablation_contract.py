import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / 'code' / 'train_sliceeq_occ_ablation.py'
RUNNER = ROOT / 'run_sliceeq_occ_ablation.sh'
PIPELINE = ROOT / 'run_sliceeq_occ_ablation_pipeline.sh'
M0_M1_PIPELINE = ROOT / 'run_sliceeq_occ_m0_m1_pipeline.sh'
M2_M3_PIPELINE = ROOT / 'run_sliceeq_occ_m2_m3_pipeline.sh'
DOC = ROOT / 'docs' / 'SLICEEQ_OCC_ABLATIONS.md'


class SliceEqOccAblationContractTest(unittest.TestCase):
    def test_ablation_choices_are_locked(self):
        tree = ast.parse(TRAIN.read_text(encoding='utf-8'))
        source = TRAIN.read_text(encoding='utf-8')
        self.assertIn("choices=['baseline', 'image_only', 'aligned_occ', 'full',", source)
        self.assertIn("components['target_mode'] == 'hard'", source)
        self.assertIn("components['target_mode'] == 'center'", source)
        self.assertIn("not components['use_labeled_reacq']", source)
        self.assertIn("if components['teacher_uses_neighbors']", source)
        self.assertIn('ema_model(unlabeled_images)', source)
        self.assertIn("if components['reacquire_unlabeled_image']", source)
        self.assertIn('unlabeled_reacquired_images = unlabeled_images', source)
        self.assertIsNotNone(tree)

    def test_incremental_chain_adds_exactly_one_component(self):
        namespace = {}
        tree = ast.parse(TRAIN.read_text(encoding='utf-8'))
        assignment = next(
            node for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name)
                    and target.id == 'ABLATION_COMPONENTS'
                    for target in node.targets))
        exec(compile(ast.Module(body=[assignment], type_ignores=[]),
                     str(TRAIN), 'exec'), namespace)
        components = namespace['ABLATION_COMPONENTS']

        self.assertEqual(components['baseline'], {
            'target_mode': 'center',
            'reacquire_unlabeled_image': False,
            'teacher_uses_neighbors': False,
            'use_labeled_reacq': False})
        self.assertEqual(components['image_only'], {
            'target_mode': 'center',
            'reacquire_unlabeled_image': True,
            'teacher_uses_neighbors': False,
            'use_labeled_reacq': False})
        self.assertEqual(components['aligned_occ'], {
            'target_mode': 'fractional',
            'reacquire_unlabeled_image': True,
            'teacher_uses_neighbors': True,
            'use_labeled_reacq': False})
        self.assertEqual(components['full'], {
            'target_mode': 'fractional',
            'reacquire_unlabeled_image': True,
            'teacher_uses_neighbors': True,
            'use_labeled_reacq': True})
        self.assertEqual(
            components['no_labeled_reacq'], components['aligned_occ'])
        self.assertEqual(components['hard_targets'], {
            'target_mode': 'hard',
            'reacquire_unlabeled_image': True,
            'teacher_uses_neighbors': True,
            'use_labeled_reacq': True})

    def test_runner_uses_shared_label7_protocol(self):
        source = RUNNER.read_text(encoding='utf-8')
        self.assertIn('OCC_ABLATION="${OCC_ABLATION:-image_only}"', source)
        self.assertIn('SliceEqOccIncremental_${OCC_ABLATION}', source)
        self.assertIn(
            'baseline|image_only|aligned_occ|full|no_labeled_reacq|hard_targets',
            source)
        self.assertIn('--labelnum 7', source)
        self.assertIn('--max_iterations 30000', source)
        self.assertIn('*7_labeled*|*label7*|*7label*', source)
        self.assertIn('cd "${ROOT}/code"', source)

    def test_document_names_required_runs(self):
        source = DOC.read_text(encoding='utf-8')
        for name in ('baseline', 'image_only', 'aligned_occ', 'full',
                     'hard_targets', 'PosteriorOcc'):
            self.assertIn(name, source)

    def test_shared_pipeline_trains_then_tests_in_order(self):
        source = PIPELINE.read_text(encoding='utf-8')
        self.assertIn('for stage in "${STAGE_LIST[@]}"', source)
        self.assertIn('bash "${ROOT}/run_sliceeq_occ_ablation.sh"', source)
        self.assertIn('python -u test_sliceeq_occ.py', source)
        self.assertIn('unet_best_model.pth', source)
        self.assertIn('performance.txt', source)
        self.assertIn('ALLOW_EXISTING="${ALLOW_EXISTING:-0}"', source)

    def test_stage_wrappers_lock_the_requested_pairs(self):
        m0_m1 = M0_M1_PIPELINE.read_text(encoding='utf-8')
        m2_m3 = M2_M3_PIPELINE.read_text(encoding='utf-8')
        self.assertIn('STAGES="baseline image_only"', m0_m1)
        self.assertIn('PIPELINE_NAME="m0_m1"', m0_m1)
        self.assertIn('STAGES="aligned_occ full"', m2_m3)
        self.assertIn('PIPELINE_NAME="m2_m3"', m2_m3)


if __name__ == '__main__':
    unittest.main()
