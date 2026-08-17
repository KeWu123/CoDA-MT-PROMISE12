"""OAAC Strong 1.25x with the locked PROMISE12 11-label budget."""

import logging
import os
import sys

import torch

from utils.promise12_preflight import validate_promise12_root


EXPERIMENT_NAME = 'SliceEqOccOAACStrong_35_5_10_label11_seed1337'


def _import_strong_parent():
    original_argv = list(sys.argv)
    try:
        sys.argv = [original_argv[0]]
        import train_sliceeq_occ_oaac_strong as strong
    finally:
        sys.argv = original_argv
    return strong


strong = _import_strong_parent()
strong.parent.parser.set_defaults(exp=EXPERIMENT_NAME, labelnum=11)
args = strong.parent.parser.parse_args()


def _validate_args(flags):
    strong.parent._validate_args(flags)
    locked_recipe = {
        'exp': EXPERIMENT_NAME,
        'model': 'unet',
        'max_iterations': 30000,
        'batch_size': 24,
        'deterministic': 1,
        'base_lr': 0.01,
        'patch_size': [256, 256],
        'seed': 1337,
        'num_classes': 2,
        'labeled_bs': 12,
        'labelnum': 11,
        'ema_decay': 0.99,
        'consistency_type': 'mse',
        'consistency': 0.1,
        'consistency_rampup': 200.0,
        'sliceeq_radius': 1,
        'sliceeq_sigma_min': 0.45,
        'sliceeq_sigma_max': 0.85,
        'sliceeq_phase_min': -0.25,
        'sliceeq_phase_max': 0.25,
    }
    for name, expected in locked_recipe.items():
        actual = getattr(flags, name)
        if name == 'patch_size':
            actual = list(actual)
        if actual != expected:
            raise ValueError(
                'OAAC Strong label11 locks --{}={!r}; received {!r}'.format(
                    name, expected, actual))


def _validate_label11_checkpoint(path):
    normalized = os.path.abspath(path).replace('\\', '/').lower()
    if not any(marker in normalized for marker in (
            '11_labeled', 'label11', '11label')):
        raise RuntimeError(
            'The Pre10000 checkpoint path needs an explicit label11 marker: '
            '{}'.format(path))


def main(flags):
    _validate_args(flags)
    parent_hash = strong.parent.locked._sha256(strong.parent.__file__)
    if parent_hash != strong.EXPECTED_PARENT_TRAIN_SHA256:
        raise RuntimeError(
            'OAAC Strong parent changed: expected {}; got {}'.format(
                strong.EXPECTED_PARENT_TRAIN_SHA256, parent_hash))

    pretrained_checkpoint = \
        strong.parent.locked._resolve_pretrained_checkpoint(
            flags.pretrained_checkpoint)
    _validate_label11_checkpoint(pretrained_checkpoint)
    checkpoint_hash = strong.parent.locked._sha256(pretrained_checkpoint)
    dataset_report = validate_promise12_root(
        flags.root_path, strict_split=True, check_hdf5=True, labelnum=11)
    print('PROMISE12 label11 preflight: {}'.format(dataset_report))

    if not flags.deterministic:
        strong.cudnn.benchmark = True
        strong.cudnn.deterministic = False
    else:
        strong.cudnn.benchmark = False
        strong.cudnn.deterministic = True

    strong.args = flags
    strong.parent.locked._reset_stage_rng(flags.seed)
    strong._configure_parent(flags)

    snapshot_path = '../model/{}_11_labeled/self_train/{}'.format(
        flags.exp, flags.model)
    os.makedirs(snapshot_path, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S',
        handlers=[logging.FileHandler(snapshot_path + '/log.txt'),
                  logging.StreamHandler(sys.stdout)], force=True)
    logging.info(
        '========= START OAAC STRONG 1.25X LABEL11 SELF-TRAINING =========')
    logging.info(str(flags))
    logging.info('Label11 Pre10000 SHA-256: %s', checkpoint_hash)
    logging.info(
        'Algorithm is identical to label7 OAAC Strong: gamma/contrast/'
        'brightness ranges are jointly scaled by 1.25')

    strong._run_cuda_smoke(torch.device('cuda'))
    appearance_generator = torch.Generator(device='cuda')
    appearance_generator.manual_seed(strong.APPEARANCE_SEED)
    strong._context.reset(appearance_generator)
    training_result = strong.parent.self_train(
        flags, pretrained_checkpoint, snapshot_path)
    strong._context.assert_complete(
        expected_paired_calls=2 * (flags.max_iterations - 1000))
    logging.info(
        'OAAC Strong label11 call contract complete: paired=%d, '
        'diagnostics=%d',
        strong._context.paired_calls, strong._context.diagnostic_calls)
    print(training_result)


if __name__ == '__main__':
    main(args)
