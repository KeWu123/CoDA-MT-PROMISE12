"""Run the next two locked SliceEqOcc appearance experiments.

Supported experiments are deliberately narrow:

* label-7 MP-OAAC: OAAC with a moment-preserving monotonic transform;
* label-11 OAAC: the original OAAC operator at the larger label budget.

The original SliceEqOcc and OAAC sources remain unchanged.
"""

import hashlib
import logging
import os
import sys

import torch

from utils.promise12_preflight import validate_promise12_root
from utils.sliceeq_mpoaac import moment_preserving_appearance_transform


EXPECTED_LABEL7_PRETRAINED_SHA256 = (
    '49e8883039a5712102dc17c5277009504b55c232a10a0af1de4d26fbb414b9b9')

SUPPORTED_EXPERIMENTS = {
    ('moment_preserving', 7):
        'SliceEqOccMPOAAC_35_5_10_label7_seed1337',
    ('original', 11):
        'SliceEqOccOAAC_35_5_10_label11_seed1337',
}


def _import_oaac_parent():
    original_argv = list(sys.argv)
    try:
        sys.argv = [original_argv[0]]
        import train_sliceeq_occ_oaac as oaac
    finally:
        sys.argv = original_argv
    return oaac


oaac = _import_oaac_parent()
oaac.parent.parser.add_argument(
    '--appearance_variant', type=str, required=True,
    choices=['original', 'moment_preserving'])
oaac.parent.parser.set_defaults(exp=None)
args = oaac.parent.parser.parse_args()


def _validate_flags(flags):
    oaac.parent._validate_args(flags)
    identity = (flags.appearance_variant, flags.labelnum)
    if identity not in SUPPORTED_EXPERIMENTS:
        raise ValueError(
            'Supported pairs are moment_preserving/label7 and '
            'original/label11; received {}/label{}'.format(*identity))
    expected_exp = SUPPORTED_EXPERIMENTS[identity]
    if flags.exp is None:
        flags.exp = expected_exp
    elif flags.exp != expected_exp:
        raise ValueError(
            'Locked experiment name is {}; received {}'.format(
                expected_exp, flags.exp))

    locked_recipe = {
        'model': 'unet',
        'max_iterations': 30000,
        'batch_size': 24,
        'deterministic': 1,
        'base_lr': 0.01,
        'patch_size': [256, 256],
        'seed': 1337,
        'num_classes': 2,
        'labeled_bs': 12,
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
                'Next OAAC experiments lock --{}={!r}; received {!r}'.format(
                    name, expected, actual))


def _normalized_source_sha256(path):
    with open(path, 'r', encoding='utf-8', newline=None) as source_file:
        source = source_file.read()
    return hashlib.sha256(source.encode('utf-8')).hexdigest()


def _check_checkpoint_identity(flags, checkpoint_path, checkpoint_hash):
    if flags.labelnum == 7:
        if checkpoint_hash != EXPECTED_LABEL7_PRETRAINED_SHA256:
            raise RuntimeError(
                'MP-OAAC label7 requires shared Pre10000 SHA-256 {}; got {}'
                .format(EXPECTED_LABEL7_PRETRAINED_SHA256, checkpoint_hash))
        return
    normalized = checkpoint_path.replace('\\', '/').lower()
    if not any(marker in normalized for marker in (
            '11_labeled', 'label11', '11label')):
        raise RuntimeError(
            'The label11 OAAC checkpoint path needs an explicit label11 '
            'marker: {}'.format(checkpoint_path))


def _select_transform(flags):
    if flags.appearance_variant == 'moment_preserving':
        oaac.ordered_appearance_transform = \
            moment_preserving_appearance_transform


def main(flags):
    _validate_flags(flags)
    parent_hash = _normalized_source_sha256(oaac.parent.__file__)
    if parent_hash != oaac.EXPECTED_PARENT_TRAIN_SHA256:
        raise RuntimeError(
            'SliceEqOcc parent changed: expected {}; got {}'.format(
                oaac.EXPECTED_PARENT_TRAIN_SHA256, parent_hash))

    pretrained_checkpoint = \
        oaac.parent.locked._resolve_pretrained_checkpoint(
            flags.pretrained_checkpoint)
    checkpoint_hash = oaac.parent.locked._sha256(pretrained_checkpoint)
    _check_checkpoint_identity(
        flags, pretrained_checkpoint, checkpoint_hash)
    dataset_report = validate_promise12_root(
        flags.root_path, strict_split=True, check_hdf5=True,
        labelnum=flags.labelnum)
    print('PROMISE12 preflight: {}'.format(dataset_report))

    if not flags.deterministic:
        oaac.cudnn.benchmark = True
        oaac.cudnn.deterministic = False
    else:
        oaac.cudnn.benchmark = False
        oaac.cudnn.deterministic = True

    oaac.parent.locked._reset_stage_rng(flags.seed)
    _select_transform(flags)
    oaac._configure_parent(flags)

    snapshot_path = '../model/{}_{}_labeled/self_train/{}'.format(
        flags.exp, flags.labelnum, flags.model)
    os.makedirs(snapshot_path, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S',
        handlers=[logging.FileHandler(snapshot_path + '/log.txt'),
                  logging.StreamHandler(sys.stdout)], force=True)
    logging.info(
        '================ START %s LABEL%d SELF-TRAINING ================',
        flags.appearance_variant.upper(), flags.labelnum)
    logging.info(str(flags))
    logging.info('Shared Pre10000 SHA-256: %s', checkpoint_hash)
    if flags.appearance_variant == 'moment_preserving':
        logging.info(
            'MP-OAAC: log-gamma=[-0.20,0.20], then positive affine '
            'restoration of each sample mean and population std')
        logging.info(
            'MP-OAAC changes no target, coordinate, network, loss, teacher, '
            'validation rule or inference operation')
    else:
        logging.info(
            'Label11 OAAC reuses the original gamma/contrast/brightness '
            'operator without changing the label7 method definition')

    oaac._run_cuda_smoke(torch.device('cuda'))
    appearance_generator = torch.Generator(device='cuda')
    appearance_generator.manual_seed(oaac.APPEARANCE_SEED)
    oaac._context.reset(appearance_generator)
    training_result = oaac.parent.self_train(
        flags, pretrained_checkpoint, snapshot_path)
    oaac._context.assert_complete(
        expected_paired_calls=2 * (flags.max_iterations - 1000))
    logging.info(
        'Appearance parent call contract complete: paired=%d, diagnostics=%d',
        oaac._context.paired_calls, oaac._context.diagnostic_calls)
    print(training_result)


if __name__ == '__main__':
    main(args)
