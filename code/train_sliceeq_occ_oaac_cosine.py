"""Original SliceEqOcc-OAAC with per-step cosine LR convergence."""

import hashlib
import logging
import os
import sys

import torch

from utils.promise12_preflight import validate_promise12_root
from utils.sliceeq_oaac_schedule import cosine_learning_rate


EXPECTED_PRETRAINED_SHA256 = (
    '49e8883039a5712102dc17c5277009504b55c232a10a0af1de4d26fbb414b9b9')
EXPERIMENT_NAME = 'SliceEqOccOAACCosine_35_5_10_label7_seed1337'


def _import_oaac_parent():
    original_argv = list(sys.argv)
    try:
        sys.argv = [original_argv[0]]
        import train_sliceeq_occ_oaac as oaac
    finally:
        sys.argv = original_argv
    return oaac


oaac = _import_oaac_parent()
oaac.parent.parser.set_defaults(exp=EXPERIMENT_NAME)
args = oaac.parent.parser.parse_args()

_original_sgd = oaac.parent.base.optim.SGD
_original_writer = oaac.parent.base.SummaryWriter
_scheduled_optimizer = None


class _CosineSGD(_original_sgd):
    def __init__(self, *optimizer_args, max_iterations, **optimizer_kwargs):
        super().__init__(*optimizer_args, **optimizer_kwargs)
        self.schedule_base_lrs = [
            float(group['lr']) for group in self.param_groups]
        self.schedule_max_iterations = int(max_iterations)
        self.schedule_iteration = 0
        self.last_scheduled_lr = self.schedule_base_lrs[0]

    def step(self, closure=None):
        scheduled_lrs = [
            cosine_learning_rate(
                base_lr, self.schedule_iteration,
                self.schedule_max_iterations)
            for base_lr in self.schedule_base_lrs
        ]
        for parameter_group, scheduled_lr in zip(
                self.param_groups, scheduled_lrs):
            parameter_group['lr'] = scheduled_lr
        self.last_scheduled_lr = scheduled_lrs[0]
        result = super().step(closure)
        self.schedule_iteration += 1
        if self.schedule_iteration == 1 or \
                self.schedule_iteration % 200 == 0:
            logging.info(
                'OAAC cosine LR iteration %d/%d: %.8f',
                self.schedule_iteration, self.schedule_max_iterations,
                self.last_scheduled_lr)
        return result


class _LRAwareSummaryWriter:
    """Report the actual scheduled LR in the inherited TensorBoard stream."""

    def __init__(self, *writer_args, **writer_kwargs):
        self._writer = _original_writer(*writer_args, **writer_kwargs)

    def add_scalar(self, tag, scalar_value, *writer_args, **writer_kwargs):
        if tag == 'info/lr' and _scheduled_optimizer is not None:
            scalar_value = _scheduled_optimizer.last_scheduled_lr
        return self._writer.add_scalar(
            tag, scalar_value, *writer_args, **writer_kwargs)

    def __getattr__(self, name):
        return getattr(self._writer, name)


def _install_cosine_schedule(flags):
    def optimizer_factory(*optimizer_args, **optimizer_kwargs):
        global _scheduled_optimizer
        if _scheduled_optimizer is not None:
            raise RuntimeError('Cosine optimizer was already constructed')
        _scheduled_optimizer = _CosineSGD(
            *optimizer_args, max_iterations=flags.max_iterations,
            **optimizer_kwargs)
        return _scheduled_optimizer

    oaac.parent.base.optim.SGD = optimizer_factory
    oaac.parent.base.SummaryWriter = _LRAwareSummaryWriter


def _validate_args(flags):
    oaac.parent._validate_args(flags)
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
        'labelnum': 7,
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
                'OAAC cosine locks --{}={!r}; received {!r}'.format(
                    name, expected, actual))


def _normalized_source_sha256(path):
    with open(path, 'r', encoding='utf-8', newline=None) as source_file:
        source = source_file.read()
    return hashlib.sha256(source.encode('utf-8')).hexdigest()


def main(flags):
    _validate_args(flags)
    parent_hash = _normalized_source_sha256(oaac.parent.__file__)
    if parent_hash != oaac.EXPECTED_PARENT_TRAIN_SHA256:
        raise RuntimeError(
            'SliceEqOcc parent changed: expected {}; got {}'.format(
                oaac.EXPECTED_PARENT_TRAIN_SHA256, parent_hash))

    pretrained_checkpoint = \
        oaac.parent.locked._resolve_pretrained_checkpoint(
            flags.pretrained_checkpoint)
    checkpoint_hash = oaac.parent.locked._sha256(pretrained_checkpoint)
    if checkpoint_hash != EXPECTED_PRETRAINED_SHA256:
        raise RuntimeError(
            'OAAC cosine requires shared Pre10000 SHA-256 {}; got {}'.format(
                EXPECTED_PRETRAINED_SHA256, checkpoint_hash))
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
    oaac._configure_parent(flags)
    _install_cosine_schedule(flags)

    snapshot_path = '../model/{}_{}_labeled/self_train/{}'.format(
        flags.exp, flags.labelnum, flags.model)
    os.makedirs(snapshot_path, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S',
        handlers=[logging.FileHandler(snapshot_path + '/log.txt'),
                  logging.StreamHandler(sys.stdout)], force=True)
    logging.info(
        '================ START OAAC COSINE SELF-TRAINING ================')
    logging.info(str(flags))
    logging.info('Shared Pre10000 SHA-256: %s', checkpoint_hash)
    logging.info(
        'OAAC cosine schedule: lr(t)=0.5*base_lr*(1+cos(pi*t/T)), '
        'base_lr=%.6f, T=%d; no warm restart or extra optimizer phase',
        flags.base_lr, flags.max_iterations)
    logging.info(
        'Appearance, targets, losses, EMA, validation and inference are '
        'identical to the original OAAC run')

    oaac._run_cuda_smoke(torch.device('cuda'))
    appearance_generator = torch.Generator(device='cuda')
    appearance_generator.manual_seed(oaac.APPEARANCE_SEED)
    oaac._context.reset(appearance_generator)
    training_result = oaac.parent.self_train(
        flags, pretrained_checkpoint, snapshot_path)
    oaac._context.assert_complete(
        expected_paired_calls=2 * (flags.max_iterations - 1000))
    if _scheduled_optimizer is None or \
            _scheduled_optimizer.schedule_iteration != flags.max_iterations:
        raise RuntimeError(
            'Cosine schedule did not execute exactly {} steps'.format(
                flags.max_iterations))
    logging.info(
        'OAAC parent call contract complete: paired=%d, diagnostics=%d',
        oaac._context.paired_calls, oaac._context.diagnostic_calls)
    print(training_result)


if __name__ == '__main__':
    main(args)
