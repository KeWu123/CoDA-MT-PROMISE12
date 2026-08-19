"""Label-11 SliceEqOcc-OAAC-Strong with a train-only MPD profile design."""

import logging
import os
import sys

import torch
import torch.backends.cudnn as cudnn

from utils.sliceeq_mpd import FrozenProfileSampler, build_direct_design_artifact


LABELNUM = 11
LABELED_SLICES = 306
EXPERIMENT = 'SliceEqOccOAACStrongMPD_35_5_10_label11_seed1337'
EXPECTED_STRONG_TRAIN_SHA256 = (
    'b3219557df39aee680b5bc055b9ff6dc88f5acfa03e8ed1fa5042aacade5bf60')
DESIGN_ARTIFACT_FILENAME = 'mpd_profile_design.json'
_ORIGINAL_ARGV = list(sys.argv)


def _inject_default(flag, value):
    if flag not in sys.argv:
        sys.argv.extend([flag, str(value)])


_inject_default('--exp', EXPERIMENT)
_inject_default('--labelnum', LABELNUM)

import train_sliceeq_occ_oaac_strong as strong  # noqa: E402


args = strong.args


def _read_list(root_path, filename):
    path = os.path.join(root_path, filename)
    with open(path, 'r', encoding='utf-8-sig') as stream:
        return [line.strip() for line in stream if line.strip()]


def _case_name(slice_name):
    if '_slice_' not in slice_name:
        raise ValueError('Unexpected PROMISE12 slice name: {}'.format(slice_name))
    return slice_name.split('_slice_', 1)[0]


def _validate_label11_boundary(root_path):
    train_cases = _read_list(root_path, 'train.list')
    train_slices = _read_list(root_path, 'train_slices.list')
    expected_cases = set(train_cases[:LABELNUM])
    selected_slices = train_slices[:LABELED_SLICES]
    selected_cases = {_case_name(item) for item in selected_slices}
    if len(train_cases) < LABELNUM or len(selected_slices) != LABELED_SLICES:
        raise RuntimeError('PROMISE12 does not contain the locked 11-label budget')
    if selected_cases != expected_cases:
        raise RuntimeError(
            'The first {} slices do not match the first {} cases'.format(
                LABELED_SLICES, LABELNUM))
    if any(_case_name(item) in expected_cases
           for item in train_slices[LABELED_SLICES:]):
        raise RuntimeError('The label-11 boundary splits a patient')
    return train_cases[:LABELNUM]


def _validate_args(flags):
    strong.parent._validate_args(flags)
    locked = {
        'exp': EXPERIMENT,
        'model': 'unet',
        'max_iterations': 30000,
        'batch_size': 24,
        'deterministic': 1,
        'base_lr': 0.01,
        'patch_size': [256, 256],
        'seed': 1337,
        'num_classes': 2,
        'labeled_bs': 12,
        'labelnum': LABELNUM,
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
    for name, expected in locked.items():
        actual = getattr(flags, name)
        if name == 'patch_size':
            actual = list(actual)
        if actual != expected:
            raise ValueError(
                'MPD label11 locks --{}={!r}; received {!r}'.format(
                    name, expected, actual))
    if '--pretrained_checkpoint' not in _ORIGINAL_ARGV:
        raise ValueError(
            'MPD label11 requires an explicit label11 Pre10000 checkpoint')


def _run_sampler_smoke(device, sampler):
    cpu_before = torch.random.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()
    first_generator = torch.Generator(device=device).manual_seed(args.seed)
    repeat_generator = torch.Generator(device=device).manual_seed(args.seed)
    call = dict(
        batch_size=128, offsets=(-1.0, 0.0, 1.0),
        sigma_range=(0.45, 0.85), phase_range=(-0.25, 0.25),
        device=device)
    first = sampler(generator=first_generator, **call)
    repeated = sampler(generator=repeat_generator, **call)
    if not all(torch.equal(a, b) for a, b in zip(first, repeated)):
        raise RuntimeError('MPD label11 sampler is not reproducible')
    if not torch.allclose(
            first[0].sum(dim=1), torch.ones(128, device=device),
            atol=1e-6, rtol=1e-6) or (first[0] < 0.0).any():
        raise RuntimeError('MPD label11 sampler violated convex weights')
    if not torch.equal(cpu_before, torch.random.get_rng_state()) or not \
            torch.equal(cuda_before, torch.cuda.get_rng_state(device)):
        raise RuntimeError('MPD label11 sampler consumed parent RNG')


if __name__ == '__main__':
    _validate_args(args)
    strong_hash = strong.parent.locked._sha256(strong.__file__)
    if strong_hash != EXPECTED_STRONG_TRAIN_SHA256:
        raise RuntimeError(
            'MPD Strong source changed: expected {}; got {}'.format(
                EXPECTED_STRONG_TRAIN_SHA256, strong_hash))
    parent_hash = strong.parent.locked._sha256(strong.parent.__file__)
    if parent_hash != strong.EXPECTED_PARENT_TRAIN_SHA256:
        raise RuntimeError(
            'MPD base source changed: expected {}; got {}'.format(
                strong.EXPECTED_PARENT_TRAIN_SHA256, parent_hash))

    pretrained_checkpoint = strong.parent.locked._resolve_pretrained_checkpoint(
        args.pretrained_checkpoint)
    checkpoint = torch.load(pretrained_checkpoint, map_location='cpu')
    if not isinstance(checkpoint, dict) or 'net' not in checkpoint or \
            'opt' not in checkpoint:
        raise RuntimeError('Label11 Pre10000 must contain both `net` and `opt`')
    checkpoint_hash = strong.parent.locked._sha256(pretrained_checkpoint)

    dataset_report = strong.validate_promise12_root(
        args.root_path, strict_split=True, check_hdf5=True)
    labeled_cases = _validate_label11_boundary(args.root_path)
    if strong.parent.base.patients_to_slices(
            args.root_path, LABELNUM) != LABELED_SLICES:
        raise RuntimeError('patients_to_slices no longer maps 11 cases to 306')
    print('PROMISE12 preflight: {}'.format(dataset_report))
    print('PROMISE12 label11 cases: {}'.format(labeled_cases))

    cudnn.benchmark = False
    cudnn.deterministic = True
    strong.parent.locked._reset_stage_rng(args.seed)

    snapshot_path = '../model/{}_{}_labeled/self_train/{}'.format(
        args.exp, args.labelnum, args.model)
    os.makedirs(snapshot_path, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S',
        handlers=[logging.FileHandler(snapshot_path + '/log.txt'),
                  logging.StreamHandler(sys.stdout)], force=True)
    logging.info('===== START OAAC-STRONG-MPD LABEL11 SELF-TRAINING =====')
    logging.info(str(args))
    logging.info('Explicit label11 Pre10000: %s', pretrained_checkpoint)
    logging.info('Label11 Pre10000 SHA-256: %s', checkpoint_hash)

    protocol_path = os.path.abspath(os.path.join(
        os.path.dirname(__file__), '..', 'research', 'experiments',
        'h7_slice_profile_reacquisition',
        'h7_19_mpd_label11_protocol.md'))
    artifact_path = os.path.join(snapshot_path, DESIGN_ARTIFACT_FILENAME)
    design = build_direct_design_artifact(
        args.root_path, artifact_path, protocol_path=protocol_path,
        labeled_case_count=LABELNUM, labeled_slice_count=LABELED_SLICES)
    firewall = design['report']['data_firewall']
    if firewall['labeled_patients_read'] != LABELNUM or \
            firewall['labeled_slices_read'] != LABELED_SLICES:
        raise RuntimeError('MPD artifact violated the label11 data boundary')
    logging.info(
        'MPD label11 frozen profile: distribution_sha256=%s; artifact=%s',
        design['distribution_sha256'], artifact_path)

    sampler = FrozenProfileSampler(design)
    strong._run_cuda_smoke(torch.device('cuda'))
    _run_sampler_smoke(torch.device('cuda'), sampler)
    appearance_generator = torch.Generator(device='cuda')
    appearance_generator.manual_seed(strong.APPEARANCE_SEED)
    strong._context.reset(appearance_generator)
    strong._configure_parent(args)
    strong.parent.sample_slice_profiles = sampler
    result = strong.parent.self_train(
        args, pretrained_checkpoint, snapshot_path)
    strong._context.assert_complete(
        expected_paired_calls=2 * (args.max_iterations - 1000))
    logging.info(
        'MPD label11 complete: paired=%d, diagnostics=%d',
        strong._context.paired_calls, strong._context.diagnostic_calls)
    print(result)
