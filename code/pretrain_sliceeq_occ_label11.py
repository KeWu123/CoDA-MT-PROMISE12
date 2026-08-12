"""Create the exact label-11 Pre10000 net+opt checkpoint for SliceEqOcc."""
import argparse
import logging
import os
import sys
from utils.promise12_preflight import validate_promise12_root

def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', type=str, required=True)
    parser.add_argument('--exp', type=str, default='SliceEqOcc_Pre10000_label11_seed1337')
    parser.add_argument('--model', type=str, default='unet')
    parser.add_argument('--pre_iterations', type=int, default=10000)
    parser.add_argument('--batch_size', type=int, default=24)
    parser.add_argument('--labeled_bs', type=int, default=12)
    parser.add_argument('--base_lr', type=float, default=0.01)
    parser.add_argument('--patch_size', type=int, nargs=2, default=[256, 256])
    parser.add_argument('--seed', type=int, default=1337)
    parser.add_argument('--deterministic', type=int, default=1)
    parser.add_argument('--num_classes', type=int, default=2)
    return parser

def import_training_base():
    original_argv = list(sys.argv)
    try:
        sys.argv = [original_argv[0]]
        import train_coda as base
    finally:
        sys.argv = original_argv
    return base

def main(flags):
    if flags.pre_iterations != 10000:
        raise ValueError('The locked label-11 pretrain requires 10000 iterations')
    if flags.batch_size != 24 or flags.labeled_bs != 12:
        raise ValueError('The locked recipe requires batch=24 and labeled_bs=12')
    report = validate_promise12_root(flags.root_path, strict_split=True, check_hdf5=True, labelnum=11)
    print('PROMISE12 label11 preflight: {}'.format(report))
    base = import_training_base()
    flags.labelnum = 11
    flags.max_iterations = 30000
    flags.ema_decay = 0.99
    flags.consistency_type = 'mse'
    flags.consistency = 0.1
    flags.consistency_rampup = 200.0
    base.args = flags
    base.cudnn.benchmark = not bool(flags.deterministic)
    base.cudnn.deterministic = bool(flags.deterministic)
    base.reset_stage_rng(flags.seed)
    snapshot_path = '../model/{}_11_labeled/pre_train/{}'.format(flags.exp, flags.model)
    os.makedirs(snapshot_path, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S', handlers=[logging.FileHandler(snapshot_path + '/log.txt'), logging.StreamHandler(sys.stdout)], force=True)
    logging.info('========== START LABEL11 PRE10000 ==========')
    logging.info(str(flags))
    base.pre_train(flags, snapshot_path)
    logging.info('Label11 Pre10000 completed: %s', snapshot_path)

if __name__ == '__main__':
    main(build_parser().parse_args())
