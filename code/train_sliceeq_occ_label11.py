"""Locked 11-label launcher for SliceEqOcc."""

import os
import runpy
import sys


def _has_argument(name):
    return any(value == name or value.startswith(name + '=')
               for value in sys.argv[1:])


if __name__ == '__main__':
    if _has_argument('--labelnum'):
        raise SystemExit(
            'This launcher fixes --labelnum to 11; remove the manual argument')
    if not _has_argument('--pretrained_checkpoint'):
        raise SystemExit(
            'Provide the exact label-11 Pre10000 net+opt checkpoint with '
            '--pretrained_checkpoint')
    if not _has_argument('--exp'):
        sys.argv.extend(['--exp', 'SliceEqOcc_PROMISE12_label11_seed1337'])
    sys.argv.extend(['--labelnum', '11'])
    runpy.run_path(
        os.path.join(os.path.dirname(__file__), 'train_sliceeq_occ.py'),
        run_name='__main__')