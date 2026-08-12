# SliceEqPosteriorOcc: single-hypothesis experiment

## Motivation

The current 7-label SliceEqOcc result is test Dice 0.844573. Its unlabeled target is built by:

1. hardening each EMA Teacher prediction into a binary mask;
2. keeping the existing largest connected component;
3. integrating those binary masks with the sampled through-plane slice profile.

The early hardening discards Teacher confidence before the physical occupancy operator is applied. This is especially undesirable at prostate boundaries and apex/base slices, where partial-volume evidence is inherently fractional.

## Single change

SliceEqPosteriorOcc keeps the existing LCC topology but projects the Teacher confidence onto that topology, then integrates the resulting posterior with the same sampled slice profile:

`q_z = LCCProject(softmax(T(x_z)))`

`o_phi = sum_k h_phi(k) q_(z+k)`

Everything else is unchanged: 35/5/10 split, first 7 labeled cases (191 slices), Pre10000 checkpoint, seed 1337, U-Net, image re-acquisition, exact-GT labeled occupancy, losses, 1k identity warmup, EMA, batch 24/12, Self30000, validation cadence, and inference.

This is not an added module. It is a more faithful estimator of the same acquisition-derived tissue occupancy.

## Run

Use exactly the same label-7 Pre10000 `net+opt` checkpoint that initialized the 0.844573 SliceEqOcc run.

```bash
cd ~/Documents/CoDA-MT-PROMISE12
conda activate my

PRE7="/exact/path/to/the/shared/label7/pre_train/unet/unet_best_model.pth"

DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" \
PRETRAINED_CHECKPOINT="$PRE7" \
EXP_NAME="SliceEqPosteriorOcc_35_5_10_Pre10000_Self30000_label7_seed1337" \
GPU=0 DETACH=1 \
bash run_sliceeq_posterior_occ.sh
```

Progress:

```bash
tail -f "$(ls -t server_logs/sliceeq_posterior_occ_*.log | head -n 1)"
```

Test with the existing strict SliceEqOcc evaluator, changing only the experiment and checkpoint path:

```bash
cd ~/Documents/CoDA-MT-PROMISE12/code
conda activate my

CUDA_VISIBLE_DEVICES=0 python test_sliceeq_occ.py \
  --root_path "$HOME/Documents/Updated_code/data/PROMISE12_h5" \
  --exp "SliceEqPosteriorOcc_35_5_10_Pre10000_Self30000_label7_seed1337" \
  --checkpoint_path "../model/SliceEqPosteriorOcc_35_5_10_Pre10000_Self30000_label7_seed1337_7_labeled/self_train/unet/unet_best_model.pth" \
  --labelnum 7 --gpu 0 --save_result False --nms 0 \
  --auto_find_checkpoint False
```

## Decision rule

This path is promising only if it improves more than the mean alone. Compare against 0.844573 using the same ten test cases:

- target: Test Dice above 0.8500;
- paired median Dice should not decline;
- improvement should cover several cases, not only Case05/09/34;
- HD95 should not materially worsen;
- `unlabeled_teacher_posterior_softness` must be finite and nonzero after warmup.

If it fails, reject posterior preservation as the next step. Do not add confidence thresholds, extra consistency losses, boundary modules, or schedules to rescue it.