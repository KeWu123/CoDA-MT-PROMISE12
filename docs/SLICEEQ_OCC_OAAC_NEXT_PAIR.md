# SliceEqOcc appearance follow-up: MP-OAAC label7 and OAAC label11

## Why this is one clean hypothesis

The original OAAC applies gamma, contrast and brightness only to the
unlabeled student views. All 36 student views then share one U-Net forward and
its BatchNorm statistics. The transform is target-preserving, but its affine
mean/variance shifts can indirectly move the labeled branch statistics. The
completed OAAC run has an active intervention and a positive development
oracle, but its validation trajectory still oscillates.

MP-OAAC tests one mechanism-level explanation: keep the useful monotonic
nonlinear histogram warp, then restore every transformed sample's original
mean and population standard deviation with a positive affine map. This keeps
the mapping monotonic and coordinate-preserving while removing first- and
second-moment leakage into the shared BatchNorm forward. It adds no network,
loss, confidence threshold, teacher pass or inference step.

The two-sentence paper motivation is:

> Acquisition-aligned occupancy targets can be invalidated indirectly when an
> unlabeled-only appearance transform shifts the shared batch statistics seen
> by labeled anchors. MP-OAAC changes histogram shape while preserving each
> sample's first two moments, separating appearance invariance from cross-branch
> normalization drift.

This is an experimental hypothesis, not a promise of Dice above 0.85. The
primary result must be the checkpoint selected by the five validation cases;
the repeatedly queried ten-case test set cannot select an iteration.

## What the paired pipeline runs

1. label7 `SliceEqOccMPOAAC_35_5_10_label7_seed1337` using the exact shared
   label7 Pre10000 checkpoint;
2. label11 `SliceEqOccOAAC_35_5_10_label11_seed1337` using the existing exact
   label11 Pre10000 checkpoint and the original OAAC operator;
3. strict test of each `unet_best_model.pth`, with no periodic-checkpoint
   search.

The second experiment answers whether the existing OAAC behavior survives a
larger label budget. It is not combined with MP-OAAC, so label budget and the
new operator are not changed in the same comparison.

## One-command server run

From `~/Documents/CoDA-MT-PROMISE12`:

```bash
PRE7="$HOME/Documents/Updated_code/model/UniMatch_35_5_10_Pre10000_Self30000_label7_seed1337_7_labeled/pre_train/unet/unet_best_model.pth"
PRE11="$PWD/model/SliceEqOcc_Pre10000_label11_seed1337_11_labeled/pre_train/unet/unet_best_model.pth"
DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" PRETRAINED_CHECKPOINT_7="$PRE7" PRETRAINED_CHECKPOINT_11="$PRE11" GPU=0 DETACH=1 bash run_sliceeq_occ_oaac_next_pair.sh
```

Monitor the sequential run with:

```bash
tail -f "$(ls -t server_logs/sliceeq_occ_oaac_next_pair_*.log | head -n 1)"
```

The label11 run starts only after label7 training and strict testing complete.
Existing output directories are rejected by default.
