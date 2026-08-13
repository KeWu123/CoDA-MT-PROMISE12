# SliceEqOcc ablation runs

These ablations keep the locked 7-label PROMISE12 protocol: 35/5/10 split, first 7 labeled cases, 191 labeled slices, seed 1337, batch 24/12, Self30000, and the same shared label-7 Pre10000 `net+opt` checkpoint.

The original `code/train_sliceeq_occ.py` full-method entry is not modified. The ablation entry is `code/train_sliceeq_occ_ablation.py`.

| `OCC_ABLATION` | Meaning | Question answered |
|---|---|---|
| `full` | Same logic as SliceEqOcc | Sanity check for the ablation launcher |
| `no_labeled_reacq` | Remove the exact-GT re-acquired labeled view | Is the labeled occupancy anchor necessary? |
| `hard_targets` | Re-acquired image, but harden profile occupancy | Is fractional occupancy necessary? |
| `image_only` | Re-acquired image, but supervise with center-slice targets | Is the gain only from image slab augmentation? |

Recommended main ablations to run, because SliceEq v1 already covers hard paired image/target re-acquisition: `hard_targets`, `image_only`, and `no_labeled_reacq`.

## Train one ablation

```bash
cd ~/Documents/CoDA-MT-PROMISE12
conda activate my

PRE7="$HOME/Documents/Updated_code/model/UniMatch_35_5_10_Pre10000_Self30000_label7_seed1337_7_labeled/pre_train/unet/unet_best_model.pth"

DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" \
PRETRAINED_CHECKPOINT="$PRE7" \
OCC_ABLATION="hard_targets" \
GPU=0 DETACH=1 \
bash run_sliceeq_occ_ablation.sh
```

Progress:

```bash
tail -f "$(ls -t server_logs/sliceeq_occ_ablation_hard_targets_*.log | head -n 1)"
```

## Test one ablation

```bash
cd ~/Documents/CoDA-MT-PROMISE12/code
conda activate my

EXP="SliceEqOccAblation_hard_targets_35_5_10_Pre10000_Self30000_label7_seed1337"

CUDA_VISIBLE_DEVICES=0 python test_sliceeq_occ.py \
  --root_path "$HOME/Documents/Updated_code/data/PROMISE12_h5" \
  --exp "$EXP" \
  --checkpoint_path "../model/${EXP}_7_labeled/self_train/unet/unet_best_model.pth" \
  --labelnum 7 --gpu 0 --save_result False --nms 0 \
  --auto_find_checkpoint False
```

## Suggested run order

Run one experiment at a time on the GPU:

1. `hard_targets`
2. `image_only`
3. `no_labeled_reacq`

Interpretation against your current 7-label result:

- If `hard_targets` is close to full SliceEqOcc, fractional occupancy is not the key.
- If `image_only` is close to full SliceEqOcc, the method may mostly be image augmentation.
- If `no_labeled_reacq` drops, the exact-GT re-acquired labeled anchor is important.