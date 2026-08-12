# SliceEqOcc 11-label experiment

This entry keeps the original PROMISE12 35/5/10 split and seed 1337. Only the labeled budget changes:

| Setting | Labeled cases | Labeled slices | Pretrain | Self-train |
|---|---:|---:|---:|---:|
| Existing experiment | 7 | 191 | 10000 | 30000 |
| New experiment | 11 | 306 | 10000 | 30000 |

Do not initialize the 11-label run with a 7-label pretrain checkpoint. The supervised pretrain must also use the first 11 train cases.

## 1. Train the label-11 supervised checkpoint

Run from the repository root:

```bash
cd ~/Documents/CoDA-MT-PROMISE12
conda activate my

DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" \
EXP_NAME="SliceEqOcc_Pre10000_label11_seed1337" \
GPU=0 DETACH=1 \
bash run_sliceeq_occ_label11_pretrain.sh
```

Watch progress:

```bash
tail -f "$(ls -t server_logs/sliceeq_occ_label11_pretrain_*.log | head -n 1)"
```

Expected checkpoint:

```text
model/SliceEqOcc_Pre10000_label11_seed1337_11_labeled/pre_train/unet/unet_best_model.pth
```

It contains both `net` and `opt`, as required by the locked SliceEqOcc continuation.

## 2. Train SliceEqOcc with 11 labels

```bash
cd ~/Documents/CoDA-MT-PROMISE12
conda activate my

PRE11="$PWD/model/SliceEqOcc_Pre10000_label11_seed1337_11_labeled/pre_train/unet/unet_best_model.pth"

DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" \
PRETRAINED_CHECKPOINT="$PRE11" \
EXP_NAME="SliceEqOcc_35_5_10_Pre10000_Self30000_label11_seed1337" \
GPU=0 DETACH=1 \
bash run_sliceeq_occ_label11.sh
```

Watch progress:

```bash
tail -f "$(ls -t server_logs/sliceeq_occ_label11_*.log | head -n 1)"
```

## 3. Test the best label-11 checkpoint

```bash
cd ~/Documents/CoDA-MT-PROMISE12
conda activate my

CKPT="$PWD/model/SliceEqOcc_35_5_10_Pre10000_Self30000_label11_seed1337_11_labeled/self_train/unet/unet_best_model.pth"

DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" \
CHECKPOINT_PATH="$CKPT" \
EXP_NAME="SliceEqOcc_35_5_10_Pre10000_Self30000_label11_seed1337" \
GPU=0 \
bash test_sliceeq_occ_label11.sh
```

Report the best checkpoint selected only by the 5-case validation set, then evaluate it once on the fixed 10-case test set. Do not select iterations using test Dice.