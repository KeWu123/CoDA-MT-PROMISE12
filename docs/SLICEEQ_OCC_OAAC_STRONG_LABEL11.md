# OAAC Strong 1.25x with 11 labels

This experiment changes only the labeled budget from 7 to 11 cases. It reuses
the exact OAAC Strong 1.25x transform, SliceEq profile, fractional occupancy,
network, loss, optimizer, EMA, 1000-step self-training warm-up, 30000-step
self-training schedule, validation rule and strict 2-D inference.

The run must start from a separately trained label11 Pre10000 `net+opt`
checkpoint. A label7 pretrain checkpoint is invalid because it has not seen the
additional four labeled cases.

## Run

```bash
cd ~/Documents/CoDA-MT-PROMISE12
conda activate my
PRE11="$PWD/model/SliceEqOcc_Pre10000_label11_seed1337_11_labeled/pre_train/unet/unet_best_model.pth"
DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" PRETRAINED_CHECKPOINT="$PRE11" GPU=0 DETACH=1 bash run_sliceeq_occ_oaac_strong_label11.sh
```

The launcher trains the locked label11 run and then tests only:

```text
model/SliceEqOccOAACStrong_35_5_10_label11_seed1337_11_labeled/self_train/unet/unet_best_model.pth
```

Monitor the detached run with:

```bash
tail -f "$(ls -t server_logs/sliceeq_occ_oaac_strong_label11_*.log | head -n 1)"
```
