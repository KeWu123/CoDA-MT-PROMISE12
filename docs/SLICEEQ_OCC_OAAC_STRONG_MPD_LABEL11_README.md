# SliceEqOcc-OAAC-Strong-MPD Label11

This entry extends the same MPD method from 7 to 11 labeled PROMISE12 cases.
It derives a new frozen profile distribution from the first 306 labeled slices
and requires a matching label11 Pre10000 `net+opt` checkpoint.

```bash
cd ~/Documents/CoDA-MT-PROMISE12
DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" \
PRETRAINED_CHECKPOINT="$PWD/model/SliceEqOcc_Pre10000_label11_seed1337_11_labeled/pre_train/unet/unet_best_model.pth" \
GPU=0 DETACH=1 bash run_sliceeq_occ_oaac_strong_mpd_label11.sh
```

Output:

```text
model/SliceEqOccOAACStrongMPD_35_5_10_label11_seed1337_11_labeled/self_train/unet/
```

The launcher runs contract tests, derives `mpd_profile_design.json`, performs
30k self-training, and tests only the validation-selected best checkpoint.
