# SliceEqOcc incremental ablations

All runs keep the locked 7-label PROMISE12 protocol: 35/5/10 split, the first
7 labeled cases (191 slices), seed 1337, loader batch 24/12, Self30000, and the
same label-7 Pre10000 `net+opt` checkpoint.

The primary evidence is now a cumulative chain. Each row adds exactly one
mechanism to the preceding row after the common 1k identity warmup.

| Stage | `OCC_ABLATION` | Re-acquired U image | Aligned fractional U target | Re-acquired labeled GT anchor |
|---|---|---:|---:|---:|
| M0 | PosteriorOcc baseline (existing result) | no | no | no |
| M1 | `image_only` | yes | no; center Teacher mask | no |
| M2 | `aligned_occ` | yes | yes | no |
| M3 | `full` | yes | yes | yes |

The expected comparison is `M0 -> M1 -> M2 -> M3`. It separately answers
whether image augmentation helps, whether acquisition-aligned fractional
occupancy adds value, and whether the exact-GT labeled anchor adds value.

`hard_targets` is an additional targeted control, not a cumulative stage. It
uses the full M3 view layout but hardens the aligned occupancies to one-hot
targets. Comparing it directly with `full` tests fractional versus hard target
supervision under otherwise matched conditions.

`no_labeled_reacq` remains accepted as a backward-compatible alias for
`aligned_occ`, so old commands and checkpoint names still work.

New runs use the `SliceEqOccIncremental_*` experiment prefix. This deliberately
avoids mixing the revised M1 semantics with checkpoints produced by the old
`SliceEqOccAblation_image_only_*` branch, which included a labeled re-acquired
view and therefore was not a clean image-only stage.

## Train one stage

```bash
cd ~/Documents/CoDA-MT-PROMISE12
conda activate my

PRE7="$HOME/Documents/Updated_code/model/UniMatch_35_5_10_Pre10000_Self30000_label7_seed1337_7_labeled/pre_train/unet/unet_best_model.pth"

DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" \
PRETRAINED_CHECKPOINT="$PRE7" \
OCC_ABLATION="image_only" \
GPU=0 DETACH=1 \
bash run_sliceeq_occ_ablation.sh
```

Run the chain one experiment at a time by changing `OCC_ABLATION` in this
order: `image_only`, `aligned_occ`, `full`. Run `hard_targets` afterward as the
mechanism control. M0 is the existing PosteriorOcc baseline and is not rerun by
this ablation launcher.

## Test one stage

```bash
cd ~/Documents/CoDA-MT-PROMISE12/code
conda activate my

STAGE="aligned_occ"
EXP="SliceEqOccIncremental_${STAGE}_35_5_10_Pre10000_Self30000_label7_seed1337"

CUDA_VISIBLE_DEVICES=0 python test_sliceeq_occ.py \
  --root_path "$HOME/Documents/Updated_code/data/PROMISE12_h5" \
  --exp "$EXP" \
  --checkpoint_path "../model/${EXP}_7_labeled/self_train/unet/unet_best_model.pth" \
  --labelnum 7 --gpu 0 --save_result False --nms 0 \
  --auto_find_checkpoint False
```

Report M0--M3 in one table. Compare `hard_targets` only against M3/full; do not
present it as another step in the cumulative chain.

## Run the remaining M2 and M3 automatically

If M0 and M1 are already complete, this command runs only M2 and M3 in strict
sequence. Each stage is tested immediately after training; M3 starts only if
M2 training and testing both succeed.

```bash
cd ~/Documents/CoDA-MT-PROMISE12
conda activate my

PRE7="$HOME/Documents/Updated_code/model/UniMatch_35_5_10_Pre10000_Self30000_label7_seed1337_7_labeled/pre_train/unet/unet_best_model.pth"

DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" \
PRETRAINED_CHECKPOINT="$PRE7" GPU=0 DETACH=1 \
bash run_sliceeq_occ_m2_m3_pipeline.sh
```

The command prints one pipeline PID and log path. Follow it with:

```bash
tail -f server_logs/sliceeq_occ_m2_m3_pipeline_*.log
```

By default the pipeline refuses to reuse an existing M2 or M3 experiment
directory. Set `ALLOW_EXISTING=1` only when reusing that directory is
intentional. Set `DETACH=0` to keep the complete pipeline in the foreground.
