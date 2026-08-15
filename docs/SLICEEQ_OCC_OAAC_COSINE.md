# SliceEqOcc-OAAC cosine convergence experiment

## Decision after MP-OAAC

The validation-selected MP-OAAC checkpoint produced test Dice `0.838997`,
Jaccard `0.724688`, HD95 `4.218845`, and ASD `1.821014`. It is below the
accepted SliceEqOcc development result near `0.844566`. Case45 and Case49 also
remain the weakest cases, so preserving input mean and variance did not solve
the observed tail. MP-OAAC is rejected and its executable code has been
removed; the negative result remains recorded for provenance.

## Single next hypothesis

The original OAAC trajectory reached a post-hoc test-selected development
oracle of `0.849538`, while its validation curve oscillated under a constant
self-training learning rate of `0.01`. The next experiment restores the exact
original OAAC operator and changes only the optimization trajectory:

```text
lr(t) = 0.5 * 0.01 * (1 + cos(pi * t / 30000))
```

There is no restart, LR floor, second optimizer phase, checkpoint averaging,
TTA, NMS, threshold search, new loss, new network or new inference operation.
The test is run once on the validation-selected `unet_best_model.pth`.

The paper motivation remains SliceEqOcc/OAAC rather than cosine annealing:

> Acquisition-aligned fractional supervision has already reached a strong
> solution region, but the inherited constant learning rate keeps the student
> moving around that region throughout late self-training. A monotonic
> parameter-free annealing trajectory tests whether the same method can
> converge to a validation-selectable solution without adding another model
> component.

If OAAC cosine is positive, a matched SliceEqOcc-with-cosine control is required
before attributing the final gain to OAAC rather than optimization alone.

## Server command

Run the optimizer and contract smoke tests first:

```bash
python -m unittest tests.test_sliceeq_oaac_schedule tests.test_sliceeq_oaac_cosine_optimizer tests.test_sliceeq_oaac_cosine_contract -v
```

```bash
cd ~/Documents/CoDA-MT-PROMISE12
conda activate my
PRE7="$HOME/Documents/Updated_code/model/UniMatch_35_5_10_Pre10000_Self30000_label7_seed1337_7_labeled/pre_train/unet/unet_best_model.pth"
DATA_ROOT="$HOME/Documents/Updated_code/data/PROMISE12_h5" PRETRAINED_CHECKPOINT="$PRE7" GPU=0 DETACH=1 bash run_sliceeq_occ_oaac_cosine.sh
```

Monitor:

```bash
tail -f "$(ls -t server_logs/sliceeq_occ_oaac_cosine_*.log | head -n 1)"
```
