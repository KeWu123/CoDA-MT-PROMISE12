# Research Findings

## Research Question

Within the user's locked PROMISE12 split and BCP-derived EMA baseline, can the local evidence loss produced by a sampled strong augmentation determine the corresponding dense pseudo-target uncertainty, improving segmentation and calibration without changing the data protocol?

## Outer-Loop History

The first idea, ViSA-MT, separated augmentation validity from student difficulty. It was literature-grounded but remained a multi-component synthesis and collided increasingly with reliability-guided mixing and pre/post augmentation regional supervision such as SGRS-Net. It is retained only as an optional comparison.

The second idea, CoDA-MT, negated a hidden weak-to-strong assumption: semantic identity can remain unchanged while blur, noise, downsampling, or masking removes evidence, so the strong view may not deserve an equally sharp pseudo-target.

The third outer loop audited the actual code in `E:/Desktop/Baseline` and constrained CoDA to a minimal, implementation-compatible form.

## What the Baseline Actually Is

The code should be described as **EMA hard-pseudo-label self-training derived from BCP**, not BCP and not yet canonical weak-to-strong Mean Teacher.

In `self_train`:

- the student forwards the complete batch;
- the EMA teacher forwards the unlabeled tail of that same tensor;
- there is no separate weak and strong view;
- teacher probabilities undergo argmax and per-slice largest-connected-component filtering;
- a one-hot `ema_output_soft` tensor is computed but unused;
- after a 1,000-iteration delay, the unlabeled loss is hard CE + hard Dice.

The locked defaults are 2D U-Net, two classes, `256x256`, 10k supervised pretraining plus 30k self-training, batch `24=12 labeled+12 unlabeled`, `labelnum=7`, SGD with constant `0.01`, EMA `0.99`, and seed `1337`.

Dataset membership is supplied externally through `train_slices.list`, `val.list`, and `test.list`. These files are absent from the copied Windows folder. Their contents, ordering, labelnum mapping, and derived labeled/unlabeled index ranges are hard constraints and will not be changed.

## Final Candidate: CoDA-MT

The method changes only the unlabeled block of self-training:

1. Preserve the loader output as teacher weak view `x_w`.
2. Sample an intensity-only evidence-degrading augmentation that returns both student view `x_s` and spatial evidence-loss map `gamma`.
3. Retain the existing largest-component topology prior but preserve teacher probabilities inside it, producing `q_M`.
4. Construct

   `q_A(v) = (1 - gamma(v)) q_M(v) + gamma(v) / C`.

5. Train the student's unlabeled prediction with soft CE + soft Dice against `q_A`.

The labeled branch, pretraining, data lists, batch sampler, model, optimizer, schedule, EMA, validation/test cases, and inference remain unchanged. The method adds no parameters, cross-patient mixing, or inference cost.

## Version-1 Augmentations

Use only two coordinate-preserving families:

- resolution degradation by downsample-upsample, with `gamma` derived from local gradient-energy loss;
- Gaussian noise scaled by slice standard deviation, with `gamma` derived from a bounded local noise-to-signal ratio.

Use Rician noise only after verifying that the stored values are non-negative magnitude-MRI intensities. Avoid Copy-Paste, CutMix, Fourier style exchange, learned augmentation policies, and boundary-specific erasing in the main method.

## Novelty Boundary

The closest collision set is now explicit:

- AISTATS 2025 supervised mollification couples image degradation and label smoothing for classification.
- GeoLS (MIDL 2024) creates image-aware spatial soft labels for supervised medical segmentation.
- Enhanced Soft Label (ICCV 2023) uses dynamic soft pseudo-labels in semi-supervised segmentation.
- SGRS-Net (MICCAI 2025) partitions regional supervision using behavior before and after mix augmentation.
- DyCON and HESS already occupy uncertainty-aware consistency and improved pseudo-label uncertainty.

Therefore, the defensible claim is not "soft labels" or "uncertainty-aware augmentation." It is the remaining intersection:

> The realized, spatially varying information loss of the exact sampled strong view transforms the corresponding unlabeled dense pseudo-target.

This distinction must be demonstrated against fixed smoothing, GeoLS-style image-aware smoothing, raw teacher probabilities, and global severity coupling.

## Mandatory Ablation Chain

All variants share the exact locked split and training budget:

1. B0: current same-view + LCC hard-target baseline.
2. B1: weak teacher / strong student + LCC hard target.
3. B2: weak/strong + raw teacher soft target.
4. B3: weak/strong + fixed label smoothing.
5. B4: weak/strong + image-aware static/GeoLS-style smoothing.
6. B5: weak/strong + global severity-coupled target.
7. B6: spatial realized-evidence CoDA.

B1 is essential: without evidence that hard targets become over-certain or harmful under degradation, CoDA lacks its motivating phenomenon.

## Candidate Contributions

1. Identify augmentation-induced target overcertainty in semi-supervised dense prediction and quantify it against corruption severity.
2. Introduce a paired augmentation interface returning both a strong MRI view and its spatial realized-evidence-loss field.
3. Construct corruption-coupled dense pseudo-targets in the audited EMA baseline without additional parameters or inference cost.
4. Provide a locked mechanistic ablation separating hard targets, generic soft pseudo-labels, fixed smoothing, image-aware smoothing, global degradation coupling, and spatial realized-evidence coupling.

## Evaluation Constraints

- Retain current Dice, Jaccard, HD95, and ASD implementation for direct comparability.
- Current HD95/ASD omit voxel spacing and are voxel-index distances, not millimeters.
- Add foreground NLL, Brier score, ECE, and boundary-band ECE on the same unchanged cases.
- Multiple seeds may be run on the same split; no new PROMISE12 split or label draw is allowed.
- Do not tune on `test.list`.
- A second medical segmentation benchmark is required before a general CVPR claim, but it does not alter the locked PROMISE12 protocol.

## Reproducibility Findings

- The copied folder contains no baseline checkpoint, `log.txt`, or `performance.txt`; the available window-ablation logs belong to a different SRCLQT/SDAA method and are not baseline evidence.
- `test_baseline.py` ends in a bare `vvvv...` identifier, producing a `NameError` after results have been written. Removing that expression is a reproducibility bug fix, not a method change.
- Before experiments on Linux, record SHA-256 hashes of all three list files and the audited code files.

## Implementation Status

An isolated implementation now exists at `implementation/coda_mt_baseline`.
It preserves the Baseline directory layout and contains a source manifest.
Twenty-two copied Python files outside the two intentional entry-point edits
match the source hashes byte for byte. Contract tests also verify the original
parser defaults, labeled/unlabeled index construction, two-stream sampler, and
validation interval.

The method is confined to the copied `self_train` unlabeled branch. Its paired
augmentations use an independent RNG stream derived from the existing seed, so
augmentation sampling does not consume the Baseline's dropout/model RNG. The
first 1,000 self-training steps preserve the original student input as well as
the original zero consistency loss.

Thirteen CPU tests cover shapes, finite values, evidence-map bounds, constant
background behavior, deterministic sampling, LCC probability preservation,
target limiting cases, hard-CE equivalence, soft-loss gradients, source hashes,
frozen defaults, and scope confinement. All Python files also pass AST parsing
and `compileall`.

This is code validation, not H4 evidence. Full entry-point and GPU validation
remain pending because this Windows environment lacks the Baseline's
`tensorboardX` dependency and the copied folder contains no PROMISE12 data,
lists, or checkpoint.

The validated implementation has also been deployed beside the original files
under `E:/Desktop/Baseline`: `code/train_coda.py` and `code/test_coda.py` are
parallel entry points, while `code/utils/coda.py` and
`code/utils/promise12_preflight.py` contain the new method and data contract.
Their defaults are `E:/Desktop/PROMISE12` and `CoDA_MT_PROMISE12`. The original
training, testing, and dataset file hashes still match the pre-deployment audit.

The desktop data audit resolved the previously missing split context: 35 train
cases produce 940 ordered slices, and the first seven cases produce exactly the
first 191 slices expected by `patients_to_slices`. There are five validation
and ten test cases. Runtime preflight now enforces these counts and the exact
list hashes without editing them.

The initial desktop copy contained Git LFS pointers, but the user has now
replaced them with real HDF5 objects. All 955 assets referenced by the locked
train/validation/test lists have valid HDF5 signatures. Sampled labeled-boundary
slices, validation volumes, and test volumes contain finite float32 images and
binary int8 labels.

The replacement lists use Windows CRLF while the original locked lists used LF.
Their ordered entries are otherwise exactly identical. Split locking now hashes
a canonical newline-joined sequence read with UTF-8-BOM tolerance. This fixes
the false positive without relaxing the actual constraint: any entry addition,
deletion, rename, or reorder still fails preflight. All 14 desktop tests now
pass without a skip, so code and data are ready for the first B0/B1 run.

The first actual desktop launch then exposed a Windows-only runtime defect inherited
from the Baseline structure: each training phase defined `worker_init_fn` locally,
which cannot be pickled by the `spawn` multiprocessing context. The parallel CoDA
entry now uses a single module-level callback with `functools.partial`; this retains
four workers and the original `seed + worker_id` behavior. Fourteen tests pass, the
callback serializes successfully, and a real four-worker spawned loader read a
two-sample 256x256 PROMISE12 batch. Original Baseline source hashes are still intact.

## Go/No-Go Decision

Keep CoDA as the headline only if B1 exposes a reproducible overcertainty/negative-transfer regime and B6 beats B3, B4, and B5 for at least two degradation families while improving both segmentation and calibration.

If B3 or B5 matches B6, simplify to global corruption-coupled pseudo-label calibration. If B1 never becomes harmful, reject H4 and return to pseudo-label quality instead of adding modules.

## Optimization Trajectory

No real-data training run has been executed because the copied folder contains
code but no data lists, checkpoints, or baseline outputs. The isolated CoDA
implementation passed its CPU and source-contract checks. The next confirmatory
sequence is still B0 reproduction followed by the pre-registered B1 severity
diagnostic; B6 must not be interpreted until B0 and B1 pass sanity checks.
