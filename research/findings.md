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

## 2026-08-11 Current-Workspace Audit and Pivot

This section supersedes the earlier next-step recommendation where the current
workspace and the historical desktop record disagree. The present repository contains
the baseline and CoDA code, but no locally auditable training log, event file,
checkpoint, performance file, list file, or PROMISE12 H5 data. The user's report that
CoDA gives no or only a very small improvement is credible exploratory evidence, but it
has no seed, command, checkpoint, or curve with which to estimate variance or attribute
the effect.

### Baseline identity

The fixed baseline is best named **BCP-derived EMA hard-pseudo-label self-training**.
It is not BCP: BCP's defining labeled/unlabeled bidirectional Copy-Paste and mixed
GT/pseudo-target supervision are absent. It is not canonical Mean Teacher either:
teacher and student receive the same loader-augmented unlabeled tensor, teacher
probabilities are reduced by argmax plus 2-D largest-connected-component filtering, and
the student is trained with hard CE+Dice rather than a prediction-consistency loss.

The user's baseline remains locked for method comparison. Network, two-stage schedule,
teacher behavior, LCC target, losses, EMA, consistency ramp, sampler, data order, and
inference stay unchanged. Evaluation errors (spacing, empty masks, and checkpoint
identity) may be corrected only symmetrically and reported beside the legacy metrics.

### Why the current CoDA result is not diagnostic

The current `train_coda.py` changes four factors at once: student weak/same view to a
strong view; hard LCC one-hot to teacher probability inside the LCC; hard CE/Dice to
soft variants; and an evidence-dependent interpolation toward the uniform target.
Therefore `gamma=0` is still not the baseline.

In binary small-organ segmentation, the uniform endpoint does not “ignore destroyed
evidence.” It assigns foreground probability `gamma/2` to every originally hard
background pixel, allowing background mass to dominate the intended local effect.
Moreover, strong unlabeled images share a BatchNorm forward with labeled images, and
the Sobel/SNR gamma maps have not been shown to predict task error. The exploratory
small gain is consequently compatible with both a weak hypothesis and an entangled,
counteracting implementation.

### Literature-driven rejection map

- generic Copy-Paste, patch displacement, and foreground-aware regional exchange are
  crowded by BCP, ABD, RCP4CL, PSC, MiDSS, and related work;
- global Fourier/style directions are crowded by MiDSS, FRCNet, beta-FFT, and UGAC;
- uncertainty weighting/selection is crowded by DyCON, ALHVR, AC-MT, and many
  conservative/radical-teacher methods;
- augmentation-orbit intersection/union is directly preceded by TTA uncertainty,
  CPCL, DUEB, and conformal segmentation sets;
- generic boundary attention, loss, sampling, or contrast is occupied by BoundaryMix,
  LoCo, BoCLIS, and many boundary-aware networks;
- adjacent-slice interpolation and partial-volume/resolution synthesis already have
  direct precedents, reducing the novelty ceiling of a simple 3-D resampling proposal.

### Primary direction: BMER

BCP now serves only as a bar for a simple, visible, single intervention. The selected
direction is independent of its method structure:

> Estimate the empirical distribution of two-sided image evidence on the unlabeled
> object boundary manifold, then resynthesize sampled evidence on labeled GT anatomy
> while leaving geometry, hard targets, and the complete self-training baseline fixed.

BMER works in `(tangential position, signed normal distance, longitudinal position)`
rather than Cartesian patch coordinates. It does not Copy-Paste, pair labeled and
unlabeled images bidirectionally, transform the pseudo-target, add a learned generator,
or alter inference. The larger unlabeled set supplies nuisance-support statistics; only
the labeled input is resynthesized and remains supervised by exact GT.

The nearest threats are semi-supervised task-driven learned intensity/deformation,
KeepMask/KeepMix, ARHNet's full-foreground affine perturbation and harmonizer,
BoundaryMix's pixel replacement, global histogram/Fourier transfer, and boundary
contrastive objectives. BMER is defensible only as *conditional boundary-manifold
evidence resynthesis*. A mask-affine, scalar contrast, histogram, or patch-replacement
implementation is not novel enough.

### Mandatory go/no-go evidence

Before training, freeze the baseline and use held-out GT masks for an oracle
intervention. Complete strong boundary profiles rendered on weak-evidence recipients
must improve boundary prediction; weak profiles rendered on strong-evidence recipients
must worsen it; the response must be concentrated in the predeclared band and exceed
area/severity-matched scalar contrast, blur, and global histogram controls. If the full
profile does not show this ordered localized effect, reject BMER immediately.

The second gate measures whether teacher-LCC profiles preserve GT-profile ordering on
oracle-labeled cases. Failure means unlabeled pseudo boundaries cannot define the
augmentation bank. Neither gate may be rescued by adding selectors, uncertainty heads,
losses, or teacher changes.

### Venue calibration

No direction can be guaranteed to publish before results. BMER has a plausible CVPR
novelty boundary, but a PROMISE12-only sub-point improvement is insufficient. A CVPR
claim requires the same operator and normalized coordinate policy on PROMISE12, ACDC,
and a genuinely 3-D benchmark, multi-seed patient-level statistics, physical surface
metrics, mechanism plots, and wins over matched simple local augmentation. If it only
works on prostate MRI, the correct target is a medical-imaging venue rather than adding
modules to inflate the method.

## 2026-08-11 External CoDA Run Evidence

The user supplied a complete self-training text log and a ten-case test performance
file for the current CoDA combination. The raw files are now archived under
`experiments/h4_evidence_coupled_target/results/coda_external_run_2026-08-11` with
SHA-256 provenance.

The run completed 30,000 self-training iterations without a reported non-finite
validation value. Best validation Dice was 0.804897 at iteration 27,200; the final
value was 0.797537. Over the final 5,000 iterations, validation Dice was
0.794807 +/- 0.004774 (sample SD). Selecting the maximum among 150 validation checks
therefore contributes a visible 0.007360 advantage over the final iterate.

The selected student checkpoint achieved test Dice 0.819876 and Jaccard 0.697646.
The user reports a baseline final Dice range of 0.78--0.80, so the apparent unpaired
difference is +0.019876 to +0.039876 absolute Dice. This is large enough that CoDA
should not be described as a demonstrated failure. It is nevertheless not a causal
validation of CoDA: the baseline lacks a paired per-case artifact, the run identity
lacks the exact command/seed and checkpoint hash, and the text log omits evidence
loss, target entropy, family/severity, and consistency-loss traces.

The code-level confounding remains decisive. Current CoDA changes strong views,
teacher target representation, loss implementation, and uniform coupling together.
Any gain could be caused by one component or by BatchNorm interaction rather than
augmentation-conditioned target entropy. H4 is therefore **exploratory positive,
mechanism unresolved**. It remains a useful empirical comparator but does not replace
BMER as the primary novelty direction or waive BMER's oracle and teacher-profile kill
tests.

Surface metrics reveal a long tail: Case34, Case09, and Case05 account for about 74%
of summed HD95. Their numeric HD95/ASD values are not physical distances because the
test implementation does not pass voxel spacing to MedPy. Formal comparisons must
rerun both methods symmetrically with physical spacing and paired patient-level
statistics.

## 2026-08-11 BMER v1 Negative Run and Conditional Pivot

The first BMER real-data artifact is negative for the current implementation and is
also incomplete. Training stopped at 20,800 of 30,000 iterations. Best validation Dice
was 0.788501 at step 15,400, followed by a decline to 0.767375. The 15.2k--20k window
mean was lower than the 10.2k--15k window, so this is not merely a visually noisy but
steadily improving curve.

The selected checkpoint achieved test Dice 0.795949, which lies inside the user's
unpaired baseline range of 0.78--0.80. Against the archived CoDA checkpoint on the same
ten cases, BMER loses 0.023927 mean Dice and worsens nine cases. Its only Dice win,
Case34, coincides with a legacy HD95 increase from 32.02 to 107.02, indicating that
overlap improvement does not represent clean boundary recovery. Current BMER therefore
does not meet the empirical bar for promotion.

This run does not cleanly falsify the abstract hypothesis because the mandatory oracle
and teacher-profile gates were skipped and the implementation has a concrete coordinate
confound. Donor fields are extracted from unaugmented slices, but labeled recipients
undergo random rotations/flips before their absolute-angle sectors are matched to donor
sectors. The claimed tangential coordinate is therefore not equivariant to the existing
geometric augmentation. This issue justifies one diagnostic correction cycle, not a
hyperparameter sweep.

The frozen bank retains 371 of 749 unlabeled slices. The approximately 50% skip rate is
ambiguous: it may include legitimate background-only slices as well as teacher misses.
Without oracle stratification it cannot support the claim that unlabeled data expands
apex/base boundary evidence. BMER also reduces training throughput by roughly 30%
because each batch performs CPU distance transforms and rendering.

The decision is now conditional pivot. Stop the current renderer and do not tune its
radius, probability, strength, confidence, target, or teacher. Run the locked oracle,
teacher-fidelity, and rotation/flip-equivariance tests. Only if all pass may sector
alignment be corrected and one shared-pretrain 2--3k B0/B4/B6/B7 screen be run. Failure
at either stage rejects H5 and triggers a clean re-bootstrap around acquisition-model
augmentation rather than adding components to BMER.

Novelty risk has also increased. FDIF (arXiv:2603.23199) already uses signed distance
to drive procedural surface appearance in synthetic 3-D medical volumes. BMER remains
different in using real unlabeled empirical evidence on fixed real anatomy, but a
distance-conditioned appearance claim by itself is no longer defensible. This lowers
the expected value of repeated BMER rescue attempts.

## 2026-08-11 Superseding Decision: Close BMER and Pivot to OBA

The user explicitly declined the previously authorized BMER diagnostic/correction
cycle. This supersedes the conditional rescue language above: H5 is archived, its code
and negative artifacts remain for provenance, and no BMER correction, tuning, or hybrid
method is authorized.

The combined result pattern supports a branch-asymmetric interpretation. CoDA's
complete exploratory run changes the pseudo-labeled unlabeled path and reaches test
Dice 0.819876, although its four-factor implementation prevents causal attribution.
BMER perturbs only the exact-GT labeled path, peaks early, tests at 0.795949, and loses
on 9/10 paired cases versus CoDA. This is not proof that labeled augmentation is always
harmful; it is sufficient evidence to stop complex labeled-image synthesis and retain
the labeled branch as a reliable optimization anchor in the next cycle.

A top-conference-first collision audit rejects the most immediate pivots. Adaptive
severity/selection is occupied by AugSeg, SAA, and iMAS; teacher-recognizable
adversarial augmentation by TeachAugment; two random strong views by UniMatch;
diverse/conflicting views by Diverse Co-training and CCVC; and supervised/unsupervised
gradient correction by ICCV 2025 POS. Frequency mixing and boundary ambiguity are also
dense in recent CVPR medical segmentation work.

The selected hypothesis is **Orbit-Balanced Augmentation (OBA)**. Instead of sampling
one directional strong perturbation, OBA evaluates an unlabeled image under a paired
transformation coordinate `+a/-a` and averages the baseline hard-pseudo-label loss. A
local Taylor expansion cancels odd-order terms, retaining second-order robustness
pressure without softening the target, synthesizing a donor image, changing the
teacher, or adding inference components.

The novelty is not antithetic sampling itself and not merely using two views. The
publishable question is whether balanced quadrature of a transformation orbit controls
the bias and variance of hard-pseudo-label dense prediction. Before implementation,
Gate 0 must show that `+a/-a` views actually have negatively correlated signed logit
displacement and smaller mean drift than two IID same-cost views. A short training
screen must then beat both two-IID-view and shuffled-pair controls. Failure at either
gate rejects OBA without module stacking.

The full formulation, 15-candidate rejection record, controls, and contribution draft
are in `ideas/orbit_balanced_augmentation.md`; the accepted top-conference collision map
is in `literature/31_top_conference_pivot_map.md`.

## 2026-08-11 OBA Full-Run Reflection

The fixed-seed OBA run completed all 30,000 iterations and reaches test Dice 0.818872,
essentially identical to CoDA's 0.819876. It is apparently positive relative to the
user-reported unpaired baseline range of 0.78--0.80, so the experiment is not a simple
failure. It does not, however, support an OBA-specific mean improvement: OBA wins only
three of ten paired cases, the median paired difference is -0.016190, and an exact
sign-flip comparison supplies no evidence against equality.

The training trajectory is the primary warning. OBA peaks at validation Dice 0.793850
at 13.8k and declines to 0.699411 by 30k. Its four consecutive 5k-window means fall
from 0.785966 to 0.772288, 0.743147, and 0.717645. In contrast, CoDA improves late and
has only a 0.007360 best-to-final gap. The timing aligns with the inherited consistency
weight increasing from about 0.116 at the selected OBA checkpoint to 0.5 at the end.
This supports a provisional explanation: antithetic views provide useful early
robustness pressure, but symmetric supervision does not cancel shared hard pseudo-label
error or even-order curvature, so increasing weight ultimately amplifies confirmation
bias. The event diagnostics are required to test this explanation.

The later-supplied pretraining log adds a second selection warning. Supervised
pretraining peaks at validation Dice 0.679773 at 7.8k but ends at 0.570292 at 10k, so
self-training starts from a validation-selected spike rather than a stable terminal
model. The deterministic code suggests CoDA, BMER, and OBA should share this
initialization, but the comparison cannot prove it without checkpoint hashes.

The user subsequently reports approximately 0.71 pretraining validation Dice for CoDA
and 0.73 for baseline. This is not an OBA effect: `train_oba.py` imports and directly
calls `train_coda.pre_train`, and all OBA operators are confined to self-training. The
30--50 millipoint initialization gap is vastly larger than the one-millipoint OBA--CoDA
test difference. Because the inherited method forms unfiltered hard LCC teacher masks
and restores SGD momentum from the pretraining checkpoint, initialization changes both
pseudo-label error and the full optimization trajectory. It may partly explain OBA's
late collapse, but cannot be used to post-hoc adjust its final Dice.

The IID gate is therefore temporarily superseded by a fairness repair. Future
self-training comparisons must share one exact `net+opt` checkpoint hash and an
explicitly reset stage RNG. Prefer the established baseline checkpoint only if its
0.73 result, code/split identity, and file hash can be verified; otherwise generate a
single fresh checkpoint and accept it without rerunning for a better validation score.

OBA does show an exploratory tail-risk pattern. It improves the two cases on which CoDA
is weakest, reduces case Dice SD from 0.051567 to 0.036590, raises minimum Dice from
0.746351 to 0.766989, and roughly halves the worst legacy HD95. These benefits are
dominated by Case05 and Case34 and do not establish robust risk reduction on ten cases.
The paper story must not be changed post hoc from mean performance to worst-case
robustness without a locked second-dataset evaluation.

The literature boundary is now sharper. UniMatch already establishes dual strong
student views guided by a shared weak target; MixMatch establishes averaging predictions
over augmentations; strong-augmentation BN shift and unreliable hard pseudo-labels are
known failure modes. Consequently, neither adding two views, moving the loss to a plain
prediction average, nor fixing BN can serve as the contribution. The only remaining OBA
claim is that antithetic coordinate pairing is superior to IID views at matched marginal
severity and compute.

The project therefore enters one bounded deepening cycle. First analyze the existing
TensorBoard OBA traces. Then run one same-seed, same-pretrain, effective-batch-36
two-IID-view control. If IID matches OBA within 0.005 Dice, is materially more stable,
or reproduces the hard-case benefit, reject H6 and pivot. No severity, probability,
consistency-ramp, duration, teacher, or target tuning is authorized before this gate.

## 2026-08-11 UniMatch Evidence and Final OBA/CoDA Decision

The user reports that the Baseline-folder UniMatch implementation averages approximately
0.83 Dice. No corresponding log, checkpoint, or per-case artifact has yet been imported, so
the number remains user-reported rather than independently audited. Nevertheless it is a
decision-relevant strong comparator: both CoDA (0.819876) and OBA (0.818872) are below it.

The user also correctly distinguishes OBA's trajectory from an ordinary convergence plateau.
OBA peaks at 13.8k and then its validation window means decrease monotonically through four
successive windows while the inherited unsupervised weight continues to rise. The selected
test checkpoint is usable, but the training dynamics show that the method's pressure becomes
increasingly harmful. Adjusting the ramp, stopping early, changing BN exposure, averaging
predictions, or adding confidence selection could improve a run, but each would be a post-hoc
repair and several are already covered by UniMatch, AugSeg/SAA, or POS. Such repair cannot
rescue the original antithetic-cancellation contribution.

The previously proposed IID control was never expected or required to be worse. A control is
designed to falsify the mechanism: if IID matches or beats OBA, antithetic pairing has no
independent value; only a clear OBA win would preserve H6. With UniMatch already around 0.83,
the opportunity cost changes. The IID experiment remains logically necessary for an OBA
paper claim, but it is not necessary to decide to abandon OBA. No additional full OBA control
or rescue run is now recommended.

CoDA is also not promoted. Its relative stability and 0.819876 test Dice make it a useful
empirical comparator, but its four simultaneous changes and the uniform-target foreground
bias prevent a clean contribution. Correcting those issues would amount to designing a new
method rather than repairing an established core.

The pretraining discrepancy remains real but is reclassified as experimental infrastructure.
Every future method must consume one explicit baseline pretraining checkpoint containing both
network and optimizer state, record its SHA-256, and reset the self-training RNG. The inspected
Desktop example uses a required `--match_pre_checkpoint`, resolves exactly one path, and fails
if it does not exist. No other code or method design from that folder is used. Shared
pretraining can make future attribution fair; it cannot retroactively turn OBA into a result
above UniMatch.

The outer loop therefore pivots to H7, **Paired Slice-Profile Re-Acquisition (working name:
SliceEq)**.
The candidate treats a reconstructed MRI slice as a finite-thickness slab observation and
passes both the image volume and its GT/teacher-mask occupancy through the same stochastic
slice-profile operator. This differs from generic image-only blur, ordinary adjacent-slice
interpolation, 2.5D inference, and confidence filtering. It preserves the 2D network and hard
CE+Dice training interface while exposing acquisition variation that the current slice-wise
pipeline discards. H7 is not yet a result: a no-training operator-validity gate must first show
boundary-localized, anatomically plausible target changes beyond a matched 2D blur control.
Recent E(3)-Pose and C3 work also means slice-profile or clinical-physics augmentation alone is
not novel; the claim must stand on the paired image/occupancy operator in semi-supervised
training.
The complete formulation and collision map are in `ideas/slice_profile_reacquisition.md` and
`literature/35_post_oba_pivot_map.md`.

## 2026-08-11 SliceEq Final Fixed-Seed Implementation

At the user's request, the project implemented the complete SliceEq training path before the
H7.1 sub-experiments. This is an ordering change, not evidence that the validity gate passed.
The method remains falsifiable through diagnostics embedded in the full run.

The implementation preserves the supervised central-slice anchor and the inherited 2D U-Net,
SGD state, EMA update, consistency ramp, hard CE+Dice objective, sampler proportions,
validation schedule, checkpoint selection, and inference graph. Iterations 0--999 execute the
baseline identity path. Thereafter, each unlabeled sample loads the real same-case slices at
offsets -1/0/+1. The teacher applies the existing hard argmax plus 2D-LCC operation to every
slice, and one sampled normalized Gaussian profile is applied identically to the image stack
and one-hot hard-mask occupancy. The student still receives one image channel and one hard
target.

The shared initialization confound is addressed prospectively: `train_sliceeq.py` uses one
fixed checkpoint containing both `net` and `opt`, loads it strictly into student/teacher and
optimizer, records SHA-256, and resets the self-training RNG. No checkpoint auto-search is
performed. The established server path is now the parser default; because no actual `.pth`
exists in this workspace, its contents cannot be runtime-validated here.

Source-level validation passed: the new files compile, six SliceEq contract tests pass, and all
21 available repository contract tests pass with two expected data-root skips. Tensor tests are
included but the local lightweight Python lacks a loadable PyTorch installation, so they remain
a required first command in the CUDA environment. No SliceEq Dice, HD95, stability, or
mechanistic benefit is claimed yet.

The training entry subsequently adopted the existing Baseline experiment's fixed Pre10000
path as its default:
`/home/aiteam/zhengtaoma/UniMatch_35_5_10_Pre10000_Self30000_label7_seed1337_7_labeled/pre_train/unet/unet_best_model.pth`.
This removes the need to pass the path for the normal server layout without weakening the
identity contract: the file must still exist, contain `net+opt`, load strictly, and have its
actual SHA-256 recorded. A CLI override is only a relocation mechanism and performs no search.

The same prospective initialization contract now applies to `train_coda.py` and
`train_oba.py`. Their main entries no longer invoke supervised pretraining: both default to
the identical Pre10000 file, require `net+opt`, load strictly, log SHA-256, reset all stage
RNGs, and run only Self30000. This makes future CoDA/OBA/SliceEq comparisons share an exact
starting state. It does not repair or retroactively reclassify the archived CoDA/OBA results,
which were produced before this change with independently selected pretraining checkpoints.
# 2026-08-11: Public SOTA target for SliceEq

Local results were excluded as requested. Under the conventional PROMISE12
semi-supervised setting of 20% labeled training volumes, the strongest accepted
top-conference result found is PMPC at **85.80 +/- 1.07 Dice** (AAAI 2026;
7:1:2 split, U-Net, three runs). Earlier close peers are PSC at 83.64 (MICCAI
2024) and beta-FFT at 83.75 +/- 0.65 (CVPR 2025). A broader 2026 journal method
using a dual-teacher CE-Net/SCFR design reports 87.50, but it is not an
architecture-matched comparison. Consequently SliceEq should use 86.0 as a
one-seed continuation threshold and 87.5 as the unqualified SOTA-facing target.
These literature values are not guaranteed to use the identical patient IDs,
so a final paper must distinguish quoted and reproduced comparisons.

# 2026-08-11: SliceEq first fixed-seed result and optimization decision

The supplied SliceEq run is a positive direction-selection result. It uses seed 1337 and
reports the fixed pretrained checkpoint hash
`49e8883039a5712102dc17c5277009504b55c232a10a0af1de4d26fbb414b9b9`. Test Dice is
0.832603, compared with 0.819876 for archived CoDA and 0.818872 for archived OBA. Validation
progresses from a mean of 0.763548 in 0--10k to 0.785795 in 10--20k and 0.795354 in 20--30k,
with a best of 0.811287 at 24.8k. This is materially healthier than OBA's monotonic late
deterioration and justifies retaining SliceEq.

The result is not yet a method-level success. It essentially ties the user-reported UniMatch
result (0.832233), falls below the 0.86 continuation gate, and lacks an identical-checkpoint
baseline artifact. Archived CoDA/OBA runs predate shared-checkpoint enforcement and are not
fully controlled comparators. The five-case validation set remains noisy: the best-to-final
gap is 0.023014.

Case-level evidence is heterogeneous. SliceEq wins only 4/10 cases versus CoDA and 5/10 versus
OBA. Against CoDA, the paired median is -0.018262 and removing the three largest positive
cases makes the remaining mean -0.021907. Case05, Case09, and Case34 dominate the apparent
gain. This could be the expected signature of acquisition-specific benefit, but it requires
z-spacing/thickness/vendor and apex/mid/base stratification; without that interaction it is
only an unexplained outlier concentration.

The implementation also reveals why straightforward severity tuning is the wrong next step.
For the three-tap Gaussian profile, the center coefficient lies between about 0.485 and 0.855
and is below one half over only about 3.5% of the sampled sigma/phase area. Since target
occupancy is immediately reduced by hard argmax, ordinary center masks almost always remain
unchanged. The text log omits the TensorBoard `target_changed_fraction` trace, so the paired
target mechanism is unverified and v1 may primarily be an adjacent-slice image averaging
augmentation.

The selected refinement is fractional-occupancy SliceEq. The same sampled profile should
produce `o_phi = sum h_phi one_hot(Y)` and supervise that distribution directly, rather than
discard it with argmax. This is materially different from CoDA's uniform smoothing: regions
where all neighboring masks agree remain exactly one-hot, and softness exists only at
acquisition-induced mixed-tissue locations. The complete formulation should keep the original
hard central labeled anchor, add one paired labeled view using exact neighboring GT occupancy,
and use detached LCC pseudo-mask occupancy on unlabeled volumes. Network and inference stay
unchanged.

This design remains adjacent to prior physics and partial-volume work. ESPRESO establishes
that MR slice profile is a through-plane PSF and may differ from nominal thickness. PV-SynthSeg
and SynthSeg simulate partial volume, resolution, thickness, and spacing, so a paper cannot
claim novelty for slice-thickness augmentation alone. The defensible claim is acquisition-
equivariant semi-supervised supervision: applying one forward operator to observed image
signal and GT/pseudo tissue occupancy together, with no inference-time module. AmbiSSL concerns
multi-annotator ambiguity rather than physical occupancy and does not occupy this exact claim.

## 2026-08-11 H7.2 independent implementation

The fractional-occupancy successor is implemented under the independent identity
`SliceEqOcc_PROMISE12`; no SliceEq v1 source was changed. The implementation deliberately
does not widen the profile range. After the exact first-1k baseline path, one student forward
contains 12 original labeled centers, 12 labeled views re-acquired from exact neighboring GT,
and 12 unlabeled views re-acquired from detached EMA/LCC masks. The original and re-acquired
labeled losses are averaged, while the unlabeled soft occupancy loss retains the inherited
consistency coefficient. This keeps one optimizer and EMA update and no inference-time module.

The new loss uses the actual profile-weighted class occupancy. It does not interpolate toward
a uniform prior: unanimous neighboring masks remain exactly one-hot. Separate seeded profile
generators prevent the added labeled view from consuming the unlabeled profile stream. Runtime
diagnostics now distinguish fractional-pixel activity from hard argmax change and are mirrored
to the text log every 200 steps, addressing the missing-event limitation of the v1 evidence.

The test entry defaults both the canonical `--save_result` destination and its user-facing
`--save_results` alias to False, disables cross-experiment checkpoint discovery, and writes to
the separate SliceEqOcc snapshot. Source validation is positive; numerical tensor validation
is deferred only because every available Windows PyTorch wheel fails to initialize `c10.dll`
in this workspace. The CUDA server must run the supplied tensor tests before the full run.
