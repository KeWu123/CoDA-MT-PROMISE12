# Research Log

| # | Date | Type | Summary |
|---|---|---|---|
| 1 | 2026-08-10 | bootstrap | Inspected the repository. No PROMISE12, BCP, or Mean Teacher implementation was found locally. Existing unrelated user changes were left untouched. |
| 2 | 2026-08-10 | bootstrap | Audited top-venue work from CVPR 2023-2026, MICCAI, MIDL, and related medical imaging literature. Found that fixed strong augmentation, confidence adaptation, learning-progress adaptation, frequency perturbation, anatomy-preserving intensity transforms, task-driven generators, and cross-sample fusion are already crowded. |
| 3 | 2026-08-10 | pivot | Rejected a direct Copy-Paste/fusion extension because BCP, ABD, OMF, PSC, MiDSS, M3HL, SF-DA, and later journal variants occupy this space. |
| 4 | 2026-08-10 | outer-loop | Reframed augmentation as a constrained view-selection problem: teacher stability estimates semantic validity; student discrepancy estimates optimization value. Direction: DEEPEN. |
| 5 | 2026-08-10 | protocol | Drafted H1/H1.1 pilot. The first go/no-go test is correlation between teacher transformation instability and oracle augmentation-induced pseudo-label error on held-out labels. |
| 6 | 2026-08-10 | report | Generated `to_human/progress-001.html`, presenting the collision map, validity-informativeness formulation, and two-week pilot. |
| 7 | 2026-08-10 | challenge | Audited whether ViSA-MT genuinely matches BCP's innovation level. Conclusion: literature-grounded and testable, but still a multi-component synthesis without the simple visible mechanism that makes BCP distinctive. |
| 8 | 2026-08-10 | literature | Added FixMatch, DyCON, and AISTATS 2025 supervised mollification. The closest direct precedent couples global image degradation with label smoothing in supervised classification. |
| 9 | 2026-08-10 | pivot | Reframed the problem as target over-certainty under information-destroying augmentation. Proposed CoDA-MT: spatially couple pseudo-label entropy to augmentation-induced evidence loss. Direction: PIVOT. |
| 10 | 2026-08-10 | protocol | Defined H4/H4.1 and a severity-sweep pilot whose go/no-go decision depends on observing overconfidence/negative transfer and improvement from coupled soft targets. |
| 11 | 2026-08-10 | baseline-audit | Located the user's actual baseline at `E:/Desktop/Baseline` and audited it read-only. Recorded SHA-256 fingerprints; no baseline file or data split was modified. |
| 12 | 2026-08-10 | correction | Reclassified B0 from Mean Teacher to EMA hard-pseudo-label self-training: teacher and student currently see the same unlabeled tensor, and teacher probabilities are discarded by argmax + 2D LCC. |
| 13 | 2026-08-10 | literature | Added GeoLS, Enhanced Soft Label, and SGRS-Net. These rule out broad claims about spatial smoothing, soft pseudo-labels, and pre/post augmentation regional response. |
| 14 | 2026-08-10 | outer-loop | Constrained CoDA to a minimal self-training change under the user's locked lists, order, sampler, label fraction, architecture, schedule, and evaluation cases. Direction: DEEPEN. |
| 15 | 2026-08-10 | final-plan | Locked the B0-B6 ablation chain. B1 must first expose augmentation-induced target overcertainty; B6 is valid only if it beats fixed, image-aware-static, and global severity-coupled soft targets. |
| 16 | 2026-08-10 | protocol | Pre-registered the isolated CoDA-MT implementation boundary, frozen Baseline contract, numerical invariants, and CPU acceptance tests before writing method code. |
| 17 | 2026-08-10 | implementation | Copied only Baseline Python sources into `implementation/coda_mt_baseline`; excluded IDE state, caches, and unrelated logs. Added CoDA only to the copied self-training unlabeled path and removed the copied test script's terminal bare identifier. |
| 18 | 2026-08-10 | sanity-fix | A constant-image test exposed epsilon-induced false evidence loss in the Gaussian branch. Removed epsilon from RMS numerators and added a regression test; this is an implementation correction before real-data results. |
| 19 | 2026-08-10 | validation | Passed 13 CPU tests, AST parsing, compileall, source-manifest checks, frozen-parser-default checks, and sampler/split-code checks. No PROMISE12 metric was produced. |
| 20 | 2026-08-10 | code-audit | The previously indexed GeoLS GitHub URL returned 404; marked it unavailable and did not reuse its code. Supervised Mollification's official convex label-decay form was used only as a reference. |
| 21 | 2026-08-10 | deployment-request | User requested the implementation live directly under desktop `Baseline` and default to desktop `PROMISE12`, while the prior no-overwrite constraint remains active. |
| 22 | 2026-08-10 | data-audit | Audited `E:/Desktop/PROMISE12`: locked lists contain 35 train cases, 940 train slices, 5 validation cases, and 10 test cases; the first 7 train cases map exactly to the first 191 slices. Recorded list hashes without editing them. |
| 23 | 2026-08-10 | data-blocker | Detected that all H5 assets are 131--133 byte Git LFS pointers, not HDF5. The folder has no `.git` metadata, so objects cannot be pulled in place. Added a fail-fast, read-only preflight instead of allowing opaque h5py failures. |
| 24 | 2026-08-10 | desktop-deployment | Deployed `train_coda.py`, `test_coda.py`, CoDA/preflight utilities, tests, and README beside the original Baseline files. The new entry recognizes PROMISE12 as the same prostate mapping and defaults to `E:/Desktop/PROMISE12`; original file hashes remain unchanged. |
| 25 | 2026-08-10 | validation | Desktop deployment passed 13 tests; the HDF5 asset test is the one expected skip while LFS pointers remain. Six deployment Python files passed `py_compile`. No training run or metric was claimed. |
| 26 | 2026-08-10 | data-update | User replaced the desktop PROMISE12 Git LFS pointers with real HDF5 files. The first retry was blocked because replacement list files used CRLF instead of the original LF. |
| 27 | 2026-08-10 | diagnosis | Verified all four list files have identical ordered non-empty entries after newline normalization; all canonical hashes match the locked values. Raw hashes differed only because every newline became CRLF. |
| 28 | 2026-08-10 | fix | Changed split locking from raw-byte hashes to canonical ordered-entry hashes using UTF-8-BOM-tolerant reading. This accepts LF/CRLF while still rejecting additions, deletions, renaming, or reordering. |
| 29 | 2026-08-10 | data-validation | Preflight now passes with 955/955 referenced assets recognized as HDF5. Thirteen desktop tests pass with no skip; sampled train slices and val/test volumes have finite float32 images and binary int8 labels. |
| 30 | 2026-08-10 | windows-runtime | The first desktop training launch reached the pre-training DataLoader but Windows `spawn` could not pickle the two function-local `worker_init_fn` callbacks. |
| 31 | 2026-08-10 | runtime-fix | Replaced both local callbacks in the parallel CoDA entry only with one module-level `seed_data_worker` bound using `functools.partial`; preserved four workers and the exact `seed + worker_id` rule. |
| 32 | 2026-08-10 | runtime-validation | Fourteen desktop tests and callback serialization passed. A real four-worker `spawn` DataLoader read a two-sample 256x256 batch from desktop PROMISE12; original Baseline hashes remain unchanged. |

## Important process note

The autoresearch skill requested a recurring 20-minute continuation job. The current tool environment has neither `/loop` nor cron support, so no recurring job was registered.
