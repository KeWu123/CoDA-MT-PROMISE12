# OAAC import provenance

Prepared: 2026-08-14

OAAC was imported from commit
`899ccce5acc3ede56e1ed2c35b5521664ced2689` in
`XGS61/CoDA-MT-PROMISE12` and integrated into the maintained repository
`KeWu123/CoDA-MT-PROMISE12` after the corrected M0/M1 ablation commit.

The imported method source is kept intact except for repository integration:

- the machine-specific dataset path is no longer part of the locked algorithm
  recipe;
- the parent-source contract uses line-ending-independent SHA-256 validation
  and recognizes the current parent preflight call;
- `run_sliceeq_occ_oaac_pipeline.sh` provides strict train-then-test execution;
- M0/M1 and M2/M3 share one ablation pipeline implementation with fixed stage
  wrappers.

Medical data, checkpoints, NIfTI/H5 files, external logs, performance dumps,
credentials and Python caches remain excluded. The raw OAAC log and checkpoint
were not copied into this repository; their hashes and metrics are recorded in
the result manifest under
`research/experiments/h7_slice_profile_reacquisition/results/`.

Before publishing, run:

```bash
python -m unittest discover -s tests -p "test_sliceeq_oaac*.py" -v
python -m unittest discover -s tests -p "test_sliceeq_occ_ablation_contract.py" -v
bash -n run_sliceeq_occ_ablation_pipeline.sh run_sliceeq_occ_m0_m1_pipeline.sh run_sliceeq_occ_m2_m3_pipeline.sh run_sliceeq_occ_oaac_pipeline.sh
```

The current `0.849538` Dice remains a test-selected development oracle because
multiple checkpoints were inspected. It is not an unbiased primary result;
fresh hidden, external, or outer-fold evaluation is still required.
