# EXP-045 final closure: train+val refit of R1

**Closed: COMPLETE (2026-12-25).** The train+val version of R1 = round6(0.80 K1 + 0.20 C6-4B) is built. Both train-only replays reproduced the archived system exactly, so the refit code is trusted. Nothing was selected and no Development ZIP of the new system exists.

Evaluation-day plan:

- **Primary:** `final_trainval`.
- **Fallback:** `final_trainonly`, which is EXP-044 R1 (Development ZIP `61246ae3964a1b0bb7c27e623de13b37f3ff3bcb15472b8ee86e158b5eb7dd86`, owner-reported hosted 0.4839; the submission number was not given).

[Handoff](../docs/exp045_kaggle.md) · [January runbook](../docs/exp045_evaluation.md) · [Config](../configs/exp045.json)

## Audit

`scripts/audit_exp045.py` recomputed the results on CPU under Linux from the archived files. **0 mismatches**, largest metric difference 0.0. Receipt: `runs/exp045/closure/audit.json`.

- Archives: results `c0eea3bb…` and progress `a57109cc…`, 53 hash-checked members each; the shared result folders are identical.
- Ten seals in each archive match the run identity (overlay `b9460f32…`, base `026720f4…`, source `7143363`, Python 3.12.10, Tesla T4). The run config equals the committed config. All 15 Validate checks passed and the 20 worker pins match.
- Population, recounted from the annotation rows: 1,571 + 85 paintings, 16,868 pairs, 86,392 votes, 25 languages, no shared painting. The val votes equal the Development gold. All four receipts agree. The replay job had no Development painting in its training list, caption targets or sampler.

| Check | Result |
| --- | --- |
| K1 train-only replay (V2, K1_mix, K1) | exact, 0 of 849 rows differ |
| C6 train-only replay, predictions | bitwise, 849 of 849 rows equal; Contrast 0.445957 for both |
| C6 train-only replay, weights | all 117 saved entries equal the EXP-037 bundle |
| Composition | `K1_TV+C6_TV`, no flags |
| Rehearsal from raw images | `REHEARSAL_PASS`: 885 pairs (36 decoys), 93 images; max abs Δp 0.002334 (limit 0.002917); Contrast difference +2.0e-6 (limit 1e-4) |
| R1 ZIP rebuilt | `61246ae3…`, byte for byte |

In the rehearsal the C6 part matched the archive exactly. The 236 differing pairs come from K1. Its own largest difference is 0.002917, the figure EXP-042 measured for Evaluation-day batching.

**Validation captions.** The unchanged EXP-036 builder accepted them: 847 of 849 val pairs have a target and it masked 2. The training rows' sums agree with the sealed ones to a cosine of 0.9999998, not bitwise (max abs difference 4.9e-4). Only the train+val model uses these targets; the replay used the sealed ones.

**Not delivered.** `exp045_january.b64`, `exp045_january.json` and `exp045_smoke.json` were not among the downloaded files. The smoke result (`SMOKE_PASS`) comes from notebook log (25). The audit rebuilt the January package from the sealed results with the run's own builder: 302 files, stored in `runs/exp045/closure/rebuilt_january/`. When the Kaggle file arrives, this command compares it with the rebuilt one, file by file:

```
python scripts/audit_exp045.py --closure <closure> --base <exp037_inputs> --overlay <restored overlay> --scratch <dir> --january-b64 exp045_january.b64 --january-json exp045_january.json
```

The two ZIPs will have different SHA-256 values because the ZIP format stores file times. The rebuilt one is `32b265c42e31fd2beb3742ad222346dee4de71db7748487b15786a4e8b4aa478`.

## Report-only figures

| Development | Contrast | Log Loss | Mean p | SD |
| --- | ---: | ---: | ---: | ---: |
| `final_trainval` (in-sample) | 0.727976 | 0.647374 | 0.6901 | 0.2224 |
| `final_trainonly` | 0.483853 | 0.724814 | 0.6949 | 0.2148 |

The first row was trained on these paintings, so it says nothing about quality. There is no held-out estimate of the gain from adding val. The two systems correlate at 0.964 on Development. The last C6 epoch's total training loss is 0.8228, against 0.8208 for the replay.

## Time

The run took 12,539 s in one `ALL` session: captions 423 s, C6 replay 10,136 s, C6 train+val 11,101 s, rehearsal inference 515 s.

Projection for 342 images on two T4s: inference 1,225 s (upper bound 1,893 s), total 3,025 s or about 50 minutes (upper bound 3,693 s, 62 minutes). The total contains fixed allowances of 900 s for setup and 900 s for downloads. The full-grid pass below is not included.

## Change after the run: full-grid output for ST2

The January notebook now also writes `st3_fullgrid_predictions.csv`: every painting in `st3_test.csv` × the 25 trained languages, with `p_primary` and `p_fallback`. The [runbook](../docs/exp045_evaluation.md) describes it. The submission function `infer` is unchanged, so the rehearsal receipt still applies to the submission path. The rehearsal did not cover the full grid; that part was tested in the dry run with stand-in GPU stages.

Checks of the change:

- The January notebook's own cells ran on the rebuilt package with a fake `st3_test.csv` (342 paintings, 855 pairs). Both ZIPs were byte-identical in three cases: with the grid, without it, and with the runtime that was exported in the package. The grid had 8,550 rows. Receipt: `runs/exp045/closure/january_dry_run.json`.
- Tests cover ZIP identity, grid coverage, row-order invariance, a failing grid and the notebook's embedded files. The decoy and shuffle tests still pass.
- Full suite: 657 passed, 6 skipped. Entrypoint dry run: PASS.
