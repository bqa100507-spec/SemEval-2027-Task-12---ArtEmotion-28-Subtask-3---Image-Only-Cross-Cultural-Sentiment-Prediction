# ST2-001 closure: kriging on top of frozen ST3

**Closed 2026-12-26: S4 selected.** S4 predicts a hidden language from ST3's prediction for that painting, corrected by the revealed languages through the covariance of their residuals. Everything ran on CPU. No hosted ST2 score exists yet.

- Cross-validation on P2: **0.638404 bits**, 0.033914 below ST3 alone and 0.113350 below the official blend. S4 wins 5/5 folds against every simpler system.
- Development (report only): **0.688627**, against 0.795384 for the official blend and 0.714555 for the best published organizer system.
- S5, the calibration step, was rejected: no gain in cross-validation, 2/5 folds, and the nested check is slightly negative.

[Task and reproduced baselines](../docs/st2_task.md) · [January runbook](../docs/st2_january.md) · [Config](../configs/st2_001.json) · Pre-registration `b4f7f27`

## Results

Official metric, lower is better. CV: 1,335 P2 paintings, five folds, five reveal draws. Everything is fitted without the scored fold.

| System | CV log loss | CV JSD | S4 better by [95% CI] | Development log loss | JSD | S4 better by [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 official blend | 0.751754 | 0.0856 | 0.1134 | 0.795384 | 0.079094 | 0.1068 |
| S0m official multi-source (port) | 0.676031 | 0.0606 | 0.0376 [0.0305, 0.0416] | 0.729737 | 0.059254 | 0.0411 [0.0252, 0.0584] |
| S1 mean of revealed shares | 0.683814 | 0.0644 | 0.0454 [0.0428, 0.0537] | 0.741170 | 0.062467 | 0.0525 [0.0329, 0.0743] |
| S2 ST3 only | 0.672318 | 0.0615 | 0.0339 [0.0273, 0.0424] | 0.729217 | 0.057870 | 0.0406 [0.0150, 0.0674] |
| S3 kriging without image | 0.678594 | 0.0601 | 0.0402 [0.0320, 0.0460] | 0.731597 | 0.059899 | 0.0430 [0.0220, 0.0550] |
| **S4 kriging on ST3** | **0.638404** | **0.0503** | | **0.688627** | **0.047664** | |
| S5 S4 + calibration | 0.638404 | 0.0503 | 0.0000 [−0.00004, 0.00004] | 0.688505 | 0.047599 | −0.0001 [−0.0003, 0.0000] |

Intervals resample paintings (2,000 replicates). They were not computed for S0. The S5 row in CV is the cross-fitted table; fully nested it is 0.000101 worse than S4.

The two public systems named in the task scored 0.693 with CLIP and 0.732 without the image. S3 matches the second. S4 is only about 0.004 ahead of the first, although our ST3 is much stronger than CLIP. Those two numbers were given by the owner and not reproduced here.

## Decision

The rule was fixed in `b4f7f27` before any score. No simpler system beats S4, so S5 was tested against it:

| Check | Required | Found |
| --- | --- | --- |
| CV gain | ≥ 0.002 bits | 0.000000 |
| Folds better | ≥ 4/5 | 2/5 |
| Nested gain | > 0 | −0.000101 |

The ridge search also chose the strongest shrinkage in its grid. S4 needs no calibration. The Development value of S5 is 0.0001 lower; it did not enter the decision.

## Sensitivity to the reveal pattern

| Simulation | S2 | S3 | S4 | S5 − S4 |
| --- | ---: | ---: | ---: | ---: |
| Official pattern (primary) | 0.672318 | 0.678594 | 0.638404 | 0.000000 |
| Uniform | 0.673622 | 0.677323 | 0.639565 | −0.000054 |
| English, Arabic, Chinese never targets | 0.675213 | 0.682689 | 0.639591 | −0.000001 |

The order of S4 against the simpler systems does not change.

## Per language on Development

S4, log loss in bits. Several languages rest on very few paintings.

| Language | S4 | S0 | S2 | S3 | Paintings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arabic | 0.4513 | 0.5535 | 0.4741 | 0.4736 | 14 |
| Burmese | 0.6049 | 0.8000 | 0.6314 | 0.6000 | 8 |
| Chinese | 0.8337 | 0.9041 | 0.8632 | 0.8278 | 41 |
| English | 0.7068 | 0.7954 | 0.7229 | 0.7546 | 15 |
| Hausa | 0.6454 | 0.6916 | 0.6951 | 0.6200 | 27 |
| Hindi | 0.5771 | 0.6609 | 0.6378 | 0.5763 | 27 |
| Igbo | 0.5952 | 0.7127 | 0.6402 | 0.6441 | 48 |
| Indonesian | 0.7644 | 0.8120 | 0.6641 | 0.9613 | 3 |
| IsiZulu | 0.7340 | 0.8106 | 0.7093 | 0.7949 | 13 |
| Korean | 0.7952 | 0.9081 | 0.8164 | 0.8519 | 37 |
| Kyrgyz | 0.5337 | 0.6894 | 0.6295 | 0.7675 | 10 |
| Malay | 0.7633 | 0.8753 | 0.8424 | 0.7500 | 22 |
| Setswana | 0.5602 | 0.6661 | 0.8068 | 0.5324 | 4 |
| Swahili | 0.6912 | 0.8489 | 0.7418 | 0.7746 | 28 |
| Tagalog | 0.9041 | 0.9405 | 0.8702 | 0.9228 | 16 |
| Tamil | 0.5370 | 0.6887 | 0.5319 | 0.6332 | 21 |
| Thai | 0.6215 | 0.8191 | 0.6805 | 0.6383 | 5 |
| Turkish | 0.8581 | 0.9083 | 0.9236 | 0.9031 | 15 |
| Uzbek | 0.8012 | 0.8470 | 0.8332 | 0.7864 | 20 |
| Vietnamese | 0.6741 | 0.8104 | 0.7638 | 0.6755 | 40 |
| Yoruba | 0.8086 | 0.9604 | 0.8354 | 0.8753 | 29 |

S4 beats S0 in all 21 languages. It loses to ST3 alone in 4 (Indonesian, IsiZulu, Tagalog, Tamil), and to S3 in 7 (Burmese, Chinese, Hausa, Hindi, Malay, Setswana, Uzbek).

## Where the implementation departs from the request

1. **No annotator counts in the input.** The request expected them. The official file has only the share, so the count is inferred as the smallest n ≥ 5 that fits. Cross-validation uses the same inference.
2. **The official metric is a macro average**, not weighted by annotators. It is the primary number; the annotator-weighted S4 value is 0.6671 in CV.
3. **The reveal is not uniform over languages** on Development (p = 0.0002), so the simulation uses propensities fitted to the input file. No target value is read.
4. S0m, the organizer's own multi-source model, was added as a second baseline.

## Limits

- ST3 values for a training fold come from models that saw the scored fold's labels, because they are out-of-fold only for their own paintings. The ST2 covariance is fitted on them, as in ordinary stacking. EXP-046 was also selected on P2, so the CV level may be slightly optimistic. Development is not affected by either.
- Development is 0.050 bits worse than CV for S4 and by similar amounts for the other systems. Development has few paintings per language, so its level is noisy.
- The January ST3 grid comes from ABC trained on train + val, while the covariance uses residuals of slightly weaker models. The correction may therefore be a little too strong. This was not tuned.
- The raw covariance has negative eigenvalues (down to −0.016) and is projected to positive semidefinite. The largest entry changed by 0.005.

## Final fit and checks

- January model `configs/st2_january_model.json` (SHA-256 `d57e4749…`), refit on train + val: S4 on 1,420 paintings (κ = 300), S3 fallback on 1,656 (κ = 100). Development residuals use train-only ST3 predictions, never in-sample ones.
- Notebook `notebooks/ST2_January.ipynb` (`ff60a59f…`). Dry run on a renamed, shuffled fake test from Development: 9/9 checks, including the missing and the incomplete ST3 grid. The real January input has not been seen.
- The same input gives the same ZIP bytes on Windows and on Linux (`f5fa4ca6…`).
- Audit (`scripts/st2_audit.py`): S4 recomputed with plain loops from the raw files. Largest difference 5e-7 on Development (rounding) and 6e-16 in CV. Its first run failed because of an indexing bug in the audit itself, which read eigenvectors by row; the study code did not change.
- No file under `src/st3` changed.
- Full test suite: 722 passed, 6 skipped, 0 failed across 53 files (28 of them new).

Development ZIPs are in `runs/st2_001/submissions/`, one per system. Selected: `st2_001_S4_development.zip`, SHA-256 `e6905be2fcfe94fc4df9f8f101e52b3a3d9a1a5bbe3bb08a3716c3339bffc674`. Nothing was uploaded.
