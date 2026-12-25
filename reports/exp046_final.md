# EXP-046 final closure: three K1-head upgrades

**Closed: CHANGED → ABC (2026-12-25).** All three changes to the K1 heads together raise filtered P2 Contrast from 0.475617 to 0.486271 against EXP-044 R1: **+0.010654 [+0.007020, +0.014299]**, 5/5 folds, with lower Log Loss. The nested cross-fit picks the same row in all five folds (mean held-out gain +0.010643). The January package was rebuilt with the new K1 as the primary system. The fallback is still R1, byte for byte.

Everything ran on CPU. The new package has **not** run on a real GPU, and ABC has no hosted score.

[January note](../docs/exp046_january.md) · [Config](../configs/exp046.json) · [PR base: EXP-045](exp045_final.md)

## Arms

The final system stays round6(0.8 K1′ + 0.2 C6-4B). C6, all features, the neighborhood correction and the weights are unchanged.

| Row | Change to K1 |
| --- | --- |
| C | Every head also trains on the pairs with 1–4 votes. Each language gets an extra intercept for those pairs, set to zero at prediction. The bank and the evaluation use pairs with at least five votes, as before |
| A | The V2 part becomes the mean of the linear head and a cubic-kernel head |
| B | The V2 part becomes the mean of the binary head and an 8-emotion head; p is the sum over the four official positive emotions |
| ABC | All of the above; the V2 part is the equal-weight mean of the three heads |

Training pairs on the full train split: 16,019 with at least five votes, 39,027 when the 1–4 vote pairs of the same paintings are added.

## Result on P2

13,600 pairs, 1,335 paintings, five grouped folds. Filtered means without English, Arabic and Chinese. Differences are against R1; intervals come from 20,000 painting bootstraps.

| Row | Filtered Contrast / LL | Δ filtered [95% CI] | Folds | Δ after 5% trim | Full Contrast / LL | Δ full [95% CI] | Δ LL filtered / full | Checks |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| R1 | 0.475617 / 0.700057 | | | | 0.465103 / 0.691384 | | | |
| C | 0.483969 / 0.697319 | +0.008352 [+0.005251, +0.011468] | 5/5 | +0.006845 | 0.472784 / 0.689068 | +0.007681 [+0.004879, +0.010550] | −0.00274 / −0.00232 | pass |
| A | 0.476457 / 0.698672 | +0.000840 [−0.001117, +0.002830] | 4/5 | +0.000406 | 0.465532 / 0.690193 | +0.000429 [−0.001309, +0.002173] | −0.00139 / −0.00119 | pass |
| B | 0.476704 / 0.699902 | +0.001088 [+0.000140, +0.002016] | 4/5 | +0.001274 | 0.466231 / 0.691192 | +0.001128 [+0.000293, +0.001979] | −0.00015 / −0.00019 | pass |
| **ABC** | **0.486271 / 0.695933** | **+0.010654 [+0.007020, +0.014299]** | **5/5** | +0.008919 | 0.474888 / 0.687848 | +0.009785 [+0.006414, +0.013191] | −0.00412 / −0.00354 | pass |

**Decision.** ABC has the highest filtered Contrast among the passing rows. C is 0.0023 lower, outside the 0.0005 tie band, so the simpler row does not win.

**Nested cross-fit.** The rule picks ABC on every set of four folds. Held-out gains: +0.012955, +0.005851, +0.013817, +0.014335, +0.006258; mean +0.010643.

### K1′ without C6

| Row | Filtered Contrast | Δ against K1 [95% CI] | Folds |
| --- | ---: | ---: | :---: |
| K1 | 0.473737 | | |
| C | 0.483252 | +0.009515 [+0.005762, +0.013259] | 5/5 |
| A | 0.473131 | −0.000606 [−0.002959, +0.001774] | 2/5 |
| B | 0.475054 | +0.001317 [+0.000164, +0.002458] | 4/5 |
| ABC | 0.484891 | +0.011154 [+0.006785, +0.015528] | 5/5 |

Most of the gain is arm C. Arm A on its own does not improve K1: its interval contains zero and it loses three folds. It is in the selected row because the rule compares whole rows.

### Languages

ABC against R1 on P2, within-language deviation correlation. Largest gains among languages with at least 150 pairs: Indonesian +0.067, Thai +0.042, Setswana +0.040, Tagalog +0.033, Kyrgyz +0.027. **Turkish falls by 0.026** (481 pairs) and its Log Loss rises by 0.0022; arm C causes this. Arabic is −0.002, and it is not in the Evaluation languages. Darija, Emakhuwa, Kinyarwanda and Urdu have 5–16 pairs each, so their values are noise. Full table: `runs/exp046/run2/p2/language_deltas.csv`.

### The 1–4 vote intercepts

Signs are mixed, so low-count pairs are not uniformly more positive. V2 head: IsiZulu +0.53, Emakhuwa +0.38, Hindi +0.29, Thai +0.28, Tamil +0.22; Vietnamese −0.32, Urdu −0.22, Korean −0.17, IsiNdebele −0.16. All languages and heads: `runs/exp046/run2/sub5_intercepts.json`.

## Development (report only)

Train-only versions. These figures did not enter the decision.

| Row | Full Contrast / LL | Evaluation-like Contrast / LL |
| --- | ---: | ---: |
| R1 | 0.483853 / 0.724814 | 0.464335 / 0.745768 |
| C | 0.494250 / 0.720320 | 0.479590 / 0.741413 |
| A | 0.484621 / 0.724266 | 0.463176 / 0.745081 |
| B | 0.480884 / 0.724566 | 0.462296 / 0.745486 |
| **ABC** | **0.493472 / 0.719421** | **0.480112 / 0.740308** |

ABC gains +0.009619 over R1. C alone is 0.0008 higher than ABC on the full set and 0.0005 lower on the Evaluation-like one. Validated Development ZIP of the train-only ABC, not uploaded: `runs/exp046/closure/submissions/exp046_ABC_trainonly_submission.zip`, SHA-256 `0a6895f5726a60a75f3268d208589d747e76a26f0357dffa285490e317c336c0`.

## January package

`runs/exp046/handoff/exp046_january.b64`, `zip_sha256` `c21ccbb59395f178f2f48942b2534013214203140bfedadca0beaf7bd9400733`, 307 members, runtime source `22e73d3`. K1 ABC was refitted on train + val: 1,656 paintings, 41,094 pairs, 160,489 votes. C6 train+val, C6 train-only and the R1 K1 are the EXP-045 files, unchanged.

| Check | Result |
| --- | --- |
| Two builds | identical SHA-256 |
| Train-only ABC through the packaged January code on the real Development pairs (Linux) | K1′ and final system equal the P2 pipeline: 0 of 849 rows differ |
| Fallback ZIP in the same run | `61246ae3…`, the R1 ZIP |
| Same run with shuffled rows and 120 decoy pairs | 0 of 849 rows differ, both systems |
| January notebook on a fake test of 342 paintings, 1,062 shuffled pairs with decoys | COMPLETE, exact coverage |
| Fallback ZIP there against the EXP-045 package on the same input | identical |
| ZIPs with and without the full grid | identical; grid has 8,550 rows and matches both ZIPs |

In the last three checks the GPU stages were stand-ins. In-sample Development of the train+val system is 0.754996; it was trained on those paintings, so this is not a score.

**One deviation from the task.** The task asked for no nested archives. The unchanged C6 train-only bundle contains two old EXP-037 submission ZIPs, and its seal lists them. Removing them would change a sealed bundle, so they stay. No other member is an archive, and Kaggle does not unpack a `.b64`.

## Audit

`scripts/audit_exp046.py` recomputed the composition, metrics, bootstraps, rule, nested cross-fit and Development scores with its own code, and compared the package with the EXP-045 one member by member. **0 mismatches**, largest metric difference 0.0. Receipt: `runs/exp046/closure/audit.json`.

- R1 and K1 replay exactly on Linux: 0 of 13,600 P2 rows and 0 of 849 Development rows differ.
- Leak test on folds 1 and 2: replacing every emotion label outside the fitting paintings with random ones changes no prediction of the binary and kernel heads. The 8-emotion head was not part of this test; it reads the same filtered vote table.

Tests on 2026-12-25: 678 passed, 6 skipped, 0 failed across 51 files (Windows, CPU).

## What to keep in mind

- **Landmarks.** The task asked for 2,048 Nyström landmarks. A fold trains on 1,068 paintings and train + val on 1,656, so every fitting painting is a landmark.
- **Optimizer.** The first Linux run stopped before any scoring: one kernel fit ended at a gradient of 5.5e-7 against the limit of 5e-7. The kernel and all-pairs heads now continue from that point to the same limit. Two of the fits needed it. R1's heads keep the original code.
- **P2 reuse.** P2 has been used for many experiments. The rows and the rule were committed (`4631a16`) before any row was scored, but the same folds chose earlier components.
- **GPU batching.** K1 features differ slightly on a GPU with different batching. For R1 the effect on p was at most 0.0029. It has not been measured for the kernel head; the January rehearsal does that.

Owner decision 2026-12-25: only safe changes from now on. No successor is designed.
