# EXP-044 final closure — C6 at 8B, and CS-CVA-3 dropped from the wrapper

**Closed: CHANGED → R1 (2026-12-23).** `R1 = round6(0.80 · K1 + 0.20 · C6-4B)`. CS-CVA-3 is dropped and C6-8B is not used. Best ZIP `61246ae3964a1b0bb7c27e623de13b37f3ff3bcb15472b8ee86e158b5eb7dd86`.

- R1 is the **candidate primary**. The owner uploads it as a sanity check (expected hosted 0.4839). After that score is recorded it becomes the incumbent and the train-only January fallback. Until then the incumbent is B2_K1, hosted 0.4799 (#1081155).
- Scaling C6 from 4B to 8B did not help on P2.
- EXP-044 was the last selection experiment. EXP-045 refits R1 on train + val and selects nothing.

[Runbook](../docs/exp044_kaggle.md) · [January path](../docs/exp044_evaluation.md) · [Config](../configs/exp044.json)

## How these numbers were checked

`scripts/audit_exp044.py` recomputed everything below on CPU from the sealed fold jobs, the sealed EXP-043 components and the P2 and Development gold. It did not reuse the run's metric JSON. Receipt: `runs/exp044/closure/audit.json`.

**Result: no mismatches.** The largest difference is 1.1e-15 (tolerance 1e-9).

- **Archives:** results `eba64067…` (63 members), Session B progress `0443bb47…`, Session A `4135b3c2…`. Every export manifest is complete and hash-exact.
- **Seals:** 11 in the results, 10 in the progress archive, 6 in Session A, including the C6-8B bundle's own seal. All match the run identity (overlay `a613746c…`, base `026720f4…`, source `b115e13`, Python 3.12.10, Tesla T4).
- **Environment:** the run config equals the committed config; all 18 Validate checks PASS; the 20 worker pins match.
- **Jobs:** all six are done. Every leakage counter is 0, and the full job trained on 1,571 paintings with no Development painting. Session B carries Session A's five folds byte for byte.
- **Metrics:** rows R0–R4 in both scopes, every comparison (seed 204401, 20,000 draws, 5% trim), the decision, the nested cross-fit, the standalone metrics, the residual correlations and the Development scores.
- **ZIPs:** all six Development ZIPs were rebuilt from the components with the deterministic writer and are byte-identical. R0's member equals the B2_K1 member.

**Not delivered:** `exp044_smoke.json`, and `exp044_session_a.b64` with its JSON. The smoke receipt is the one printed in notebook log (22). Re-encoding the Session A ZIP gives the reported `.b64` SHA `8ed77d4a…`.

## P2 rows

| Row | K1 / CS-CVA-3 / C6-4B / C6-8B | Filtered Contrast | Filtered LL | Full Contrast | Full LL |
| --- | --- | ---: | ---: | ---: | ---: |
| R0 | .60/.20/.20/0 (nested, = B2_K1) | 0.473893 | 0.698293 | 0.463203 | 0.689605 |
| **R1** | .80/0/.20/0 | **0.475617** | 0.700057 | 0.465103 | 0.691384 |
| R2 | .80/0/0/.20 | 0.474805 | 0.700188 | 0.464525 | 0.691483 |
| R3 | .80/0/.10/.10 | 0.475293 | 0.699892 | 0.464889 | 0.691210 |
| R4 | .70/0/.15/.15 | 0.475310 | 0.698474 | 0.464722 | 0.689834 |

| Row − R0 | Filtered Δ | 95% CI | Fold wins | 5% trim | Full Δ | LL Δ (filtered / full) |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| **R1** | +0.001724 | [−0.000393, +0.003873] | 4/5 | +0.00083 | +0.001900 | +0.00176 / +0.00178 |
| R2 | +0.000912 | [−0.001359, +0.003206] | 4/5 | +0.00021 | +0.001322 | +0.00190 / +0.00188 |
| R3 | +0.001400 | [−0.000751, +0.003576] | 4/5 | +0.00082 | +0.001686 | +0.00160 / +0.00160 |
| R4 | +0.001417 | [−0.000237, +0.003074] | 5/5 | +0.00094 | +0.001519 | +0.00018 / +0.00023 |

**Decision.** All four rows pass every check. R1 has the highest filtered Contrast; R3 and R4 are within 0.0005 of it, and the tie order also picks R1.

**How strong is the evidence?**
- No row's filtered interval against R0 excludes 0. The rule asked for a positive delta with stable folds, not significance.
- The nested cross-fit picks R1 in 5/5 folds, with a mean held-out Δ of +0.001732. It accounts for choosing among these four rows. It does not remove the optimism from R1 itself being noticed post hoc in EXP-043 on the same five folds, so read it as slightly optimistic.
- Against bare K1, R1 gains +0.001880 [+0.000241, +0.003508] filtered, 4/5 folds, and lowers Log Loss by 0.0045 bits.

## C6-8B against C6-4B

| Scope | C6-4B | C6-8B | Δ | 95% CI | Fold wins |
| --- | ---: | ---: | ---: | --- | ---: |
| P2 full | 0.446349 | 0.443972 | −0.002378 | [−0.006311, +0.001464] | 1/5 |
| P2 filtered | 0.457360 | 0.454028 | −0.003332 | [−0.007651, +0.001040] | 1/5 |
| Development full (82 paintings) | 0.445957 | 0.463040 | +0.017083 | [−0.002645, +0.038383] | — |

- **Scaling C6 did not help on P2.** The two models are close to interchangeable: their centred residuals correlate at 0.990, and each correlates with K1 at 0.972.
- The closure prompt listed 2/5 fold wins on P2 full. The recomputed value is **1/5** (only fold 1 is positive: +0.0073, −0.0016, −0.0099, −0.0019, −0.0059).
- **Watch item: P2 and Development disagree.** On Development the full-data C6-8B is 0.0171 above C6-4B, although C6-4B's epochs were originally chosen on Development, which if anything favors 4B there. The Development interval includes 0. The rule uses P2, which has about 15 times more paintings, so the decision stands and is not re-opened.

## Development (report only)

| System | Full Contrast / LL | Evaluation-like Contrast / LL |
| --- | ---: | ---: |
| R0 (= B2_K1, hosted 0.4799) | 0.479926 / 0.722053 | 0.462634 / 0.742854 |
| **R1** | **0.483853 / 0.724814** | 0.464335 / 0.745768 |
| R2 | 0.484242 / 0.723466 | 0.464535 / 0.744171 |
| R3 | 0.484142 / 0.723974 | 0.464503 / 0.744786 |
| R4 | 0.484010 / 0.723819 | 0.466019 / 0.744600 |
| K1 | 0.481536 / 0.726311 | 0.458806 / 0.747312 |
| C6-4B standalone | 0.445957 / 0.744758 | 0.437744 / 0.766806 |
| C6-8B standalone | 0.463040 / 0.748272 | 0.455809 / 0.769889 |

R1 − R0 on Development is +0.0039 [−0.0043, +0.0137] over 82 paintings, 41 wins and 41 losses. A hosted score near 0.4839 therefore confirms the file, not the size of the gain.

## Run and budget

| Item | Value |
| --- | --- |
| Smoke (log 22) | SMOKE_COMPLETE in 1,841.6 s; bitwise determinism; 1.764 paintings/s; inference 1.52 images/s; recommended A+B |
| Session A (log 23) | 29,185.3 s, **all five folds** (the forecast planned four; the start check allowed the fifth) |
| Session B (log 24) | 16,204.8 s, COMPLETE; `C6_8B_full` 14,370 s |
| Fold jobs | GPU 0: 9,121–9,265 s; GPU 1: 10,590–10,651 s |
| C6-8B inference | load 175 s, 0.85 s per image; 342 images in about 468 s on one T4 |

GPU 1 was about 15% slower than GPU 0 in every pair of fold jobs. Later forecasts should budget the slower card.
