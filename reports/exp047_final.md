# EXP-047 final closure: bank votes and C6 weight

> **Owner decision 2026-12-26: Q3 is not adopted. The final ST3 system is EXP-046 ABC.** The pre-registered rule selected Q3 and the owner overrides it toward NO_CHANGE. Q3 gained only +0.000912 on P2 [−0.000848, +0.002706] and lost 0.0090 on Development [−0.018636, −0.000012]; the owner's precision-weighted combination of the two is about +0.0005. It is also the third neighborhood-correction change that raised P2 and lowered Development, after the EXP-038 and EXP-042 watch items. For correction changes, this disagreement is treated as a real risk. This keeps the conservative option; it does not pick a better-looking row from Development data. The results below are unchanged.

**Closed: CHANGED → Q3 (2026-12-25).** The neighborhood-correction bank now uses every pair with at least one vote; the C6 weight stays at 0.20. Q3 passes the pre-registered rule against EXP-046 ABC (Q0), but the evidence is weak and mixed:

- P2 filtered Contrast rises from 0.486271 to 0.487183: **+0.000912 [−0.000848, +0.002706]**, 5/5 folds. The interval contains zero.
- Development falls from 0.493472 to 0.484472: **−0.009000 [−0.018636, −0.000012]**, 82 scored paintings. The rule treats Development as report only, so this did not enter the decision.

Everything ran on CPU. The package has not run on a real GPU, and Q3 has no hosted score. ST3 is frozen after this experiment.

[January note](../docs/exp047_january.md) · [Config](../configs/exp047.json) · [Base: EXP-046](exp046_final.md)

## Result on P2

13,600 pairs, 1,335 paintings, five grouped folds. Filtered means without English, Arabic and Chinese. Differences are against Q0; intervals come from 20,000 painting bootstraps. Heads, C6 predictions, k = 64, τ = 0.10 and 20 pseudo-votes are unchanged.

| Row | Bank votes | C6 weight | Filtered Contrast / LL | Δ filtered [95% CI] | Folds | Δ full | Δ LL filtered / full | Checks |
| --- | :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| Q0 | n ≥ 5 | 0.20 | 0.486271 / 0.695933 | | | | | |
| Q1 | n ≥ 5 | 0.10 | 0.485978 / 0.697466 | −0.000293 [−0.001213, +0.000611] | 1/5 | +0.000029 | +0.00153 / +0.00153 | fail |
| Q2 | n ≥ 5 | 0.30 | 0.485785 / 0.695139 | −0.000486 [−0.001399, +0.000448] | 1/5 | −0.000695 | −0.00079 / −0.00081 | fail |
| **Q3** | **n ≥ 1** | **0.20** | **0.487183 / 0.695711** | **+0.000912 [−0.000848, +0.002706]** | **5/5** | +0.000778 | −0.00022 / −0.00016 | pass |
| Q4 | n ≥ 1 | 0.10 | 0.486756 / 0.697320 | +0.000484 [−0.001727, +0.002689] | 4/5 | +0.000677 | +0.00139 / +0.00145 | pass |
| Q5 | n ≥ 1 | 0.30 | 0.486779 / 0.694865 | +0.000508 [−0.001211, +0.002266] | 4/5 | +0.000149 | −0.00107 / −0.00101 | pass |

**Decision.** Q3, Q4 and Q5 pass. Q3 has the highest filtered Contrast and is also first in the tie order.

**Nested cross-fit.** The rule picks Q3 on every set of four folds. Held-out gains: +0.000148, +0.000084, +0.000867, +0.002283, +0.001188; mean +0.000914.

**C6 weight.** 0.20 is still the best weight in Contrast with either bank.

**K1′ without C6.** The new bank gives +0.000463 [−0.001712, +0.002643], 4/5 folds.

The new bank holds 2.4 times the pairs and 1.9 times the votes: 39,027 pairs and 152,445 votes on the train split, against 16,019 and 82,072. The gain is a small fraction of what the same votes gave in the heads (+0.0084 in EXP-046).

**Languages.** Among languages with at least 150 pairs, deviation correlation changes most for Burmese (+0.020, 163 pairs) and Indonesian (+0.019, 246 pairs). The largest fall is Igbo, −0.003. Full table: `runs/exp047/run/p2/language_deltas.csv`.

## Development (report only)

Train-only versions, scored after the decision was computed.

| Row | Full Contrast / LL | Evaluation-like Contrast / LL |
| --- | ---: | ---: |
| Q0 (EXP-046 ABC) | 0.493472 / 0.719421 | 0.480112 / 0.740308 |
| Q1 | 0.493813 / 0.719412 | 0.480211 / 0.740348 |
| Q2 | 0.491846 / 0.720082 | 0.478869 / 0.740965 |
| **Q3** | **0.484472 / 0.719146** | **0.474256 / 0.740088** |
| Q4 | 0.483610 / 0.719134 | 0.473151 / 0.740133 |
| Q5 | 0.484039 / 0.719787 | 0.474151 / 0.740714 |

Every row with the new bank loses about 0.008 to 0.010 on the full set. For Q3 the paired differences are −0.009000 [−0.018636, −0.000012] full and −0.005856 [−0.015349, +0.002564] Evaluation-like. After trimming the largest 5% of painting differences they are −0.003932 and +0.001153, so a few paintings carry much of the drop. Log Loss is slightly better. The audit rebuilt these predictions with separate code and got the same values, so the drop is not a wiring error. Its cause was not investigated.

Development has 82 scored paintings against 1,335 on P2. It is weaker evidence, but it points the other way.

Hosted check of the reference: the owner reported EXP-046 ABC train-only at **0.4935 (#1177189)**, matching local 0.493472. Validated Development ZIP of the train-only Q3, not uploaded: `runs/exp047/closure/submissions/exp047_Q3_trainonly_submission.zip`, SHA-256 `3f1655772da19d6f57f55ba337324769cc7ce380c79705c88bb6281ea946b5c7`.

**Owner decision (2026-12-25): keep the EXP-047 package for January**, after seeing both the P2 and the Development numbers.

## Leak test and replays

- **Leak test: PASS on all five folds.** Every annotation outside the training fold was replaced with a random emotion, and the query pairs got random vote counts. All six ABC heads (outer and inner fits), both banks and K1′ stayed identical.
- **Replays: exact.** Q0 equals the EXP-046 ABC rows on 13,600 P2 pairs and 849 Development pairs, and its K1′ equals the EXP-046 K1′.
- **Repeated inner fits.** EXP-046 had not stored inner predictions for pairs with 1–4 votes, so its inner fits were repeated. On the pairs with at least five votes they equal the stored ones, 0 rows differ.

## January package

`runs/exp047/handoff/exp047_january.b64`, `zip_sha256` `7ff74663d07a639ed46e374baf52e4482f4f6972f33831688e63b6cbe4fbe9ef`, 307 members. Against the EXP-046 package only `k1/trainval/banks.npz`, its manifest and the two package manifests change. Heads, C6, the R1 fallback and the runtime keep their bytes. The train+val bank has 41,094 pairs and 160,489 votes from 1,656 paintings.

| Check | Result |
| --- | --- |
| Two builds | identical |
| n ≥ 5 bank rebuilt from the same fits | equals the EXP-046 bank, train+val and train-only |
| Train-only Q3 through the packaged January code on Development (Linux) | K1′ and final system: 0 of 849 rows differ from the P2 pipeline |
| Same with shuffled rows and 120 decoys | 0 of 849 rows differ, both systems |
| Fallback ZIP | `61246ae3…`, the R1 ZIP |
| EXP-046 January notebook on 342 fake paintings, 1,062 pairs with decoys | COMPLETE; fallback ZIP equal to the EXP-046 package's |
| ST2 full grid | COMPLETE, 8,550 rows; ZIPs identical with and without it |

The GPU stages were stand-ins in the notebook run. The notebook file is unchanged, but it searches for `exp046_january.b64` by name, so the new file needs `PACKAGE_INPUT` as well as `PACKAGE_SHA256`.

As in EXP-046, the sealed C6 train-only bundle still holds two old EXP-037 submission ZIPs.

## Audit and tests

`scripts/audit_exp047.py`: 0 mismatches, largest metric difference 0.0. It recounted the votes, rebuilt the new bank and correction with plain loops (0 difference on P2 and Development) and recomputed metrics, bootstraps, rule, nested cross-fit and the package comparison. Receipt: `runs/exp047/closure/audit.json`.

Tests on 2026-12-25: 694 passed, 6 skipped, 0 failed across 52 files (Windows, CPU).

## Notes

- **Low-count pairs in the bank.** The heads learn a separate intercept for pairs with 1–4 votes and drop it at prediction. The bank uses the predictions as they are, so any offset of those pairs enters its residuals. This was fixed before scoring.
- **P2 reuse.** The same folds chose earlier components. The grid and rule were committed (`4019c56`) before scoring.

ST3 is frozen. No successor is designed.
