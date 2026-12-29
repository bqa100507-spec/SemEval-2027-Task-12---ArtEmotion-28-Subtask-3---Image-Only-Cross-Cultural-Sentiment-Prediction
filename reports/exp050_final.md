# EXP-050 final closure: three upgrades of the V2 branch

**Closed: NO_CHANGE (2026-12-29). ST3 is closed on EXP-046 ABC.** None of the seven rows passes the frozen rule. The best row, T3 (the V2 feature averaged over seven looks at the picture), gains +0.000996 [−0.000354, +0.002346] filtered Contrast and wins 3/5 folds. The rule needs a lower bound above 0 and at least 4/5 folds.

- **T1 and T2 change nothing.** In every fold the inner CV kept the current view, the current ridge strength and the current training objective, so rows T1, T2 and T12 equal ABC exactly.
- **T3 gives a small gain that is not stable.** It improves Log Loss by 0.0025 bits, but folds 3 and 5 lose Contrast.
- T13 has a lower bound just above 0 (+0.000043), and still wins only 3/5 folds.

The 10 January run uses `exp046_january.b64` (`c21ccbb5…`). No EXP-050 refit, package or rehearsal was made. The next work is ST2.

[Config and frozen rule](../configs/exp050.json) · [Base: EXP-046](exp046_final.md) · [Receipts](exp050/)

## What was tested

Everything outside the V part of ABC is unchanged: Fixed Ridge, C6-4B, the correction and all weights.

| Arm | Change | Choices, made by inner CV on the training paintings of each fold |
| --- | --- | --- |
| T1 | A second block of three heads, mixed 0.5/0.5 with the ABC block | Six views of V2-8B (50, 75 or 100% depth; last token or image mean) × ridge factor 0.25, 0.5, 1, 2 |
| T2 | A different objective for the linear head | Equal painting weights on or off × Pearson weight λ 0, 0.1, 0.3, 1 |
| T3 | The V2 feature is the mean of seven looks: original, left-right flip and five crops | None |

## P2 result

13,600 pairs, 1,335 paintings, five grouped folds. "Filtered" leaves out English, Arabic and Chinese. Log Loss is in bits. Intervals come from 20,000 painting bootstraps.

| Row | Filtered Contrast / LL | Filtered Δ [95% CI] | Folds | Full Δ [95% CI] | LL Δ filtered / full | Pass |
| --- | ---: | ---: | :---: | ---: | ---: | :---: |
| ABC | 0.486271 / 0.695933 | | | | | |
| T1, T2, T12 | 0.486271 / 0.695933 | 0 (equal to ABC) | 0/5 | 0 | 0 / 0 | no |
| T3, T23 | 0.487267 / 0.693417 | +0.000996 [−0.000354, +0.002346] | 3/5 | +0.001160 [−0.000084, +0.002405] | −0.002516 / −0.002339 | no |
| T13, T123 | 0.486992 / 0.694404 | +0.000720 [+0.000043, +0.001394] | 3/5 | +0.000790 [+0.000168, +0.001412] | −0.001529 / −0.001436 | no |

T2 always chose the current objective, so a row with T2 equals the same row without it. T1 always chose the current view, so T13 is the current V2 block and the seven-look block at half weight each.

| Filtered Δ by fold | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| T3, T23 | +0.001173 | +0.002752 | −0.000597 | +0.002799 | −0.001236 |
| T13, T123 | +0.000859 | +0.001539 | −0.000093 | +0.001692 | −0.000441 |

**Nested result:** with the whole rule repeated on four folds, no row passes in any of the five cases. ABC is kept 5/5 and the mean held-out Δ is 0.

## Inner choices

All five folds, and the fit on all training paintings used for Development, made the same choices: view 100% depth, last token, ridge factor 1; T2 option (weights off, λ 0) in every block. The tables show the mean inner filtered Contrast of the linear head over the five folds. [Per fold](exp050/fits.json)

| View | Factor 0.25 | 0.5 | 1 | 2 | Best against the current view, range over folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| **100%, last token (current)** | 0.458656 | 0.467730 | **0.471148** | 0.468516 | |
| 50%, image mean | **0.461492** | 0.450729 | 0.435281 | 0.416575 | −0.0124 to −0.0065 |
| 75%, image mean | **0.458668** | 0.446053 | 0.428788 | 0.408748 | −0.0141 to −0.0110 |
| 100%, image mean | 0.447323 | **0.454980** | 0.454761 | 0.446687 | −0.0190 to −0.0120 |
| 75%, last token | **0.453561** | 0.436940 | 0.416008 | 0.394129 | −0.0195 to −0.0151 |
| 50%, last token | **0.395622** | 0.379943 | 0.365565 | 0.354590 | −0.0775 to −0.0728 |

The 50% and 75% views do best at 0.25, the weakest ridge in the grid, so a weaker one might suit them better. The grid was frozen and is not extended.

| Pearson weight λ | Current V2, votes | Current V2, equal paintings | Seven looks, votes | Seven looks, equal paintings |
| --- | ---: | ---: | ---: | ---: |
| 0 | **0.471148** | 0.470735 | **0.473850** | 0.473412 |
| 0.1 | 0.390839 | 0.390363 | 0.393337 | 0.392992 |
| 0.3 | 0.334848 | 0.333573 | 0.336563 | 0.335504 |
| 1 | 0.314842 | 0.313919 | 0.315350 | 0.314623 |

The Pearson term overfits. In one inner fit of fold 1, λ 0.1 lowers its training loss from 0.425 to 0.088 while held-out Contrast falls by about 0.08. Some inner fits with λ above 0 stopped before full convergence, so those scores are approximate. All 72 fits at the chosen options converged.

## Standalone scores

P2, held-out folds.

| Part | Filtered Contrast / LL | Full Contrast / LL | Centred residual r with V_ABC |
| --- | ---: | ---: | ---: |
| **V part of ABC** | **0.480951 / 0.705822** | **0.469391 / 0.697305** | 1 |
| **V part with T3** | **0.483940 / 0.696791** | **0.473065 / 0.688939** | 0.9946 |
| V part with T1 and T3 | 0.483665 / 0.699428 | 0.472362 / 0.691281 | 0.9986 |
| Current V2, linear (also the T1 and T2 linear heads) | 0.478206 / 0.707834 | 0.467437 / 0.698923 | 0.9949 |
| Current V2, kernel | 0.459412 / 0.719082 | 0.446708 / 0.710988 | 0.9826 |
| Current V2, eight emotions | 0.478992 / 0.707092 | 0.468637 / 0.698187 | 0.9915 |
| Seven looks, linear | 0.481360 / 0.699131 | 0.471322 / 0.690834 | 0.9903 |
| Seven looks, kernel | 0.464343 / 0.707694 | 0.452381 / 0.700459 | 0.9754 |
| Seven looks, eight emotions | 0.481281 / 0.699761 | 0.471200 / 0.691367 | 0.9871 |

T3 raises the V part by 0.0030, and about a third of that is left in the complete system. The five new T1 views have no outer-fold score, because none was chosen; the inner table above is their only measurement.

## Development (report only)

849 pairs, train-only models. Computed after the decision and not used for it.

| Row | Full Contrast / LL | Evaluation-like Contrast / LL |
| --- | ---: | ---: |
| ABC, T1, T2, T12 | 0.493472 / 0.719421 | 0.480112 / 0.740308 |
| T3, T23 | 0.494316 / 0.720011 | 0.479732 / 0.740671 |
| T13, T123 | 0.494074 / 0.719438 | 0.480130 / 0.740189 |

## Checks

- **ABC replay: exact.** 13,600 P2 rows (final and K1) and 849 Development rows, 0 differing. The replay passed before any new row was scored.
- **Features:** the Kaggle copy of the current V2 feature equals the sealed one bitwise on all 1,656 pictures. One private run on two T4, version 1, COMPLETE after 71 minutes including the queue.
- **Leak test: 0.0** for the heads on the view and looks blocks and for the T2 head on all three blocks.
- **Audit: PASS, 0 mismatches** (`scripts/audit_exp050.py`, written before any score; [result](exp050/audit.json)). With separate scoring code it rebuilds the features from the Kaggle pieces and repeats the inner choices, all rows, the bootstrap, the rule, the nested result and Development. The correction is rebuilt with plain loops (difference 0). It takes the stored head predictions as given and does not refit the heads.
- **Tests on 2026-12-29:** 839 passed, 6 skipped, 0 failed (Windows, CPU).

The validated train-only Development ZIPs are in `runs/exp050/closure/submissions/`, SHA-256 in [audit.json](exp050/audit.json). The T1, T2 and T12 files are byte-identical to the EXP-046 ABC train-only ZIP (`0a6895f5…`). None was uploaded.

## To disclose

- **Overlap with EXP-043 K1r.** It had already chosen the ridge strength of the current V2-8B feature by inner CV and failed: −0.000681 [−0.001884, +0.000502], 0/5 folds. T1 was kept because its five other views were new.
- **Probe before the config.** On 29 December linear heads with several ridge strengths were compared by 4-fold CV inside the training paintings of P2 fold 1. The best factor for V2-8B was 1, the value T1 then chose everywhere.
- **T2 on the current feature was fitted while the Kaggle job ran.** Its inner scores were seen before the other arms existed. Nothing in the config changed, and the rule was applied once, with all seven rows.

## Next

EXP-050 is closed and has no successor. The only ST3 action left is the 10 January run with the EXP-046 package ([note](../docs/exp046_january.md)). The next work is ST2.

Branch `codex/exp050-v2-branch`, [draft PR 61](https://github.com/bqa100507-spec/SemEval-2027-Task-12---ArtEmotion-28-Subtask-3---Image-Only-Cross-Cultural-Sentiment-Prediction/pull/61), not merged.
