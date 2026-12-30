# EXP-052 final report: more use of the external paintings in ST3

**Closed: NO_CHANGE (2026-12-31).** No row passes the rule, so EXP-051 NE stays the ST3 primary for 10 January and EXP-046 ABC the fallback. The best row, FRT, gains +0.002753 filtered Contrast over NE with interval [−0.000434, +0.005881] and 3/5 folds. The rule needs a lower bound above 0 and 4/5 folds.

FRT also improves full-scope Contrast (+0.003236 [+0.000222, +0.006207], 5/5), Log Loss and Development. That makes it a watch item, not a result: the rule was fixed before scoring, and the filtered interval includes zero.

[Config and frozen rule](../configs/exp052.json) · [Base: EXP-051](exp051_final.md) · [Receipts](exp052/)

## What was tested

| Arm | Change to NE |
| --- | --- |
| F | The three encoder heads of Fixed Ridge also read φ, the 24 external emotion logits. Scale per encoder from {0, 0.5, 1, 2} by inner CV |
| R | Every head that reads φ also reads ψ: ψ-mlp (96 components of the hidden layers of three small networks trained on the external emotion votes), ψ-text (96 caption components predicted from V2) or both. Scale 0, 0.5 or 1 by inner CV |
| T | The V2 heads read the average of seven looks (EXP-050) instead of one |

Without F, only the V2 heads read φ, so R alone adds ψ there only. The neighbour correction, C6-4B, the n ≥ 5 bank and all weights are those of NE.

## External features, held-out paintings

13,903 of 69,514 external paintings were held out. Loss in nats per vote, lower is better. The two bottom rows are linear emotion heads on the 96 numbers.

| Model | English | Arabic | Chinese |
| --- | ---: | ---: | ---: |
| φ, linear (EXP-051) | 1.6047 | 1.5522 | 1.3158 |
| Networks behind ψ-mlp, mean of 3 seeds | 1.6006 | 1.5477 | 1.3119 |
| ψ-mlp | 1.6055 | 1.5531 | 1.3162 |
| ψ-text | 1.6053 | 1.5515 | 1.3117 |

The networks beat the linear model by about 0.004 nats, so V2 predicts emotion almost linearly. The ψ-text model explains 53.6% (English), 66.4% (Arabic) and 67.9% (Chinese) of the variance of the 32 caption components per language. Its penalties are 1e-5, 3e-6 and 3e-6, all inside the grid.

## P2 result

13,600 pairs, 1,335 paintings, five grouped folds. "Filtered" leaves out English, Arabic and Chinese. Log Loss is in bits. Intervals come from 20,000 painting bootstraps.

| Row | Filtered Contrast / LL | Filtered Δ [95% CI] | Folds | Full Δ [95% CI] | LL Δ filtered / full | Pass |
| --- | ---: | ---: | :---: | ---: | ---: | :---: |
| NE | 0.489679 / 0.693494 | | | | | |
| F | 0.490366 / 0.692434 | +0.000687 [−0.001411, +0.002722] | 3/5 | +0.000708 [−0.001192, +0.002602] | −0.001060 / −0.001073 | no |
| T | 0.489765 / 0.691992 | +0.000086 [−0.001316, +0.001494] | 3/5 | −0.000001 [−0.001289, +0.001281] | −0.001502 / −0.001413 | no |
| R | 0.490495 / 0.692367 | +0.000816 [−0.000012, +0.001632] | 4/5 | +0.001053 [+0.000283, +0.001823] | −0.001127 / −0.001123 | no |
| FT | 0.490993 / 0.689981 | +0.001314 [−0.000940, +0.003520] | 4/5 | +0.001241 [−0.000802, +0.003238] | −0.003513 / −0.003384 | no |
| FR | 0.491721 / 0.690751 | +0.002043 [−0.001143, +0.005210] | 5/5 | +0.002513 [−0.000493, +0.005497] | −0.002744 / −0.002859 | no |
| RT | 0.490625 / 0.691074 | +0.000946 [−0.000373, +0.002262] | 3/5 | +0.001233 [−0.000005, +0.002465] | −0.002420 / −0.002330 | no |
| FRT | 0.492432 / 0.688621 | +0.002753 [−0.000434, +0.005881] | 3/5 | +0.003236 [+0.000222, +0.006207] | −0.004874 / −0.004863 | no |

Every row fails the lower bound. F, T, R and RT also miss the minimum gain of +0.0010; F, T, RT and FRT win only 3/5 folds; T loses 0.000001 on the full scope.

| Filtered Δ by fold | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| F | +0.000421 | +0.001177 | −0.000356 | −0.000880 | +0.003144 |
| T | +0.000909 | +0.002062 | −0.001512 | +0.003139 | −0.004321 |
| R | +0.001890 | +0.000167 | +0.000617 | +0.001680 | −0.000289 |
| FT | +0.001730 | +0.003247 | −0.002108 | +0.002416 | +0.001267 |
| FR | +0.002423 | +0.000624 | +0.000931 | +0.005372 | +0.000846 |
| RT | +0.000909 | +0.002354 | −0.000753 | +0.004407 | −0.002307 |
| FRT | +0.003406 | +0.002911 | −0.000574 | +0.008038 | −0.000099 |

**Nested result** (the rule repeated on four folds, scored on the fifth): NE in folds 1–4, R in fold 5, where it lost 0.000289. Mean held-out gain −0.000058.

## Parts on their own (P2)

No neighbour correction and no C6. φ and ψ use the scales chosen by inner CV.

| Part | Filtered Contrast / LL | Full Contrast / LL |
| --- | ---: | ---: |
| Fixed Ridge | 0.471135 / 0.714896 | 0.460662 / 0.706280 |
| Fixed Ridge + φ | 0.480230 / 0.699855 | 0.469297 / 0.691821 |
| Fixed Ridge + φ + ψ | 0.485088 / 0.697138 | 0.474799 / 0.688768 |
| V part of NE (V2 + φ) | 0.483734 / 0.702262 | 0.472305 / 0.694050 |
| V part + ψ | 0.484278 / 0.700692 | 0.473199 / 0.692525 |
| V part, seven looks | 0.485084 / 0.695380 | 0.473940 / 0.687579 |
| V part, seven looks + ψ | 0.485680 / 0.694540 | 0.475031 / 0.686725 |

Fixed Ridge alone gains 0.0140 from φ and ψ, but the whole system gains much less, probably because the V part already carries the same external signal.

## Inner choices

| Block | 1 | 2 | 3 | 4 | 5 | Development fit |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| φ, V2, one look | 0.5 | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 |
| φ, V2, seven looks | 0.5 | 0.5 | 0.5 | 0.5 | 0.0 | 0.5 |
| φ, CLIP | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| φ, SigLIP2 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| φ, CLIP-L | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| ψ, V2, one look | both 0.5 | text 0.5 | both 0.5 | text 0.5 | both 0.5 | text 0.5 |
| ψ, V2, seven looks | 0 | text 0.5 | both 0.5 | both 0.5 | both 0.5 | both 0.5 |
| ψ, CLIP | both 1 | both 1 | both 0.5 | both 1 | both 1 | both 1 |
| ψ, SigLIP2 | both 0.5 | both 0.5 | both 0.5 | both 1 | both 1 | both 0.5 |
| ψ, CLIP-L | both 1 | both 0.5 | both 0.5 | both 1 | both 1 | both 0.5 |

## Development (report only)

849 pairs, heads fitted on train only. Not used for the decision. No row fell 0.02 below NE, the limit for a bug search.

| Row | Full Contrast / LL | Evaluation-like Contrast / LL |
| --- | ---: | ---: |
| NE | 0.498719 / 0.716507 | 0.485821 / 0.737182 |
| F | 0.501673 / 0.713280 | 0.488867 / 0.732983 |
| T | 0.499270 / 0.717297 | 0.485694 / 0.737755 |
| R | 0.499888 / 0.716036 | 0.487106 / 0.736495 |
| FT | 0.501949 / 0.713842 | 0.488402 / 0.733344 |
| FR | 0.508725 / 0.710633 | 0.498493 / 0.729823 |
| RT | 0.502012 / 0.715328 | 0.489178 / 0.735630 |
| FRT | 0.510076 / 0.709850 | 0.499629 / 0.728882 |

## ST2 side report

Log loss in bits of plain kriging (S4N) with each row as its mean, primary scenario of ST2-002, lower is better. Not used for the decision. The NE value equals the stored S4N score.

| NE | F | T | R | FT | FR | RT | FRT |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.638463 | 0.638545 | 0.638287 | 0.638363 | 0.637882 | 0.639050 | 0.638292 | 0.638736 |

All rows are within 0.0006 bits of NE. FRT, the best ST3 row, is 0.0003 bits worse.

## Checks

- **NE replay: exact** on P2 (13,600 rows, final and K1) and Development (849 rows), before any new row was scored.
- **Leak test: 0.0** for all ten new head blocks, and identical inner choices, with scrambled annotations outside the training paintings.
- **External data:** captions and votes hold only the 69,514 kept paintings; no competition painting name is among them.
- **Audit: PASS, 0 mismatches** (`scripts/audit_exp052.py`, [external part](exp052/audit_external.json), [rows](exp052/audit_rows.json)). It recomputes ψ-mlp from the stored networks and refits ψ-text, then repeats the inner choices, the pair-by-pair correction, all rows, the rule, the nested check and Development. It takes the stored head predictions as given, and it reuses the metric and bootstrap code of earlier audits. It was written before any row was scored.
- **Tests on 2026-12-31:** 950 passed, 6 skipped, 0 failed (Windows, CPU, two halves).

The seven Development archives are in `runs/exp052/closure/submissions/`, all named `NOT_FOR_SUBMISSION`. None was uploaded.

## To disclose

- **Learning-rate look before the freeze.** The network settings came from one seed on external held-out paintings. No competition label was read.
- **The external data still use the 0.90 limit of EXP-051,** so unknown evaluation paintings may be in them. Every external model here is `NOT_FOR_SUBMISSION`.
- **P2 has been reused by many experiments.** Its results are exploratory.
- **Seven rows were compared,** and the intervals are not corrected for that.

## GPU use and cost

Two private Modal jobs on `canhan`: the caption export (CPU) and the embedding of 1,062,329 captions with multilingual-E5-base on one A10 (212 s). The balance fell by 0.06 USD, all free credit. The other two accounts were not needed. All heads ran on the local CPU.

## Next

No January package was built, as the rule asks. The owner runs `notebooks/ST3_January_EXP051_Kaggle.ipynb` on 10 January. No successor is designed.

Branch `codex/exp052-external-features`, [draft PR 64](https://github.com/bqa100507-spec/SemEval-2027-Task-12---ArtEmotion-28-Subtask-3---Image-Only-Cross-Cultural-Sentiment-Prediction/pull/64), not merged.
