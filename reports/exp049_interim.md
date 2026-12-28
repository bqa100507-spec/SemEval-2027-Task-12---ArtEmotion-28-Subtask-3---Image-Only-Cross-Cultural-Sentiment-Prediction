# EXP-049 interim report: the four frozen models on P2

29 December 2026. Arm V is complete. Arm C (C6 on Qwen3-VL-32B) has three of its five P2 folds. **The final ST3 system is still EXP-046 ABC**; no grid row has been scored with these models and no decision has been taken.

**None of the four models beats the V part of ABC on its own.** Qwen3.8-27B and Qwen3-VL-32B come within 0.0062 filtered Contrast of it, WeMM-9B within 0.0122, and Gemma 4 31B trails by 0.0659. Whether a mixture helps is decided by the frozen grid and the nested check, after all five C32 folds are here.

[Config and frozen grid](../configs/exp049.json) · [Final system: EXP-046](exp046_final.md)

## Standalone scores

P2: 13,600 pairs, 1,335 paintings, five grouped folds. "Filtered" leaves out English, Arabic and Chinese. Every new model uses the ABC recipe (all pairs with at least one vote; linear, kernel and 8-emotion heads; equal mean). Log Loss is in bits.

| V part | Filtered Contrast / LL | Full Contrast / LL | Linear | Kernel | 8 emotions |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ABC (V2-8B)** | **0.480951 / 0.705822** | **0.469391 / 0.697305** | 0.478206 | 0.459412 | 0.478992 |
| V27, Qwen3.8-27B | 0.474861 / 0.717549 | 0.463907 / 0.708408 | 0.473360 | 0.457548 | 0.470802 |
| V32, Qwen3-VL-32B | 0.474795 / 0.726184 | 0.464005 / 0.716489 | 0.462120 | 0.475336 | 0.457244 |
| VW, WeMM-Embedding-9B | 0.468746 / 0.710422 | 0.456832 / 0.702344 | 0.467522 | 0.443054 | 0.468200 |
| VG, Gemma 4 31B | 0.415086 / 0.770360 | 0.408290 / 0.758594 | 0.389039 | 0.444737 | 0.385258 |

The last three columns are filtered Contrast of the single heads. The complete ABC system, with Fixed Ridge, the correction and C6, scores 0.486271.

## Chosen views

The view is chosen by a 4-fold inner CV inside each outer fold's training paintings.

| Model | Folds 1–5 | Train-only | Inner filtered Contrast, train-only (best / second) |
| --- | --- | --- | ---: |
| V32 | 50% depth, image mean, in all five | same | 0.4607 / 0.4484 (100%, image mean) |
| V27 | 100% depth, image mean, in all five | same | 0.4724 / 0.4472 (100%, last token) |
| VG | 75% depth, image mean; fold 4: 100%, last token | 75%, image mean | 0.3916 / 0.3862 (100%, last token) |
| VW | official embedding, no choice | same | 0.4676 |

## Do the errors differ from V2-8B?

Correlation of the filtered P2 residuals with the V part of ABC. The centred value removes each painting's mean, which is what Contrast measures.

| Model | Residual r | Centred residual r |
| --- | ---: | ---: |
| VG | 0.831 | 0.936 |
| V27 | 0.901 | 0.970 |
| V32 | 0.902 | 0.970 |
| VW | 0.924 | 0.974 |

For comparison, C6-4B against C6-8B is 0.990. Gemma's errors differ the most, and it is also by far the weakest model. The gold votes are noisy and shared by every model, so these correlations are high for that reason too.

## Checks

- ABC heads, ABC scores and the scores of V32, V27 and VG are identical to the earlier run without VW.
- Leak test: rerunning with scrambled annotations outside the training folds changes no view and no head prediction (difference 0) for all four models.
- Feature replay: the first 32 images read again in reverse order change no head prediction (difference 0).
- The independent audit script (`scripts/audit_exp049.py`) was tried on a run with synthetic features: every one of its 2,574 grid scores, the choices, the bootstrap and the correction agree. It has not run on the real search yet.
- That synthetic run was made on 27 December, after the grid was committed. Its rows without any new model are real scores, so a few reweightings of the old parts were visible before this report. The grid and the rule have not changed since.

## GPU use

| Platform | Work | Result |
| --- | --- | --- |
| Colab | 366 requests by 03:49 on 29 December: G4 176, A100 174, L4 13, H100 3 | no accepted GPU, 0 compute units |
| Kaggle, two T4 (owner approval 28 Dec) | V_VW | first version failed; second one finished, 20,342 s |
| Modal, A100 80 GB (owner approvals 28–29 Dec) | V27, VG, V32 | finished; first V27 run failed on Hugging Face's request limit |
| Modal, A100 80 GB | C32 smoke | first run failed on a bug in the wrapper; second passed, 531 s |
| Modal, A100 80 GB | C32 folds 1–3 | finished, 3,646 / 3,632 / 4,184 s |
| Modal, A100 80 GB | C32 folds 4–5 | fold 4 running, fold 5 queued |

All three finished folds passed their seal checks. They are not scored: the plan does not score a partial OOF.

## Next

1. C32 folds 4 and 5.
2. The frozen grid once, then the candidate, the nested check and the audit.
3. January work only if the nested check accepts a row. Otherwise EXP-049 closes NO_CHANGE.
