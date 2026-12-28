# EXP-049 final closure: about 30B models for V2 and C6

**Closed: NO_CHANGE (2026-12-29).** The best mixture found by the frozen search gains +0.001600 filtered Contrast over EXP-046 ABC on the data that chose it. When the choice is repeated without the fold being scored, the gain is **−0.000076 [−0.001992, +0.001842], 2/5 folds**. The rule needs a lower bound above 0 and at least 4/5 folds. The final ST3 system stays EXP-046 ABC, with `exp046_january.b64` (`c21ccbb5…`) on 10 January. No EXP-049 January package, refit or rehearsal was made.

- None of the five new models beats the part it would replace on its own.
- Qwen3-VL-32B in place of Qwen3-VL-4B in C6 changes nothing useful: 0.456844 against 0.457360 filtered.
- The nested interval still allows a gain of up to about +0.0018. It rules out the kind of jump the experiment was looking for, not a very small one.

[Config and frozen grid](../configs/exp049.json) · [Interim report](exp049_interim.md) · [Base: EXP-046](exp046_final.md) · [Receipts](exp049/)

## Standalone scores

P2: 13,600 pairs, 1,335 paintings, five grouped folds. "Filtered" leaves out English, Arabic and Chinese. Log Loss is in bits.

| Part | Filtered Contrast / LL | Full Contrast / LL |
| --- | ---: | ---: |
| **V part of ABC (V2-8B)** | **0.480951 / 0.705822** | **0.469391 / 0.697305** |
| V27, Qwen3.8-27B | 0.474861 / 0.717549 | 0.463907 / 0.708408 |
| V32, Qwen3-VL-32B | 0.474795 / 0.726184 | 0.464005 / 0.716489 |
| VW, WeMM-Embedding-9B | 0.468746 / 0.710422 | 0.456832 / 0.702344 |
| VG, Gemma 4 31B | 0.415086 / 0.770360 | 0.408290 / 0.758594 |
| **C6-4B (in ABC)** | **0.457360 / 0.712726** | **0.446349 / 0.703928** |
| C6-4B, mean of three seeds | 0.459549 / 0.707430 | 0.448699 / 0.699050 |
| C6-8B | 0.454028 / 0.713941 | 0.443972 / 0.704641 |
| C32, C6 on Qwen3-VL-32B | 0.456844 / 0.715936 | 0.446782 / 0.706475 |
| *Complete ABC system* | 0.486271 / 0.695933 | 0.474888 / 0.687848 |

The new models also make much the same errors as the old ones. After removing each painting's mean, the residual correlation with ABC's V part is 0.970 for V27 and V32, 0.974 for VW and 0.936 for VG; C32 against C6-4B is 0.988. The gold votes are noisy and shared by all models, which also raises these numbers. Heads and chosen views per model are in the [interim report](exp049_interim.md).

## Search

8,910 rows, each scored once, with every arm complete. ABC is one of the rows and is reproduced exactly.

| | Row | Filtered Δ against ABC [95% CI] | Folds |
| --- | --- | ---: | :---: |
| In-sample | V32+V27, a 0.5, f 0.2, C6-4B three seeds, b 0, w 0.2 | +0.001600 [−0.000186, +0.003344] | 4/5 |
| **Nested** | chosen again in each fold, below | **−0.000076 [−0.001992, +0.001842]** | **2/5** |

The candidate scores 0.487871 / 0.697188 filtered. Its full Contrast Δ is +0.001476 [−0.000151, +0.003108], and its Log Loss Δ is +0.001256 filtered and +0.001083 full. The highest row of the grid is 0.00006 better but also uses C32, so the tie rule takes the row with two new models. Even the in-sample interval includes zero. The nested full-scope Δ is +0.000077. Intervals come from 20,000 painting bootstraps.

| Held-out fold | Row chosen on the other four | Held-out Δ |
| :---: | --- | ---: |
| 1 | V32, a 0.25, f 0.2, w 0.2 | −0.000309 |
| 2 | V32+V27, a 0.5, f 0.2, w 0.1 | −0.002893 |
| 3 | V27, a 0.5, f 0.2, w 0.2 | −0.000288 |
| 4 | V27, a 0.25, f 0.2, w 0.3 | +0.003032 |
| 5 | V27, a 0.5, f 0.2, w 0.2 | +0.000117 |

All five picks use the three-seed C6-4B mean and none uses C32. The selected models and weights change from fold to fold.

**Where the in-sample gain comes from.** With Fixed Ridge at ABC's weight (f 0.5), the best eligible row gains only +0.000217. Reweighting ABC's old parts without any new model gives +0.000587. The larger numbers appear only when Fixed Ridge falls to 0.2, the lowest value in the grid, and part of the V weight goes to V27 or V32. The grid was frozen and is not extended.

## Best weights for each pair

Each cell is the best filtered Δ against ABC in units of 0.001, then the weights a/f/b/w. a is the share of the new V model, f the Fixed Ridge weight, b the share of C32 in the C part, w the C weight. † means that no row of the pair passes the full Contrast and Log Loss limits; the best failing row is shown. In the "none" column there is no C part. All of these are in-sample. [CSV with every metric](exp049/pairs.csv)

| V_new | C6_4B | C6_4B_3seed | C6_8B | C32 | C6_4B+C32 | C6_4B_3seed+C32 | C6_8B+C32 | none |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V32+V27 | +1.48<br>0.5/0.2/0/0.2 | +1.60<br>0.5/0.2/0/0.2 | +1.06<br>0.5/0.2/0/0.1 | +1.55<br>0.5/0.2/1/0.2 | +1.61<br>0.5/0.2/0.5/0.2 | +1.66<br>0.5/0.2/0.5/0.2 | +1.44<br>0.5/0.2/0.75/0.2 | +0.50†<br>0.5/0.2/0/0 |
| V27 | +1.34<br>0.25/0.2/0/0.2 | +1.44<br>0.25/0.2/0/0.2 | +0.69<br>0.25/0.2/0/0.2 | +1.33<br>0.25/0.2/1/0.2 | +1.44<br>0.25/0.2/0.5/0.2 | +1.47<br>0.25/0.2/0.25/0.2 | +1.25<br>0.25/0.2/0.75/0.2 | −0.38<br>0.25/0.2/0/0 |
| V32 | +1.25<br>0.25/0.2/0/0.2 | +1.34<br>0.25/0.2/0/0.2 | +0.56<br>0.25/0.2/0/0.2 | +1.20<br>0.25/0.2/1/0.2 | +1.33<br>0.25/0.2/0.5/0.2 | +1.37<br>0.25/0.2/0.25/0.2 | +1.12<br>0.25/0.2/0.75/0.2 | +0.31†<br>0.5/0.2/0/0 |
| V27+VW | +1.08<br>0.25/0.2/0/0.2 | +1.15<br>0.25/0.2/0/0.2 | +0.41<br>0.25/0.2/0/0.2 | +1.03<br>0.25/0.2/1/0.2 | +1.16<br>0.25/0.2/0.5/0.2 | +1.18<br>0.25/0.2/0.25/0.2 | +0.95<br>0.25/0.2/0.75/0.2 | −0.58†<br>0.25/0.2/0/0 |
| V32+VW | +1.06<br>0.25/0.2/0/0.2 | +1.12<br>0.25/0.2/0/0.2 | +0.37<br>0.25/0.2/0/0.2 | +0.98<br>0.25/0.2/1/0.2 | +1.12<br>0.25/0.2/0.5/0.2 | +1.15<br>0.25/0.2/0.25/0.2 | +0.91<br>0.25/0.2/0.75/0.2 | −0.35†<br>0.5/0.2/0/0 |
| V32+V27+VG+VW | +0.86<br>0.25/0.2/0/0.2 | +0.94<br>0.25/0.2/0/0.2 | +0.18<br>0.25/0.2/0/0.2 | +0.80<br>0.25/0.2/1/0.2 | +0.93<br>0.25/0.2/0.5/0.2 | +0.97<br>0.25/0.2/0.25/0.2 | +0.73<br>0.25/0.2/0.75/0.2 | −0.41†<br>0.5/0.2/0/0 |
| VW | +0.53<br>0.25/0.35/0/0.2 | +0.58<br>0.25/0.35/0/0.2 | −0.17†<br>0.25/0.35/0/0.2 | +0.48<br>0.25/0.35/1/0.2 | +0.60<br>0.25/0.35/0.5/0.2 | +0.65<br>0.25/0.2/0.25/0.3 | +0.39<br>0.25/0.35/0.75/0.2 | −1.16†<br>0.25/0.35/0/0 |
| none | +0.53<br>0/0.35/0/0.2 | +0.59<br>0/0.35/0/0.2 | −0.19†<br>0/0.35/0/0.2 | +0.47<br>0/0.35/1/0.2 | +0.60<br>0/0.35/0.5/0.2 | +0.62<br>0/0.35/0.25/0.2 | +0.38<br>0/0.35/0.75/0.2 | −1.27†<br>0/0.35/0/0 |
| V27+VG | +0.50<br>0.25/0.2/0/0.2 | +0.59<br>0.25/0.2/0/0.2 | −0.23<br>0.25/0.2/0/0.1 | +0.46<br>0.25/0.2/1/0.2 | +0.58<br>0.25/0.2/0.5/0.2 | +0.62<br>0.25/0.2/0.25/0.2 | +0.38<br>0.25/0.2/0.75/0.2 | −0.84†<br>0.25/0.35/0/0 |
| V32+VG | +0.30<br>0.25/0.2/0/0.2 | +0.38<br>0.25/0.2/0/0.2 | −0.36†<br>0.25/0.2/0/0.1 | +0.25<br>0.25/0.2/1/0.2 | +0.38<br>0.25/0.2/0.5/0.2 | +0.41<br>0.25/0.2/0.25/0.2 | +0.16<br>0.25/0.2/0.75/0.2 | −0.96†<br>0.25/0.35/0/0 |
| VG+VW | +0.13†<br>0.25/0.2/0/0.2 | +0.19†<br>0.25/0.2/0/0.2 | −0.56†<br>0.25/0.2/0/0.2 | +0.05<br>0.25/0.2/1/0.2 | +0.19<br>0.25/0.2/0.5/0.2 | +0.22<br>0.25/0.2/0.25/0.2 | −0.02†<br>0.25/0.2/0.75/0.2 | −1.26†<br>0.25/0.35/0/0 |
| VG | −1.01†<br>0.25/0.2/0/0.2 | −0.92†<br>0.25/0.2/0/0.2 | −1.55†<br>0.25/0.35/0/0.1 | −1.05†<br>0.25/0.2/1/0.2 | −0.93†<br>0.25/0.2/0.5/0.2 | −0.89†<br>0.25/0.2/0.25/0.2 | −1.14†<br>0.25/0.2/0.75/0.2 | −1.97†<br>0.25/0.35/0/0 |

## Top 20 rows, in-sample

Row 8 uses C32 alone as the C part.

| # | V_new | a | f | C_old | b | w | Δ filtered | Δ full | Δ LL filtered | Eligible |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | V32+V27 | 0.5 | 0.2 | C6_4B_3seed | 0.5 | 0.2 | +0.001658 | +0.001663 | +0.001454 | yes |
| 2 | V32+V27 | 0.5 | 0.2 | C6_4B_3seed | 0.25 | 0.2 | +0.001650 | +0.001588 | +0.001301 | yes |
| 3 | V32+V27 | 0.5 | 0.2 | C6_4B_3seed | 0.75 | 0.2 | +0.001622 | +0.001701 | +0.001716 | yes |
| 4 | V32+V27 | 0.5 | 0.2 | C6_4B | 0.5 | 0.2 | +0.001613 | +0.001608 | +0.001454 | yes |
| 5 | V32+V27 | 0.5 | 0.2 | C6_4B | 0.75 | 0.2 | +0.001605 | +0.001677 | +0.001705 | yes |
| 6 | V32+V27 | 0.5 | 0.2 | C6_4B_3seed | 0 | 0.2 | +0.001600 | +0.001476 | +0.001256 | yes |
| 7 | V32+V27 | 0.5 | 0.2 | C6_4B | 0.25 | 0.2 | +0.001572 | +0.001496 | +0.001333 | yes |
| 8 | V32+V27 | 0.5 | 0.2 | none | 1 | 0.2 | +0.001546 | +0.001702 | +0.002087 | yes |
| 9 | V32+V27 | 0.25 | 0.2 | C6_4B_3seed | 0.25 | 0.2 | +0.001534 | +0.001493 | −0.000198 | yes |
| 10 | V32+V27 | 0.25 | 0.2 | C6_4B_3seed | 0.5 | 0.2 | +0.001523 | +0.001554 | −0.000074 | yes |
| 11 | V32+V27 | 0.25 | 0.2 | C6_4B_3seed | 0 | 0.2 | +0.001500 | +0.001393 | −0.000209 | yes |
| 12 | V32+V27 | 0.25 | 0.2 | C6_4B | 0.5 | 0.2 | +0.001494 | +0.001500 | −0.000073 | yes |
| 13 | V32+V27 | 0.5 | 0.2 | C6_4B | 0 | 0.2 | +0.001481 | +0.001340 | +0.001343 | yes |
| 14 | V32+V27 | 0.25 | 0.2 | C6_4B | 0.25 | 0.2 | +0.001477 | +0.001403 | −0.000164 | yes |
| 15 | V27 | 0.25 | 0.2 | C6_4B_3seed | 0.25 | 0.2 | +0.001475 | +0.001420 | −0.000808 | yes |
| 16 | V32+V27 | 0.25 | 0.2 | C6_4B_3seed | 0.75 | 0.2 | +0.001471 | +0.001577 | +0.000161 | yes |
| 17 | V27 | 0.25 | 0.2 | C6_4B_3seed | 0.5 | 0.2 | +0.001468 | +0.001482 | −0.000694 | yes |
| 18 | V32+V27 | 0.25 | 0.2 | C6_4B | 0.75 | 0.2 | +0.001461 | +0.001553 | +0.000150 | yes |
| 19 | V32+V27 | 0.5 | 0.2 | C6_4B_3seed | 0.5 | 0.1 | +0.001450 | +0.001719 | +0.003068 | no |
| 20 | V32+V27 | 0.5 | 0.2 | C6_4B_3seed | 0.25 | 0.1 | +0.001445 | +0.001681 | +0.002988 | yes |

## Development (report only)

849 pairs. Computed after the decision and not used for it. The K1 rows replace the whole V part with the new model (a 1, f 0.5) and have no C part.

| System | Full Contrast / LL | Evaluation-like Contrast / LL |
| --- | ---: | ---: |
| ABC | 0.493472 / 0.719421 | 0.480112 / 0.740308 |
| P2 candidate | 0.497062 / 0.720172 | 0.482013 / 0.740279 |
| K1 with V27 | 0.496138 / 0.732491 | 0.474549 / 0.753957 |
| K1 with VW | 0.489288 / 0.721630 | 0.474564 / 0.743056 |
| K1 with V32 | 0.486294 / 0.727106 | 0.465444 / 0.748765 |
| K1 with VG | 0.479845 / 0.738232 | 0.457778 / 0.762538 |

The candidate is 0.0036 above ABC on Development. That set has 82 scored paintings and may not select, so this does not reopen the decision. C32 has P2 folds only; a Development model was not trained.

## GPU use

| Platform | Work | Result |
| --- | --- | --- |
| Colab | 428 requests, 27–29 December: G4 207, A100 205, L4 13, H100 3 | no accepted GPU, 0 compute units |
| Kaggle, two T4 | V_VW | first version failed; second finished, 20,342 s |
| Modal, A100 80 GB | V27, VG, V32 | finished; the first V27 run failed on Hugging Face's request limit |
| Modal, A100 80 GB | C32 smoke | first run failed on a wrapper bug; second passed, 531 s |
| Modal, A100 80 GB | C32 folds 1–5 | finished: 3,646 / 3,632 / 4,184 / 3,660 / 4,249 s; no rerun |

The five folds cost about 13.4 USD at the GPU price in the [log](exp049/modal.log). The actual charge on earlier runs was 1.35 to 1.5 times that figure, because CPU and memory are billed too. It is covered by the free monthly credit of one account. The owner approved Modal and the Kaggle job on 28–29 December, after Colab gave no GPU.

## Checks

- **ABC replay: exact.** 13,600 P2 rows (final and K1′) and 849 Development rows, 0 differing.
- **Leak test: PASS** for all four frozen models: scrambling the annotations outside the training folds changes no view and no head prediction.
- **C32 folds:** 0 held-out paintings in the training list, caption targets, sampler and statistics in all five folds; every fold passed its seal check.
- **Audit: PASS, 0 mismatches** (`scripts/audit_exp049.py`, [result](exp049/audit.json)). With separate scoring code it repeats the view choice, all 8,910 rows, the candidate, the nested choice, the bootstrap and Development. It rebuilds the correction with plain loops for eight variants (difference 0) and runs the official scorer on the key rows. It takes the stored head and C32 predictions as given; it does not refit the heads.
- **Tests on 2026-12-29:** 811 passed, 6 skipped, 0 failed (Windows, CPU).

Validated train-only Development ZIPs for the candidate and the four K1 rows are in `runs/exp049/closure/submissions/`, SHA-256 in [audit.json](exp049/audit.json). None was uploaded. C32 has no ZIP because it has no Development model.

## To disclose

- A run with synthetic features was made on 27 December, after the grid was committed. Its rows without any new model are real scores, so a few reweightings of the old parts were seen before the search. Neither the grid nor the rule changed afterwards.
- The four V models were scored alone before C32 was complete. This is the interim report the plan asked for. It changed nothing in the search.
- WeMM-9B ran on two T4 instead of a big GPU, with the owner's approval.

## Next

EXP-049 is closed and has no successor. The remaining ST3 step is the 10 January run with the EXP-046 package ([note](../docs/exp046_january.md)).
