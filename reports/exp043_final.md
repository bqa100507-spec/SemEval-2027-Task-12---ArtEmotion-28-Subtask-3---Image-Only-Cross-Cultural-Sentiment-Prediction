# EXP-043 final closure — the B2 wrapper on P2

**Closed: NO_CHANGE (2026-12-10).** W0 (the nested B2_K1 wrapper) stays. The best ZIP is byte-identical to the EXP-042 B2_K1 ZIP `e7a48d8f9fa0189dbd1714771fe9f7114985bb5cfcb5c39cb125161b02736d6e`. K1r failed, so the V2 head keeps its current regularization. The C6 scaling gate said NO_GO, but that gate was built on the wrong question (see [Decision-rule flaw](#decision-rule-flaw)).

**Main findings (P2, filtered = Evaluation-like scope):**
- The wrapper adds about 0 Contrast over the bare K1 core: W0 − W1 = +0.0002, not significant. Its benefit is Log Loss: −0.0063 bits.
- C6 earns weight and CS-CVA-3 does not. Adding 0.20 C6 to K gives +0.0019 [+0.0003, +0.0035], with a CI above 0. Adding 0.20 CS-CVA-3 gives +0.0004, not significant.
- These are post-hoc observations. The selection is not changed. [Runbook](../docs/exp043_kaggle.md) · [Config](../configs/exp043.json)

## How these numbers were checked

`scripts/audit_exp043.py` recomputed everything below on CPU from:
- the sealed fold jobs' held-out predictions;
- the sealed EXP-042 K1 P2 OOF;
- the P2 gold and the Development gold.

It did not reuse the run's metric JSON. Receipt: `runs/exp043/closure/audit.json`.

**Result: no mismatches.** The largest difference across every compared metric is 1.1e-15 (tolerance 1e-9). The audit covered the following.
- **Inputs:** the four delivered files match their SHA-256. Both export manifests (125 results and 104 progress members) are complete and hash-exact.
- **Seals:** every seal matches the run identity (overlay `33399769…`, base `026720f4…`, source `afa48bc`, Python 3.12.10, Tesla T4, transformers 4.57.6). That is 25 seals in the results, including 20 fold jobs, plus 24 in the progress archive.
- **Environment:** the run's config equals the committed `configs/exp043.json`. All 15 Validate checks PASS. The 20 worker pins equal the committed pins and this checkout.
- **OOF jobs:** all 20 are done, none failed, skipped or remaining. Every leakage counter is 0 (held-out paintings in the training list, caption targets, sampler and normalization statistics). Each job's held-out keys are exactly its fold.
- **Rebuilds and metrics:**
  - CS-CVA-3 (the round6 mean of the three seeds) and C6 rebuild `p2/*_oof.csv` exactly.
  - K1 equals the sealed EXP-042 K1.
  - Every row W0–W6, recomposed in numpy, equals `p2/rows.csv`.
  - Recomputed: pooled and per-fold Contrast and Log Loss in both scopes, every comparison with W0 (bootstrap seed 204301, 20,000 draws, 5% trim, fold wins), the decision rule (own implementation), K1r's gate, the nested cross-fit, the C6 gate, the standalone metrics and the centred residual correlations.
- **Development:** every row's Development predictions rebuilt from the sealed components equal the archived row ZIPs. The Development scores match. W0's member equals the B2_K1 member.
- **Selection:** `development_used_for_selection` is false, and the best ZIP is `e7a48d8f…` in the closure, in the results and in the overlay.

**Not delivered:** `exp043_smoke.json`. The smoke receipt quoted below is the one printed in the smoke notebook log (`notebookdafcca630d (20).log`).

## Question and design

EXP-042 accepted K1 inside the deployed wrapper B2 = round6(0.80 × round6(0.75 K + 0.25 CS-CVA-3) + 0.20 C6). The wrapper had never been measured on P2, because CS-CVA-3 and C6 had no P2 out-of-fold predictions. EXP-043 trained them out-of-fold on the five P2 folds and tested seven weightings.

How the components were trained:
- The exact EXP-036/037 worker code was used, hash-pinned.
- CS-CVA-3: three seeds, epoch 5 of 6.
- C6-4B: A4 → B6 → C6.
- No epoch selection. Fold-only caption targets.

The run also tested **K1r**, which chooses the V2 head's strength by inner 4-fold CV from {¼, ½, 1, 2, 4}.

The rule, frozen before the run:
1. Take the highest filtered row.
2. It replaces W0 only if all of these hold: filtered Δ > 0, ≥ 3/5 fold wins, full Δ ≥ 0, and Log Loss Δ ≤ +0.001 in both scopes.
3. If it is within 0.0005 of W0, keep W0.

## Run

| Item | Value |
| --- | --- |
| Session | one `SESSION="ALL"` Run All, COMPLETE, 26,698.9 s (smoke forecast 34,995.8 s, `recommended: ALL`) |
| C6-4B fold jobs | 7,116–7,366 s each (two T4s in parallel) |
| CS-CVA jobs | 666–700 s each |
| Caption reproduction | bitwise; mask equal, 16,001 target pairs |
| Smoke determinism | CS-CVA and C6 bitwise over two passes |
| C6-8B probe (one T4, 16 steps) | 1.58 paintings/s = 0.60 × the 4B rate; peak 6.73 GB allocated, 8.62 GB reserved; fits one T4 |
| Results / best / progress | `a75ea2c1…` / `e7a48d8f…` / `6a1d5ec1…`; `c6_scaling_gate.json` `e2ff3c19…` |

## P2 rows (1,252 filtered / 1,269 full scored paintings)

| Row | K / CS / C6 | Filtered Contrast | Filtered LL | Full Contrast | Full LL |
| --- | --- | ---: | ---: | ---: | ---: |
| W0 | .60/.20/.20 (nested) | 0.473893 | 0.698293 | 0.463203 | 0.689605 |
| W1 | 1/0/0 | 0.473737 | 0.704548 | 0.463909 | 0.695751 |
| **W2** | .80/0/.20 | **0.475617** | 0.700057 | 0.465103 | 0.691384 |
| W3 | .80/.20/0 | 0.474132 | 0.701108 | 0.463840 | 0.692310 |
| W4 | .80/.10/.10 | 0.475130 | 0.700281 | 0.464694 | 0.691558 |
| W5 | .70/.15/.15 | 0.474869 | 0.699011 | 0.464265 | 0.690310 |
| W6 | .50/.25/.25 | 0.472141 | 0.698126 | 0.461435 | 0.689439 |

**Rows against W0, filtered.** These comparisons are the run's own. The CI is a painting-paired bootstrap (seed 204301, 20,000 draws).

| Row − W0 | Δ | 95% CI | Fold wins | Full Δ | LL Δ (filtered / full) | Checks failed |
| --- | ---: | --- | ---: | ---: | --- | --- |
| W1 | −0.000156 | [−0.003628, +0.003348] | 3/5 | +0.000706 | +0.006256 / +0.006146 | gain, LL |
| W2 | +0.001724 | [−0.000385, +0.003848] | 4/5 | +0.001900 | +0.001764 / +0.001779 | LL (both scopes) |
| W3 | +0.000240 | [−0.001466, +0.001911] | 3/5 | +0.000637 | +0.002815 / +0.002706 | LL |
| W4 | +0.001237 | [−0.000564, +0.003027] | 4/5 | +0.001491 | +0.001988 / +0.001953 | LL |
| W5 | +0.000977 | [+0.000065, +0.001884] | 4/5 | +0.001062 | +0.000718 / +0.000706 | none |
| W6 | −0.001752 | [−0.002684, −0.000801] | 0/5 | −0.001768 | −0.000167 / −0.000166 | gain, wins, full |

**Decision: NO_CHANGE.**
- The rule tests the argmax row, W2. W2 fails only the Log Loss cap (+0.0018 bits against +0.001), so W0 stays.
- Nested cross-fit (rule chosen on four folds, scored on the fifth): it picks W0 in every fold, so the mean held-out Δ is 0.

**Post-hoc comparisons against W1, the bare core.** These are report only and computed by the audit with the run's bootstrap rule. They change nothing.

| Comparison | Δ filtered | 95% CI | Fold wins | LL Δ filtered |
| --- | ---: | --- | ---: | ---: |
| W2 − W1 (+0.20 C6) | +0.001880 | [+0.000286, +0.003502] | 4/5 | −0.004491 |
| W3 − W1 (+0.20 CS-CVA-3) | +0.000395 | [−0.001674, +0.002451] | 4/5 | −0.003440 |
| W4 − W1 | +0.001393 | [−0.000330, +0.003113] | 4/5 | −0.004267 |
| W5 − W1 | +0.001132 | [−0.001476, +0.003722] | 4/5 | −0.005538 |
| W0 − W1 (the current wrapper) | +0.000156 | [−0.003348, +0.003628] | 2/5 | −0.006256 |

**Components.**

| | K (K1) | CS-CVA-3 | C6 |
| --- | ---: | ---: | ---: |
| Standalone full Contrast / LL | 0.463909 / 0.695751 | 0.417975 / 0.706220 | 0.446349 / 0.703928 |
| Standalone filtered Contrast | 0.473737 | 0.426315 | 0.457360 |
| Centred residual r vs K (filtered / full) | — | 0.9547 / 0.9569 | 0.9721 / 0.9728 |

- C6 is the stronger component and adds Contrast over K.
- CS-CVA-3 adds Log Loss but not Contrast.
- With both present, CS-CVA-3 substitutes for part of C6. This is why removing C6 from W0 (leaving W3) costs nothing.

**K1r: failed.**
- The inner CV chose ×0.5 in folds 1, 2, 4 and 5, and ×1 in fold 3. The deployment factor would have been ×0.5.
- Outer result, K1r − K1 filtered: −0.000681 [−0.001884, +0.000502], 0/5 fold wins (fold 3 tied at 0). Full: −0.000920.
- Log Loss: −0.000649 filtered, −0.000513 full.
- Keep the current V2 regularization.

**C6 scaling gate: NO_GO, as specified.** Removing C6 from W0, with K absorbing its weight, changes filtered Contrast by −0.000240, with 2/5 fold wins. The rule needed ≥ 0.001 and ≥ 3/5.

## Development (report only; 82 full / 79 Evaluation-like scored paintings)

| Row | Full Contrast | Evaluation-like Contrast | Full LL |
| --- | ---: | ---: | ---: |
| W0 (= B2_K1, `e7a48d8f`) | 0.479926 | 0.462634 | 0.722053 |
| W1 | 0.481536 | 0.458806 | 0.726311 |
| W2 | 0.483853 | 0.464335 | 0.724814 |
| W3 | 0.480799 | 0.460152 | 0.721865 |
| W4 | 0.482658 | 0.462508 | 0.722921 |
| W5 | 0.481769 | 0.463068 | 0.722194 |
| W6 | 0.477130 | 0.461135 | 0.722477 |

- Development agrees in direction with P2: W2 is the highest.
- The run's paired interval for W2 − W0 on full Development is +0.0039 [−0.0043, +0.0137]. This interval was taken from the run and was not recomputed by the audit.
- Development was not used for selection.

## Decision-rule flaw

The analysis side owns this flaw. It is recorded here, and the selection is not changed.

The rule said: "take the highest filtered row; it replaces W0 only if it passes". That tests only the argmax.
- W2 was the argmax and failed only the Log Loss cap.
- W5 passed every check: +0.000977, CI above 0, 4/5 folds, full +0.001062, LL +0.000718 / +0.000706. It was never evaluated.

The same anchoring shaped the C6 gate. It asked "does removing C6 from W0 cost Contrast?" (no, because CS-CVA-3 covers it). It should have asked "does C6 add over the bare core?" (yes: W2 − W1 +0.0019, CI above 0).

For future rules:
- Evaluate the best row among the rows that pass every check.
- Gates measure a component's value against the bare core.

([workflow standard](../docs/experiment_workflow_standard.md))

## Organizer ruling (issue #2, 2026-12-07)

Pretrained VLMs, frozen or fine-tuned, are allowed when ST3 inference uses only the image and the target language. `UNCONFIRMED_QWEN_ST3` is therefore resolved: it is now `CONFIRMED_ELIGIBLE (organizer ruling 2026-12-07)`. Archived ZIPs and manifests keep their old label. Details: [competition rules](../docs/competition.md#organizer-ruling-on-llms-and-additional-data-issue-2-2026-12-07).

## Limitations

- The P2 differences between rows are small (≤ 0.002), and the CIs mostly span zero.
- The post-hoc comparisons are not pre-registered and are not corrected for multiplicity.
- The C6-8B numbers come from a 16-step probe on one T4, not from training.
- Development has only 82 scored paintings.

## Successor

Left open. EXP-044 is not designed.
