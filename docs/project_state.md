# SemEval-2027 ST3 project state

Updated 3 December 2026. **New candidate primary: EXP-042 `B2_K1_cscva3`** (`e7a48d8f…`) = round6(0.80 × round6(0.75 × K1 + 0.25 × CS-CVA-3) + 0.20 × C6), K1 = round6(0.5 Fixed Ridge + 0.5 V2) + neighborhood correction. Local Development 0.479926 / 0.722053, `UNCONFIRMED_QWEN_ST3`. **It has no hosted score yet; the owner uploads it, and it becomes the incumbent only after that score is recorded.** Until then **the active incumbent is EXP-038 `B2_C2_cscva3`** = round6(0.80 × round6(0.75 × C2 + 0.25 × CS-CVA-3) + 0.20 × C6), adopted by the owner on 2026-11-27, owner-reported hosted 0.4737 (#1071328), `UNCONFIRMED_QWEN_ST3`. **The VLM-free fallback remains the EXP-036 ensemble** (75% Corrected Ridge and 25% epoch-5 CS-CVA), then Corrected Ridge. E50+L remains the historical released fallback, with E50 and CLIP available explicitly. [Experiment registry](experiment_registry.md) · [Evaluation inference](exp036_evaluation.md) · [E50+L release](competition_release.md)

## Hosted Development

| System | Hosted Contrast | Submission | Repository status |
| --- | ---: | ---: | --- |
| EXP-042 `B2_K1_cscva3` | pending | — | Candidate primary (EXP-042 closed ACCEPTED 2026-12-03); local 0.479926 / 0.722053; best ZIP `e7a48d8f9fa0189dbd1714771fe9f7114985bb5cfcb5c39cb125161b02736d6e`; owner upload pending; Qwen (V2, C6) eligibility unresolved; no MetaCLIP 2 in its core |
| **EXP-038 `B2_C2_cscva3`** | **0.4737** | **#1071328** | Active incumbent (owner decision 2026-11-27); owner-reported 2026-11-27 18:09 UTC+7, matches local 0.473743 / 0.725075; Qwen (E3, C6) eligibility unresolved; MetaCLIP 2 CC-BY-NC-4.0 |
| EXP-037 original C6 blend | 0.4728 | #1068597 | Owner-reported 2026-11-26, matches local 0.472818; Qwen eligibility unresolved; incumbent decision is the owner's |
| EXP-036 ensemble | 0.4703 | #1065924 | VLM-free fallback, local Development replay 0.470339 / 0.729709 |
| Corrected Ridge | 0.4655 | #1063064 | Primary fallback, local Development replay 0.465462 / 0.740305 |
| E50+L | 0.4643 | #1046158 | Released production fallback |
| EL8 | 0.4537 | #1053827 | Archived, production NO-GO |

The hosted values and submission IDs come from owner reports. The EXP-036 closure independently rescored the archived 849 Development predictions against the official Development counts. Development selected both the CS-CVA checkpoint and the ensemble coefficient. Earlier Fixed Ridge and Corrected Ridge archive validation also verified their 849 keys and byte-identical saved replay.

| Local Development archive | SHA-256 |
| --- | --- |
| `runs/exp036/closure/exp036_ensemble_submission.zip` | `bd6752c9a8a60f7c3754053afe11eec0187172838e9c67d43880b9c41fb5b274` |
| `runs/exp036/closure/exp036_standalone_submission.zip` | `d4feaa9dc09422eb78bf530b3cf9d36a6c76bcc2fc8e5cc50f57be5acdb25df1` |
| `runs/codabench_dev_release/corrected_ridge/submission.zip` | `39db05b31bb37a82c327a55c0d981af73db957e7133377308200218dfc67f958` |
| `runs/codabench_dev_release/fixed_ridge/submission.zip` | `d77f1bf6881afef898a73ea2a6d41c218dfccbd735295d8017509e3e09069b24` |

Fixed Ridge's full-training heads are in `runs/competition_track1/january_bundle/`. Corrected Ridge uses those heads and the cross-fitted residual bank in `runs/codabench_dev_release/corrected_bundle/`. The [registry](experiment_registry.md#competition-candidates-and-controls) records source and result fingerprints. The official January evaluation inputs will require a fresh prediction run and pair-coverage validation. The published ST3 submission window is January 10–16, 2027 UTC. [Organizer schedule](https://github.com/artemotion-28/artemotion-28/blob/516d7641c3c1d099e63aa8d066971c6b07c89384/README.md#important-dates)

## Exploratory P2 reference scores

| Model | Full Contrast / Macro Log Loss | Test-like Contrast / Macro Log Loss |
| --- | ---: | ---: |
| E50+L | 0.447098 / 0.710554 | 0.455486 / 0.719860 |
| Fixed Ridge | 0.451702 / 0.709247 | 0.460043 / 0.718425 |
| Corrected Ridge | **0.454134 / 0.708500** | **0.463108 / 0.717479** |

P2 uses five grouped folds over 1,335 official training paintings and 13,600 pairs. Test-like P2 excludes English, Arabic and Chinese, then recomputes eligibility on 11,643 pairs. Both populations reuse research paintings, and their results are exploratory. The correction gained **+0.003065** test-like Contrast over Fixed Ridge, with a painting-paired 95% interval of **[+0.000530, +0.005567]** and four fold wins. The gain shrank to **+0.001799** after trimming the largest 5% of absolute painting differences. Log Loss is in bits.

## Evidence guiding the next comparison

- **Cultural interaction is useful.** Refitting matched heads with image–language interactions instead of additive effects gained **+0.109123 full / +0.116100 test-like** P2 Contrast. The earlier **+0.138631** full-P2 term-deletion result measured reliance of an already-fitted model. Sparse votes matter: 90.3% of P2 pairs have five votes, the estimated sampling share of observed cross-language variance is **58.2%** full / **56.7%** test-like under the stated binomial assumptions, and conditional split-panel Pearson is **0.232** full / **0.242** test-like. These are reliability diagnostics. [Diagnostics and validation audits](experiment_registry.md#diagnostics-and-strategy)
- **Qwen reached the adapters, with limited score gains.** EXP-027 verified a nonzero gradient from stabilized within-painting Pearson into Qwen2.5-VL LoRA. Both treatments trailed BCE. The later Qwen3-VL semantic run cached all 1,571 training images and gained **+0.002687** test-like Contrast in joint fusion, below its **+0.005** gate. Direct Qwen3-VL QLoRA improved on frozen Qwen, with **0.344625** versus Corrected Ridge's **0.441599** on test-like fold 3. [Qwen experiments and objective audit](experiment_registry.md#post-release-research)
- **Additional representations have yet to displace the incumbent.** DINOv2-L global features and language-conditioned patch attention failed their comparisons. EmotionCLIP's fixed blend gained **+0.000637** test-like, with an interval spanning zero and a negative result after removing the top painting wins. Cultural concepts improved their own matched-language control while their blend regressed by **0.006065**. EXP-033 spatial adaptation remains closed. [Competition comparisons](experiment_registry.md#competition-candidates-and-controls)

## Completed experiments

- **EXP-042 V2-centred blend — closed ACCEPTED, K1 (2026-12-03).** K1 = 0.5 FR + 0.5 V2 (sealed EXP-041 V2 features, no re-extraction) beat on-platform C2 on P2 filtered: 0.473737, +0.0051 [+0.0019, +0.0083], 5/5 folds, Log Loss −0.0023. K2 also passed, within 0.0005, so the simpler K1 was kept. The live V2 check on two T4s reproduced the sealed Development rows bitwise. Development (report only): B2_K1 0.479926 vs the incumbent 0.473743, paired +0.0062 [+0.0003, +0.0121]. Watch item: on Development the neighborhood correction lowers K1 again (K1_mix 0.4825 vs K1 0.4815). Results `97e1a093…`, best ZIP `e7a48d8f…`, audit 0 mismatches (`runs/exp042/closure/audit.json`). [Report](../reports/exp042_final.md)
- **EXP-041 multi-family VLM-embedding ensemble — closed NO_GO (2026-12-02); incumbent unchanged.** G1–G3 each won only 2 of 5 filtered folds against on-platform C2 (G3 +0.0021, interval spans zero), so none was accepted. **V2 (Qwen3-VL-Embedding-8B) is the best single arm the project has measured:** filtered 0.4697, +0.0092 [+0.0033, +0.0151] vs E3, 4/5 folds. The other families did not beat E3, and the equal-weight candidates diluted V2. A post-hoc, uncorrected 0.5 FR + 0.5 V2 mix (+0.0062 vs C2_mix, 5/5) motivated EXP-042 (closed ACCEPTED, above). **Reusable input:** the sealed V2 features (`features/V2/features.npz` in results `69b6083b…`; 1,656 × 4,096; npz `5dddf2df…`, seal `670b1f0a…`). [Report](../reports/exp041_final.md)

  Preparation record (2026-12-01): Four optional frozen arms (WeMM-4B, Qwen3-VL-Embedding-8B, jina-v4, gme-2B) on the C2 recipe, with the owner's score-first rule against on-platform C2. Implementation, tests and the overlay are ready (draft PR, not merged). Next: the Linux preflight (analysis side), then the owner's Kaggle `SMOKE_ONLY`, which is the first test of V1 and V3 in FP16 and of the 8B on two T4s. V3 is licensed for non-commercial research only. [Handoff](exp041_kaggle.md)

- **EXP-040 E3-LoRA — closed NO_GO (2026-12-01); incumbent unchanged.** The full Kaggle run completed (worker `8dcfabd`, results `d880ee50…`) and the CPU audit found no mismatches. Against on-platform C2, F1 gained +0.000546 [+0.000095, +0.001012] (1/5 folds, four exact ties) and F2 +0.001050 [−0.000049, +0.002156] (3/5); both FAIL. Inner Contrast fell after LoRA in 4/5 folds (selected epochs 0, 0, 2, 0, 0). Owner interpretation: the system is label-limited, not representation-limited (learning-curve slope +0.0333 per log N). The slope supports the first part; the second is a working hypothesis, and held-out fold 3 does not show a better global fit. Watch item, not acted on: D4 and F2 each gain about +0.001 from more VLM weight; they are not independent, both intervals include zero, and F2 gains only +0.0005 on the epoch-0 folds. No successor designed. [Report](../reports/exp040_final.md)

- **H1 Gate 0 (analysis) — STOP_H1 (2026-11-28); incumbent unchanged.** A painting's gold en/ar/zh cultural deviations carry no usable information about its deviations in the 22 scored languages. Added to C2 as an oracle they lower P2 test-like Contrast by 0.0143 [0.0076, 0.0211] (951 paintings), and the disjoint-reference correlation is −0.009 [−0.020, +0.004]. The deviations are partly learnable from pixels (Arabic r 0.28), with rising curves, but transfer is what H1 needs. H1 (ArtELingo en/ar/zh deviation pretraining) is not pursued; whether ArtELingo is allowed at all is still pending organizer issue #2. [Report](../reports/h1_gate0.md)

- **EXP-039 — closed NO_GO (2026-11-28); incumbent unchanged.** Against on-platform C2 (P2 filtered 0.468648): D2 (E6 instruction pool) −0.000528 [−0.001711, +0.000690], 2/5 folds; D3 (E7 1024²) −0.000694 [−0.001283, −0.000092], 0/5; D4 (VLM third) +0.001218 [−0.000528, +0.002973], 3/5, Log Loss −0.0035. All failed the +0.003 gate. E6 0.4607 ≈ E3 0.4604; E7 0.4582 with better Log Loss (0.7071). Frozen 2B instruction pooling and resolution look saturated for Contrast. E5/D1 (8B) is untested after two technical failures; the owner did not pursue it. Independent audit: no mismatches. [Closure](../reports/exp039_final.md)

- **EXP-038 — closed GO, selected C2; adopted as incumbent.** Kaggle run 4 (2026-11-27, worker `8b42a10`) completed. P2 test-like gate vs on-platform Corrected Ridge (0.463108): C2 **0.468648**, +0.005540 [+0.002561, +0.008476], 5/5 folds, PASS; C3 passed but lost the tie rule; C1 (VLM-free) +0.001696 failed. E3 (Qwen3-VL-Embedding-2B, neutral) alone matches Fixed Ridge (0.4604 vs 0.4600) with better Log Loss; E4's language instruction adds nothing (E4 − E3 −0.000027 [−0.000571, +0.000511]). Development (reporting only): `B2_C2_cscva3` 0.473743 / 0.725075 full, 0.456763 Evaluation-like; owner-reported hosted 0.4737 (#1071328). Independent CPU audit: no mismatches. No VLM-free improvement. [Closure](../reports/exp038_final.md) · [Evaluation inference](exp038_evaluation.md)

- **EXP-037 — complete and artifact-verified, experimental.** Original C6 blend: **0.472818 / 0.728088** full and **0.454041 / 0.750275** Evaluation-like. Separately selected post-hoc 65/15/20: **0.473143 / 0.729246** full and **0.453667 / 0.751549** Evaluation-like. Both are local Development results with unresolved Qwen eligibility. The incumbent stays EXP-036. [Closure](../reports/exp037_final.md) · [Deployment](exp037_evaluation.md)

- **EXP-036 — closed as the selected competition candidate.** Kaggle completed six epochs. Epoch-5 standalone scored **0.437632 / 0.742911**. The frozen 75/25 blend gained **+0.004876 Contrast** and reduced Macro Log Loss by **0.010597 bits** versus Corrected Ridge on Development. The deployment bundle is in `runs/exp036/deployment/`. Fresh CS-CVA GPU inference passed on two new synthetic artworks. Hidden Evaluation remains unmeasured. [Closure report](../reports/exp036_final.md) · [Smoke test](exp037_evaluation.md#closure-replay)

- **EXP-035 — Kaggle fold-3 pilot complete, scientific NO-GO for five-fold expansion.** Both four-epoch arms selected epoch 1. Test-like Contrast / Macro Log Loss was **0.441386 / 0.721157** for frozen Qwen residuals and **0.441396 / 0.721156** for merger LoRA, versus **0.441599 / 0.721110** for Corrected Ridge. Both corrections were small, and the paired Contrast intervals span zero. [Verified final report](../reports/exp035_cultural_residual.md#final-kaggle-outcome)

## Competition-first evaluation strategy

Default to a single resumable Kaggle run on the full authorized official training split. Use official Development for checkpoint selection and bounded model or blend selection. Prioritize Contrast, track Macro Log Loss, and preserve the risks of Development reuse in the record. Development gold remains scorer-only and hidden Evaluation annotations remain out of scope. Every completed fit produces its validated standalone ZIP and applicable ensemble ZIPs. Five-fold and nested CV are opt-in. The owner retains upload control. [Workflow and upload-safe packaging standard](experiment_workflow_standard.md)

## Active, blocked and proposed work

- **EXP-043 B2 wrapper on P2 — prepared, not run (2026-12-03).** Trains CS-CVA-3 (3 seeds, epoch 5) and C6-4B (A4/B6/C6) out-of-fold on the five P2 folds with the exact EXP-036/037 worker code, so the B2 wrapper weights can be tested on P2 for the first time: rows W0 (nested B2, reference) to W6 over K / CS-CVA-3 / C6, plus K1r (V2 head strength by inner 4-fold CV). A row replaces W0 only if filtered Δ > 0, ≥ 3/5 folds, full Δ ≥ 0 and LL Δ ≤ +0.001; otherwise the best ZIP stays byte-identical to `e7a48d8f…`. Also: deterministic ZIPs, a C6-8B smoke probe and `c6_scaling_gate.json`. Needs the owner's Kaggle `SMOKE_ONLY` run first. Worktree `runs/exp043/review/`, branch `codex/exp043-wrapper-p2`. [Handoff](exp043_kaggle.md)
- **EXP-038 shared-basis recommendation — SUPERSEDED** by the closed cultural-deviation ensemble. [Superseded recommendation](../reports/exp038_design_recommendation.md)

- **DINOv3 — access pending.** The official ViT-B/16 gate returned authenticated HTTP 403 for the pinned weights and config. Hugging Face approval is pending in the project record. A valid checkpoint preflight, feature extraction and outer evaluation are all unmeasured. Preserve the existing runner and its frozen scope. [Track 2 access receipt and runner](experiment_registry.md#competition-candidates-and-controls)
- **EXP-034 — paused, proposal only.** No implementation or run is recorded. The latest possible CPU-only direction is a whole-image color, tone and coarse-composition branch. It is an untested idea. More Qwen Pearson fine-tuning was declined in the latest audit. [Diagnostics and proposals](experiment_registry.md#diagnostics-and-strategy)

## Maintenance and history

Every completed competition experiment updates the [registry](experiment_registry.md) in its results commit or PR. Update this page in the same commit or PR whenever the best model, active work, blockers or strategic decision changes. Record the run population, outcome, source revision, artifact and evidence status. Distinguish verified local files, owner-reported hosted results and diagnostic scores. Keep evaluation annotations sealed and retain previous states in Git.

The [pre-sync local snapshot](project_state_history.md) preserves the earlier text verbatim, including superseded readiness instructions. The [reconciliation notes](experiment_registry.md#reconciliation-and-evidence-gaps) identify newer snapshots on other branches and the source records that remain incomplete.
