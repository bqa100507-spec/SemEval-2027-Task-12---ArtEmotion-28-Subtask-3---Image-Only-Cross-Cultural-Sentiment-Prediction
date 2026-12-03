# EXP-042 final closure — V2-centred blend

**Closed: ACCEPTED, K1 (2026-12-03).** K1 = round6(0.5 × Fixed Ridge + 0.5 × V2), followed by the unchanged neighborhood correction, passed every pre-registered check against on-platform C2, including the bootstrap guard. The best ZIP is `B2_K1_cscva3` = round6(0.80 × round6(0.75 × K1 + 0.25 × CS-CVA-3) + 0.20 × C6), SHA-256 `e7a48d8f9fa0189dbd1714771fe9f7114985bb5cfcb5c39cb125161b02736d6e`, labelled `UNCONFIRMED_QWEN_ST3`.

**Status: candidate primary, not yet the incumbent.** It has no hosted score. The owner uploads it to Codabench; it becomes the incumbent only after that score is recorded. [Runbook](../docs/exp042_kaggle.md) · [Deployment](../docs/exp042_evaluation.md) · [Config](../configs/exp042.json)

## How these numbers were checked

`scripts/audit_exp042.py` recomputed every P2 and Development number below on CPU. It used the archived `p2/oof.csv`, `p2/components.csv`, the archived ZIPs, the P2 gold and the Development gold. It did not reuse the run's metric JSON.
- **No mismatches.** The largest difference across every compared metric is 5.4e-16 (tolerance 1e-9). This covers:
  - per-fold metrics in both scopes;
  - the 20,000-draw bootstrap (seed 204201) and the 5% trim;
  - M0 and the per-language deltas (own implementation);
  - the Development scores and paired intervals;
  - the Evaluation-day embedding differences.
- **Recomposition:** all 6 B1/B2 compositions were rebuilt from their components and match the archived predictions byte for byte. B2(C2) is byte-identical to the incumbent's predictions.
- **Rebuilt mixes:** round6(0.5 FR + 0.5 arms) from `components.csv` equals the run's `C2_mix`, `K1_mix`, `K2_mix` and `M0_mix` exactly.
- **Development selection:** `development_used_for_selection = false`.
- **Receipt:** `runs/exp042/closure/audit.json` (`33fba01c…`).

The archive checks also passed:
- the export manifest (74 members) and all 5 seals (validate, benchmark, live, p2, development);
- the run identity: overlay manifest `497156fc…`, base manifest `026720f4…`, source `fe2bacc`;
- the committed config;
- the environment: Python 3.12.10, transformers 4.57.6 and torch 2.7.1+cu126 on two Tesla T4s, with V2 split (inputs on `cuda:0`, hidden state on `cuda:1`).

## Question and design

EXP-041 measured V2 (Qwen3-VL-Embedding-8B) as the strongest single encoder: filtered 0.4697, +0.0092 vs E3. Its equal-weight candidates diluted V2 with weaker arms. A post-hoc mix, 0.5 FR + 0.5 V2, looked +0.0062 better than C2_mix, but it was chosen after seeing the data.

EXP-042 tested that mix under a pre-registered rule. It reused the **sealed EXP-041 V2 features** (`5dddf2df…`, seal `670b1f0a…`) and re-extracted nothing for P2 or the refit.
- **K1** = round6(0.5 FR + 0.5 V2) + correction
- **K2** = round6(0.5 FR + 0.5 mean(E3, V2)) + correction
- **M0** = 0.5 FR + 0.5 E3 + correction: diagnostic only, never selectable

**Rule.** The reference is C2, recomputed in the run. K is accepted only if all of these hold:
- filtered Δ > 0;
- at least 3/5 filtered fold wins;
- full Δ ≥ 0;
- Log Loss Δ ≤ +0.001 in both scopes;
- the filtered painting-paired bootstrap 95% lower bound > 0.

The bootstrap guard was added because K1 and K2 were chosen after seeing EXP-041 P2 data. Between accepted candidates, K1 is kept unless K2 is more than 0.0005 better.

**Two more gates:**
- The V2 head had to replay EXP-041 exactly on Kaggle.
- V2 loaded live on two T4s had to reproduce the sealed Development rows inside their original EXP-041 batches.

## Runs

There were 0 failed Kaggle runs: the Linux preflight (analysis side), the smoke, then the full run.

| Run | Result |
| --- | --- |
| Smoke (2026-12-03) | `SMOKE_COMPLETE`, 1,211 s. All 12 Validate checks PASS. The V2 replay was exact: 13,600 P2 rows and 849 Development rows, 0 differing. Key audit live, 749/750. V2 is bitwise deterministic at 3.54 images/s, with a 79 s load. Forecast 5,557 s; `fits_session` true. |
| Full run (2026-12-03) | `COMPLETE`, 2,182 s; ACCEPTED, K1. |

## Replays and live check

| Check | Result |
| --- | --- |
| R0 | 33 checks within tolerance, not bit-exact (worst 0.25 of its threshold), as in earlier runs. The log's "R0 inner hash differs" lines are this known diagnostic. |
| C2 | 26 checks, all exact (Validate, P2 and Development, including B2(C2) against the incumbent) |
| V2 | Exact in Validate, P2 and Development: 13,600 and 849 rows, 0 differing, `exact_required = true` |
| Fits | 168 L-BFGS fits, all converged; largest final gradient 3.2e-7 |
| **Live, original batches (the gate)** | **PASS:** 85/85 Development rows bitwise equal, max difference 0, 320 images embedded |
| Live, Evaluation-day batches (report only) | Development images only, sorted by image name, batch 4: max difference 1.08e-3, min cosine 0.99996, 66/85 rows bitwise equal |
| Effect of Evaluation-day batching | At most 1.24e-5 on Development Contrast (K1, K2, B2(K1), B2(K2)); largest single-probability change 0.0029. Marked `negligible`, no warning. |

The audit recomputed the Evaluation-day effect a second way. It ran `deploy_exp042.py` on the archived live features, and the deltas matched the run's exactly: B2(K1) −0.0000001 full and −0.0000114 Evaluation-like.

## P2 decision (test-like scope, vs on-platform C2 filtered 0.468648)

1,252 filtered and 1,269 full scored paintings.

| Candidate | Filtered | Δ | Bootstrap 95% | Fold wins | Trim 5% | Full Δ | LL Δ full / filtered | Status |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| **K1** (FR + V2) | **0.473737** | **+0.005089** | **[+0.001945, +0.008288]** | **5/5** | +0.003920 | +0.005410 | −0.002346 / −0.002273 | **ACCEPTED, selected** |
| K2 (FR + mean(E3, V2)) | 0.473329 | +0.004681 | [+0.001808, +0.007602] | 5/5 | +0.003396 | +0.005466 | −0.003960 / −0.004077 | ACCEPTED |
| M0 (FR + E3, diagnostic) | 0.471433 | +0.002785 | [−0.000086, +0.005674] | 4/5 | +0.001749 | +0.003913 | −0.002877 / −0.003098 | not selectable |

- **Fold deltas:**
  - K1: +0.0027, +0.0011, +0.0048, +0.0116, +0.0053.
  - K2: +0.0074, +0.0006, +0.0033, +0.0095, +0.0027.
  - M0: +0.0066, −0.0008, +0.0031, +0.0046, +0.0005.
- **Selection:** K1 has the higher filtered Contrast, and K2 is within 0.0005 of it anyway, so the rule keeps K1, the simpler candidate.
- **The post-hoc estimate held.** EXP-041 put the uncorrected 0.5 FR + 0.5 V2 at 0.472305 filtered, and this run's `K1_mix` is exactly 0.472305. The correction then added +0.001432 on P2 (to 0.473737).
- **The gain is cumulative.** Corrected Ridge (R0) is 0.463108 filtered. EXP-038's C2 added +0.005540, and K1 adds +0.005089 over C2. K1 is +0.010629 over Corrected Ridge.
- **M0 separates the two effects.** Dropping E1/E2 and keeping E3 gives +0.0028, but its interval includes 0 and it wins 4/5 folds. The rest of K1's gain, about +0.0023, comes from replacing E3 with the 8B encoder.
- **Per language (22 test-like languages, deviation r and Log Loss vs C2; report only):**
  - K1 improves deviation r in 20/22 languages (median +0.0078) and Log Loss in 15/22.
  - K2 improves them in 18/22 and 18/22.
  - M0 improves them in 13/22 and 16/22.
  - V2 alone improves them in 11/22 and 6/22. Alone it is not better than C2; it gains in the blend.

| P2 system | Filtered Contrast | Full Contrast | Filtered LL |
| --- | ---: | ---: | ---: |
| Corrected Ridge (R0) | 0.463108 | 0.454133 | 0.717479 |
| E3 alone | 0.460446 | 0.451759 | 0.709892 |
| V2 alone | 0.469650 | 0.458848 | 0.710194 |
| C2_mix / C2 | 0.466105 / 0.468648 | 0.456686 / 0.458499 | 0.707920 / 0.706821 |
| K1_mix / **K1** | 0.472305 / **0.473737** | 0.462186 / 0.463909 | 0.705524 / 0.704548 |
| K2_mix / K2 | 0.471341 / 0.473329 | 0.461757 / 0.463964 | 0.703869 / 0.702745 |

## Development (report only; 82 full / 79 Evaluation-like scored paintings)

| System | Full Contrast | Evaluation-like | Full LL |
| --- | ---: | ---: | ---: |
| Incumbent `B2_C2_cscva3` (hosted 0.4737) | 0.473743 | 0.456763 | 0.725075 |
| **`B2_K1_cscva3`** | **0.479926** | **0.462634** | **0.722053** |
| `B2_K2_cscva3` | 0.475408 | 0.456789 | 0.720963 |
| K1 standalone | 0.481536 | 0.458806 | 0.726311 |
| K1_mix (no correction) | 0.482503 | 0.465732 | 0.725947 |
| C2 standalone | 0.473462 | 0.450837 | 0.731046 |

**Paired comparison, B2(K) minus the incumbent** (painting-paired bootstrap, seed 204202):

| | Full | Evaluation-like |
| --- | --- | --- |
| B2_K1 | **+0.006182 [+0.000321, +0.012101]**, 51 wins / 31 losses | +0.005871 [−0.001472, +0.013485], 45 / 34 |
| B2_K2 | +0.001665 [−0.005006, +0.008123], 42 / 40 | +0.000026 [−0.007607, +0.007531], 34 / 45 |

**For the first time, an accepted P2 gain is also positive on Development, with a full-scope interval above 0.** The Evaluation-like interval still includes 0, and Development has only 85 paintings.

The best ZIP holds 849 rows (`painting, language, p_positive`), with no NaN and p in [0.015397, 0.983158].

## January path

`deploy_exp042.py infer --selected-only` was run on the official Development input with the sealed Development features. It used the Fixed Ridge encoders plus V2, the archived CS-CVA-3, and C6.
- It extracted only V2, as K1 requires.
- The `predictions.csv` it wrote for K1, B1_K1, B2_K1 and the best ZIP is **byte-identical** to the archived one (member SHA-256 `8721971a…`).
- **The ZIP files themselves are not hash-identical.** `write_submission` stamps the current time on the member, so a rerun produces a new ZIP hash with the same predictions.

On Evaluation day, V2 takes about 176 s for 342 images (smoke: 79 s load + 342 / 3.54 images/s). Images are embedded in a fixed order (image name) with batch 4. [Deployment guide](../docs/exp042_evaluation.md)

## Licensing and dependencies

- The K1 core is Fixed Ridge plus V2 (Qwen3-VL-Embedding-8B, Apache-2.0). It has no E1/E2, so **no CC-BY-NC MetaCLIP 2 dependency.**
- B2 still depends on CS-CVA-3 (SigLIP2) and C6 (Qwen3-VL-4B). It remains `UNCONFIRMED_QWEN_ST3`.
- The VLM-free fallback is unchanged: the EXP-036 ensemble (hosted 0.4703).

## Limitations

- **Post-hoc choice.** K1 and K2 were chosen after seeing EXP-041 P2 data, on the same 1,335 paintings. The bootstrap guard tightens the rule but cannot remove this; K1's P2 gain is likely somewhat optimistic.
- **Development watch item (recorded; nothing changed).** On Development, the neighborhood correction lowers the score again: K1_mix scores 0.482503 / 0.465732 and K1 scores 0.481536 / 0.458806. On P2 the correction raises it by +0.0014. EXP-038 showed the same pattern.
- **Fold 4 is again the largest** (+0.0116 for K1). Unlike EXP-041, every fold is positive.
- **Development is small:** 85 paintings. The Evaluation-like interval includes 0.
- **The hosted score is pending.** Local Development matched the hosted score exactly for the incumbent (0.473743 / 0.4737), but this has not yet been checked for B2_K1.

## Technical log (full run, from `kaggle_full_run.log`)

| Step | Time |
| --- | --- |
| Launcher (dataset restore, environment) | 192 s |
| Validate (R0, C2 and V2 replays; V2 download about 72 s) | about 807 s |
| Benchmark (V2 load, 32 images twice) | about 114 s |
| Live check (two loads; 320 + 85 images) | 273 s |
| P2 | 611 s |
| Refit, Development, submissions, export | about 184 s |
| **Total** | **2,182 s** |

**Forecast:**
- The smoke planned 5,557 s for the whole run (1,209 s before the live check plus 4,349 s).
- The full run's own plan was 4,206 s for its stages after Validate.
- The run took 2,182 s in total. The plan stays conservative because of its 2.5× CPU factor.

**On real hardware:**
- Identical batches reproduced the sealed EXP-041 V2 rows bitwise across sessions.
- Batch composition alone moved embeddings by up to 1.08e-3, close to the 1.65e-3 measured on the RTX 4060 with the 2B model.
- That effect on Development Contrast was 1e-5.

## Possible successors (evidence only; not designed)

1. **A larger or newer Qwen3-VL-Embedding, if one is released.** The 8B over the 2B was this project's largest single gain. The family is the axis that has worked.
2. **The neighborhood correction, given the Development watch item.** It helps on P2 (+0.0014) but has twice lowered Development. This should be a CPU analysis before any run.
3. *Not recommended:* the FR weight. It was flat between 0.3 and 0.5 in EXP-041's post-hoc mixes (0.4723–0.4731), so a weight search is not worth a run.
