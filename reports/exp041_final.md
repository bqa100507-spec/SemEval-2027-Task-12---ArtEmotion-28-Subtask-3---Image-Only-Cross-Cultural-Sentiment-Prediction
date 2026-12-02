# EXP-041 final closure — multi-family frozen VLM-embedding ensemble

**Closed: NO_GO (2026-12-02).** None of the three candidates met the owner's score-first rule against the on-platform C2. Each won only 2 of 5 filtered folds (folds 1 and 4), and the rule needs 3. The best ZIP is the byte-identical EXP-038 incumbent `B2_C2_cscva3` (`62093a31…`, owner-reported hosted 0.4737). **The incumbent is unchanged.** [Runbook](../docs/exp041_kaggle.md) · [Config](../configs/exp041.json)

**Main finding:** V2, Qwen3-VL-Embedding-8B, is the strongest single image encoder the project has measured. The equal-weight candidates diluted it with three weaker arms.

## How these numbers were checked

`scripts/audit_exp041.py` recomputed every P2 and Development number below on CPU from the archived `p2/oof.csv`, `p2/components.csv`, the archived ZIPs and the P2 gold. It did not reuse the run's metric JSON.
- **No mismatches.** Every compared metric was equal exactly (largest difference 0; tolerance 1e-9). This includes the per-fold metrics, the 20,000-draw bootstrap and the 5% trim.
- **Development selection:** `development_used_for_selection = false`.
- **Receipt:** `runs/exp041/closure/audit.json`.

## Question and design

E3 (Qwen3-VL-Embedding-2B) gave the project's one large gain. EXP-039 and EXP-040 found that instruction pooling, resolution and LoRA did not improve it. EXP-041 tested two levers those experiments left untested: **capacity** and **other model families**.

The arms were four frozen encoders added to C2, each optional and each with the unchanged Track 1 ridge:

| Arm | Model | Family |
| --- | --- | --- |
| V1 | WeMM-Embedding-4B | Qwen3.5 |
| V2 | Qwen3-VL-Embedding-8B | E3's family, larger |
| V3 | jina-embeddings-v4 | Qwen2.5-VL |
| V4 | gme-Qwen2-VL-2B | Qwen2-VL |

The candidates were pre-registered, with fixed weights over every available arm and no arm or weight search:
- **G1** = 0.5 FR + 0.5 mean(E1, E2, E3, V*)
- **G2** = (FR + mean(E1, E2) + mean(E3, V*)) / 3
- **G3** = 0.5 FR + 0.5 mean(E3, V*)

FR is Fixed Ridge; `V*` is every available new arm. A candidate is accepted against the on-platform C2 if all of these hold:
- its filtered Contrast gain is above 0;
- it wins at least 3 of 5 filtered folds;
- its full-P2 Contrast does not fall;
- its Macro Log Loss rises by at most 0.001 bits in both scopes.

## Runs

| Run | Files (SHA-256) | Outcome |
| --- | --- | --- |
| Smoke | `exp041_smoke.json` (`15b0cc42…`). **Rebuilt from text the owner pasted;** the hash is of that copy, not the original file. The notebook log is `closure/kaggle_smoke.log` (`c585db7d…`). | SMOKE_COMPLETE. All four arms PASS. |
| **Full (official)** | Results `69b6083bd26729a66ec999c1fde880fcfac322e4778219553b0775c78873f241` (172,785,682 bytes); progress `174e394e…`; best ZIP `62093a31…` (8,958 bytes); log `closure/kaggle_full_run.log` (`a752d3e5…`) | COMPLETE, NO_GO. Every arm COMPLETE. 4,609 s to export (4,613 s by the end of the notebook). |

Run identity, as verified:
- Overlay manifest `7e7e25f3…`, worker `556174b`, Python 3.12.10, torch 2.7.1+cu126, Tesla T4 ×2.
- All 8 seals match, including the four feature seals with their arm, spec and environment. All 89 exported members match the manifest.
- Each arm ran in its own interpreter, matching the smoke receipt:

| Arm | Environment | Revision | Visible GPU(s) | Inputs → hidden state |
| --- | --- | --- | --- | --- |
| V1 | transformers 5.2.0 | `41a4fafd` | GPU 0 | `cuda:0` → `cuda:0` |
| V2 | transformers 4.57.6 (main) | `2c456551` | GPUs 0 and 1 | `cuda:0` → `cuda:1` |
| V3 | transformers 4.52.4 + peft 0.15.2 | `853c867b` | GPU 1 | `cuda:0` → `cuda:0` |
| V4 | transformers 4.51.3 | `9cfa6413` | GPU 0 | `cuda:0` → `cuda:0` |

V2's row is the EXP-039 split-model case, now working. Every arm's key audit ran live in its own environment and passed.

**Replays and fits:**
- R0 tolerance replay: 33 checks, not bit-exact (as expected across platforms), all within threshold. The worst is 0.25 of its threshold.
- C2 replay: exact in Validate (13 checks) and in P2 (7 checks), including E1, E2 and E3.
- All 240 L-BFGS fits converged, across the P2 outer and inner fits and the deployment fit with its cross-fit. The largest final gradient was 3.2e-7.

## P2 decision (test-like scope, vs on-platform C2 filtered 0.468648)

| Candidate | Filtered Contrast | Δ | Fold wins | Fold Δ (1, 2, 3, 4, 5) | Bootstrap 95% (report only) | 5% trim | Full Δ | Filtered LL Δ | Full LL Δ | Status |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| G1 equal arms | 0.469601 | +0.000953 | 2/5 | +0.0016, −0.0005, −0.0010, **+0.0066**, −0.0021 | [−0.000995, +0.002961] | +0.000340 | +0.001515 | −0.000216 | −0.000276 | REJECTED |
| G2 VLM third | 0.469426 | +0.000779 | 2/5 | +0.0011, −0.0006, −0.0001, **+0.0046**, −0.0012 | [−0.001059, +0.002630] | +0.001335 | +0.000985 | −0.001159 | −0.001230 | REJECTED |
| G3 VLM half | 0.470791 | +0.002143 | 2/5 | +0.0031, −0.0004, −0.0002, **+0.0100**, −0.0018 | [−0.000654, +0.005055] | +0.000487 | +0.002739 | −0.000916 | −0.000919 | REJECTED |

Every candidate passed every check except fold wins. Fold 4 carries most of each gain. For G3, the mean of the other four fold deltas is +0.0002.

## Each arm on its own (P2 filtered; Δ vs E3 is painting-paired, report only)

| Arm | Filtered Contrast | Macro LL | Δ vs E3 | 95% CI | Folds beating E3 | Centered residual r vs E3 / vs FR |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| E3 Qwen3-VL-Emb-2B | 0.460446 | 0.709892 | — | — | — | — / 0.976 |
| **V2 Qwen3-VL-Emb-8B** | **0.469650** | 0.710194 | **+0.009203** | **[+0.003303, +0.015147]** | **4/5** | 0.983 / 0.976 |
| V1 WeMM-Embedding-4B | 0.456063 | 0.715269 | −0.004384 | [−0.012487, +0.003866] | 1/5 | 0.973 / 0.977 |
| V3 jina-embeddings-v4 | 0.450673 | 0.731519 | −0.009773 | [−0.018089, −0.001587] | 1/5 | 0.973 / 0.977 |
| V4 GME-Qwen2-VL-2B | 0.441709 | 0.731852 | −0.018738 | [−0.028209, −0.009328] | 0/5 | 0.963 / 0.966 |

On full P2, V2 minus E3 is +0.0071.

## Findings

- **V2 is the strongest single encoder measured in this project.** On its own, its filtered Contrast (0.4697) is about the same as the full C2 ensemble (0.4686). That is a comparison of two pooled numbers, not a paired test. Against E3, V2's gain has a positive interval and wins 4 of 5 folds. Scaling within the Qwen3-VL-Embedding family works.
- **The other families did not beat E3.** V3 and V4 are significantly worse. V1 is lower too, but its interval includes zero, so it is not shown to be worse.
- **Why the candidates failed:** each candidate averaged V2 equally with three weaker arms, which diluted V2's signal. V4's lower residual correlation (0.966 vs FR) did not make up for its weaker quality.

## Post-hoc observation (exploratory — NOT pre-registered)

This section was computed after the decision and decides nothing. It uses the mix space **before** the neighborhood correction (`p2/components.csv`), against `C2_mix` = round6(0.5 FR + 0.5 mean(E1, E2, E3)), filtered **0.466105**. The rebuilt `C2_mix` equals the archived column exactly.

**It is optimistic:** these 7 mixes were chosen and compared on the same P2 paintings that produced them. The corrected (final) version of any of them is unknown. Intervals are painting-paired bootstraps with seed 204102.

| Mix (uncorrected) | Filtered | Δ vs C2_mix | Fold wins | Paired bootstrap 95% |
| --- | ---: | ---: | ---: | --- |
| 0.5 FR + 0.5 E3 | 0.467886 | +0.001781 | 3/5 | [−0.000971, +0.004562] |
| 0.5 FR + 0.5 V2 | 0.472305 | +0.006200 | 5/5 | [+0.003212, +0.009215] |
| 0.5 FR + 0.5 mean(E3, V2) | 0.471341 | +0.005236 | 5/5 | [+0.002799, +0.007683] |
| 0.5 FR + 0.5 mean(E1, E2, V2) | 0.467604 | +0.001499 | 4/5 | [+0.000496, +0.002509] |
| 0.3 FR + 0.7 V2 | 0.473101 | +0.006996 | 5/5 | [+0.002837, +0.011185] |
| 0.4 FR + 0.6 V2 | 0.473005 | +0.006900 | 5/5 | [+0.003338, +0.010478] |
| 0.6 FR + 0.4 V2 | 0.471011 | +0.004906 | 5/5 | [+0.002414, +0.007420] |

What this suggests:
- Dropping E1 and E2 alone adds about +0.0018, with a fold record of 3/5 and an interval that includes zero.
- Swapping E3 for V2 adds most of the rest: +0.0062 − 0.0018 = +0.0044.
- The weight on FR is flat between 0.3 and 0.5 (0.4723–0.4731) and falls at 0.6.

This motivates EXP-042, which is **not designed here.** Any successor must pre-register its mix and judge it after the neighborhood correction, on its own evidence.

## Development (report only; 82 full / 79 Evaluation-like scored paintings)

| System | Full Contrast | Evaluation-like Contrast | Full LL |
| --- | ---: | ---: | ---: |
| B2_C2_cscva3 (incumbent) | 0.473743 | 0.456763 | 0.725075 |
| B2_G1_cscva3 | 0.474731 | 0.457505 | 0.724108 |
| B2_G2_cscva3 | 0.473623 | 0.457396 | 0.724913 |
| B2_G3_cscva3 | 0.475422 | 0.457269 | 0.723076 |
| V2 alone | 0.472371 | **0.458692** | 0.727269 |
| V1 alone | **0.474521** | 0.452961 | 0.734402 |
| E3 alone | 0.455980 | 0.428930 | 0.725244 |

- **The candidates' B2 compositions do not differ materially from the incumbent.** They score 0.4736–0.4754 full and 0.4573–0.4575 Evaluation-like, against 0.4737 and 0.4568.
- **Among the arms,** V2 leads the Evaluation-like scope and V1 leads the full scope.
- **Recomposition:** all 8 B1/B2 compositions were rebuilt from their components and match the archived ZIPs byte for byte. B2(C2) is byte-identical to the incumbent's predictions.

## Licensing

V3 (jina-embeddings-v4) is under the Qwen RESEARCH LICENSE AGREEMENT: non-commercial research only. V4 asks for a "Built with GME" attribution if it is used. Neither is in the incumbent. Verbatim texts are in `configs/exp041.json`.

## Reusable inputs

Sealed V2 features: `features/V2/features.npz` inside the results ZIP (`69b6083b…`).
- 1,656 images × 4,096 dimensions, unit norm, FP16 forward, E3's formatting.
- `features.npz` SHA-256: `5dddf2dfb071c7ddea640e29125756b7680753402a0a14a132791b1e2de5185a`.
- `seal.json` SHA-256: `670b1f0ae52f4e8963a26f54501bf63c34bcd3d497948e9858d50e52ab755b69`.

The seal's identity pins the overlay, source, environment and spec. The V1, V3 and V4 features are sealed in the same archive.

## Limitations

- **Winner's curse:** the lenient rule over three correlated candidates overstates the selected candidate's gain. Here none was selected.
- **Fold-4 concentration:** every candidate's gain comes mostly from fold 4, so the fold rule rejected gains that P2 as a whole would have shown.
- **The post-hoc mixes are optimistic** (above).
- **Paintings:** P2 reuses the 1,335 research training paintings, and Development has 85 paintings.

## Technical log

| Step | Time |
| --- | --- |
| Setup | 184 s |
| Validate (model downloads and both replays) | about 929 s |
| Benchmark | 315 s |
| Feature extraction | 1,991 s |
| P2 | 922 s |
| Development, submissions and export | about 270 s |

**Forecast:** the smoke planned the whole run at 9,607 s. The full run's own Benchmark planned 8,069 s, and the run took 4,613 s. The plans were therefore 2.1× and 1.75× the actual time. The plan assumes the worst case: one repeated download per arm and a 2.5× CPU factor.

**Process (as reported by the owner):** this was the first experiment to go from handoff to a full run with no failed Kaggle run: the Linux preflight, then SMOKE_ONLY, then the full run. The repository holds no Linux preflight receipt for this overlay.

**On real hardware**, the smoke and the full run confirmed what the local checks could not:
- V1 and V3 are finite and bitwise deterministic in FP16 on T4s.
- The 8B model runs split over two T4s, with the hidden state on `cuda:1` and the device-safe pooling working.

## Possible successors

EXP-042, motivated by the post-hoc section, is **not designed here.**
