# EXP-040 final closure — E3-LoRA

**Closed: NO_GO (owner decision, 2026-12-01).** Neither F1 nor F2 passed the frozen P2 gate against the on-platform C2. The best ZIP is the byte-identical EXP-038 incumbent `B2_C2_cscva3` (`62093a31…`, owner-reported hosted 0.4737). **The incumbent is unchanged.** [Runbook](../docs/exp040_kaggle.md) · [Config](../configs/exp040.json)

`scripts/audit_exp040.py` recomputed the P2 and Development numbers below on CPU from the archived predictions. There were **no mismatches**, and every compared metric was equal exactly (largest difference 0, tolerance 1e-9). As a sanity check on the audit itself, changing one F2 prediction in memory produced 12 mismatches. The receipt is `runs/exp040/closure/audit.json` (`28f48554…`).

**Not recomputable:** the inner-split Contrast per epoch. The run did not archive inner predictions, so those values come from the sealed fold histories. The audit only re-derives the selected epoch from them.

## Question

EXP-038's C2 gain came mostly from E3, the frozen Qwen3-VL-Embedding-2B. EXP-040 asked whether adapting E3 improves the image-level language deviation. It used LoRA r16 on q/k/v/o of all 28 decoder layers, a head initialized from the frozen ridge, and binomial NLL. F1 replaces E3 with the adapted E3L inside C2; F2 adds E3L to C2.

## Runs

| Run | Worker / overlay manifest | Outcome |
| --- | --- | --- |
| Smoke, patch 1 | `53d2c52` / `c5d28340…` | FAILED in Setup after about 4 minutes, before any GPU work (incident log). |
| Smoke, patch 2 | patch-2 overlay | SMOKE_COMPLETE in 991.9 s (16.5 min). Both T4s ran at once at 10.0 s per first-visit step and 8.6 s per revisit step, with 4.5 GB peak on each. Log: `closure/kaggle_smoke.log`. |
| **Full (official)** | `8dcfabd` / `aeb95714…` | COMPLETE, NO_GO, with no failed piece, in 8,708 s (2 h 25 min). |

Full-run files:
- Results ZIP `d880ee50776bc6b59479e3bf0c3f8d4b0ae915233e87faef44b3868d0f190371` (723,319,306 bytes).
- Progress ZIP `c954b6d0…`.
- Log `closure/kaggle_full_run.log`.

**Time against forecast.** The benchmark forecast was 15,143 s (4.2 h), including the 1.15 margin. The run was shorter mainly because the forecast assumes the worst case:
- The deployment epoch was 0, so the full refit (forecast 3,728 s) never ran.
- Four folds selected epoch 0 and skipped their embedding passes.

### Audit

- **Archive integrity:** all 107 exported members match the manifest, and all 9 stage seals match the run identity (`mode: full`). The run config equals the committed config.
- **Learned files:** all 25 epoch checkpoints match their recorded hashes, and so do fold 3's embeddings and held-out probabilities.
- **Placement:** every fold reports one visible GPU with the model on `cuda:0`.
- **Validate:** all 9 checks PASS, including the real R0 and C2 replays. The step-0 max |Δp| was 3.9e-8 (tolerance 1e-5). The cached and uncached vision paths were bitwise equal, so the cache was on.
- **Epoch selection:** all five selected epochs follow from the histories. In the four epoch-0 folds, E3L equals E3 and F1 equals C2 on every row. In fold 3, the E3L column equals the archived held-out probabilities.
- **Gate reference:** the C2 recomputed on-platform. Its 7 P2 replay checks against EXP-038 are exact.
- **Gates:** the deltas, bootstrap intervals (20,000 draws, seed 204003), fold wins, trims, individual checks and decisions all match.
- **Recomposition:** all 6 B1/B2 compositions were rebuilt from their components, and their members match byte for byte. The recomputed B2(C2) member is byte-identical to the incumbent's member. The exported best ZIP is the incumbent ZIP itself.
- **Development:** all 18 archives were rescored and match. Development was not used for selection.

## Epoch selection

| Fold | Inner test-like Contrast, epochs 0–4 | Best adapted − epoch 0 | Selected |
| --- | --- | ---: | ---: |
| 1 | 0.4267, 0.4208, 0.4130, 0.4149, 0.4157 | −0.0059 | 0 |
| 2 | 0.4731, 0.4644, 0.4700, 0.4663, 0.4671 | −0.0031 | 0 |
| 3 | 0.4516, 0.4450, **0.4556**, 0.4534, 0.4547 | +0.0039 | 2 |
| 4 | 0.4585, 0.4475, 0.4564, 0.4569, 0.4513 | −0.0016 | 0 |
| 5 | 0.4405, 0.4360, 0.4329, 0.4374, 0.4312 | −0.0031 | 0 |

In 4 of 5 folds, **every** adapted epoch scored below epoch 0. At epoch 1, all five folds were below it. Each inner split has only 107 paintings, and no intervals can be computed because the inner predictions are not archived. The training NLL fell from epoch 1 to epoch 4 in every fold (for example, fold 5 went from 0.4664 to 0.4499).

The median selected epoch is 0, so the deployment E3L is the frozen E3 and no full refit was trained.

## P2 gate (test-like scope, vs on-platform C2 filtered 0.468648)

| Candidate | Filtered Contrast | Δ | 95% CI | Fold wins | 5% trim | Full Δ | Filtered LL Δ | Gate |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| F1 (E3 → E3L) | 0.469194 | +0.000546 | [+0.000095, +0.001012] | 1/5 (4 ties) | −0.000037 | +0.000408 | −0.000134 | FAIL |
| F2 (C2 + E3L) | 0.469698 | +0.001050 | [−0.000049, +0.002156] | 3/5 | +0.000828 | +0.001093 | −0.001551 | FAIL |

- **F1** fails the minimum gain (+0.003), the fold wins (4/5) and the trim.
- **F2** fails the minimum gain, the bootstrap lower bound and the fold wins.

### Where the gains come from

| Filtered Δ against C2 | Four epoch-0 folds (1,000 paintings) | Fold 3, the adapted fold (252 paintings) |
| --- | --- | --- |
| F1 | exactly 0 (F1 is C2) | +0.0027 [+0.0005, +0.0050] |
| F2 | +0.0005 [−0.0007, +0.0017] (E3 counted twice) | +0.0031 [+0.0004, +0.0058] |

- **F1:** its whole gain, and its positive interval, come from fold 3. The interval is therefore evidence from one adapted fit, not five.
- **F2:** in the four epoch-0 folds it is exactly an E3 re-weighting, and its gain there is +0.0005 with an interval spanning zero. Fold 3 also contains the adapted arm and supplies more than half of the pooled +0.0011. So F2 is mostly a re-weighting by construction, but **its +0.0011 is not a clean estimate of the re-weighting effect**.

### E3L against E3 on held-out paintings (fold 3 only)

| Fold 3 | Contrast | Macro LL | Global RMSE | Deviation RMSE |
| --- | ---: | ---: | ---: | ---: |
| Filtered: E3 | 0.441114 | 0.719942 | 0.133819 | 0.181044 |
| Filtered: E3L | 0.444017 | 0.726135 | 0.141707 | 0.181232 |
| Full: E3 | 0.441116 | 0.709452 | 0.131450 | 0.181922 |
| Full: E3L | 0.441283 | 0.714463 | 0.138605 | 0.182442 |

The paired Contrast difference (E3L − E3) is +0.0029 [−0.0072, +0.0133] filtered and +0.0002 [−0.0085, +0.0090] full.

## Conclusion

**What the evidence shows:**
- This LoRA recipe did not give a usable gain. Adaptation lowered inner Contrast in 4 of 5 folds, and neither candidate passed the gate.
- The **training** NLL improved with more epochs. Better **held-out** global fit is not shown. The only adapted held-out predictions (fold 3) have worse Log Loss and worse global RMSE than E3, with Contrast not significantly different.
- The inner-split Contrast fell, which is consistent with a weaker language-deviation signal. Fold 3's held-out deviation is essentially unchanged, and the epoch-0 folds have no adapted held-out predictions to test it.

**Owner's closure interpretation (recorded as stated; only partly supported by this run):** LoRA adaptation of E3 under binomial NLL improves global fit slightly but degrades the language-deviation signal. Combined with the learning-curve slope, the system is label-limited, not representation-limited.

How the evidence compares with that interpretation:
- **"Improves global fit slightly"** holds for training NLL only. Held-out fold 3 shows the opposite.
- **"Degrades the language-deviation signal"** is supported by inner Contrast in 4 of 5 folds. It is not confirmed on held-out paintings.
- **"Label-limited"** is supported by the CPU learning curve of the frozen C2 recipe: +0.0333 [+0.0283, +0.0378] filtered Contrast per log N, so more labelled paintings should help.
- **"Not representation-limited"** is a working hypothesis. The slope does not rule out a representation limit; both can hold at once. EXP-040 tested one LoRA recipe, and EXP-039 tested variants of one frozen 2B encoder.

## Watch item (recorded, not acted on)

Two small signals point the same way: more VLM weight gives about +0.001 filtered P2 Contrast.

| Signal | Filtered Δ | 95% CI | Filtered LL Δ | Full Development Contrast of its B2 (incumbent 0.473743) |
| --- | ---: | --- | ---: | ---: |
| EXP-039 D4 (E3+E6+E7 as one third) | +0.001218 | [−0.000528, +0.002973] | −0.003505 | 0.471606 |
| EXP-040 F2 (E3 + E3L) | +0.001050 | [−0.000049, +0.002156] | −0.001551 | 0.472126 |

Cautions:
- Both intervals include zero.
- The signals are not independent: they use the same P2 paintings, the same C2 reference and the same E3.
- F2's value includes the adapted arm in fold 3. On the epoch-0 folds, the pure re-weighting gain is only +0.0005 [−0.0007, +0.0017].
- Both B2 compositions score below the incumbent on Development Contrast (reporting only).

## Development (reporting only; 82 full / 79 Evaluation-like paintings)

| System | Full Contrast / LL | Evaluation-like Contrast |
| --- | ---: | ---: |
| B2_C2_cscva3 (incumbent, on-platform) | 0.473743 / 0.725075 | 0.456763 |
| B2_F1_cscva3 | identical to B2_C2_cscva3 | 0.456763 |
| B2_F2_cscva3 | 0.472126 / 0.723944 | 0.453550 |
| C2 and F1 (identical) | 0.473462 / 0.731046 | 0.450837 |
| F2 | 0.471042 / 0.728776 | 0.445923 |

At deployment epoch 0, E3L is E3 and F1 is C2 on every Development row. Development therefore contains **no** evidence about LoRA adaptation, and F2 there is purely the E3 re-weighting.

## Eligibility

Every Qwen-dependent output is `UNCONFIRMED_QWEN_ST3`. MetaCLIP 2 (E2) is CC-BY-NC-4.0. No Evaluation data was used.

## Technical record and incident log

The patch-2 smoke and the full run were the first runs under checklist items 1–11, and both had **zero technical failures**. Running folds on both T4s at once worked on real hardware. The repository holds no Linux preflight receipt for the patch-2 overlay (item 4, analysis side); its Windows preflight passed in both layouts.

1. **Patch-1 smoke, Setup.**
   - *Symptom:* `TypeError: super(type, obj): obj must be an instance or subtype of type`.
   - *Root cause:* `run_exp040.Backend` subclassed `r38.SubprocessBackend` but called `r39.Backend.runtime(self)`, whose zero-argument `super()` needs an `r39.Backend`. Mock-backend tests and `cpu-validate` never ran the real entrypoint.
   - *Fix:* patch 2 calls the class's own `super().runtime()`.
   - *Rule:* checklist item 11, the entrypoint dry run.

## Possible successors

None proposed here.
