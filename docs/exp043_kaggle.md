# EXP-043 Kaggle handoff — the B2 wrapper on P2

**Closed NO_CHANGE (2026-12-10):** one Run All completed; see [the final report](../reports/exp043_final.md). Status at handoff: **prepared, not run.** The owner approved implementation, tests and packaging on 2026-12-03
(`runs/exp043/claude_code_prompt.md`). No Kaggle run has started.

## What runs

EXP-042 accepted K1 = round6(0.5 FR + 0.5 V2) + neighborhood correction on P2, but the deployed wrapper
B2 = round6(0.80 × round6(0.75 × K + 0.25 × CS-CVA-3) + 0.20 × C6) was never measured on P2: CS-CVA-3 and C6 had no
P2 out-of-fold predictions. EXP-043 trains them out-of-fold on the five P2 folds and tests the wrapper's weights.

### OOF training (GPU)

The exact EXP-036/037 worker code, hash-verified at Validate (`worker_pins` in `configs/exp043.json`: the runtime
copy, the EXP-037 base dataset's runtime copy and the pin must agree). Only the training painting list (the fold's
P2 training paintings) and the output location change.
- **CS-CVA-3:** seeds 203036, 203836, 203936; epoch 5 of the 6-epoch schedule; probabilities averaged, round6.
- **C6-4B:** progressive A → B → C; A stops at 4, B at 6, C at 6 (schedules 4/6/8); A4 and B6 are restored at the
  stage transitions, as EXP-037.
- Microbatch 4, effective batch 8. **No epoch selection.**
- **Caption targets per fold:** the unchanged EXP-036 text teacher writes the raw per-pair caption sums once
  (`captions`). Its all-training targets must reproduce the sealed `training/targets.npz` (mask equal, minimum
  cosine 0.99999; bitwise is reported). Each fold then re-centres them on its training rows only: language means,
  painting means and the norm filter never see a held-out painting.
- Before every fit the child asserts fold membership: held-out paintings are absent from the training list, the
  caption targets, the normalization statistics and the sampler (`train.json` → `leakage`, all zero).
- Every fold job is sealed as soon as it finishes. **Plausibility guard:** a component whose standalone pooled full
  P2 Contrast is below 0.40 is `FAILED_OPTIONAL`.
- No deployment refit: the Development components are the sealed deployed CS-CVA-3 and C6.

### K1r (CPU)

The V2 head's regularization strength (Track 1 ridge = 1/(reference_c × votes)) times a factor in
{¼, ½, 1, 2, 4}, chosen per outer fold by inner 4-fold painting-grouped CV on the pooled filtered Contrast of the K1
mix. The rest of K1 is the unchanged code. Deployment uses the median of the five choices. K1r replaces K1 only if,
against K1: filtered Δ > 0, ≥ 3/5 filtered fold wins, full Δ ≥ 0, Macro Log Loss Δ ≤ +0.001 in both scopes.

### Rows and the decision (K / CS-CVA-3 / C6)

| Row | K | CS-CVA-3 | C6 | Note |
| --- | ---: | ---: | ---: | --- |
| W0 | 0.6 | 0.2 | 0.2 | the nested B2 recipe (EXP-042), the reference |
| W1 | 1 | 0 | 0 | |
| W2 | 0.8 | 0 | 0.2 | |
| W3 | 0.8 | 0.2 | 0 | |
| W4 | 0.8 | 0.1 | 0.1 | |
| W5 | 0.7 | 0.15 | 0.15 | |
| W6 | 0.5 | 0.25 | 0.25 | |

W0 is composed exactly as B2 (two round6 steps); the others are round6 of the flat mix. The highest filtered row
replaces W0 only if filtered Δ > 0, ≥ 3/5 fold wins, full Δ ≥ 0 and LL Δ ≤ +0.001 in both scopes. Within 0.0005 of
W0 → keep W0. Rows within 0.0005 of the top → fewer components, then closer to W0 (L1 over the weights).

**Reported, not used:** the painting-paired bootstrap 95% CI (20,000 draws, seed 204301), the 5% trim, per-language
deltas, the nested cross-fit estimate (choose on four folds, score on the fifth), each component's standalone
metrics, the centred residual correlations with K, and the Development scores of every row.

**C6-8B gate** (`c6_scaling_gate.json`): GO only if the selected row gives C6 ≥ 0.10 and removing C6 (K absorbs its
weight) costs ≥ 0.001 filtered Contrast with ≥ 3/5 fold wins.

### Submissions

Every row's Development ZIP, K1r's standalone ZIP if K1r passed, and `exp043_best_submission.zip`: the selected row,
or — if W0 is kept and K1r failed — the byte-identical B2_K1 ZIP `e7a48d8f…`. All are `UNCONFIRMED_QWEN_ST3`.

### Deterministic ZIPs

`st3.submission.pack` writes a fixed member time (1980-01-01), fixed permissions (0644), Unix `create_system`,
deflate level 6 and sorted members, so the same predictions always give the same bytes. Existing archives are not
rewritten. The EXP-042 B2_K1 container was written with its wall-clock time; its recorded member time and mode
(`reuse.exp042.legacy_member`) rebuild it byte for byte (tested on the real `e7a48d8f`, and at Validate).

## Sessions

`SESSION = "ALL"` runs everything in one Run All. If the smoke forecast says one session does not fit
(`forecast.plans.recommended = "A+B"`):
1. **Session A** (`SESSION = "A"`): Setup → Validate → Benchmark → OOF training. C6 folds first, then CS-CVA. A job
   starts only if its margin-scaled forecast ends before the allowance. It exports `exp043_session_a.b64` (and
   `exp043_session_a.json` with `zip_sha256`).
2. **Session B** (`SESSION = "B"`): attach the `.b64` as a private dataset, set `SESSION_A_SHA256`. Validate decodes
   it, checks the SHA-256, restores it and verifies every sealed job against this run's identity (a mismatch stops
   Validate). Then the remaining jobs and every later stage.

A session that cannot finish its queue never starts the unfinishable job; it exports its sealed jobs and stops as
`NEEDS_SESSION_B`.

## SMOKE_ONLY

Setup → collect-all Validate (inputs, seals, worker pins, the reused EXP-042 files, R0/C2/V2/K1 replays, the W0 ↔
`e7a48d8f` member and legacy-container checks, GPUs, snapshots) → Smoke: the caption reproduction; 16 real CS-CVA and
C6-4B stage-C steps on fold 1, twice from one state (determinism), in parallel on the two T4s; the **C6-8B probe**
(Qwen3-VL-8B-Instruct, pinned revision `0c351dd0…`, same QLoRA and adapters, 16 steps on one T4, VRAM and rate, with
projected stage-C epoch, fold and five-fold times); the forecast with `fits_session` for ALL, A and B. No submission.
A two-T4 split of the 8B is not measured: the C6 recipe loads Qwen with `device_map {"": 0}`.

## How failures are handled

- **Validate** reports every check in one pass, then stops; a check whose dependency failed is `SKIPPED_DEPENDENCY`.
- **A component fails** (benchmark, a fold job, or the plausibility guard): `FAILED_OPTIONAL`; its remaining jobs are
  dropped and rows that need it are dropped. W0 is then unmeasured on P2, so the run keeps W0 and reports the rule's
  result against W0 restricted to the remaining components (K absorbs the failed weight) as `p2_only`, for an owner
  decision.
- **The session times out:** a resumable stop (`exp043_progress.zip`).

## Inputs

Attach two private datasets (both unchanged in form from earlier experiments):

| Input | File | Size | SHA-256 |
| --- | --- | ---: | --- |
| Base (unchanged) | `runs/exp037/handoff/exp037_inputs.zip` | 167,329,516 B | `eaf16b9301cb131fbdf61a1b86fb191d3617b2141e39398f0c3b12bcf57ffce2` (manifest `026720f4…`) |
| EXP-043 overlay | `runs/exp043/handoff/exp043_inputs.zip` | 81,988,397 B | `02f4e5249a9ed43e0778a5865f1f3307bbba8763e5d7ee1f1ba2395cb96530d7` |

- Overlay manifest `exp043_manifest.json` SHA-256 `3339976972d8ed9630dd68e1d95fada71edf94390bdd9dd610e8d8e8dc200cfb`,
  290 files, worker source `afa48bc0d7e73e1526f5f2c1a4b2b30fe2fd2142`. Fifteen archive members are stored as `.b64`
  (decoded and hash-checked by the launcher), including the B2_K1 ZIP `e7a48d8f…` as `exp042/best_submission.zip`.
- Superseded build (do not upload): overlay `166fc338…` (source `7bd57eb`). Its Windows entrypoint dry run found a
  race between the two GPU queues on shared temporary files (fixed in `afa48bc`); receipt
  `runs/exp043/receipts/windows_preflight_superseded_166fc338.json`.
- Notebook: `notebooks/EXP043_Kaggle.ipynb`, built from `runs/exp043/handoff/exp043_handoff.json`.
- Models fetched on Kaggle at pinned revisions: SigLIP2 So400m `e8e48729…`, Qwen3-VL-4B-Instruct `ebb281ec…`, and for
  the smoke probe only Qwen3-VL-8B-Instruct `0c351dd0…` (all Apache-2.0).

## Deployment

`scripts/deploy_exp043.py compose --selected-only` composes the selected row from K (K1 from `deploy_exp042.py`,
or K1r from the bundle `prepare` writes), CS-CVA-3 (one ZIP or three seed ZIPs) and C6, and writes
`exp043_best_submission.zip`. For NO_CHANGE it writes the B2_K1 container with its recorded member metadata. On the
real EXP-042 Development components it reproduces `e7a48d8f…` byte for byte
(`runs/exp043/receipts/deploy_no_change_compose.json`).
