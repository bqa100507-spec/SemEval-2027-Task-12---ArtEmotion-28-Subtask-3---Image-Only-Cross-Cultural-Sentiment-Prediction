# EXP-044 Kaggle handoff — C6 at 8B, and CS-CVA-3 dropped from the wrapper

**Closed CHANGED → R1 (2026-12-23):** see [the final report](../reports/exp044_final.md). Status at handoff: **prepared, not run.** Owner approval 2026-12-18 (goal: raise the score). EXP-044 is the last selection
experiment before the train+val refit (EXP-045); every composition choice for January is locked here. No Kaggle run
has started. Sequence: packaging (this page) → analysis-side Linux preflight → owner `SMOKE_ONLY` → owner full run.

The incumbent is B2_K1 = EXP-043 W0 = EXP-044 R0, owner-reported hosted Development **0.4799 (#1081155)**, best ZIP
`e7a48d8f…`.

## What runs

### New training (GPU): C6-8B

- Backbone `Qwen/Qwen3-VL-8B-Instruct` at revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` (Apache-2.0), pinned by
  code. Its shape is derived from the pinned `config.json` (git blob checked): width 4096, 36 layers; `qwen_tail` 8
  as EXP-037. The GPU child checks the snapshot's shape against the config before training.
- Recipe identical to the EXP-037 C6: NF4 double quantization, FP16 compute, the same adapters, losses, schedule,
  learning rates and seed (203037); microbatch 4, effective batch 8; A4 → B6 → C6 with fixed stops, **no selection**.
  The EXP-043 fold trainer runs unchanged, with the 8B setup swapped in.
- Jobs (one T4 each):
  - `C6_8B_fold1…5`: out-of-fold on the P2 folds, with the EXP-043 leakage assertions (held-out paintings absent
    from the training list, the caption targets, the normalization statistics and the sampler);
  - `C6_8B_full`: all 1,571 training paintings, like the deployed C6-4B. It predicts Development and saves the
    deployable checkpoint (`oof/C6_8B_full/bundle/`, sealed). Its leakage receipt asserts no Development painting
    in the training list, the caption targets or the sampler.
- **Plausibility guard:** pooled full P2 OOF Contrast < 0.40 → `FAILED_OPTIONAL`; every row using C6-8B is dropped.
  Any failing C6-8B job (fold or full) does the same.

### Reused (no retraining), seals verified at Validate

From the sealed EXP-043 outputs (results `a75ea2c1…`): `p2/` (C6-4B and CS-CVA-3 OOF, the K1 OOF, rows and folds;
run seal), `captions/` (raw caption sums; job seal; the all-training targets must reproduce the sealed EXP-036
targets) and `run.json`. Each file is pinned in `configs/exp044.json` → `reuse.exp043`, and its seal identity is
rebuilt from the EXP-043 `run.json`. A changed file or seal stops Validate. The Development predictions of the
deployed K1, CS-CVA-3 and C6-4B come from the EXP-042/038 inputs already in the overlay.

### Rows (flat weights then round6) and the decision

| Row | K1 | CS-CVA-3 | C6-4B | C6-8B | Note |
| --- | ---: | ---: | ---: | ---: | --- |
| R0 | 0.6 | 0.2 | 0.2 | 0 | reference: the exact nested B2 recipe (two round6 steps) = B2_K1 |
| R1 | 0.8 | 0 | 0.2 | 0 | = EXP-043 W2 (seen post hoc: winner's curse) |
| R2 | 0.8 | 0 | 0 | 0.2 | |
| R3 | 0.8 | 0 | 0.1 | 0.1 | |
| R4 | 0.7 | 0 | 0.15 | 0.15 | |

A row **passes** against R0 if: filtered Contrast Δ > 0; ≥ 3/5 filtered fold wins; full Δ ≥ 0; Macro Log Loss
Δ ≤ +0.003 bits in both scopes (a loose safety guard, not a criterion). The **passing row with the highest filtered
Contrast** is selected; rows within 0.0005 of each other are tied and R1 < R2 < R3 < R4 wins. No passing row →
NO_CHANGE (R0). This fixes the EXP-043 flaw: a failing argmax no longer hides a passing runner-up.

**Reported, not used:** painting-paired bootstrap 95% CI against R0 and against bare K1 (20,000 draws, seed 204401);
5% trim; per-language deltas; the nested cross-fit of this rule; C6-8B standalone metrics; C6-8B − C6-4B with its
CI; centred residual correlations against K and against C6-4B; the Development scores of every row.

### Submissions

Every row's Development ZIP (`exp044_R0…R4_submission.zip`), `exp044_C6_8B_standalone_submission.zip`, and
`exp044_best_submission.zip`: the selected row, or for NO_CHANGE the byte-identical B2_K1 ZIP `e7a48d8f…`. All are
labelled `CONFIRMED_ELIGIBLE (organizer ruling 2026-12-07)` and written by the deterministic writer.
`selection.json` lists the selected row's components and recipes for EXP-045.

## Sessions and forecast

Pre-smoke forecast (`runs/exp044/receipts/pre_smoke_forecast.json`; input: the EXP-043 C6-8B probe rate, 1.58
paintings/s on one T4, times the EXP-043 real/forecast calibration 1.112; margin 1.15; usable session 36,600 s):

| Plan | Jobs | Planned seconds | Fits |
| --- | --- | ---: | :-: |
| ALL | 5 folds + full | 53,228 | no |
| A | folds 1–4 (two per T4) | 31,556 | yes |
| B | fold 5 ∥ full, then evaluation, Development, ZIPs, export | 25,272 | yes |

Per job: about 12,155 s per fold and 17,280 s for the full job. **Expected: two sessions (A+B).** The smoke decides.

**Sensitivity.** Session A must fit two folds per T4 (2 × fold × 1.15 plus fixed stages within 36,600 s), which needs
a measured stage-C rate of about **1.35 paintings/s** or more (EXP-043 probe: 1.58). The entrypoint dry run uses a
deliberately slower fake rate (1.27): there A fits only one fold per T4 and the forecast reports
`A+B (B does not fit either: stop)`. If the real smoke reports that, do not start Session A; bring the smoke receipt
back for an owner decision (a third session or fewer jobs is a protocol change).

1. **Session A** (`SESSION = "A"`): Setup → Validate → Benchmark → folds 1–4. Exports `exp044_session_a.b64` and
   `exp044_session_a.json` (`zip_sha256`).
2. **Session B** (`SESSION = "B"`): attach the `.b64`, set `SESSION_A_SHA256`. Validate imports it and verifies every
   sealed job against this run's identity. Then fold 5 and the full job in parallel, evaluation, Development, ZIPs
   and export.

A session never starts a job its margin-scaled forecast cannot finish; it exports its sealed jobs and stops as
`NEEDS_SESSION_B`.

## SMOKE_ONLY

Setup → collect-all Validate (inputs, every reused EXP-043 seal and pin, the caption reproduction, worker pins,
R0/C2/V2/K1 replays, the B2_K1 member and legacy-container checks, GPUs, snapshots) → 16 real C6-8B steps on fold 1,
twice from the same seed (bitwise determinism) → C6-8B inference timing on 32 held-out images → forecast with
`fits_session` for ALL, A and B → `exp044_smoke.json`. No submission, no SUCCESS marker.

## Inputs

| Input | File | Size | SHA-256 |
| --- | --- | ---: | --- |
| Base (unchanged) | `runs/exp037/handoff/exp037_inputs.zip` | 167,329,516 B | `eaf16b9301cb131fbdf61a1b86fb191d3617b2141e39398f0c3b12bcf57ffce2` (manifest `026720f4…`) |
| EXP-044 overlay | `runs/exp044/handoff/exp044_inputs.zip` | 146,712,638 B | `a45eab9766e0b5cd831e98475effddf71ea66bb80adfbace0b6bf2d2c19461e7` |

- Overlay manifest `exp044_manifest.json` SHA-256 `a613746c24fb2c6dd8226b59ec7dfff4a7ae3b11be5759a78645f5da0dc451fe`,
  317 files, worker source `b115e13415be82dd5a874aecd022d408fcbfdb3b`. Archive-like members (`.npz`, `.zip`) are
  stored as `.b64` and restored by the launcher.
- Superseded build (do not upload): overlay `cc0635ff…` (source `b3c793a`; the local-step receipt script was fixed
  after it).
- Notebook: `notebooks/EXP044_Kaggle.ipynb`, built from `runs/exp044/handoff/exp044_handoff.json`.
- Models fetched on Kaggle at pinned revisions: SigLIP2 So400m `e8e48729…` and Qwen3-VL-8B-Instruct `0c351dd0…`
  (Apache-2.0). The 4B is not loaded.

## Pre-upload receipts (`runs/exp044/receipts/`)

- `local_fold_step.json`: one real C6-8B training step through the fold trainer on the RTX 4060 Laptop GPU (8 GB).
  Reduced settings: 1 step, 1 pass, 4 inference images (Kaggle: 16 steps, 2 passes, 32 images). Microbatch 4 fit:
  peak 6.66 GB allocated, 7.56 GB reserved; losses finite; fold-1 leakage receipt all zero; the shape check passed
  (4096 / 36); the reused EXP-043 seals passed and the caption targets reproduced bitwise. Its seconds per step
  includes first-step warm-up and is not a throughput figure.
- `windows_preflight.json`: **PASS** for overlay `a45eab97…` (manifest `a613746c…`, source `b115e13`), both the intact
  ZIP and the recursively expanded layout. `cpu-validate`: 51 checks, 0 failures; worker pins 20 files; the K1 replay
  is within tolerance (max |Δ| 5e-6, 0.40 of the threshold; identical to the EXP-043 preflight). Entrypoint dry run
  (ALL smoke, A smoke, A full with six fake jobs and the Session A export, B smoke with the import): PASS, no problems
  (intact 3,931 s).
- `deploy_no_change_compose.json`: `deploy_exp044.py compose --selected-only` on the real Development components (K1
  `fc81d8bf…`, CS-CVA-3 `432d2755…`, C6-4B `b84b8ae6…`) reproduces `e7a48d8f…` byte for byte.
- `pre_smoke_forecast.json`.

## Deployment

See [the January path](exp044_evaluation.md). `scripts/deploy_exp044.py compose --selected-only` composes the
selected row from its components and reproduces `exp044_best_submission.zip` byte for byte.
