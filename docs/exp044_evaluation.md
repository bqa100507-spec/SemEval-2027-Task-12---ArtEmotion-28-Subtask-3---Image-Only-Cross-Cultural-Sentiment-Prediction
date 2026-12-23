# EXP-044 January path — composing the selected row on the Evaluation pairs

Status: **prepared, not run.** This page is the plan for the evaluation day. The Development numbers it needs come
from the owner's EXP-044 Kaggle runs; nothing here is measured yet unless it says so.

## What the selected row needs

| Row | K1 | CS-CVA-3 | C6-4B | C6-8B |
| --- | :-: | :-: | :-: | :-: |
| R0 (= B2_K1 `e7a48d8f…`, NO_CHANGE) | ✓ | ✓ | ✓ | |
| R1 | ✓ | | ✓ | |
| R2 | ✓ | | | ✓ |
| R3, R4 | ✓ | | ✓ | ✓ |

`selection.json` in `exp044_results.zip` lists the selected row's components and recipes (`components`), and the
formula. Each component comes from its own January path, using only artwork pixels and the target language:

- **K1:** `scripts/deploy_exp042.py infer` (Fixed Ridge heads, the V2 head on fresh Qwen3-VL-Embedding-8B
  features, the neighborhood correction). Take its K1 ZIP.
- **CS-CVA-3 (R0 only):** the EXP-036/038 path, three seeds averaged and rounded (or one combined ZIP).
- **C6-4B:** `scripts/run_exp037.py infer` with the EXP-037 stage-C bundle (Qwen3-VL-4B-Instruct `ebb281ec…`).
- **C6-8B:** `scripts/run_exp037.py infer` with the bundle from this run. `scripts/deploy_exp044.py prepare
  --results exp044_results.zip --output <dir>` extracts it, hash-checked, to `<dir>/c6_8b_bundle/`
  (`inference.pt`, `bundle.json` with the Qwen3-VL-8B-Instruct `0c351dd01ed8…` config, `seal.json`).

Then:

```powershell
.venv\Scripts\python.exe scripts\deploy_exp044.py compose --selection <dir>\selection.json --k <K1.zip> --c6 <C6-4B.zip> --c6-8b <C6-8B.zip> --keys <official_pairs.csv> --output <new dir> --selected-only
```

`--cscva` is needed only for R0. The writer is deterministic (fixed member time, mode, compression and order), so the
same predictions give the same bytes; for NO_CHANGE the B2_K1 container is written with EXP-042's recorded member
metadata. `compose` accepts any pair list in any order, decoys included, and predicts every pair independently
(`tests/test_january_pairs.py`). On Development, `--selected-only` must reproduce `exp044_best_submission.zip` byte
for byte (`compose_receipt.json` → `byte_identical_to_archived_best`).

## Evaluation-day time estimate (342 images, one T4)

The Kaggle run measures C6-8B inference on a T4 twice: the smoke times 32 images (`exp044_smoke.json` →
`inference`), and the full job predicts all Development paintings at microbatch 1. `development/scores.json` →
`january` records, from the full job's `train.json`:

- `load_seconds`: the 8B NF4 load on one T4;
- `seconds_per_image`: Development prediction time per painting;
- `c6_8b_seconds` = load + 342 × seconds_per_image (`evaluation_day_images` = 342).

Pre-smoke priors (not measurements): the EXP-043 probe loaded the 8B in 141.7 s on one T4 and trained at 0.60× the
4B rate; inference at microbatch 1 is expected to take roughly 5–10 minutes for 342 images on one T4. The full
evaluation day adds K1 (V2 feature extraction on the 8B embedding model, minutes), C6-4B (as in EXP-037) and, for
R0 only, CS-CVA-3.

**Measured in the full run (2026-12-23):** C6-8B load 175 s, 0.855 s per image at microbatch 1, so about 468 s for 342
images on one T4. The selected row R1 does not use C6-8B.

## EXP-045 hand-off (implemented: [handoff](exp045_kaggle.md), [January runbook](exp045_evaluation.md))

EXP-045 refits the selected row's components on train + val for the Evaluation phase (organizer ruling 2026-12-07).
It needs, per selected component, the recipe recorded in `selection.json` → `components`:

- **K1:** Fixed Ridge heads and the V2 head (reference_c, votes weighting) and the neighborhood residual bank, refit on
  train + val pairs with the EXP-042 code;
- **C6-4B / C6-8B:** the EXP-037 C6 recipe (A4 → B6 → C6 fixed stops, microbatch 4, effective batch 8, seed
  203037, NF4 double quantization, FP16 compute), with caption targets recomputed on train + val;
- **CS-CVA-3 (R0 only):** seeds 203036, 203836, 203936, epoch 5 of 6.

Evaluation paintings (`phase_inputs/test/`, `st3_test.csv`) must be filtered out of every training list.
