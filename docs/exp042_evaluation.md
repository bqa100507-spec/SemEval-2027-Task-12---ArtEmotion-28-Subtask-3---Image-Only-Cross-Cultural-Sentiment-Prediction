# EXP-042 Evaluation-phase inference (deployment)

**Selected recipe (EXP-042 closed ACCEPTED, K1, 2026-12-03): `B2_K1_cscva3`** = round6(0.80 × round6(0.75 × K1 +
0.25 × CS-CVA-3) + 0.20 × C6), K1 = round6(0.5 Fixed Ridge + 0.5 V2) + neighborhood correction. Best Development ZIP
`e7a48d8f…`, `UNCONFIRMED_QWEN_ST3`. It is the **candidate primary**: no hosted score yet. If the owner does not
promote it, use the EXP-038 incumbent path, `scripts/deploy_exp038.py` ([guide](exp038_evaluation.md)).
[Final report](../reports/exp042_final.md) · [Kaggle runbook](exp042_kaggle.md)

Status: **reproduced on CPU from the archived features; not yet run with live extraction on real Evaluation inputs.**

## Steps

1. **Prepare.** `python scripts/deploy_exp042.py prepare --results exp042_results.zip --output deploy42 --identity <overlay-manifest-sha256>`
   copies the hash-checked Development bundle: the ridge heads, neighbor banks, training features and decision
   files.
2. **Environment.** V2 (Qwen3-VL-Embedding-8B) and E3 run in the main interpreter (Transformers 4.57.6,
   `qwen-vl-utils` 0.0.14). No arm environment is needed.
3. **Infer.**

   ```
   python scripts/deploy_exp042.py infer --selected-only --bundle deploy42 --input <official input CSV> --images <artwork root> --output out42 --cscva <CS-CVA-3 ZIP> --c6 <C6 ZIP>
   ```

   - It extracts only the selected candidate's arms: V2 for K1; E3 and V2 for K2. V2 goes through the unchanged
     EXP-041 `Backend` and child process, split over two GPUs, with the package-version and snapshot-hash checks.
   - **Fixed order and batches (owner decision, 2026-12-02):** images are embedded sorted by image name, in fixed
     batches of 4. This is the order the full run's Evaluation-day measurement used.
   - It applies the selected mix and neighbor bank, then composes
     B2 = round6(0.80 × round6(0.75 × K + 0.25 × CS-CVA-3) + 0.20 × C6).
   - It writes the ZIPs and `inference_receipt.json` (each arm's wall time, the total, the flagged licenses).
   - **If an arm fails, inference stops.** It never falls back to fewer arms, which would be another candidate.
4. **Inputs used.** Only artwork pixels and the target language. Painting IDs and image paths only locate files and
   join results.

## Time for 342 images

| Step | Time | Source |
| --- | --- | --- |
| **V2, two T4s (measured)** | **about 176 s:** 79 s load + 342 / 3.54 images/s (full run: 82 s + 342 / 3.56 = 178 s) | EXP-042 Kaggle smoke and full-run benchmark (`runs/exp042/closure/`) |
| Fixed Ridge features (CLIP-B, SigLIP2-Base, CLIP-L) | a few minutes | [EXP-038 guide](exp038_evaluation.md) |
| CS-CVA-3 | ≈ 3 × (25 s + model load) | [EXP-038 guide](exp038_evaluation.md) |
| C6 | ≈ 3 min + load | [EXP-038 guide](exp038_evaluation.md) |
| Heads, mix, neighbor bank, B2 | seconds (CPU) | — |

**Estimate:** about 3 minutes for V2, plus about 10 minutes for Fixed Ridge, CS-CVA-3 (three seeds) and C6, so **about
13–15 minutes of compute**. Add environment setup and the 16.3 GB V2 snapshot download (about 72 s on Kaggle); do both
**before** Evaluation day. Recheck the count of 342 against the official input-only CSV.

## Reproduction receipt (Development, CPU, 2026-12-03)

`scripts/audit_exp042.py` ran `deploy_exp042.py prepare` on the archived results, then `infer --selected-only` on the
official Development input (`phase_inputs/dev/st3_test.csv`, 849 pairs). The features were precomputed: the Fixed
Ridge encoders plus the sealed V2 rows, which the live check reproduced bitwise on two T4s. CS-CVA-3 was the archived
ZIP and C6 the EXP-037 standalone predictions.
- It extracted only V2, as K1 requires.
- **The `predictions.csv` of K1, B1_K1, B2_K1 and the best ZIP is byte-identical to the archived one** (member
  SHA-256 `8721971ac090fbea41c5281d40c62ad180469b2a4732f64e747bfbd6ae828f47`).
- **The ZIP file hash differs** (`9ca7ca25…` vs `e7a48d8f…`) only because `write_submission` stamps the current time on
  the member. Upload the archived `exp042_best_submission.zip` for Development; a January run writes new ZIPs.
- With the Evaluation-day V2 features (Development images only, by name, batch 4), B2_K1's Development Contrast moved
  by −0.0000001 full and −0.0000114 Evaluation-like. This matches the run's own `evaluation_day_effect` exactly.

Receipt: `runs/exp042/closure/audit.json` → `deployment`.

## Batch composition

On the RTX 4060 with the 2B model and the same code, identical batches repeat bitwise, but a different batch
composition moves embeddings by up to 1.65e-3 (`runs/exp042/local_batching.json`). The Evaluation images will be
batched only with each other, so their features cannot match any Development batch exactly. The full run measures
what this does to Development Contrast (`development/scores.json` → `evaluation_day_effect`). Below 0.001 it is
negligible. At or above 0.001 the run records a warning flag, which does not block the decision.

**Measured on two T4s with the 8B:** Evaluation-day batching moved embeddings by up to 1.08e-3 (66/85 rows bitwise
equal). Development Contrast moved by at most 1.24e-5, so the effect is negligible. The fixed order and batch size
above keep it reproducible.

## Licenses

All EXP-042 ZIPs are `UNCONFIRMED_QWEN_ST3` (V2 and E3 are Qwen models; C6 uses Qwen3-VL-4B).
- **K1:** the core is Fixed Ridge + V2, with no E1 or E2, so there is no CC-BY-NC MetaCLIP 2 in it. B2(K1) still uses
  CS-CVA-3 and C6.
- **K2:** Fixed Ridge + E3 + V2; no MetaCLIP 2.
- **C2 and the incumbent:** include E2, MetaCLIP 2 worldwide, CC-BY-NC-4.0.
