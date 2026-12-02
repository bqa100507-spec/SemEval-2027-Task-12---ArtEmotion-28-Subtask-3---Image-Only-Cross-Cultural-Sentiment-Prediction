# EXP-042 Evaluation-phase inference (deployment)

Status: **prepared, tested on CPU fixtures only; not exercised on real Evaluation inputs.** Use this path only if the
EXP-042 full run selects K1 or K2 and the owner adopts it. On NO_GO, the best ZIP is the EXP-038 incumbent: use
`scripts/deploy_exp038.py` ([guide](exp038_evaluation.md)). [Kaggle runbook](exp042_kaggle.md)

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
| V2, two T4s | about 214 s: 107 s load + 342 / 3.19 images/s | EXP-041 Kaggle smoke (`runs/exp041/closure/exp041_smoke.json`) |
| E3 (K2 only) | about 52 s: 38 s + 14 s load | EXP-038 T4 benchmark ([guide](exp038_evaluation.md)) |
| Fixed Ridge features (CLIP-B, SigLIP2-Base, CLIP-L) | a few minutes | [EXP-038 guide](exp038_evaluation.md) |
| CS-CVA-3 | ≈ 3 × (25 s + model load) | [EXP-038 guide](exp038_evaluation.md) |
| C6 | ≈ 3 min + load | [EXP-038 guide](exp038_evaluation.md) |
| Heads, mix, neighbor bank, B2 | seconds (CPU) | — |

**Estimate:** about 4 min (K1) or 5 min (K2) for the V arms, plus about 10 minutes for Fixed Ridge, CS-CVA-3 and C6,
so **about 15 minutes of compute**. Add environment setup and the 16.3 GB V2 snapshot download; do both **before**
Evaluation day. The full run's `benchmark/benchmark.json` re-measures V2 on T4s; copy that value here before
Evaluation. Recheck the count of 342 against the official input-only CSV.

## Batch composition

On the RTX 4060 with the 2B model and the same code, identical batches repeat bitwise, but a different batch
composition moves embeddings by up to 1.65e-3 (`runs/exp042/local_batching.json`). The Evaluation images will be
batched only with each other, so their features cannot match any Development batch exactly. The full run measures
what this does to Development Contrast (`development/scores.json` → `evaluation_day_effect`). Below 0.001 it is
negligible. At or above 0.001 the run records a warning flag, which does not block the decision.

## Licenses

All EXP-042 ZIPs are `UNCONFIRMED_QWEN_ST3` (V2 and E3 are Qwen models; C6 uses Qwen3-VL-4B).
- **K1:** the core is Fixed Ridge + V2, with no E1 or E2, so there is no CC-BY-NC MetaCLIP 2 in it. B2(K1) still uses
  CS-CVA-3 and C6.
- **K2:** Fixed Ridge + E3 + V2; no MetaCLIP 2.
- **C2 and the incumbent:** include E2, MetaCLIP 2 worldwide, CC-BY-NC-4.0.
