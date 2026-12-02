# EXP-041 Evaluation-phase inference (deployment)

**EXP-041 closed NO_GO (2026-12-02): do not use this path; use `scripts/deploy_exp038.py`.** Measured T4 extraction times for 342 images, from the smoke: V1 219 s, V2 214 s, V3 245 s, V4 142 s, 819 s for all four (load plus extraction).

Original status: **prepared, not exercised on real Evaluation inputs.** Use it only if EXP-041 is ACCEPTED. For NO_GO, the best ZIP is the EXP-038 incumbent: use `scripts/deploy_exp038.py`.

## Steps

1. **Prepare.** `python scripts/deploy_exp041.py prepare --results exp041_results.zip --output deploy41` copies the hash-checked Development bundle: the ridge heads, neighbor banks, training features and decision files.
2. **Build the environments.** V1, V3 and V4 each need their own interpreter from `requirements-exp041-*-kaggle.lock.txt`; V2 uses the main one. `exp041_kaggle.py` builds them and writes the interpreter table, `interpreters.json`.
3. **Infer.** Run:

   ```
   python scripts/deploy_exp041.py infer --selected-only --bundle deploy41 --input <official input CSV> --images <artwork root> --output out41 --cscva <CS-CVA-3 ZIP> --c6 <C6 ZIP> --interpreters interpreters.json
   ```

   This does the following:
   - extracts only what the selected candidate needs. The V arms run one at a time through the same `Backend`, child process and interpreters as the Kaggle run, including the package version check and snapshot hash check;
   - applies the selected mix and neighbor bank, then composes B2 = round6(0.80 × round6(0.75 × G + 0.25 × CS-CVA-3) + 0.20 × C6);
   - writes ZIPs and `inference_receipt.json`, which records each arm's wall time, the total, and the flagged licenses.

   `--v1-snapshot` to `--v4-snapshot` (and `--e1-snapshot` to `--e3-snapshot`) use local snapshots instead of downloading them. **If a required arm fails, inference stops.** It never falls back to fewer arms, because that would be a different candidate.
4. **Inputs used.** Only artwork pixels and the target language. Painting IDs and image paths are used only to locate files and join results.

V2 needs two T4s.

## Extraction time for 342 images

**The new arms' T4 times have not been measured.** The Kaggle smoke measures them on T4s and writes `evaluation_day` to `exp041_smoke.json`: per arm, load time + 342 / rate, and the total for running the arms one after another. The full run writes the same to `benchmark/benchmark.json`. Copy the measured values here before Evaluation.

| Step | Time for 342 images | Source |
| --- | --- | --- |
| E1 / E2 / E3 | about 36 s / 33 s / 52 s, including load | EXP-038 T4 benchmark (`docs/exp038_evaluation.md`) |
| V4 | about 100 s on the **RTX 4060** (FP16): 342 / 4.2 images/s + 18 s load. Based on 4 images only; not a T4 time. | `runs/exp041/local_gpu/V4_single/bench.json` |
| V1, V2, V3 | not measured (V1 and V3 ran only in NF4, which says nothing about FP16 speed) | Kaggle smoke |
| Total for the new arms | not measured | Kaggle smoke |

These times exclude:
- building the environments and downloading snapshots (43.4 GB for all four new arms);
- the Fixed Ridge, CS-CVA-3 and C6 steps, listed in `docs/exp038_evaluation.md`.

Download the snapshots and build the environments **before** Evaluation day. Recheck the count of 342 against the official input-only CSV.

## Licenses

All EXP-041 ZIPs are `UNCONFIRMED_QWEN_ST3`. The receipts list each ZIP's flagged licenses:
- **V3:** Qwen RESEARCH LICENSE, non-commercial research only.
- **V4:** Apache-2.0 plus the GME model-card conditions.
- **E2:** CC-BY-NC-4.0.

The verbatim texts are in `configs/exp041.json`.
