# ST3 January runbook (10–16 January 2027 UTC)

> **Superseded for the primary system (2026-12-26).** Attach the EXP-046 package and use the EXP-046 notebook: [January note](exp046_january.md). ST3 is frozen. The steps, stop messages and full-grid section below still apply. The EXP-045 package stays as the backup.

Status: **ready.** The EXP-045 run finished and passed its audit ([report](../reports/exp045_final.md)). The notebook is
`notebooks/ST3_January_Kaggle.ipynb`; use the version from 2026-12-25 or later, which also writes the full grid.
The owner runs it and uploads the ZIP by hand.

## Datasets to attach (exactly three, all private)

| Dataset | File | From |
| --- | --- | --- |
| Base | `exp037_inputs.zip` (`eaf16b93…`), the dataset already on Kaggle | EXP-037 |
| January package | `exp045_january.b64`; its `zip_sha256` is in `exp045_january.json` | the output of the EXP-045 full run, or a private dataset made from it. Take the file from the notebook output, never from a chat paste |
| Test inputs | `january_inputs.zip` | made on 10 January with the command below |

If the notebook output is lost, `runs/exp045/closure/rebuilt_january/` holds the same package rebuilt from the sealed
results, with its own `exp045_january.json`. Use the `.b64` and the `.json` from the same place.

The EXP-045 overlay is **not** needed. Models are fetched on Kaggle at pinned revisions (Internet on): CLIP-B/32,
CLIP-L/14, SigLIP2 base, SigLIP2 So400m, Qwen3-VL-Embedding-8B, Qwen3-VL-4B-Instruct.

## Steps

1. Get the official `st3_test.csv` and test images. In the EXP-045 worktree:

   ```powershell
   ..\..\..\.venv\Scripts\python.exe scripts\package_january_inputs.py --test-csv <official>\st3_test.csv --images-root <folder that holds images\> --output ..\january\january_inputs.zip
   ```

   It packs only listed images under upload-safe names and prints the pair, painting and image counts. A missing
   image stops it. Attaching the official files directly (`st3_test.csv` beside `images/`) also works, unless Kaggle
   renames or rejects a file name.
2. Attach the three datasets. GPU **T4 ×2**, Internet **on**. First code cell: `AUTHORIZE_RUN = True` and
   `PACKAGE_SHA256` = `zip_sha256` from `exp045_january.json`. Run All.
3. Stages: Setup → Validate → infer → Submission validation → Export → Full grid. Submit only when `january_status.json` says
   `COMPLETE`.
4. Download `st3_primary_submission.zip` (submit this one), `st3_fallback_submission.zip` (train-only R1),
   `st3_fullgrid_predictions.csv` (keep for ST2, never submit), `inference_receipt.json`, `january_status.json`.

**Submission plan:** primary = `final_trainval`; fallback = `final_trainonly` (R1, hosted 0.4839 on Development).

## Full grid for ST2

The owner expects the ST2 test on 17 January, after ST3 closes, with the same 342 paintings. The notebook therefore saves
`st3_fullgrid_predictions.csv` with columns `painting, language, p_primary, p_fallback`: every painting in
`st3_test.csv` × the 25 trained languages, about 8,550 rows for 342 paintings.

- It runs after both ZIPs are exported and reads them without writing to them. If it fails, `january_status.json` still says
  `COMPLETE`, `fullgrid.state` says `FAILED`, and the ZIPs are valid.
- Pairs in `st3_test.csv` carry the submitted values. The other pairs come from a second C6 pass with the same models.
  The receipt records the largest difference between the two passes on the official pairs.
- Its SHA-256 is in `inference_receipt.json` and `january_status.json` under `fullgrid`.
- A painting that is missing from `st3_test.csv` is not in the grid. Official pairs in a language outside the 25 (IsiNdebele,
  IsiXhosa, Kazakh) are not either; `official_rows_outside_grid` counts them.
- The January package was exported before this output existed. The notebook carries the two changed runtime files, checks
  the hashes of the files they replace, and applies them to a copy. The package itself is not modified.

## What stops the run

| Message | Meaning | Action |
| --- | --- | --- |
| corrupt / differs | a file does not match its SHA-256 | re-upload that dataset |
| `st3_test.csv is missing`, `exactly one official` | no or several test inputs attached | fix the attached datasets |
| `missing or unsafe` | a listed image has no file | check the official image folder |
| `overlaps the training population` | a test painting (by ID, image name or image content) was trained on | **do not submit either ZIP**; both systems must be refit without those paintings, which is a new decision for the owner |

Decoy pairs, any row order and languages without a training pair for that image are accepted. Each pair is predicted
independently of the rest up to GPU batching (measured in EXP-042: at most 0.0029 in p), and the same input gives the
same ZIP bytes.

## Time

Measured in the EXP-045 rehearsal (93 images) and scaled to 342 images: inference about 1,225 s (upper bound 1,893 s).
With 1,800 s allowed for setup and downloads the total is about 50 minutes (upper bound 62). The full grid adds a second
C6 pass, which should take about as long as the first (roughly 300 s projected; not measured on a T4).
