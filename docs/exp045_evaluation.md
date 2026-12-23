# ST3 January runbook (10–16 January 2027 UTC)

Status: **prepared; it needs the finished EXP-045 Kaggle run.** The notebook is `notebooks/ST3_January_Kaggle.ipynb`.
The owner runs it and uploads the ZIP by hand.

## Datasets to attach (exactly three, all private)

| Dataset | File | From |
| --- | --- | --- |
| Base | `exp037_inputs.zip` (`eaf16b93…`), the dataset already on Kaggle | EXP-037 |
| January package | `exp045_january.b64`; its `zip_sha256` is in `exp045_january.json` | the EXP-045 full run |
| Test inputs | `january_inputs.zip` | made on 10 January with the command below |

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
3. Stages: Setup → Validate → infer → Submission validation → Export. Submit only when `january_status.json` says
   `COMPLETE`.
4. Download `st3_primary_submission.zip` (submit this one), `st3_fallback_submission.zip` (train-only R1),
   `inference_receipt.json`, `january_status.json`.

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

`exp045_results.zip` → `rehearsal/rehearsal.json` → `january_budget` holds the measured seconds per stage and the
projection to 342 images. Until that run there is no measured figure for the whole path. Known parts: V2 loads in 82 s
and runs 3.556 images/s on two T4s (EXP-042).
