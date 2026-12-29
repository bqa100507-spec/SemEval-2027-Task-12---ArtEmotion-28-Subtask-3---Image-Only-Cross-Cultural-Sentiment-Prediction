# January note for the owner (EXP-051 NE package)

**Status:** see the "Rehearsal" section. NE replaces ABC only after `REHEARSAL_PASS`. If the rehearsal fails or is late, use `ST3_January_EXP046_Kaggle.ipynb` and [its note](exp046_january.md).

## 10 January

1. Build the test input from the official release:

   ```powershell
   ..\..\..\.venv\Scripts\python.exe scripts\package_january_inputs.py --test-csv <st3_test.csv> --images-root <folder that holds images> --output <new folder>\january_inputs.zip
   ```

2. Create one private Kaggle dataset from `january_inputs.zip`.
3. Open `notebooks/ST3_January_EXP051_Kaggle.ipynb` on Kaggle and attach four private datasets:

   | Dataset | Holds |
   | --- | --- |
   | `exp037-inputs` | competition training data |
   | `exp046-january` | the unchanged ABC package |
   | `exp051-january` | the NE package, external features and votes |
   | the new one from step 2 | the official test input |

   Do **not** attach `st3-rehearsal` or `st3-rehearsal-exp051`.
4. GPU **T4 ×2**, Internet **on**, `AUTHORIZE_RUN = True`, `REHEARSAL = False`, Run All. Both package hashes are already filled in.
5. Read the last lines. `SUBMIT:` names the file to upload.

| File | Use |
| --- | --- |
| `st3_primary_NE_submission.zip` | Submit this one if `SUBMIT:` names it |
| `st3_fallback_ABC_submission.zip` | EXP-046 ABC, train + val. Written and checked before NE starts |
| `st3_fullgrid_predictions.csv` | For ST2 only: `p_primary` = `p_NE`, `p_fallback` = `p_ABC`. If NE failed, the EXP-046 grid is copied here and `p_primary` is ABC |
| `evaluation_filter.json`, `removed_external_paintings.csv`, `evaluation_paintings_checked.csv` | Which evaluation paintings were found and which external paintings were removed. Keep them for the organizers |
| `exp046/`, `audit/` | The EXP-046 output and the features, for checks. `exp046/st3_primary_submission.zip` is ABC, not NE |

Always open `evaluation_filter.json` before you submit NE. About 80% of the earlier competition paintings are in the external data (1,339 of 1,658 by name), so a similar share of the evaluation paintings should be found. If far fewer are found, the names or pictures did not match: submit ABC.

## What stops NE

Each of these leaves the ABC ZIP valid:

- an evaluation painting is still in the external data after the filter;
- a file differs from its pinned hash, or the package holds an already fitted external model;
- a fit does not converge;
- the notebook reaches 4 hours.

If the EXP-046 part itself fails, submit nothing from the session and read the [EXP-046 note](exp046_january.md).

## Limits of the filter

It finds a painting by its painting name, its image file name, or a CLIP-L cosine of at least 0.90. A painting that has another name **and** a very different photograph is missed. Of 1,657 known pairs, 0.90 finds 99.6% by picture alone.

ST2 was tuned on the ABC grid. With this notebook its `p_primary` is NE; `p_ABC` holds the old input.
