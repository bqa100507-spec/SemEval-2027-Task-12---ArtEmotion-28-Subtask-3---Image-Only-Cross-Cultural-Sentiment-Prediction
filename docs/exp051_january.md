# January note for the owner (EXP-051 NE package)

**Status: rehearsal run 1 failed on 29 December 2026. Use EXP-046 on 10 January unless a later run passes.** See the "Rehearsal" section. NE replaces ABC only after `REHEARSAL_PASS`. If the rehearsal fails or is late, use `ST3_January_EXP046_Kaggle.ipynb` and [its note](exp046_january.md).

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

## Rehearsal

**Run 1, 29 December 2026: `REHEARSAL_FAIL`.** The filter found 199 of the 200 external paintings; the limit set before the run was 200. EXP-046 ABC stays the 10 January system.

| Check | Result | Limit | |
| --- | --- | --- | --- |
| External paintings found and removed | **199 / 200** | 200 | **fail** |
| NE against the Linux reference, 849 Development pairs | 0.002808 | 0.01 | pass |
| ABC against the Linux reference | 0.002860 | 0.01 | pass |
| NE computed again on Linux from the exported features, 1,488 pairs | 0.000002 | 0.0001 | pass |
| Full grid | 7,125 rows, with `p_NE` and `p_ABC` | complete | pass |
| Notebook time | 2.03 h | 4 h | pass |

- **Found:** same name 70/70 by name and by picture; renamed 70/70 by picture; renamed, reduced to 75% and saved as JPEG quality 60, 59/60 by picture.
- **Missed:** `jules-cheret_th-tre-de-l-op-ra-carnaval-1896-grand-veglione-de-gala-1896`, CLIP-L cosine 0.8904 with its own copy. The limit is 0.90. The code did what it was written to do.
- **The stop rule did not see it.** "0 evaluation paintings left" uses the same limit as the filter, so it cannot show a copy below that limit.
- **Time of the NE part on Kaggle:** filter 18 s, external fit 3,719 s, scale choice 1,879 s, E heads 439 s, total 6,063 s.
- **The NE and ABC checks use the external model that the Kaggle run fitted.** An independent fit on Linux moved Development predictions by up to 0.0094.

Measured afterwards on the same 200 paintings, so a choice made from this table is not independent of the miss:

| CLIP-L limit | Found | External paintings removed, of 69,514 |
| ---: | ---: | ---: |
| 0.90 | 199 | 323 |
| 0.88 | 200 | 693 |
| 0.85 | 200 | 2,969 |

The effect of a lower limit on the NE score was not measured. The limit is unchanged; a new limit and a second Kaggle run wait for the owner.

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
