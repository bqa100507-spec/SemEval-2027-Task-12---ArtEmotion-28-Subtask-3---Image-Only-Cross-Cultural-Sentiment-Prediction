# January note for the owner (EXP-051 NE package)

**Status: `REHEARSAL_PASS` on 30 December 2026 (run 2). Since 31 December 2026 it is the fallback: run `ST3_January_EXP053_Kaggle.ipynb` first ([note](exp053_january.md)), and this package (NE, then ABC) only if that notebook breaks.** Run 1 failed on the filter; both runs are in the "Rehearsal" section. If this notebook itself breaks on the day, use `ST3_January_EXP046_Kaggle.ipynb` and [its note](exp046_january.md).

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

Always open `evaluation_filter.json` before you submit NE. About 80% of the earlier competition paintings are in the external data (1,339 of 1,658 by name), so a similar share of the evaluation paintings should be found. Read `found_by_name` and `found_by_image_at_the_earlier_limit` (0.90) for this. Do not use `found_by_image`: at 0.85 it also counts look-alikes. In run 2 it matched 56 of the 85 Development pictures, although no Development painting was in the external data. If far fewer than 80% are found, the names or pictures did not match: submit ABC.

## Rehearsal

**Run 2, 30 December 2026: `REHEARSAL_PASS`.** The owner approved a CLIP-L limit of 0.85 for evaluation paintings and one more Kaggle run. It used 200 new external paintings, none of them in run 1. The pass limits did not change.

| Check | Result | Limit | |
| --- | --- | --- | --- |
| External paintings found and removed | 200 / 200 | 200 | pass |
| NE against the Linux reference, 849 Development pairs | 0.001205 | 0.01 | pass |
| ABC against the Linux reference | 0.000883 | 0.01 | pass |
| NE computed again on Linux from the exported features, 1,488 pairs | 0.000002 | 0.0001 | pass |
| Full grid | 7,125 rows, with `p_NE` and `p_ABC` | complete | pass |
| Notebook time | 2.03 h | 4 h | pass |

- **Found:** same name 70/70 by name and by picture; renamed 70/70 and renamed with re-encoding 60/60 by picture.
- **The margin is small.** The lowest cosine of a copy with its original was 0.8764. Five of the 60 re-encoded copies were below 0.90, so the old limit would have missed them.
- **Removed:** 3,190 of 69,514 external paintings, 71 by name and 3,119 by picture. Most are look-alikes, not copies.
- **Time of the NE part on Kaggle:** filter 19 s, external fit 3,601 s, scale choice 1,919 s, E heads 448 s, total 5,998 s. ABC was written and checked before it started.
- **Effect of 0.85 on the score, Development, report only:** one Linux refit gave 0.498827 at 0.85 against 0.498321 at 0.90; the locked research result is 0.498719. This is refit noise, not a gain. That refit removed 1,097 external paintings; P2 was not scored again at 0.85.
- **Train and val paintings keep the 0.90 limit**, the one used to clean the external data.

**Run 1, 29 December 2026: `REHEARSAL_FAIL`.** The filter found 199 of the 200 external paintings; the limit set before the run was 200.

| Check | Result | Limit | |
| --- | --- | --- | --- |
| External paintings found and removed | **199 / 200** | 200 | **fail** |
| NE against the Linux reference, 849 Development pairs | 0.002808 | 0.01 | pass |
| ABC against the Linux reference | 0.002860 | 0.01 | pass |
| NE computed again on Linux from the exported features, 1,488 pairs | 0.000002 | 0.0001 | pass |
| Full grid | 7,125 rows, with `p_NE` and `p_ABC` | complete | pass |
| Notebook time | 2.03 h | 4 h | pass |

- **Found:** same name 70/70 by name and by picture; renamed 70/70 by picture; renamed, reduced to 75% and saved as JPEG quality 60, 59/60 by picture.
- **Missed:** `jules-cheret_th-tre-de-l-op-ra-carnaval-1896-grand-veglione-de-gala-1896`, CLIP-L cosine 0.8904 with its own copy. The limit was 0.90. The code did what it was written to do.
- **The stop rule did not see it.** "0 evaluation paintings left" uses the same limit as the filter, so it cannot show a copy below that limit.
- **Time of the NE part on Kaggle:** filter 18 s, external fit 3,719 s, scale choice 1,879 s, E heads 439 s, total 6,063 s.
- **The NE and ABC checks use the external model that the Kaggle run fitted.** An independent fit on Linux moved Development predictions by up to 0.0094.

Measured afterwards on the same 200 paintings, so a choice made from this table is not independent of the miss:

| CLIP-L limit | Found | External paintings removed, of 69,514 |
| ---: | ---: | ---: |
| 0.90 | 199 | 323 |
| 0.88 | 200 | 693 |
| 0.85 | 200 | 2,969 |

The owner chose 0.85 on 29 December after seeing this table. Run 2 tested that choice on other paintings.

## What stops NE

Each of these leaves the ABC ZIP valid:

- an evaluation painting is still in the external data after the filter;
- a file differs from its pinned hash, or the package holds an already fitted external model;
- a fit does not converge;
- the notebook reaches 4 hours.

If the EXP-046 part itself fails, submit nothing from the session and read the [EXP-046 note](exp046_january.md).

## Limits of the filter

It finds a painting by its painting name, its image file name, or a CLIP-L cosine of at least 0.85. A painting that has another name **and** a very different photograph is missed, and the "0 left" check cannot show it because it uses the same limit. Of 1,657 known pairs, 0.90 already finds 99.6% by picture alone.

ST2 was tuned on the ABC grid. With this notebook its `p_primary` is NE; `p_ABC` holds the old input.
