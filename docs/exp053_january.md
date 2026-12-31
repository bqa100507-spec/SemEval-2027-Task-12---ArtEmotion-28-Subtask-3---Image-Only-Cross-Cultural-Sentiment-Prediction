# January note for the owner (EXP-053: FRT, NE and ABC in one notebook)

**Status: ready. The Kaggle rehearsal of 31 December 2026 passed (`REHEARSAL_PASS`).**

## 10 January

1. Build the test input from the official release:

   ```powershell
   ..\..\..\.venv\Scripts\python.exe scripts\package_january_inputs.py --test-csv <st3_test.csv> --images-root <folder that holds images> --output <new folder>\january_inputs.zip
   ```

2. Create one private Kaggle dataset from `january_inputs.zip`.
3. Open `notebooks/ST3_January_EXP053_Kaggle.ipynb` on Kaggle and attach five private datasets:

   | Dataset | Holds |
   | --- | --- |
   | `exp037-inputs` | competition training data |
   | `exp046-january` | the unchanged ABC package |
   | `exp051-january` | the unchanged NE package, external features and votes |
   | `exp053-january` | the FRT package, caption means, seven-look features of train and validation |
   | the new one from step 2 | the official test input |

   Do **not** attach `st3-rehearsal`, `st3-rehearsal-exp051` or `st3-rehearsal-exp053`.
4. GPU **T4 ×2**, Internet **on**, `AUTHORIZE_RUN = True`, `REHEARSAL = False`, Run All. The three package hashes are already filled in. The run may take up to 6 hours.
5. Read the last lines, then do the filter check below, then upload one ZIP by hand.

## Which file to submit

First open `evaluation_filter.json`. **NE and FRT both need this check.** Use the larger of `found_by_name` and `found_by_image_at_the_earlier_limit`; the test list should have 242 paintings.

| Paintings found, of 242 | Submit |
| --- | --- |
| 180 or more | the file on the `SUBMIT:` line |
| 160 to 179 | nothing yet: ask first |
| fewer than 160 | `st3_fallback_ABC_submission.zip` |

Do not use `found_by_image` for this. It counts at the limit 0.85, so it also counts look-alikes.

| What happened | `SUBMIT:` names |
| --- | --- |
| everything worked | `st3_primary_FRT_submission.zip` |
| FRT failed or ran out of time | `st3_primary_NE_submission.zip` |
| NE failed (FRT cannot run then) | `st3_fallback_ABC_submission.zip` |
| ABC failed | nothing: read the [EXP-046 note](exp046_january.md) |

If this notebook itself breaks, use `ST3_January_EXP051_Kaggle.ipynb` with [its note](exp051_january.md) (NE and ABC, about 2 hours).

## Files in the output

| File | Use |
| --- | --- |
| `st3_primary_FRT_submission.zip`, `st3_primary_NE_submission.zip`, `st3_fallback_ABC_submission.zip` | the three submissions; each was checked before the next stage began |
| `st3_fullgrid_predictions.csv` | for ST2 only: `p_primary` = `p_NE`, `p_fallback` = `p_ABC`, and `p_FRT`. **ST2 keeps using `p_NE`.** Never submit it |
| `evaluation_filter.json`, `removed_external_paintings.csv`, `evaluation_paintings_checked.csv` | what the filter found and removed. Keep them for the organizers |
| `exp051_receipt.json`, `external_model_after_filter.npz` | the ST2 refit needs both |
| `exp053_receipt.json`, `exp053_status.json`, `psi_model_after_filter.npz`, `exp053_test_looks.npz`, `audit/`, `exp046/` | receipts and features for checks |

Download the whole output for ST2 and follow [the ST2 note](st2_january.md). Its steps do not change; the folder of this notebook takes the place of the EXP-051 folder.

## Rehearsal

One private Kaggle run on 31 December 2026, 4.12 hours. All 200 planted external paintings were found. FRT, NE and ABC are within 0.0064, 0.0031 and 0.0029 of their Linux references (limit 0.01). [All checks](../reports/exp053_final.md#rehearsal)

FRT is the primary by owner decision. It did not pass the EXP-052 rule; [the report](../reports/exp053_final.md) says why it is used anyway.

## What stops FRT

Each of these leaves the NE and ABC ZIPs valid:

- the filter does not repeat the NE stage, or the phi model is not the one of this run;
- the package holds anything besides code, config and training votes, or a data file differs from its hash;
- a live V2 feature differs from its stored value by more than 0.001: look 1 and the seven-look mean of 16 train and validation pictures, look 1 of every test picture;
- a fit does not converge;
- the notebook reaches 6 hours.

The limits of the filter are those in the [EXP-051 note](exp051_january.md#limits-of-the-filter).
