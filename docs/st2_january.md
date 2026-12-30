# ST2 January runbook (17–31 January 2027 UTC)

One CPU notebook, one Run All: `notebooks/ST2_January.ipynb`. The code and the fitted model are inside it. System: S4, kriging on the ST3 grid ([report](../reports/st2_001_final.md)). Submissions close **31 January, 23:59 UTC**, on [Codabench 18467](https://www.codabench.org/competitions/18467/).

## Before 17 January

Keep `st3_fullgrid_predictions.csv` from the 10 January ST3 run (EXP-046). ST2 reads its `p_primary` column. Check that `fullgrid.state` is `COMPLETE` in `january_status.json`; if it says `FAILED`, there is time to rerun it before 17 January.

Optional check now: upload `runs/st2_001/submissions/st2_001_S4_development.zip` to the ST2 Development phase. The expected log loss is 0.688627.

## On 17 January

1. Take `phase_inputs/test/st2_test.csv` from the organizer repository. Read the README changes first.
2. On Kaggle, create a private dataset with `st2_test.csv` and `st3_fullgrid_predictions.csv`. Open the notebook, attach it, accelerator **None**, Run All. It takes under a minute.
3. The last lines must show `"state": "COMPLETE"` and `"submit": "st2_primary_submission.zip"`, with system S4.
4. Upload `st2_primary_submission.zip` by hand. Keep `st2_january_receipt.json`.

To run it on this computer instead, from the repository folder:

```powershell
..\..\..\.venv\Scripts\python.exe src\st2\core.py --test <st2_test.csv> --st3 <st3_fullgrid_predictions.csv> --model configs\st2_january_model.json --output <new folder>
```

## If it stops or warns

| Message | Meaning and action |
| --- | --- |
| `WARNING: no ST3 grid` | The grid was not attached. Only `st2_fallback_submission.zip` (S3, no image) was written. It is valid, but about 0.04 bits worse. Attach the grid and run again. |
| `The ST3 grid misses N of M painting-language cells` | The grid is from another run or incomplete. Use the file from 10 January. To submit without ST3, remove it. |
| `missing columns` | The official format changed. Stop and compare it with [the task note](st2_task.md). |
| `also a revealed source`, `duplicate triples`, `unknown languages` | The official file breaks its own rules. Ask the organizers. |
| `Found N files named` | Two datasets hold the same file name. Set `TEST_CSV` or `ST3_CSV`. |

If ST3 changes, only the grid file changes. The model does not need a refit to run.
