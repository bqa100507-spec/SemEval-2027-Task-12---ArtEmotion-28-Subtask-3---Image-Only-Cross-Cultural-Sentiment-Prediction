# ST2 January runbook (10–31 January 2027 UTC)

System: ST2-002 row **ABD** on the NE grid ([report](../reports/st2_002_final.md)). Notebook: `notebooks/ST2_January_002.ipynb`, CPU, one Run All. Submissions close **31 January, 23:59 UTC**, on [Codabench 18467](https://www.codabench.org/competitions/18467/).

The notebook in Git still holds a research model labelled `NOT_FOR_SUBMISSION`. Until the clean refit below is done, it does not write a primary and names the ABC file instead.

## 10 January: the ST3 run

1. Run the EXP-053 notebook as in [its note](exp053_january.md). It also writes the four NE files below. If it breaks, run the EXP-051 notebook ([note](exp051_january.md)); the steps here are the same.
2. Download its **whole output** into one new folder on this computer. The refit needs four files from the top level of that output:

   | File | Use |
   | --- | --- |
   | `external_model_after_filter.npz` | the external model fitted after the evaluation paintings were removed |
   | `evaluation_filter.json` | proof of the filter |
   | `exp051_receipt.json` | label `EVALUATION_DAY` and the hashes of the two files above |
   | `st3_fullgrid_predictions.csv` | the grid with `p_NE` and `p_ABC`, for 17 January. ST2 does not read `p_FRT` |

   `exp046/st3_fullgrid_predictions.csv` has the same name but no `p_NE`. Do not use it for ST2.
3. If NE failed, the first file is missing. Skip the refit. On 17 January the notebook names the ABC file by itself.

## 11–16 January: clean refit (this computer, CPU, about 70 minutes)

Ask Claude Code to do it, or run it by hand from the worktree of `codex/st2-002`. Replace `<output>` with the folder of step 2.

1. Check the receipts. It stops on a rehearsal, a research model or a missing filter receipt.

   ```powershell
   ..\..\..\.venv\Scripts\python.exe scripts\refit_st2_evaluation.py check --exp051 <output>
   ```

2. Rebuild the out-of-fold NE predictions of P2 and the train-only predictions of Development with the clean external model. This part runs in WSL, because the ABC heads replay exactly only on Linux:

   ```bash
   P=~/exp045_preflight; X=/mnt/d/ML/Semeval2027_Task12_Subtask3+2/runs
   export OPENBLAS_CORETYPE=Haswell
   cd "$X/exp047/review"
   nice -n 15 $P/venv/bin/python -B scripts/refit_st2_evaluation.py st3 --exp051 <output> \
     --output $X/st2_002/refit_january --root ~/st2_002/root_january --base $P/base --overlay $P/overlay_final \
     --exp046 ~/exp046/run2 --abc-jobs ~/exp051/full/jobs/abc --competition-v2 $X/exp051/competition_v2.npz \
     --keys $X/st2_002/subfive_keys.csv --research $X/exp051/external_full --workers 3
   ```

3. Fit ABD on train + val residuals and build the notebook again:

   ```powershell
   ..\..\..\.venv\Scripts\python.exe scripts\refit_st2_evaluation.py st2 --output ..\..\st2_002\refit_january
   ```

   ```powershell
   ..\..\..\.venv\Scripts\python.exe scripts\st2_002_build_notebook.py
   ```

   ```powershell
   ..\..\..\.venv\Scripts\python.exe scripts\st2_002_dry_run.py --output ..\..\st2_002\dry_run_january
   ```

   The model must have the label `EVALUATION_DAY`, and the last command must print `"state": "PASS"` with `"model_label": "EVALUATION_DAY"`. The first line of the notebook then shows that label too.

Until this is done, keep `~/exp045_preflight`, `~/exp046/run2` and `~/exp051/full` in WSL, and `runs/exp051`, `runs/st2_001` and `runs/st2_002` on disk.

If the refit cannot be finished, submit the ABC file. It needs nothing from this section.

## From 17 January: the ST2 run

1. Take `phase_inputs/test/st2_test.csv` from the organizer repository. Read the README changes first.
2. On Kaggle, create a private dataset with `st2_test.csv` and the top-level `st3_fullgrid_predictions.csv` of 10 January. Attach only this dataset. Accelerator **None**, `REHEARSAL = False`, Run All. It takes under a minute.
3. The last line is `SUBMIT: <file>`. Upload that file by hand and keep `st2_january_receipt.json`.

| File | System | Column |
| --- | --- | --- |
| `st2_primary_submission.zip` | ABD, clean refit | `p_NE` (its mixture may also read `p_ABC`) |
| `st2_fallback_ABC_submission.zip` | S4 of ST2-001, unchanged | `p_ABC` |
| `st2_fallback_noimage_submission.zip` | S3, no image | none |

## If it stops or warns

| Message | Meaning and action |
| --- | --- |
| The model is `NOT_FOR_SUBMISSION` | The clean refit was not done, or an old copy of the notebook was used. The ABC file is named. |
| NE is absent or equals ABC | NE failed on 10 January, or the grid came from `exp046/`. Check that you used the top-level file. If you did, submit the ABC file. |
| No ST3 grid | Only S3 was written. It is valid, but about 0.04 bits worse. Attach the grid and run again. |
| `The ST3 grid misses N of M painting-language cells` | The grid is from another run or incomplete. Use the file from 10 January. |
| `missing columns` | The official format changed. Stop and compare it with [the task note](st2_task.md). |
| `also a revealed source`, `duplicate triples`, `unknown languages` | The official file breaks its own rules. Ask the organizers. |
| `Found N files named` | Two attached files have the same name. Set `TEST_CSV` or `ST3_CSV`. |

If this notebook itself breaks, `notebooks/ST2_January.ipynb` (ST2-001) still runs with the same two files. **It reads `p_primary`, which is NE on a normal day, while its model was fitted on ABC.** First make a copy of the grid in which `p_primary` holds `p_ABC`.
