# January note for the owner (EXP-047 package)

> **Not adopted (owner decision 2026-12-26). Do not use this package.** Follow the [EXP-046 note](exp046_january.md). The text below is kept as the record of the 2026-12-25 plan.

**On 10 January attach `exp047_january.b64`** and run the same notebook, `notebooks/ST3_January_EXP046_Kaggle.ipynb`. This is the package the pre-registered rule selected. Its Development score is 0.0090 below EXP-046 while its P2 gain is only 0.0009 ([report](../reports/exp047_final.md)). **Owner decision 2026-12-25: keep EXP-047**, knowing both numbers. Rehearse this package; `exp046_january.b64` stays as the backup.

| | EXP-047 (use this) | EXP-046 (backup) |
| --- | --- | --- |
| Package | `runs/exp047/handoff/exp047_january.b64` | `runs/exp046/handoff/exp046_january.b64` |
| `PACKAGE_SHA256` | `7ff74663d07a639ed46e374baf52e4482f4f6972f33831688e63b6cbe4fbe9ef` | `c21ccbb59395f178f2f48942b2534013214203140bfedadca0beaf7bd9400733` |
| `PACKAGE_INPUT` | path of the file under `/kaggle/input` (copy it from the notebook's Input panel) | leave empty |

Attach exactly one January package. The other datasets do not change: `exp037_inputs.zip` and `january_inputs.zip`. Without `PACKAGE_INPUT` the notebook stops with "Attach exactly one exp046_january.b64 (found [])".

Submit `st3_primary_submission.zip`. The fallback is still R1 train-only. The [EXP-045 runbook](exp045_evaluation.md) covers the remaining steps and stop messages.

## One GPU rehearsal, 6–8 January

1. Create two private datasets: one from the package, one from `runs/exp046/rehearsal/january_inputs.zip`. Attach both and the EXP-037 dataset. GPU **T4 ×2**, Internet **on**.
2. Set `AUTHORIZE_RUN = True`, `PACKAGE_SHA256` and `PACKAGE_INPUT`. Run All.
3. Expect `COMPLETE` in `january_status.json` and `fullgrid.state` = `COMPLETE`. Download the two ZIPs into one folder.
4. In the EXP-047 worktree:

   ```powershell
   ..\..\..\.venv\Scripts\python.exe scripts\make_exp046_rehearsal.py check --rehearsal ..\..\exp046\rehearsal --reference ..\handoff\rehearsal_reference.csv --downloads <folder with the two ZIPs>
   ```

   Both entries must say `"passed": true`. For an EXP-046 run, use `--reference ..\..\exp046\handoff\rehearsal_reference.csv`.

**Do not submit the rehearsal ZIPs**, and detach the rehearsal dataset before 10 January. If only the primary fails, use the EXP-045 package with `notebooks/ST3_January_Kaggle.ipynb`; it was rehearsed on real GPUs, while EXP-046 was not. If the fallback fails too, stop: the problem is in the shared feature path.
