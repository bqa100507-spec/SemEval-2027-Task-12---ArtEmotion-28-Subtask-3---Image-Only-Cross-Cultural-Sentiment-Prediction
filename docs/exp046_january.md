# January note for the owner (EXP-046 package)

> **Fallback plan since 30 December 2026.** The EXP-051 package passed its rehearsal and is the primary; follow [its note](exp051_january.md). Its notebook also writes the ABC ZIP. Use this page only if that notebook breaks. This package passed its GPU rehearsal on 26 December 2026. Do not attach the EXP-047 package.

**On 10 January attach `exp046_january.b64`, not `exp045_january.b64`,** and run `notebooks/ST3_January_EXP046_Kaggle.ipynb`. The [EXP-045 runbook](exp045_evaluation.md) covers the remaining steps, stop messages and the ST2 full grid; they have not changed.

| | |
| --- | --- |
| Package | `runs/exp046/handoff/exp046_january.b64` |
| `PACKAGE_SHA256` | `c21ccbb59395f178f2f48942b2534013214203140bfedadca0beaf7bd9400733` |
| Other two datasets | `exp037_inputs.zip` (already on Kaggle) and `january_inputs.zip` |
| Submit | `st3_primary_submission.zip`: EXP-046 ABC, trained on train + val |
| Fallback | `st3_fallback_submission.zip`: EXP-044 R1, train only, hosted Development 0.4839 |

Attach exactly one January package. The notebook looks for the new file name and checks its SHA-256.

## Rehearsal, before 8 January

**Passed on 2026-12-26 (owner-reported):** primary max abs Δp 0.00286 against 0.01, fallback 0.00233 against 0.0029. `package_sha256` in the run's receipt (`6b5e1cb5…`) is the hash of `january_package.json` inside the ZIP. It is not the hash of the ZIP (`c21ccbb5…`) or of the `.b64` file (`2abbc2f2…`), so the difference is expected. This notebook has no rehearsal switch, so its receipt always says `"rehearsal": false`; the rehearsal used the same code path as 10 January.

The new heads have run on CPU only. One Kaggle run checks them with real GPU features.

1. Create two private datasets: one from `exp046_january.b64`, one from `runs/exp046/rehearsal/january_inputs.zip`. Name the second one clearly, for example `st3-rehearsal`.
2. Open the notebook, attach both and the EXP-037 dataset. GPU **T4 ×2**, Internet **on**. Set `AUTHORIZE_RUN = True` and `PACKAGE_SHA256` to the value above. Run All. Plan for about an hour; the EXP-045 projection for 342 images was 50 minutes plus the full grid, and this input has 85.
3. Expect `COMPLETE` in `january_status.json` and `fullgrid.state` = `COMPLETE`. Download the two ZIPs into one folder.
4. In the EXP-046 worktree:

   ```powershell
   ..\..\..\.venv\Scripts\python.exe scripts\make_exp046_rehearsal.py check --rehearsal ..\rehearsal --reference ..\handoff\rehearsal_reference.csv --downloads <folder with the two ZIPs>
   ```

   Both entries must say `"passed": true`. Limits on the largest difference in p: 0.0029 for the fallback (the EXP-045 limit) and 0.01 for the primary (set before any GPU run).

**Do not submit the rehearsal ZIPs.** The input holds the Development images as PNG files under new names, because the notebook refuses training paintings. Detach the rehearsal dataset before 10 January.

**If the rehearsal fails:** keep the output and log. If only the primary fails, use the EXP-045 package with `notebooks/ST3_January_Kaggle.ipynb`; it was rehearsed on real GPUs and its primary is R1 on train + val. If the fallback fails too, the problem is in the shared feature path, so stop and investigate first.
