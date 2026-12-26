# EXP-048 Kaggle handoff: language-instructed V2 embeddings and two C6 seeds

Status: **prepared, not run.** Owner approval 2026-12-26 for the experiment; the owner starts every Kaggle run. EXP-046 ABC stays the January system unless EXP-048 passes its rule and closes by **5 January 2027**. Runs that miss **31 December** drop their arm.

| Notebook | What it does | Expected time on T4 ×2 | Download |
| --- | --- | --- | --- |
| `notebooks/EXP048_H1_Kaggle.ipynb` | embeds 1,656 images with 25 language instructions and one neutral one | about 4 h | `exp048_H1.zip` (about 0.7 GB) |
| `notebooks/EXP048_H2_seed204811_Kaggle.ipynb` | trains C6-4B with seed 204811: 5 P2 folds, train+val, train-only | about 8.5 h | `exp048_H2_seed204811.zip` |
| `notebooks/EXP048_H2_seed204812_Kaggle.ipynb` | the same with seed 204812 | about 8.5 h | `exp048_H2_seed204812.zip` |

The times are forecasts from the measured EXP-041, EXP-043 and EXP-045 runs. Total: about 21 hours of T4 ×2 session time. Check the weekly GPU quota before starting.

## Steps for the owner

1. Upload `runs/exp048/handoff/exp048_inputs.zip` as one new **private** Kaggle dataset (name it `exp048-inputs`).
2. Import the three notebooks. In each one attach **two** datasets: `exp048-inputs` and the existing EXP-037 one (`exp037_inputs`). Attach nothing else.
3. Settings: Accelerator **GPU T4 ×2**, Internet **On**.
4. In the second cell set `AUTHORIZE_RUN = True`. Then **Save Version → Save & Run All (Commit)**. The notebooks are independent and can run at the same time if Kaggle allows it.
5. When a run ends, open `exp048_status.json` in Output. Expect `"state": "COMPLETE"` and `"missing": []`.
6. Download the ZIP, its `.sha256` and `exp048_status.json` for each notebook.

Run H1 first if the quota does not cover everything: it is the shortest and it is the arm that tests a new signal.

### What a run checks before it spends hours

- **H1** embeds the first 64 images with the original V2 instruction and stops if any value differs from the sealed V2 features by more than 1e-3.
- **H2** runs 8 real stage-C steps twice on fold 1 with the new seed. It stops if the batch does not fit one T4, a loss is not finite, the two passes differ by more than 1e-3, or a step takes more than 7.6 s. `SMOKE_ONLY = True` runs only this part (about 25 minutes). It is optional.

### If a run does not finish

| `state` | Meaning | Action |
| --- | --- | --- |
| `RESUMABLE_STOP` | the session was too short | Add this notebook version's output as an extra input and run the same notebook again. Finished folds and languages are checked and reused. |
| `FAILED` | the error is in `exp048_status.json`; H2 jobs that finished before it are kept in Output | Send `exp048_status.json` and `exp048_launcher.log`. |

A session killed by Kaggle may keep no output. The worker therefore starts a job only if its estimate fits the 11 hours of `SESSION_HOURS`.

## Contents of the package

Sealed V2 features, EXP-043 raw caption sums, P2 folds, the official val annotations, the EXP-045 train+val caption targets, and the source at one commit. No Evaluation data. The base images come from the EXP-037 dataset. Hashes: `runs/exp048/handoff/exp048_handoff.json`.

## After the downloads (Claude, CPU only)

```
python scripts/prepare_exp048_language.py --archive exp048_H1.zip --base BASE --overlay OVERLAY45 --output language
python scripts/run_exp048.py --arms H1 H2 H3 --language language --c6 c6_seeds --label all ...
```

The evaluation was rehearsed with fake H1 and H2 files before the handoff. It replays EXP-046 ABC exactly, repeats the leak test, scores the seven rows and applies the rule in `configs/exp048.json`.
