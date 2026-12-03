# EXP-042 Kaggle handoff — V2-centred blend

**Status: closed ACCEPTED, K1 (2026-12-03).** The smoke and the full run completed with no failed Kaggle run; see the
[final report](../reports/exp042_final.md). Do not rerun this notebook. The rest of this page is the archived handoff.

Status at handoff: **prepared, not run.** The owner approved implementation, tests and packaging on 2026-12-02.

## What runs

EXP-041 measured V2 (Qwen3-VL-Embedding-8B) as the best single arm: filtered 0.4697, +0.0092 [+0.0033, +0.0151] vs
E3. Its equal-weight candidates diluted it. EXP-042 tests V2 in place of the E-arm mean, **reusing the sealed
EXP-041 V2 features**. Nothing is re-extracted for P2 or the refit; the GPUs only run V2 live for the check below.

### Candidates and decision

FR is the unchanged Fixed Ridge. Every candidate gets the unchanged C2 neighborhood correction (k = 64, τ = 0.10,
20 pseudo-votes), with the similarity space built from the FR encoders plus the candidate's own arms.
- **K1** = round6(0.5 FR + 0.5 V2)
- **K2** = round6(0.5 FR + 0.5 mean(E3, V2))
- **M0** = 0.5 FR + 0.5 E3: **diagnostic only, never selectable.**

The reference is the C2 recomputed in the run on P2 test-like. K is **ACCEPTED** if all of these hold:
- its filtered Contrast gain is above 0;
- it wins at least 3 of 5 filtered folds;
- its full-P2 Contrast does not fall;
- its Macro Log Loss rises by at most 0.001 bits in both scopes;
- **the filtered painting-paired bootstrap 95% lower bound is above 0** (20,000 draws, seed 204201).

The bootstrap guard is there because K1 and K2 were chosen after seeing EXP-041 P2 data. If both are accepted, K1 is
selected unless K2's filtered Contrast is more than 0.0005 higher. If neither is accepted, or the live check below
fails, the result is NO_GO and the best ZIP is the byte-identical incumbent `62093a31…`.

The submission is B2(K) = round6(0.80 × round6(0.75 × K + 0.25 × CS-CVA-3) + 0.20 × C6).

**Reported, not used for the decision:** the 5% trim, M0, per-language deltas, and the Development scores of K, B2(K),
C2 and the incumbent, with the paired Development Δ of B2(K) − incumbent and its CI.

### V2 replay (mandatory)

The V2 head is refitted on the reused features, per fold and on the full training set. Its P2 OOF and Development
predictions must replay EXP-041's. On Kaggle (the platform EXP-041 ran on) the replay must be **exact**; elsewhere
(`cpu-validate`) it must be within the probability tolerance. A mismatch stops Validate.

### Live V2 check (owner decision, 2026-12-02)

V2 is loaded live and split over both T4s, as on Evaluation day. It runs twice:
1. **Decides:** every Development image is embedded **inside its original EXP-041 batch** (the same neighbors in the
   same 64-image chunk, batch 4). Each row must match its sealed EXP-041 row within 1e-3 (max absolute difference).
   A mismatch (`LIVE_FEATURE_MISMATCH`) or a failure (`LIVE_CHECK_FAILED`) is NO_GO, with every report still written.
2. **Report only:** the 85 Development images embedded the way Evaluation day will embed its images: only themselves,
   sorted by image name, batch 4. The run reports their embedding differences. It also replaces the sealed rows with
   them and reports the change in Development Contrast of K1, K2, B2(K1) and B2(K2). Below 0.001 the effect is
   negligible. At or above 0.001 it raises a `WARNING` flag that does not block the decision.

**Why two runs.** On the owner's RTX 4060, with the 2B model and the same code (88 training images,
`runs/exp042/local_batching.json`):

| Comparison | Max difference | Min cosine | Rows bitwise equal |
| --- | ---: | ---: | ---: |
| Same batches, run again | 0 | 1.0000 | 88 / 88 |
| Subset-only batches of 4 | 1.65e-3 | 0.99988 | 18 / 88 |
| Batch 1 | 1.30e-3 | 0.99989 | 0 / 88 |

Batch composition alone exceeds the 1e-3 tolerance. So the gate compares like with like, and the Evaluation-day
effect is measured on the metric instead. Evaluation day fixes the order and the batch size
([deployment](exp042_evaluation.md)).

## How failures are handled

- **A mandatory check fails** (pins, locks, inputs, sealed EXP-038 features, the reused V2 cache, R0, C2 or V2
  replay, GPUs, the V2 environment, key audit or snapshot): Validate reports every check in one pass, then stops.
  A check whose dependency failed is `SKIPPED_DEPENDENCY`.
- **The reused V2 cache:** its seal and feature hashes must equal the pins in `configs/exp042.json`. The keys, shape,
  finiteness and unit norm are checked too.
- **The live check fails:** NO_GO with the incumbent bytes, and all P2 and Development reports still written.
- **The session times out:** a resumable stop (`exp042_progress.zip`).
- **The forecast doesn't fit:** the run stops before the live check and reports NO_GO. The protocol is never shrunk.

## Inputs

| Dataset | File | SHA-256 |
| --- | --- | --- |
| Existing base (exempt) | `exp037_inputs.zip` | `eaf16b9301cb131fbdf61a1b86fb191d3617b2141e39398f0c3b12bcf57ffce2` (manifest `026720f4…`) |
| New overlay | `runs/exp042/handoff/exp042_inputs.zip`, 81,033,462 bytes, 273 files | `10eb443573711e02476386f638b2807e4efa7d3efef7a078fcaaafb66910e5ae` |
| Overlay manifest | `exp042_manifest.json` | `497156fca6aba13e432e01b3b1379434c4a617cec235f6b53b108c3e71d9d378` |

The worker source is `fe2bacc`, and the notebook is `notebooks/EXP042_Kaggle.ipynb`. The overlay carries the exact
EXP-041 overlay's inputs (`9dcc82ae…`) without its runtime, V1/V3/V4 key records and licenses. It adds the reused
EXP-041 members below.

### Reused EXP-041 members

Read from the EXP-041 results ZIP `69b6083b…`, checked against its export manifest, the closure audit and the
prefixes in `docs/project_state.md`, then pinned in `configs/exp042.json` by `scripts/make_exp042_config.py`.

| Overlay member | SHA-256 |
| --- | --- |
| `exp041/features/V2/features.npz` (1,656 × 4,096) | `5dddf2dfb071c7ddea640e29125756b7680753402a0a14a132791b1e2de5185a` |
| `exp041/features/V2/seal.json` | `670b1f0ae52f4e8963a26f54501bf63c34bcd3d497948e9858d50e52ab755b69` |
| `exp041/p2_oof.csv` (V2 replay reference) | `6455467cd2514c6d770924bae9a88594b81a5c3ae3b43754bc9a2bd2d2143786` |
| `exp041/development_predictions.csv` (V2 replay reference) | `9168e85c2b8014f5ae827f5885efe7494fd3196a08044ef6cfa8fbf6f3d91e0c` |
| `exp041/run.json` | `4341a4f5b4adc602096a56b403860d406e10a576c033905d7d600cdff08b1026` |

E1, E2 and E3, the FR references, the P2 folds, the C2 replay references, CS-CVA-3, C6 and the incumbent ZIP come
unchanged from the EXP-041 overlay (originally EXP-038).

## Owner steps

1. **Upload** `exp042_inputs.zip` as a new private dataset, and attach it together with the EXP-037 input. Select
   **GPU T4 ×2** and **Internet on**.
2. **Smoke.** Keep `SMOKE_ONLY = True`, set `AUTHORIZE_RUN = True`, and click **Run All**. It downloads V2 (16.3 GB),
   runs the collect-all Validate (including the R0, C2 and V2 replays), and runs 32 real images twice through V2.
   Send back `exp042_smoke.json`; it holds the replays, the key audit, the V2 throughput, the Evaluation-day time and
   the full-run forecast. No submission is produced.
3. **Full run.** Only after reviewing the smoke and checking that `forecast.fits_session` is true: set
   `SMOKE_ONLY = False` and click **Run All** once. Save `exp042_results.zip`, `exp042_best_submission.zip` and their
   `.sha256` files, or `exp042_diagnostic.zip`. To resume, use `exp042_progress.zip`.

Every ZIP is `UNCONFIRMED_QWEN_ST3`. The results ZIP holds standalone K1, K2 and M0, B2(K1), B2(K2), C2 and B2(C2) for
reference, and the best ZIP. K1 has no E1/E2, so there is no CC-BY-NC MetaCLIP 2 in its core.

## Forecast

**Estimate before the smoke (not measured for EXP-042):** about **4,100 s** after Validate, using EXP-041's Kaggle
numbers in the worker's own formula:
- live check: two V2 loads (106.5 s + 30 s each) + (85 Development + 320 original-batch images) / 3.19 images/s ≈ 400 s;
- CPU P2 and refit: 2.5 × the on-platform C2 replay (396.8 s) × the width factor 1.97 (8,320 / 4,224) + 600 s ≈ 2,554 s;
- export 600 s; × 1.15 margin ≈ 4,087 s.

Setup and Validate come before that: the 16.3 GB V2 download plus the R0, C2 and V2 replays. EXP-041 spent 1,481 s
before extraction, with four environments and 43 GB. So the full run should take **about 1.5 hours** of the
10.5-hour session. The smoke re-measures the V2 rate and the C2 replay on Kaggle and writes the real forecast with
`fits_session` to `exp042_smoke.json`. The Evaluation-day V2 time is about 214 s for 342 images
([deployment](exp042_evaluation.md)).

## Pre-upload checklist evidence

| Item | Evidence |
| --- | --- |
| 1 No nested archives | The packager encodes or refuses them and rechecks every written member; tested on both layouts below. |
| 2 Generated pins | `make_exp042_config.py` reads every reused hash from the EXP-041 results ZIP and checks it against the closure audit and `docs/project_state.md`. All other pins are inherited from `configs/exp041.json`. |
| 3 Measured tolerances | The unchanged `replay_tolerance`; the live-check tolerance is EXP-041's two-pass tolerance (1e-3), applied only to like-for-like batches, because batch composition alone was measured at 1.65e-3. |
| 4 Preflight from the exact ZIP | Windows, both layouts: below. **The Linux run is pending on the analysis side.** |
| 5 Collect-all Validate | Every mandatory check is reported in one pass; dependents are `SKIPPED_DEPENDENCY`. |
| 6 Optional never kills the core | There is no optional arm. The Evaluation-day batching is report-only and can only flag. |
| 7 Single relay | Same launcher and `stream` as EXP-041. |
| 8 CPU key audit | V2 only (`Qwen3VLForConditionalGeneration`, 749 / 750; only the untied, unused `lm_head.weight`), rebuilt live. |
| 9 Real hardware and `SMOKE_ONLY` | The V2 loader path is unchanged from EXP-041, which ran on two T4s, so no RTX 4060 rerun. The batching measurement above ran on the RTX 4060. |
| 10 Rerun only with value | — |
| 11 Entrypoint dry run | Runs in tests and for each preflight layout, with real subprocesses through the real EXP-041 `Backend`. |

## Windows preflight (both layouts)

`scripts/linux_preflight.py --experiment exp042 --allow-non-linux` ran on Windows 11 from the packaged overlay's own
runtime (`fe2bacc`). It used the notebook's `locate` code on the intact ZIP and on a simulated recursive Kaggle
expansion. **Both layouts PASS:**
- **`cpu-validate`:**
  - All 48 R0, C2 and V2 tolerance checks pass; the worst difference is 0.40 of its threshold.
  - The reused V2 cache verifies: 1,656 rows, seal and feature hashes equal to their pins.
  - The V2 replay is within tolerance (max 5e-6) but **not bit-exact on Windows**, as the R0 and C2 replays are not.
    The references were written on Kaggle; the run requires exactness there.
  - The pins and lock files match, and the V2 key audit passes with the class **rebuilt live**: 749 checkpoint keys /
    750 class keys, only the untied `lm_head.weight` absent.
- **Entrypoint dry run:** the real `run --smoke` entrypoint and the real EXP-041 `Backend` went through Setup →
  Validate (with the real replays) → Smoke → Benchmark. Real child processes ran `probe` (no GPU visible) and `bench`
  in the main environment with both GPUs visible (`0,1`). Only `nvidia-smi`, the snapshot download and the package
  version lookup were stubbed. The forecast counted 85 Development and 320 original-batch images.

Receipt: `runs/exp042/handoff/windows_preflight.json` (`a2aba66cdb6d2e173713c545e90d3bb77cfb807baf0da01408f0d76f2cd7b5d5`).

**For the Linux preflight**, run `scripts/linux_preflight.sh OVERLAY HANDOFF BASE OUT exp042`.

## Tests

`python -m pytest -q`: 552 passed, 6 skipped (Windows, CPU). The EXP-042 file has 18 tests, all passing. They cover the candidate arithmetic including the round6 nesting of B2; the bootstrap lower-bound guard, each other check and the 0.0005 tie rule; M0 never being selectable; NO_GO keeping the incumbent bytes; a reused-cache seal or feature-hash mismatch stopping Validate; the V2 replay (exact on Kaggle); the live check failing over tolerance or failing outright (NO_GO); the Evaluation-day effect only warning; the image-name order; smoke writing no submission; the entrypoint dry run and `cpu-validate`; and deployment reproducing Development.
