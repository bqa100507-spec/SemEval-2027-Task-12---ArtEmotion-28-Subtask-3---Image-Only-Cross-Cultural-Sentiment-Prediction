# EXP-045 Kaggle handoff — final train+val refit of R1 and the January rehearsal

**Closed COMPLETE (2026-12-25):** see [the final report](../reports/exp045_final.md). Status at handoff: **prepared, not
run.** Owner approval 2026-12-23. Nothing is selected here and Development scores nothing: its
85 paintings are training data in this experiment (organizer ruling 2026-12-07). The Kaggle run, including fixes, must
be finished by about 3 January 2027; 4–8 January is reserved for rehearsal fixes; the ST3 window is 10–16 January 2027
UTC.

## What runs

`final = round6(0.80 × K1 + 0.20 × C6-4B)` (EXP-044 R1), with K1 = round6(0.5 Fixed Ridge + 0.5 V2) plus the
neighborhood correction (k = 64, τ = 0.10, 20 pseudo-votes). No regularization, weight, epoch or seed changes.

| Output | K1 | C6-4B | January ZIP |
| --- | --- | --- | --- |
| `final_trainval` | refit on 1,656 paintings, residual bank rebuilt with the existing cross-fitted recipe | EXP-037 A4 → B6 → C6, same seed, fixed epochs, 1,656 paintings | `st3_primary_submission.zip` |
| `final_trainonly` | the EXP-042 K1 | the archived EXP-037 C6 bundle | `st3_fallback_submission.zip` |

**Population** (official votes only, at least five binary votes per pair): 1,571 train + 85 val = 1,656 paintings;
16,019 + 849 = 16,868 pairs; 86,392 votes; 25 languages. The code asserts no duplicate painting, image name or image
content between the two splits, and that the val votes aggregate exactly to the Development gold.

**Validation captions: INCLUDED.** The official val release has captions for all 849 pairs (4,320 usable caption
rows), so the caption targets are recomputed on train+val by the unchanged EXP-036 builder. The training rows' raw sums
are compared with the sealed EXP-043 sums. A pair without a caption is masked by the builder itself. The builder has
**not yet run on val captions with the real teacher**: the smoke is the first time (the local SigLIP2 snapshot has no
tokenizer files).

### Proof that the refit code is right

| Replay | Where | Rule |
| --- | --- | --- |
| K1 train-only | CPU, Validate | equal to the archived EXP-042 Development K1 exactly on Linux; otherwise the run stops before export |
| C6-4B train-only | GPU 0, beside C6 train+val on GPU 1 | PASS = bitwise, or max abs Δp ≤ 1e-4 and Development Contrast within ±0.0005 |

| K1 | C6 replay | Primary system |
| --- | --- | --- |
| exact | PASS | K1 train+val + C6 train+val |
| exact | FAIL, not run, or the C6 train+val job failed | K1 train+val + **archived** C6-4B, flag "the C6 refit is not trusted" |
| not exact | — | none: the run stops |

`compose/compose.json` reports the sanity figures: in-sample Development scores (expected far above the train-only
ones; not a quality estimate), mean and SD per model, the correlation between the two systems, and the C6 losses per
epoch beside the replay's.

### Rehearsal

The 85 Development images become a fake test: new painting IDs, shuffled rows, 8 decoy images and 12 pairs in missing
languages. The run builds the January package and calls its `infer` from raw images. The fallback must match the
archived R1: max abs Δp ≤ 0.002917 (the EXP-042 Evaluation-day batching figure) and Contrast within 1e-4 →
`REHEARSAL_PASS`, else `REHEARSAL_FAIL`. The primary must be finite with exact coverage.
`rehearsal/rehearsal.json` → `january_budget` projects the wall time to 342 images.

## Steps for the owner

1. Upload `runs/exp045/handoff/exp045_inputs.zip` as a new private Kaggle dataset. Attach it and the existing
   `exp037_inputs` dataset to `notebooks/EXP045_Kaggle.ipynb`. GPU **T4 ×2**, Internet **on**.
2. **Smoke:** `SMOKE_ONLY = True`, `AUTHORIZE_RUN = True`, Run All (about 1 hour). It runs Validate (all seals, K1
   replay), the caption job, 16 real C6 steps twice on train+val (bitwise), 32-image timings of V2 and C6, the Fixed
   Ridge workers against the archived features, and the forecast. Download `exp045_smoke.json`. Go on only with
   `SMOKE_PASS`. It writes no submission.
3. **Full run:** `SMOKE_ONLY = False`, `SESSION = "ALL"` (or A, then B, if the smoke recommends it).
4. Download `exp045_results.zip`, `exp045_january.b64`, `exp045_january.json`, `exp045_best_submission.zip` and the
   `.sha256` files; after a failure `exp045_diagnostic.zip`. `exp045_best_submission.zip` is R1 again
   (`61246ae3…`, byte for byte). There is no Development ZIP of the train+val system, on purpose.
5. Make a private dataset from `exp045_january.b64` for [January](exp045_evaluation.md).

**Pre-smoke forecast** (priors from EXP-043, not measured): captions 400 s, C6 replay 10,834 s, C6 train+val 11,421 s;
total 15,421 s (4.3 h), 17,464 s with the 1.15 margin, against 36,600 usable seconds → one `ALL` session. The smoke
replaces the C6 prior.

## Inputs

| Input | File | Size | SHA-256 |
| --- | --- | ---: | --- |
| Base (unchanged) | `runs/exp037/handoff/exp037_inputs.zip` | 167,329,516 B | `eaf16b9301cb131fbdf61a1b86fb191d3617b2141e39398f0c3b12bcf57ffce2` (manifest `026720f4…`) |
| EXP-045 overlay | `runs/exp045/handoff/exp045_inputs.zip` | 173,063,124 B | `e56cf04a5e4928e88ee529ad8740aa011d14523fb79b438672aec449b3b96dd3` |

- Overlay manifest `exp045_manifest.json` SHA-256 `b9460f32023325f4a9aa4f5709c00a0c2479cac4bb8cb2e722a682203036ec94`,
  344 files, worker source `7143363b0a0412da739810ebf01cb5bb4027a6cf`.
- `runs/exp045/handoff_dev1/` is a superseded development build: do not upload it.
- Reused, hash-pinned and checked at Validate: the EXP-041 V2 features, the EXP-042 K1 predictions and heads, the
  EXP-043 raw caption sums, the EXP-037 C6 bundle (seal `202cce51…`), the EXP-044 R1 ZIP (`61246ae3…`).
- Environments: the main one as in EXP-044, plus two small overlays for the Fixed Ridge feature workers
  (`requirements-exp045-clip.txt`, Transformers 4.49.0; `requirements-exp045-siglip2.txt`, 4.51.3), the versions that
  made the archived features.

## Pre-upload receipts (`runs/exp045/receipts/`)

- `linux_preflight.json`: **PASS** on real Linux (WSL2 Ubuntu, CPU lock, `OPENBLAS_CORETYPE=Haswell`), intact and
  recursively expanded layouts of overlay `e56cf04a…`. `cpu-validate`: the K1 train-only replay is **exact** (max abs
  Δ 0.0 on V2, K1_mix and K1), and R1 replays as `61246ae3…`. Entrypoint dry run: smoke, full run
  (`REHEARSAL_PASS`), January path with a fake `st3_test.csv`, and its refusal of a training painting: no problems.
- `windows_preflight.json`: PASS, both layouts. K1 replay within tolerance, not exact (max abs Δ 5e-6), as in earlier
  experiments; exactness is required on Linux only.
- `local_rtx4060.json` (RTX 4060 Laptop, 8 GB): one real C6-4B stage-C step on the 1,656-painting population,
  microbatch 4, losses finite, peak 4.29 GB allocated. **Stand-in caption targets:** training rows from the sealed
  sums, all 849 val pairs masked, because the local snapshot has no tokenizer. The real `c6_infer` child on six
  Development images differs from the archived T4 predictions by at most 0.0062 (other GPU type; report only). The
  three Fixed Ridge workers reproduce the archived features to 5.8e-6 on 32 images.
- `pre_smoke_forecast.json`.
- The January notebook's own cells were executed locally on the dry-run package with the launcher call captured: the
  package unpacks and verifies, and a wrong `PACKAGE_SHA256` or a missing authorization stops it.
- Full test suite: 654 passed, 6 skipped.

**TF32 finding.** PyTorch enables TF32 convolutions by default on Ampere and later GPUs; this moved CLIP features by up to
1.7e-3 on the RTX 4060. The January path turns TF32 off in the feature workers. T4s have no TF32, so Kaggle results do
not depend on it.
