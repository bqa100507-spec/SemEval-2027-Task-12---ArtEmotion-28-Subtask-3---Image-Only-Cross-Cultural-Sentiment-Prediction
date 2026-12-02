# EXP-041 Kaggle handoff — multi-family frozen VLM-embedding ensemble

**Status: closed NO_GO (2026-12-02).** The smoke and the full run completed; see the [final report](../reports/exp041_final.md). Do not rerun this notebook. The rest of this page is the archived handoff.

Status at handoff: **prepared, not run.** The owner approved implementation, tests and packaging on 2026-12-01. Next steps, in order: the Linux preflight (analysis side), the owner's Kaggle `SMOKE_ONLY`, then the owner's full Run All.

## What runs

Four frozen image encoders are added to the sealed E1/E2/E3 features. Each one gets the unchanged Track 1 per-encoder ridge. **Every new arm is optional.**

| Arm | Model @ revision | License | Environment (transformers) | Placement | Width |
| --- | --- | --- | --- | --- | ---: |
| V1 | `tencent/WeMM-Embedding-4B` @ `41a4fafd…` | Apache-2.0 | `v1` (5.2.0) | one T4 | 2,560 |
| V2 | `Qwen/Qwen3-VL-Embedding-8B` @ `2c456551…` | Apache-2.0 | `main` (4.57.6) | split over both T4s | 4,096 |
| V3 | `jinaai/jina-embeddings-v4` @ `853c867b…` | **Qwen RESEARCH LICENSE (non-commercial research only)** | `v3` (4.52.4, peft 0.15.2) | one T4 | 2,048 |
| V4 | `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct` @ `9cfa6413…` | Apache-2.0, plus model-card conditions | `v4` (4.51.3) | one T4 | 1,536 |

All four repositories exist, are public and ungated, and have downloadable weights. No arm was dropped or replaced. The verbatim license texts, their sources and flags are in `configs/exp041.json`; the V1 and V3 LICENSE files are also in the overlay.

**Flag in the paper:**
- **V3:** Section 2a allows use "FOR NON-COMMERCIAL PURPOSES ONLY". Its model card says the earlier CC-BY-NC-4.0 label was an error.
- **V4:** its model card asks for "Built with GME" on distributed products. It also asks for a "GME" prefix on the name of any distributed model built with its outputs.
- **E2 (existing):** CC-BY-NC-4.0.

### Image input

| Arm | Formatting | Pixel limits |
| --- | --- | --- |
| V1 | An image-only user message in the model's own chat template; the final `<embedding>` token is pooled. No instruction. | 65,536–262,144. The minimum is the processor's; the maximum is E3's, because the processor's own 16.8 MP is impractical. |
| V2 | E3's exact formatting and instruction ("Represent the emotion a viewer would feel looking at this artwork.") | 4,096–262,144 (E3's) |
| V3 | The model's own image text ("Describe the image."), the retrieval adapter, and the mean over the image span | 3,136–602,112 (the model's) |
| V4 | The official document-side embedding, with the default system prompt ("You are a helpful assistant.") and last-token pooling | 200,704–1,003,520 (the model's 256–1,280 tokens) |

Every text is fixed and language-free. All arms use eval mode, FP16 and their full dimension. V1, V3 and V4 use batch 1, so padding never affects their pooling; V2 keeps EXP-039's batch of 4.

**One deliberate numerical difference from the official code:** pooling and L2 normalization run in FP32, because FP16 sums and norms can overflow. V3's official BF16 autocast becomes FP16, since the T4 has no native BF16. The local comparison with each model's own API is below.

### Candidates and decision

`V*` means every available new arm. There is no weight search and no arm-subset search. The neighborhood correction is unchanged.
- **G1** = 0.5 Fixed Ridge + 0.5 mean(E1, E2, E3, V*)
- **G2** = (Fixed Ridge + round6(mean(E1, E2)) + round6(mean(E3, V*))) / 3
- **G3** = 0.5 Fixed Ridge + 0.5 mean(E3, V*)

The reference is the C2 recomputed in the run on P2 test-like. A candidate is **ACCEPTED** if all of these hold:
- its filtered Contrast gain is above 0;
- it wins at least 3 of 5 filtered folds;
- its full-P2 Contrast does not fall;
- its Macro Log Loss rises by at most 0.001 bits in both scopes.

The highest filtered Contrast wins. Within 0.0005, the simpler candidate wins (G1 < G3 < G2). If none is accepted, the result is NO_GO and the best ZIP is the byte-identical incumbent `62093a31…`.

**Reported, not used for the decision:**
- the bootstrap 95% CI (20,000 draws, seed 204101) and the 5% trim;
- per-arm standalone metrics;
- centered residual correlations with E3 and with Fixed Ridge;
- per-language deltas.

Contrast is a within-painting correlation over languages, so it doesn't exist for a single language. The per-language table therefore gives the deviation correlation and Log Loss deltas.

**Winner's curse:** a lenient rule that picks the best of three correlated candidates on the same paintings overstates the selected candidate's P2 gain. `gates.json` and `decision.json` both carry this note.

## How failures are handled

- **One arm fails:** it becomes `FAILED_OPTIONAL` with its reason, and the other arms continue. This covers its environment build, package versions, snapshot hash, key audit, benchmark, extraction, and a ridge head that doesn't converge in P2.
- **A head fails in the deployment refit:** the result is NO_GO. Dropping that arm would deploy a candidate that P2 never evaluated.
- **A mandatory check fails** (pins, locks, inputs, sealed features, R0 or C2 replay): the run stops after reporting every mandatory and arm result together.
- **The session times out:** this is a resumable stop. It never drops an arm, because that would change `V*`. Sealed feature chunks (64 images each) are reused on resume.
- **The forecast doesn't fit:** the run stops before extraction and reports NO_GO.

**Disk.** The four snapshots total 43.4 GB. Each one is downloaded when needed. If scratch space is short (a 4 GB reserve is kept), idle snapshots are removed and downloaded again later. Only the launcher's own scratch cache can ever be removed. If there still isn't enough space, only that arm fails, with a `DISK` reason.

**Remote code.** V1, V3 and V4 use their repositories' Python code. The model code was read for this handoff (Claude Code, 2026-12-01). One file was only scanned for risky calls: Jina's `qwen2_5_vl.py`, a 133 KB vendored copy of the Hugging Face model. Every executed file is checked against its pinned git blob, and children run with the Hub offline.

## Inputs

| Dataset | File | SHA-256 |
| --- | --- | --- |
| Existing base (exempt) | `exp037_inputs.zip` | `eaf16b9301cb131fbdf61a1b86fb191d3617b2141e39398f0c3b12bcf57ffce2` (manifest `026720f4…`) |
| New overlay | `runs/exp041/handoff/exp041_inputs.zip`, 53,736,598 bytes, 278 files | `9dcc82ae90cf52ce4922c7de4f16862f688ad30ea2c9feaa5268075b20212b68` |
| Overlay manifest | `exp041_manifest.json` | `7e7e25f321d56bab95517dcb2a18c3b55ad5dae9a5446890e8dc0c392bd655e9` |

The worker source is `556174b`, and the notebook is `notebooks/EXP041_Kaggle.ipynb`. The overlay carries the exact EXP-040 overlay's inputs (`67da6ed0…`) without its runtime and key files. It adds the EXP-041 audit files and licenses.

## Owner steps

1. **Upload** `exp041_inputs.zip` as a new private dataset, and attach it together with the EXP-037 input. Select **GPU T4 ×2** and **Internet on**.
2. **Smoke.** Keep `SMOKE_ONLY = True`, set `AUTHORIZE_RUN = True`, and click **Run All**. It builds four environments, downloads about 43 GB, replays R0 and C2, and runs 32 images twice through each arm. Its duration has not been measured. Send back `exp041_smoke.json`; it contains:
   - each arm's state and reason, environment versions and key audit;
   - determinism, throughput, peak VRAM per GPU, and the devices of the inputs, hidden states and outputs;
   - the Evaluation-day extraction times and the full-run forecast.
3. **Full run.** Do this only after reviewing the smoke: check each arm's state and that `forecast.fits_session` is true. Set `SMOKE_ONLY = False` and click **Run All** once. Save `exp041_results.zip`, `exp041_best_submission.zip` and their `.sha256` files, or `exp041_diagnostic.zip`. To resume, use `exp041_progress.zip`.

## RTX 4060 checks (checklist item 9)

These ran on the owner's RTX 4060 Laptop GPU (8 GB), with real training images and the pinned versions for each environment. V1, V3 and V4 were loaded from folders holding **only the pinned files**, verified by hash as on Kaggle. Receipts are in `runs/exp041/local_gpu/`.

### V1, V3 and V4: 4 images, two passes

| Arm | Precision | Two passes | Peak VRAM allocated | All devices | Cosine with the official API | Max difference |
| --- | --- | --- | ---: | --- | --- | ---: |
| V4 | **FP16** | bitwise equal | 4.55 GB | `cuda:0` | 1.0000 | 4.1e-5 |
| V1 | NF4 (path test only) | bitwise equal | 4.97 GB | `cuda:0` | 1.0000 | 3.0e-5 |
| V3 | NF4 (path test only) | bitwise equal | 4.51 GB | `cuda:0` | 0.9991–0.9998 | 3.3e-3 |

- **8 GB is not enough for V1 or V3 in FP16,** so they used NF4, for this path test only. **Their FP16 behavior is untested until the Kaggle smoke.** The smoke checks that outputs are finite and that the two passes agree. NF4 speeds say nothing about T4 speed.
- **The API comparison** uses the same loaded weights. V3's gap is expected: it compares FP16 autocast with the official BF16 autocast. The comparison ran on the full snapshots, before the pinned-files-only runs.
- **V1:** the pooled token is `<embedding>`, as intended.
- **V3:** all 1,518 adapter tensors loaded, and all 253 retrieval `lora_B` tensors match the saved file and are nonzero.
- **V4 was also run through the real `Backend`:** version check, snapshot verification, its own interpreter, sealed chunks, then reload. Two separate processes gave bitwise-identical features for 8 images.

**Failure found and fixed:** the first V3 load failed because `flash_attn` is not installed. The pinned `config.json` asks for `flash_attention_2`. When the class loads that config itself, the request overrides the code's own SDPA fallback. The encoder now passes the config as an object, as the documented `AutoModel` route does, and checks that SDPA is in use.

### V2 path: Qwen3-VL-Embedding-2B split across `cuda:0` and the CPU

A plain `device_map` with `cpu` entries only offloads weights: accelerate still runs those layers on the GPU. The test therefore uses `dispatch_model(..., main_device="cpu")`, which really runs them on the CPU. The tolerance was fixed before the run: cosine ≥ 0.999 and max difference ≤ 5e-3 against the single-GPU embeddings of the same 4 images.

| Case | Inputs → hidden state | Min cosine | Max difference | Old `last_token` |
| --- | --- | ---: | ---: | --- |
| A: last 4 layers and the norm on the CPU | `cuda:0` → `cpu` | 0.999999 | 4.2e-4 | **Fails with EXP-039's device error** |
| B: input embedding on the CPU | `cpu` → `cuda:0` | 1.0 | 0 | Works (CPU indices are allowed) |

Both cases pass. `last_token` now builds its indices on the hidden state's device. Inputs go to the device that runs the input embedding. These were the only two device assumptions in our code around the forward pass: after pooling, the result goes straight to FP32 normalization and then to the CPU. Peak VRAM was 4.29 GB. **The 8B model itself on two T4s is untested until the smoke.**

In the first attempt, case B's device map separated the 2B's tied `lm_head` from its input embedding. That was a mistake in the test, not in the encoder; the 8B's head isn't tied.

## Pre-upload checklist evidence

| Item | Evidence |
| --- | --- |
| 1 No nested archives | The packager encodes or refuses them and rechecks every written member. Tested with a simulated recursive expansion. |
| 2 Generated pins | `prepare_exp041_pins.py` (Hub API, git blobs, safetensors headers) and `make_exp041_config.py`. V2's pins must equal EXP-039's. |
| 3 Measured tolerances | The unchanged `replay_tolerance`; gates use the on-platform C2. |
| 4 Preflight from the exact ZIP | Windows, both layouts: below. **The Linux run is pending on the analysis side.** |
| 5 Collect-all Validate | Mandatory and per-arm checks are reported in one pass. |
| 6 Optional never kills the core | Each failure type above is tested on its own, as is the case where all arms fail. |
| 7 Single relay | Same launcher and `stream` as EXP-040. |
| 8 CPU key audit | Below. |
| 9 Real hardware and `SMOKE_ONLY` | The RTX 4060 checks above. The two-T4 paths run first in the smoke. |
| 10 Rerun only with value | A failed arm does not by itself justify a rerun. |
| 11 Entrypoint dry run | Runs in tests and for each preflight layout, with real subprocesses. Each child reports the interpreter it was given; a misrouted arm or the EXP-040 `Backend` bug makes the dry run fail. |

### Key audits (meta device, each in its own environment)

| Arm | Class | Checkpoint / class names | Only difference |
| --- | --- | --- | --- |
| V1 | `WeMMEmbedding` | 724 / 724 | none |
| V2 | `Qwen3VLForConditionalGeneration` | 749 / 750 | `lm_head.weight` (untied and never used; the EXP-039 allowance) |
| V3 | `JinaEmbeddingsV4Model` | 826 / 827, plus 1,518 / 1,518 adapter tensors | tied `lm_head.weight` |
| V4 | `GmeQwen2VL` | 729 / 729 | none |

The packaged records hold the class names built by each environment. On Kaggle, Validate rebuilds the classes live and requires an exact match, then checks the downloaded tensor names too. `cpu-validate` also rebuilds the V1, V3 and V4 classes live when given `--interpreters`. Without that option it compares only the records, and it always builds V2's class live.

### Environment locks

`uv 0.9.11`, the version the launcher uses, resolved the V1, V3 and V4 locks for Linux x86-64 and Python 3.12.10. They keep the main lock's torch, torchvision, numpy and pillow; the main lock is unchanged. A dry-run install confirmed that all 176 pinned entries (71 + 53 + 52) have Linux wheels. **The locks have not been installed on Linux.** The RTX 4060 checks used the same package versions on Windows, plus bitsandbytes for NF4.

## Windows preflight (both layouts, 2026-12-01)

`scripts/linux_preflight.py --experiment exp041 --allow-non-linux --interpreters …` ran on Windows 11 from the packaged overlay's own runtime (`556174b`). It used the notebook's `locate` code on the intact ZIP and on a simulated recursive Kaggle expansion. **Both layouts PASS:**
- **`cpu-validate`:**
  - All 46 R0/C2 tolerance checks pass; the worst difference is 0.40 of its threshold. The checks are not bit-exact, as expected between Windows and the Linux-built references.
  - The pins and lock files match.
  - All four key audits pass, each with its class **rebuilt live in its own environment**.
- **Entrypoint dry run:** the real `run --smoke` entrypoint and the real `Backend` went through Setup → Validate (including the real R0 and C2 replays) → Smoke → Benchmark.
  - Real child processes ran V1, V3 and V4 in their own environments with one visible GPU each, and V2 in the main one with both GPUs visible.
  - Only `nvidia-smi`, the snapshot download, the main process's package version lookup and the child bodies were stubbed. Every interpreter in the dry run is the same Python with a marker, so this checks the routing, not the real environments.

Receipt: `runs/exp041/handoff/windows_preflight.json` (`b86f1532f54dbad436332da868432e46790a2beb7a78cf8511600b6ea0d156a5`).

**For the Linux preflight**, run `scripts/linux_preflight.sh OVERLAY HANDOFF BASE OUT exp041`. It compares V1, V3 and V4 with the recorded class names. To rebuild them live, run `linux_preflight.py` directly with an `--interpreters` table for environments built from the three locks. That would also be the first real Linux install of those locks.

## Tests

`python -m pytest -q`: 534 passed, 6 skipped. The EXP-041 file has 52 tests, all passing. One of them moves tensors between a real GPU and the CPU, and is skipped on machines without a GPU.
