#!/usr/bin/env python3
"""Generate configs/exp043.json by code.

Inherited or measured; only the pre-registered EXP-043 protocol is written here:
- every EXP-042 key (arms, V2 reuse, blends, replay tolerances, references, runtime) comes from configs/exp042.json;
- the reused EXP-042 outputs (P2 OOF, Development predictions, run.json, the B2_K1 ZIP e7a48d8f) are hashed from the
  EXP-042 results ZIP and checked against its export manifest and the EXP-042 closure audit;
- the pinned EXP-036/037 worker files are hashed here and must equal the EXP-037 base dataset's runtime copy;
- the SigLIP2 and Qwen3-VL-4B snapshot pins come from configs/exp036.json and configs/competition_semantic_vlm.json;
  the Qwen3-VL-8B-Instruct pins were read from the Hugging Face API at a fixed revision (listed below).
"""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from st3.exp038_io import check_config_pins  # noqa: E402

REUSED = {"p2/oof.csv": "exp042/p2_oof.csv",
          "development/predictions.csv": "exp042/development_predictions.csv",
          "run.json": "exp042/run.json",
          "exp042_best_submission.zip": "exp042/best_submission.zip"}
BEST_SHA256 = "e7a48d8f9fa0189dbd1714771fe9f7114985bb5cfcb5c39cb125161b02736d6e"
# EXP-042 wrote its ZIP member with the wall-clock time and mode 0o600; recorded so the deterministic writer can
# rebuild that container byte for byte (tests/test_exp043.py and Validate's b2_k1_replay).
LEGACY_MEMBER = {"date_time": [2026, 12, 3, 10, 15, 54], "mode": "600"}

# Pinned worker code: this runtime == the EXP-037 base dataset's runtime copy == the pin.
WORKER_FILES = ("scripts/run_exp036.py", "scripts/run_exp037.py", "src/st3/exp036.py", "src/st3/exp036_io.py",
                "src/st3/exp036_train.py", "src/st3/exp037.py", "src/st3/exp037_runtime.py", "src/st3/exp037_io.py",
                "src/st3/competition_semantic_recovery.py", "src/st3/competition_semantic_generation.py",
                "src/st3/competition_direct_qwen.py", "src/st3/competition_semantic_vlm.py", "src/st3/siglip2.py",
                "src/st3/data.py", "src/st3/metrics.py", "configs/exp036.json", "configs/exp037.json",
                "configs/competition_semantic_vlm.json", "configs/st3.json")
# EXP-038 code that trained the deployed CS-CVA-3 seeds; not in the EXP-037 base, so pinned against this runtime.
RUNTIME_ONLY_FILES = ("src/st3/exp038_cscva.py",)

QWEN8B = {
    "model": "Qwen/Qwen3-VL-8B-Instruct",
    "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
    "license": "Apache-2.0",
    "weights_sha256": {
        "model-00001-of-00004.safetensors": "d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa",
        "model-00002-of-00004.safetensors": "8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5",
        "model-00003-of-00004.safetensors": "83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192",
        "model-00004-of-00004.safetensors": "0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5"},
    "metadata_git_blobs": {
        "README.md": "06fb2c8220b4fb51ccca87dd694ef9d240c36745",
        "chat_template.json": "1081bacf1af7c7c6de4a585ce02cd0fd34e382da",
        "config.json": "0e2df614c5fe1ad2b6b540c8625bebf2d7ec43ca",
        "generation_config.json": "e116347d7ef42621c7a5957f82c015c38d939c1f",
        "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
        "model.safetensors.index.json": "5857ec62530eb589b1876034dd5386f1d98131a6",
        "preprocessor_config.json": "2ea84a437d448ff71b08df68fdd949d5cc4ebb64",
        "tokenizer.json": "c6cc1014128b19d1fc46b1d30a23e3b1d35db421",
        "tokenizer_config.json": "d3d3763207692c78780f4bf42d4dadf49a5c8012",
        "video_preprocessor_config.json": "3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe",
        "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569"},
    "download_bytes": 17_600_000_000}

ROWS = {"W0": {"K": 0.6, "CSCVA3": 0.2, "C6": 0.2, "nested": True,
               "formula": "round6(0.8 x round6(0.75 K + 0.25 CS-CVA-3) + 0.2 C6): B2, exactly the EXP-042 recipe"},
        "W1": {"K": 1.0, "CSCVA3": 0.0, "C6": 0.0},
        "W2": {"K": 0.8, "CSCVA3": 0.0, "C6": 0.2},
        "W3": {"K": 0.8, "CSCVA3": 0.2, "C6": 0.0},
        "W4": {"K": 0.8, "CSCVA3": 0.1, "C6": 0.1},
        "W5": {"K": 0.7, "CSCVA3": 0.15, "C6": 0.15},
        "W6": {"K": 0.5, "CSCVA3": 0.25, "C6": 0.25}}


def sha_bytes(content):
    return hashlib.sha256(content).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def reused_pins(results_zip, audit, best_sha=BEST_SHA256):
    if sha_file(results_zip) != audit["files"]["exp042_results.zip"]["sha256"]:
        raise ValueError("EXP-042 results ZIP differs from the closure audit")
    if audit["files"]["exp042_best_submission.zip"]["sha256"] != best_sha:
        raise ValueError("The EXP-042 best ZIP in the closure audit is not e7a48d8f")
    pins = {}
    with ZipFile(results_zip) as z:
        manifest = json.loads(z.read("export_manifest.json"))
        for source, target in REUSED.items():
            content = z.read(source)
            if sha_bytes(content) != manifest["files"][source]:
                raise ValueError(f"EXP-042 results member differs from its export manifest: {source}")
            pins[target] = sha_bytes(content)
    if pins["exp042/best_submission.zip"] != best_sha:
        raise ValueError("The reused B2_K1 ZIP is not e7a48d8f")
    return pins


def base_runtime_reader(base_zip):
    """rel -> bytes of the EXP-037 base dataset's runtime copy."""
    z = ZipFile(base_zip)
    prefix = next(n for n in z.namelist() if n.endswith("/runtime/scripts/run_exp037.py"))[:-len("scripts/run_exp037.py")]
    return lambda rel: z.read(prefix + rel)


def worker_pins(read_base_runtime):
    files = {}
    for rel in WORKER_FILES:
        mine, archived = sha_file(ROOT / rel), sha_bytes(read_base_runtime(rel))
        if mine != archived:
            raise ValueError(f"Worker file differs from the EXP-037 base runtime: {rel}")
        files[rel] = mine
    return {"files_sha256": files,
            "runtime_only_sha256": {rel: sha_file(ROOT / rel) for rel in RUNTIME_ONLY_FILES},
            "rule": "hash-verified at Validate: runtime == EXP-037 base runtime == pin (runtime-only files: "
                    "runtime == pin); the fold trainers call this code unchanged and change only the training "
                    "painting list and the output location"}


def snapshots(exp036, vlm):
    return {"SIGLIP2": {"model": exp036["model"], "revision": exp036["revision"], "license": "Apache-2.0",
                        "weights_sha256": exp036["weights"], "metadata_git_blobs": exp036["metadata_git_blobs"],
                        "source": "configs/exp036.json"},
            "QWEN4B": {"model": vlm["model"], "revision": vlm["revision"], "license": vlm["license"],
                       "weights_sha256": vlm["weight_sha256"], "metadata_git_blobs": vlm["git_blobs"],
                       "source": "configs/competition_semantic_vlm.json"},
            "QWEN8B": QWEN8B | {"source": "Hugging Face API at the pinned revision (2026-12-03)"}}


def build(exp042, exp036, vlm, read_base_runtime, handoff42, overlay42, results_zip, audit, best_sha=BEST_SHA256,
          legacy=LEGACY_MEMBER):
    if sha_file(overlay42) != handoff42["archive_sha256"]:
        raise ValueError("EXP-042 overlay ZIP differs from its handoff receipt")
    old = copy.deepcopy(exp042)
    decision = {"reference": "W0", "rule": "score-first (EXP-043 prompt section 4)",
                "minimum_fold_wins": 3, "maximum_log_loss_delta": 0.001, "tie_tolerance": 0.0005,
                "bootstrap_seed": 204301, "bootstrap_draws": 20000, "trim_fraction": 0.05,
                "replaces_W0_if": "highest filtered row: filtered Contrast delta > 0; >= 3/5 filtered fold wins; "
                                  "full Contrast delta >= 0; Macro Log Loss delta <= +0.001 in both scopes",
                "ties": "within 0.0005 of W0 keep W0; rows within 0.0005 of each other: fewer components, then "
                        "closer to W0 (L1 over the three weights)",
                "report_only": ["bootstrap 95% CI", "5% trim", "per-language deltas", "nested cross-fit",
                                "component standalone metrics", "centred residual correlations vs K",
                                "Development scores of every row"]}
    config = {key: old[key] for key in ("eligibility", "arms", "environments", "parallel", "disk", "chunk_items",
                                        "evaluation_day_images", "replay_tolerance", "blends", "mix", "similarity",
                                        "runtime", "test_like_excluded", "v2_replay", "smoke", "live_check")} | {
        "experiment": "EXP-043",
        "title": "B2 wrapper on P2 (CS-CVA-3 and C6 out-of-fold), V2 head regularization, deterministic ZIPs",
        "owner_approval": "2026-12-03",
        "candidates": {"K1": ["V2"]},
        "selectable": [],
        "gate": old["gate"],
        "diagnostic_seed": 204302,
        "rows": ROWS,
        "decision": decision,
        "k1r": {"factors": [0.25, 0.5, 1.0, 2.0, 4.0], "inner_folds": 4, "inner_seed": 204310,
                "criterion": "pooled filtered Contrast of K1 = round6(0.5 FR + 0.5 V2) + neighbourhood correction "
                             "over the inner query sets",
                "strength": "the V2 Track 1 ridge 1/(reference_c x votes) times the factor (reference_c / factor); "
                            "Fixed Ridge and everything else unchanged",
                "deployment": "median of the five outer-fold choices",
                "ties": "closest to 1, then stronger",
                "gate_vs_K1": "filtered delta > 0; >= 3/5 folds; full delta >= 0; LL <= +0.001 in both scopes"},
        "c6_gate": {"rule": "GO only if the selected row gives C6 >= 0.10 and removing C6 (K absorbs its weight) "
                            "costs >= 0.001 filtered Contrast with >= 3/5 fold wins",
                    "minimum_weight": 0.10, "minimum_cost": 0.001, "minimum_fold_wins": 3},
        "plausibility": {"minimum_full_contrast": 0.40,
                         "rule": "a component whose standalone pooled full P2 Contrast < 0.40 is FAILED_OPTIONAL"},
        "oof": {"cscva_seeds": [203036, 203836, 203936], "cscva_freeze_epoch": 5, "cscva_schedule_epochs": 6,
                "c6_stops": {"A": 4, "B": 6, "C": 6}, "c6_schedule_epochs": {"A": 4, "B": 6, "C": 8},
                "microbatch": 4, "effective_batch": 8, "epoch_selection": False,
                "rule": "exact EXP-036/037 recipes; only the training painting list (P2 fold training paintings) "
                        "and the output location change; held-out paintings are absent from the training list, "
                        "caption targets, normalization statistics and sampler; each fold sealed immediately"},
        "captions": {"minimum_cosine": 0.99999, "bitwise_on_kaggle": False,
                     "rule": "the unchanged EXP-036 text teacher's raw sums, re-centred per fold on fold training "
                             "rows only; on all training rows they must reproduce the sealed targets.npz (mask "
                             "equal, min cosine >= minimum_cosine; bitwise reported)"},
        "snapshots": snapshots(exp036, vlm),
        "worker_pins": worker_pins(read_base_runtime),
        "smoke": old["smoke"] | {"fold": 1, "steps": 16, "passes": 2, "limit_seconds": 2400},
        "c6_8b": {"qwen_width": 4096, "qwen_layers": 36, "steps": 16, "gpus": 1,
                  "two_t4_split": "not measured: the C6 recipe loads Qwen with device_map {'': 0} "
                                  "(competition_semantic_vlm.load_model), so a two-T4 split would change the recipe",
                  "role": "price only (smoke); no 8B training in EXP-043"},
        "forecast": {"setup_seconds": 600, "validate_seconds": 1500, "benchmark_seconds": 2400,
                     "captions_seconds": 900, "cpu_seconds": 3600, "export_seconds": 600,
                     "cscva_overhead_seconds": 180, "prediction_speedup": 3.0, "c6_overhead_seconds": 300,
                     "c6_stage_rate_ratio_to_C": {"A": 2.16 / 2.11, "B": 2.51 / 2.11, "C": 1.0},
                     "c6_prediction_paintings_per_second": 2.0,
                     "source": "stage ratios from the EXP-037 measured rates (A 2.16, B 2.51, C 2.11 paintings/s); "
                               "CPU seconds from EXP-042 (P2 611 s) plus K1r inner CV; everything else a prior "
                               "that the smoke replaces with measured rates"},
        "reuse": old["reuse"] | {"exp042": {
            "files_sha256": reused_pins(results_zip, audit, best_sha), "best_submission": "exp042/best_submission.zip",
            "best_sha256": best_sha, "legacy_member": legacy,
            "exp042_results_zip_sha256": audit["files"]["exp042_results.zip"]["sha256"],
            "rule": "never recomputed; verified at Validate (file hashes; K1 replay; W0 member equals e7a48d8f)"}},
        "dependencies": old["dependencies"] | {
            "C6-8B": "Qwen3-VL-8B-Instruct, Apache-2.0 (price probe only; UNCONFIRMED_QWEN_ST3 applies)"},
        "budget": {"session_hours": 10.5, "persistence_reserve_seconds": 1200, "forecast_margin": 1.15,
                   "progress_interval_seconds": 900,
                   "on_forecast_over": "start no GPU job that cannot finish; export sealed jobs (Session A/B)"},
        "references": old["references"] | {"exp042_overlay_zip_sha256": handoff42["archive_sha256"],
                                           "exp042_overlay_manifest_sha256": handoff42["manifest_sha256"]},
    }
    check_config_pins(config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runs = ROOT.parents[1] if ROOT.parent.name == "exp043" else ROOT / "runs"
    parser.add_argument("--exp037-base", type=Path, default=runs / "exp037/handoff/exp037_inputs.zip")
    parser.add_argument("--exp042-overlay", type=Path, default=runs / "exp042/handoff/exp042_inputs.zip")
    parser.add_argument("--exp042-handoff", type=Path, default=runs / "exp042/handoff/exp042_handoff.json")
    parser.add_argument("--exp042-results", type=Path, default=runs / "exp042/closure/exp042_results.zip")
    parser.add_argument("--exp042-audit", type=Path, default=runs / "exp042/closure/audit.json")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/exp043.json")
    args = parser.parse_args()

    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    config = build(read(ROOT / "configs/exp042.json"), read(ROOT / "configs/exp036.json"),
                   read(ROOT / "configs/competition_semantic_vlm.json"), base_runtime_reader(args.exp037_base),
                   read(args.exp042_handoff),
                   args.exp042_overlay, args.exp042_results, read(args.exp042_audit))
    args.output.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
