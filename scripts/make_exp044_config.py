#!/usr/bin/env python3
"""Generate configs/exp044.json by code.

Inherited or measured; only the pre-registered EXP-044 protocol is written here:
- every EXP-043 key (arms, V2 and EXP-042 reuse, blends, worker pins, snapshot pins, replay tolerances, runtime)
  comes from configs/exp043.json;
- the reused EXP-043 outputs (the sealed P2 folder with C6-4B and CS-CVA-3 OOF and K1, the sealed caption raw sums,
  run.json) are hashed from the EXP-043 results ZIP, checked against its export manifest and the EXP-043 closure
  audit;
- the C6-8B shape keys (decoder width and depth) are derived from the pinned Qwen3-VL-8B-Instruct config.json,
  whose git blob must equal the pin; the Kaggle child checks them again on the downloaded snapshot.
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

LABEL = "CONFIRMED_ELIGIBLE (organizer ruling 2026-12-07)"
# EXP-043 results members reused here -> overlay path. The P2 and captions folders are carried whole so their
# seals verify (a seal lists every file of its folder).
REUSED_PREFIXES = {"p2/": "exp043/p2/", "captions/": "exp043/captions/"}
REUSED_FILES = {"run.json": "exp043/run.json"}

ROWS = {"R0": {"K": 0.6, "CSCVA3": 0.2, "C6": 0.2, "C6_8B": 0.0, "nested": True,
               "formula": "round6(0.8 x round6(0.75 K1 + 0.25 CS-CVA-3) + 0.2 C6-4B): the incumbent B2_K1 "
                          "(e7a48d8f, hosted 0.4799 #1081155), exactly the EXP-042 recipe"},
        "R1": {"K": 0.8, "CSCVA3": 0.0, "C6": 0.2, "C6_8B": 0.0, "note": "= EXP-043 W2 (seen post hoc in EXP-043)"},
        "R2": {"K": 0.8, "CSCVA3": 0.0, "C6": 0.0, "C6_8B": 0.2},
        "R3": {"K": 0.8, "CSCVA3": 0.0, "C6": 0.1, "C6_8B": 0.1},
        "R4": {"K": 0.7, "CSCVA3": 0.0, "C6": 0.15, "C6_8B": 0.15}}


def sha_bytes(content):
    return hashlib.sha256(content).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob(content):
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def reused_pins(results_zip, audit):
    """overlay path -> SHA-256 of every reused EXP-043 results member (checked against the export manifest)."""
    if sha_file(results_zip) != audit["files"]["exp043_results.zip"]["sha256"]:
        raise ValueError("EXP-043 results ZIP differs from its closure audit")
    pins = {}
    with ZipFile(results_zip) as z:
        manifest = json.loads(z.read("export_manifest.json"))
        for name, digest in sorted(manifest["files"].items()):
            target = REUSED_FILES.get(name) or next(
                (dst + name[len(src):] for src, dst in REUSED_PREFIXES.items() if name.startswith(src)), None)
            if target is None:
                continue
            content = z.read(name)
            if sha_bytes(content) != digest:
                raise ValueError(f"EXP-043 results member differs from its export manifest: {name}")
            pins[target] = digest
    for required in ("exp043/p2/C6_oof.csv", "exp043/p2/CSCVA3_oof.csv", "exp043/p2/k1_k1r.csv", "exp043/p2/seal.json",
                     "exp043/captions/raw.npz", "exp043/captions/seal.json", "exp043/run.json"):
        if required not in pins:
            raise ValueError(f"EXP-043 results lack {required}")
    return pins, manifest["identity"]


def calibration(results_zip):
    """EXP-043 C6-4B: the slowest real fold job over its smoke-rate forecast (the same forecast method as here)."""
    with ZipFile(results_zip) as z:
        forecast = json.loads(z.read("budget_plan.json"))["per_job_seconds"]["C6"]
        ran = [r["seconds"] for r in json.loads(z.read("oof_status.json"))["ran"] if r["job"].startswith("C6_fold")]
    return {"real_over_forecast": max(ran) / forecast, "exp043_c6_forecast_seconds": forecast,
            "exp043_c6_real_seconds": sorted(ran)}


def qwen8b_shape(config_json, spec):
    """Decoder width and depth of the pinned 8B, from its config.json (git blob checked against the pin)."""
    if git_blob(config_json) != spec["metadata_git_blobs"]["config.json"]:
        raise ValueError("Qwen3-VL-8B config.json differs from its pinned git blob")
    text = json.loads(config_json)["text_config"]
    return {"qwen_width": int(text["hidden_size"]), "qwen_layers": int(text["num_hidden_layers"])}


def build(exp043, exp037, qwen8b_config_json, handoff43, overlay43, results_zip, audit):
    if sha_file(overlay43) != handoff43["archive_sha256"]:
        raise ValueError("EXP-043 overlay ZIP differs from its handoff receipt")
    old = copy.deepcopy(exp043)
    for key in ("k1r", "c6_gate", "rows", "decision", "c6_8b"):
        old.pop(key)
    pins, identity = reused_pins(results_zip, audit)
    shape = qwen8b_shape(qwen8b_config_json, old["snapshots"]["QWEN8B"])
    decision = {"reference": "R0", "rule": "best passing row (EXP-044 prompt section 3; fixed from EXP-043)",
                "minimum_fold_wins": 3, "maximum_log_loss_delta": 0.003, "tie_tolerance": 0.0005,
                "tie_order": ["R1", "R2", "R3", "R4"],
                "bootstrap_seed": 204401, "bootstrap_draws": 20000, "trim_fraction": 0.05,
                "passes_if": "against R0: filtered Contrast delta > 0; >= 3/5 filtered fold wins; full Contrast "
                             "delta >= 0; Macro Log Loss delta <= +0.003 bits in both scopes",
                "selects": "the passing row with the highest filtered Contrast; rows within 0.0005 of each other "
                           "are tied and R1 < R2 < R3 < R4 (fewer and smaller components) wins; no passing row = "
                           "NO_CHANGE (R0 stays)",
                "log_loss": "a loose safety guard (+0.003 bits), not a decision criterion",
                "report_only": ["painting-paired bootstrap 95% CI vs R0 and vs bare K1", "5% trim",
                                "per-language deltas", "nested cross-fit of this rule",
                                "C6-8B standalone metrics and C6-8B - C6-4B with its CI",
                                "centred residual correlations vs K and vs C6-4B", "Development scores of every row"],
                "winners_curse": "R1 = EXP-043 W2 was seen post hoc in EXP-043, so R1's own evidence carries some "
                                 "selection optimism"}
    config = old | {
        "experiment": "EXP-044",
        "title": "C6 at 8B (out of fold and full data), CS-CVA-3 dropped from the wrapper",
        "owner_approval": "2026-12-18",
        "eligibility": old["eligibility"] | {"label": LABEL},
        "rows": ROWS,
        "decision": decision,
        "plausibility": {"minimum_full_contrast": 0.40,
                         "rule": "C6-8B whose pooled full P2 OOF Contrast < 0.40 is FAILED_OPTIONAL and every row "
                                 "that needs it is dropped (C6-4B scored 0.4463)"},
        "oof": {"folds": [1, 2, 3, 4, 5], "c6_stops": dict(old["oof"]["c6_stops"]),
                "c6_schedule_epochs": dict(old["oof"]["c6_schedule_epochs"]), "microbatch": 4, "effective_batch": 8,
                "epoch_selection": False,
                "full_job": "C6_8B_full: all official training pairs (the 1,571 training paintings, as the "
                            "deployed C6-4B), the sealed TRAIN-only EXP-036 caption targets (training/targets.npz); "
                            "predicts Development and keeps the checkpoint",
                "rule": "exact EXP-037 C6 recipe (NF4 double quantization, FP16 compute, Qwen final-eight-block Q/V "
                        "LoRA, SigLIP2 adapters, losses, schedules, learning rates, seed, microbatch 4 / effective "
                        "8, A4 -> B6 -> C6 with fixed stops); only the Qwen backbone and its derived shape keys "
                        "change. Fold jobs: the EXP-043 fold trainer, training list and fold-only caption targets"},
        "captions": {"source": "exp043/captions (sealed EXP-043 job output: the EXP-036 text teacher's raw sums, "
                               "bitwise reproduction on Kaggle)",
                     "rule": "never recomputed; seal verified at Validate; fold jobs re-centre them on fold "
                             "training rows only"},
        "c6_8b": shape | {"snapshot": "QWEN8B", "qwen_tail": exp037["qwen_tail"],
                          "derived_from": "text_config.hidden_size and text_config.num_hidden_layers of the pinned "
                                          "config.json; checked again in every GPU child on the downloaded snapshot",
                          "unchanged": "every other EXP-037 hyperparameter (configs/exp037.json, pinned)",
                          "gpus_per_job": 1,
                          "probe": "EXP-043 smoke: 6.73 GB peak allocated on one T4, 0.5996x the 4B stage-C rate"},
        "smoke": old["smoke"] | {"fold": 1, "steps": 16, "passes": 2, "inference_images": 32,
                                 "limit_seconds": 3600},
        "forecast": {"setup_seconds": 600, "validate_seconds": 1500, "benchmark_seconds": 900,
                     "cpu_seconds": 1800, "export_seconds": 600, "c6_8b_overhead_seconds": 600,
                     "c6_stage_rate_ratio_to_C": dict(old["forecast"]["c6_stage_rate_ratio_to_C"]),
                     "prediction_paintings_per_second": 1.2,
                     "prior_fold_seconds": 10100, "prior_full_seconds": 14900,
                     "calibration": calibration(results_zip),
                     "source": "EXP-043 smoke: C6-8B stage-C rate 0.5996x C6-4B, projected about 10,100 s per fold "
                               "and 14,900 s for the full-data job; stage ratios from EXP-037; the smoke replaces "
                               "every prior with measured rates; training time is multiplied by the EXP-043 C6-4B "
                               "real/forecast ratio (calibration), then by the budget margin"},
        "reuse": old["reuse"] | {"exp043": {
            "files_sha256": pins, "results_zip_sha256": audit["files"]["exp043_results.zip"]["sha256"],
            "results_identity": identity, "seals": {"exp043/p2": "run", "exp043/captions": "job"},
            "rule": "never recomputed; verified at Validate: file pins, both seals against exp043/run.json, P2 "
                    "keys and folds, K1 equal to the EXP-042 K1"}},
        "dependencies": old["dependencies"] | {
            "C6": f"EXP-037 Qwen3-VL-4B with SigLIP2 ({LABEL})",
            "C6-8B": f"Qwen3-VL-8B-Instruct, Apache-2.0, trained here in the C6 recipe ({LABEL})"},
        "references": old["references"] | {"exp043_overlay_zip_sha256": handoff43["archive_sha256"],
                                           "exp043_overlay_manifest_sha256": handoff43["manifest_sha256"]},
    }
    check_config_pins(config)
    return config


def local_qwen8b_config(spec):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(spec["model"], "config.json", revision=spec["revision"], token=False)).read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runs = ROOT.parents[1] if ROOT.parent.name == "exp044" else ROOT / "runs"
    parser.add_argument("--exp043-overlay", type=Path, default=runs / "exp043/handoff/exp043_inputs.zip")
    parser.add_argument("--exp043-handoff", type=Path, default=runs / "exp043/handoff/exp043_handoff.json")
    parser.add_argument("--exp043-results", type=Path, default=runs / "exp043/closure/exp043_results.zip")
    parser.add_argument("--exp043-audit", type=Path, default=runs / "exp043/closure/audit.json")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/exp044.json")
    args = parser.parse_args()

    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    exp043 = read(ROOT / "configs/exp043.json")
    config = build(exp043, read(ROOT / "configs/exp037.json"), local_qwen8b_config(exp043["snapshots"]["QWEN8B"]),
                   read(args.exp043_handoff), args.exp043_overlay, args.exp043_results, read(args.exp043_audit))
    args.output.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
