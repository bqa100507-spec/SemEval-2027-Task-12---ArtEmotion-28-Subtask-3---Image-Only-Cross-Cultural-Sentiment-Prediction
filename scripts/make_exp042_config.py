#!/usr/bin/env python3
"""Generate configs/exp042.json by code.

Everything is inherited or measured; only the pre-registered protocol is written here:
- E1/E2/E3/V2 specs, the main environment, the replay tolerances and every reference pin come from the committed
  EXP-041 config;
- the EXP-041 overlay hashes are measured;
- the reused V2 feature hashes and the EXP-041 results ZIP hash are read from the EXP-041 closure audit, checked
  against the files themselves and against the prefixes recorded in docs/project_state.md.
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

# Members of the EXP-041 results ZIP that EXP-042 reuses (the V2 cache and the EXP-041 V2 replay references).
REUSED = {"features/V2/features.npz": "exp041/features/V2/features.npz",
          "features/V2/seal.json": "exp041/features/V2/seal.json",
          "p2/oof.csv": "exp041/p2_oof.csv",
          "development/predictions.csv": "exp041/development_predictions.csv",
          "run.json": "exp041/run.json"}
DEPENDENCIES = {
    "Fixed Ridge": "CLIP ViT-B/32 (openai/clip-vit-base-patch32), SigLIP2-Base and CLIP ViT-L/14 image features "
                   "(configs/st3.json, configs/competition_track1.json)",
    "CS-CVA-3": "EXP-036 SigLIP2 So400m with a rank-32 vision LoRA, three seeds (SigLIP2 Apache-2.0 per "
                "docs/exp036_kaggle.md)",
    "C6": "EXP-037 Qwen3-VL-4B with SigLIP2 (Qwen permission for ST3 unconfirmed: UNCONFIRMED_QWEN_ST3)",
    "E2": "MetaCLIP 2 worldwide, CC-BY-NC-4.0 (used by C2, the reference, and by the incumbent)"}


def sha_bytes(content):
    return hashlib.sha256(content).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def reused_pins(results_zip, audit, project_state, width):
    """sha256 of every reused member, checked against the closure audit and the recorded prefixes."""
    if sha_file(results_zip) != audit["files"]["exp041_results.zip"]["sha256"]:
        raise ValueError("EXP-041 results ZIP differs from the closure audit")
    v2 = audit["v2_features"]
    if v2["width"] != width:
        raise ValueError("The reused V2 width differs from the V2 spec")
    for full in (v2["features_npz_sha256"], v2["seal_sha256"]):
        if f"`{full[:8]}…`" not in project_state:
            raise ValueError(f"{full[:8]} is not the hash recorded in docs/project_state.md")
    pins = {}
    with ZipFile(results_zip) as z:
        manifest = json.loads(z.read("export_manifest.json"))
        for source, target in REUSED.items():
            content = z.read(source)
            if sha_bytes(content) != manifest["files"][source]:
                raise ValueError(f"EXP-041 results member differs from its export manifest: {source}")
            pins[target] = sha_bytes(content)
    if pins["exp041/features/V2/features.npz"] != v2["features_npz_sha256"] or \
            pins["exp041/features/V2/seal.json"] != v2["seal_sha256"]:
        raise ValueError("Reused V2 features differ from the closure audit")
    return pins


def build(exp041, overlay41, handoff41, results_zip, audit, project_state):
    if sha_file(overlay41) != handoff41["archive_sha256"]:
        raise ValueError("EXP-041 overlay ZIP differs from its handoff receipt")
    old = copy.deepcopy(exp041)
    arms = {arm: old["arms"][arm] for arm in ("E1", "E2", "E3", "V2")}
    reused = reused_pins(results_zip, audit, project_state, arms["V2"]["width"])
    config = {
        "experiment": "EXP-042",
        "title": "V2-centred blend: Qwen3-VL-Embedding-8B replaces the E-arm mean",
        "owner_approval": "2026-12-02",
        "eligibility": old["eligibility"],
        "arms": arms,
        "environments": {"main": old["environments"]["main"]},
        "reuse": {
            "V2": {"rows": audit["v2_features"]["rows"], "width": audit["v2_features"]["width"],
                   "source": "EXP-041 full run, results ZIP", "files_sha256": reused,
                   "rule": "never re-extracted; verified at Validate (seal hash, file hashes, keys, shape, unit norm)"},
            "exp041_results_zip_sha256": audit["files"]["exp041_results.zip"]["sha256"]},
        "candidates": {"C2": ["E1", "E2", "E3"], "K1": ["V2"], "K2": ["E3", "V2"], "M0": ["E3"]},
        "selectable": ["K1", "K2"],
        "diagnostic_only": ["M0"],
        "gate": {"reference": "C2", "rule": "score-first plus a bootstrap guard (owner, 2026-12-02)",
                 "minimum_fold_wins": 3, "maximum_log_loss_delta": 0.001, "bootstrap_lower_bound_above": 0.0,
                 "tie_tolerance": 0.0005, "simplicity": ["K1", "K2"],
                 "accepted_if": "filtered Contrast delta > 0; >= 3/5 filtered fold wins; full Contrast delta >= 0; "
                                "Macro Log Loss delta <= +0.001 bits in both scopes; filtered painting-paired "
                                "bootstrap 95% lower bound > 0",
                 "report_only": ["5% trim", "M0", "per-language deltas", "Development"],
                 "bootstrap_seed": 204201, "bootstrap_draws": old["gate"]["bootstrap_draws"],
                 "trim_fraction": old["gate"]["trim_fraction"],
                 "why_the_guard": "K1 and K2 were chosen after seeing EXP-041 P2 data (post-hoc mixes)"},
        "diagnostic_seed": 204202,
        "smoke": {"images": 32, "passes": 2, "maximum_pass_difference": old["smoke"]["maximum_pass_difference"]},
        "live_check": {
            "arm": "V2", "maximum_abs_difference": old["smoke"]["maximum_pass_difference"],
            "decides": "original_batches",
            "rule": "V2 split over both T4s, loaded and run live, must reproduce the sealed EXP-041 V2 Development "
                    "rows within the EXP-041 tolerance when each Development image is embedded inside its original "
                    "EXP-041 batch (same neighbours, batch 4); otherwise NO_GO (LIVE_FEATURE_MISMATCH), with every "
                    "report still written",
            "why": "measured on the RTX 4060 with the 2B and the same code (runs/exp042/local_batching.json): "
                   "identical batches repeat bitwise, but batch composition alone moves embeddings by up to "
                   "1.65e-3, above 1e-3; owner decision 2026-12-02",
            "evaluation_day_batches": {
                "order": "image name (the official image file name), ascending", "batch": 4,
                "role": "report only: the Development images embedded the way Evaluation day will (only "
                        "themselves, sorted by image name, batch 4); reported as embedding differences and as the "
                        "change in Development Contrast of K1, K2, B2(K1) and B2(K2) when these features replace "
                        "the sealed ones",
                "negligible_below": 0.001,
                "above": "warning flag only; it does not block the decision"}},
        "v2_replay": {"rule": "the V2 head's P2 OOF and Development predictions must replay EXP-041 within the "
                              "probability tolerance, and exactly on Kaggle (the same platform)",
                      "exact_on": "kaggle"},
        "parallel": {"max_gpus": 2},
        "disk": old["disk"],
        "chunk_items": old["chunk_items"],
        "evaluation_day_images": old["evaluation_day_images"],
        "dependencies": DEPENDENCIES | {
            "K1": "Fixed Ridge + V2 only: no E1/E2, so no CC-BY-NC MetaCLIP 2 in the K1 core; B2(K1) still uses "
                  "CS-CVA-3 and C6 as listed"},
        "replay_tolerance": old["replay_tolerance"], "blends": old["blends"], "mix": old["mix"],
        "similarity": old["similarity"],
        "budget": {"session_hours": 10.5, "persistence_reserve_seconds": 1200, "forecast_margin": 1.15,
                   "progress_interval_seconds": 900, "mandatory": ["R0", "C2_replay", "V2_replay"],
                   "on_forecast_over": "stop before the live check and report (no protocol shrinking)"},
        "runtime": old["runtime"],
        "references": old["references"] | {"exp041_overlay_zip_sha256": handoff41["archive_sha256"],
                                           "exp041_overlay_manifest_sha256": handoff41["manifest_sha256"]},
        "test_like_excluded": old["test_like_excluded"],
    }
    check_config_pins(config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("exp041-overlay", "exp041-handoff", "exp041-results", "exp041-audit"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "configs/exp042.json")
    args = parser.parse_args()

    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    config = build(read(ROOT / "configs/exp041.json"), args.exp041_overlay, read(args.exp041_handoff),
                   args.exp041_results, read(args.exp041_audit),
                   (ROOT / "docs/project_state.md").read_text(encoding="utf-8"))
    args.output.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
