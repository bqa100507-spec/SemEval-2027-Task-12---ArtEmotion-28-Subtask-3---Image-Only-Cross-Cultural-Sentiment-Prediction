#!/usr/bin/env python3
"""Generate configs/exp045.json by code.

Every model setting is inherited from configs/exp044.json (which carries EXP-042/043's) and nothing is tuned here.
New keys: the two training populations, the final formula (EXP-044 R1), the replay and rehearsal rules from the
owner's prompt, the pins of the reused EXP-037 C6-4B bundle, the EXP-044 R1 ZIP and the official val rows, the two
Transformers overlays of the Track 1 feature workers, and the forecast priors measured in EXP-042/043.
"""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from st3.exp038_io import check_config_pins  # noqa: E402

DROPPED = ("rows", "decision", "plausibility", "oof", "c6_8b", "live_check", "gate", "similarity", "v2_replay",
           "candidates", "selectable")
OVERLAYS = {"clip": "requirements-exp045-clip.txt", "siglip2_base": "requirements-exp045-siglip2.txt"}
VAL_FILE = "exp045/val_annotations.csv"


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def text_sha(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").replace("\r\n", "\n").encode()).hexdigest()


def pinned(path):
    lines = [line.split("==") for line in Path(path).read_text(encoding="utf-8").splitlines()
             if "==" in line and not line.startswith("#")]
    return {name.strip(): version.strip() for name, version in lines}


def build(exp044, handoff44, overlay44, bundle37, best44, val_csv, population, root=ROOT):
    if sha_file(overlay44) != handoff44["archive_sha256"]:
        raise ValueError("EXP-044 overlay ZIP differs from its handoff receipt")
    old = copy.deepcopy(exp044)
    rate = old["forecast"]["calibration"]
    for key in DROPPED:
        old.pop(key, None)
    bundle37 = Path(bundle37)
    seal = json.loads((bundle37 / "seal.json").read_text(encoding="utf-8"))
    bundle = {"exp037/c6/seal.json": sha_file(bundle37 / "seal.json")}
    for name, digest in seal["files"].items():
        if sha_file(bundle37 / name) != digest:
            raise ValueError(f"The EXP-037 C6 bundle differs from its seal: {name}")
        bundle[f"exp037/c6/{name}"] = digest
    environments = old["environments"] | {name: {
        "overlay_of": "main", "locks": [file], "lock_text_sha256": {file: text_sha(root / file)},
        "packages": pinned(root / file)} for name, file in OVERLAYS.items()}
    config = old | {
        "experiment": "EXP-045",
        "title": "Final train+val refit of R1 (K1 and C6-4B) and the January inference pipeline",
        "owner_approval": "2026-12-23",
        "candidates": {"K1": ["V2"]},
        "final": {"weights": {"K1": 0.8, "C6": 0.2}, "source": "EXP-044 R1 (locked; nothing is selected here)",
                  "formula": "round6(0.80 * K1 + 0.20 * C6-4B); K1 = round6(0.5 * Fixed Ridge + 0.5 * V2) + "
                             "neighbourhood correction"},
        "population": {"trainonly": population["trainonly"], "trainval": population["trainval"],
                       "rule": "official votes only, at least five binary votes per pair; no duplicate painting, no "
                               "image shared by name or content; train+val allowed for the Evaluation system by the "
                               "organizer ruling of 2026-12-07; Development scores nothing in EXP-045"},
        "captions": {"val": population["captions"], "minimum_cosine": 0.9999,
                     "rule": "EXP-036 text_targets, unchanged, on the train+val panel; the training rows' raw sums "
                             "are checked against the sealed EXP-043 sums"},
        "c6": {"stops": dict(exp044["oof"]["c6_stops"]), "snapshot": "QWEN4B",
               "rule": "exact EXP-037 C6 recipe and seed, fixed stops A4/B6/C6; only the population differs"},
        "replay": {"maximum_abs_difference": 1e-4, "maximum_contrast_difference": 5e-4,
                   "rule": "PASS = bitwise, or max |dp| <= 1e-4 and Development Contrast within 0.0005 of the "
                           "archived C6-4B; FAIL = the primary system uses the archived train-only C6-4B; a K1 "
                           "replay that is not exact on Linux stops the run"},
        "rehearsal": {"maximum_abs_difference": 0.002917, "maximum_contrast_difference": 1e-4, "seed": 204501,
                      "decoy_images": 8, "missing_language_pairs": 12,
                      "rule": "fallback from raw images against the archived EXP-044 R1 Development predictions; the "
                              "tolerance is the largest |dp| the EXP-042 live check measured for Evaluation-day "
                              "batches of K1"},
        "january": {"device": "cuda", "v2_load_seconds": 82.0, "images": 342,
                    "window_utc": ["2027-01-10", "2027-01-16"]},
        "smoke": {"steps": 16, "passes": 2, "inference_images": 32, "images": 32, "maximum_pass_difference": 0.001,
                  "limit_seconds": 3600, "maximum_base_feature_difference": 1e-4},
        "forecast": {"setup_seconds": 900, "validate_seconds": 900, "captions_seconds": 400, "k1_seconds": 900,
                     "rehearsal_seconds": 1200, "export_seconds": 600, "c6_overhead_seconds": 600,
                     "c6_stage_rate_ratio_to_C": old["forecast"]["c6_stage_rate_ratio_to_C"],
                     "calibration": rate["real_over_forecast"],
                     "prior_seconds_per_training_painting": max(rate["exp043_c6_real_seconds"]) / 1068,
                     "source": "EXP-043 C6-4B fold jobs (1,068 training paintings, slowest real job) and its "
                               "real/forecast ratio; EXP-042 V2 load; the smoke replaces the C6 prior"},
        "environments": environments,
        "reuse": old["reuse"] | {
            "exp037_c6": {"files_sha256": bundle, "rule": "the deployed train-only C6-4B bundle"},
            "exp044": {"best_submission": "exp044/best_submission.zip", "best_sha256": sha_file(best44),
                       "rule": "R1 on Development; final_trainonly must equal it byte for byte"},
            "val_annotations": {"file": VAL_FILE, "val_annotations_sha256": sha_file(val_csv)}},
        "references": old["references"] | {"exp044_overlay_zip_sha256": handoff44["archive_sha256"],
                                           "exp044_overlay_manifest_sha256": handoff44["manifest_sha256"]},
    }
    config["disk"] = old["disk"]
    check_config_pins(config)
    return config


def write_val(upstream, destination):
    """The official val rows (all columns the trainer needs), exactly as released."""
    import pandas as pd

    from st3 import data

    frame = pd.read_csv(Path(upstream) / data.ANNOTATIONS, dtype=str, keep_default_na=False)
    clean = data.read_annotations(Path(upstream))
    columns = [*data.ANNOTATION_COLUMNS, "caption"]
    val = frame.loc[frame.split.eq("val"), columns].reset_index(drop=True)
    if not val[data.ANNOTATION_COLUMNS].equals(
            clean.loc[clean.split.eq("val"), data.ANNOTATION_COLUMNS].reset_index(drop=True)):
        raise ValueError("The released val rows need normalisation; the training code expects them as released")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(val.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    return val


def populations(base, val):
    """Exact counts of both populations and the caption case, computed from the official files."""
    import pandas as pd

    from st3 import data
    from st3 import exp045 as plan

    base = Path(base)
    images = json.loads((base / "exp037_manifest.json").read_text(encoding="utf-8"))["images"]
    content = {name: Path(path).stem for name, path in images.items()}
    train = pd.read_csv(base / "training/annotations.csv", dtype=str, keep_default_na=False)
    dev, gold = data.read_dev_input(base), pd.read_csv(base / "scoring/dev_gold.csv")
    keep = ("paintings", "pairs", "train_paintings", "val_paintings", "val_pairs", "languages", "votes")
    alone = plan.population(train, dev, image_sha=content).summary
    both = plan.population(train, dev, val, gold, content)
    decision = plan.caption_decision(val, both.pairs.loc[both.pairs.origin.eq("val")])
    return {"trainonly": {k: alone[k] for k in keep}, "trainval": {k: both.summary[k] for k in keep},
            "captions": decision}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    runs = ROOT.parents[1] if ROOT.parent.name == "exp045" else ROOT / "runs"
    parser.add_argument("--exp044-overlay", type=Path, default=runs / "exp044/handoff/exp044_inputs.zip")
    parser.add_argument("--exp044-handoff", type=Path, default=runs / "exp044/handoff/exp044_handoff.json")
    parser.add_argument("--exp044-best", type=Path, default=runs / "exp044/closure/exp044_best_submission.zip")
    parser.add_argument("--exp037-bundle", type=Path, default=runs / "exp037/deployment/C6")
    parser.add_argument("--base", type=Path, default=runs / "exp044/local/base/exp037_inputs")
    parser.add_argument("--upstream", type=Path, default=runs.parent / "data/upstream")
    parser.add_argument("--val-output", type=Path, default=runs / "exp045/inputs/val_annotations.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/exp045.json")
    args = parser.parse_args()

    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    val = write_val(args.upstream, args.val_output)
    config = build(read(ROOT / "configs/exp044.json"), read(args.exp044_handoff), args.exp044_overlay,
                   args.exp037_bundle, args.exp044_best, args.val_output, populations(args.base, val))
    args.output.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
