#!/usr/bin/env python3
"""Generate configs/exp041.json by code.

E1/E2/E3 pins, carried-artifact hashes and reference pins come from the committed EXP-040 config; the EXP-040
overlay hashes are measured; every new-model pin, size and license text comes from ``prepare_exp041_pins.py``;
environment pins are parsed from the committed lock files. Only the pre-registered protocol is written here.
"""

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from st3.exp038_io import check_config_pins  # noqa: E402

PROBED = {"main": ("torch", "torchvision", "transformers", "tokenizers", "numpy", "pillow", "safetensors",
                   "huggingface-hub", "accelerate", "qwen-vl-utils"),
          "v1": ("torch", "torchvision", "transformers", "tokenizers", "numpy", "pillow", "safetensors",
                 "huggingface-hub", "accelerate", "qwen-vl-utils"),
          "v3": ("torch", "torchvision", "transformers", "tokenizers", "numpy", "pillow", "safetensors",
                 "huggingface-hub", "accelerate", "peft"),
          "v4": ("torch", "torchvision", "transformers", "tokenizers", "numpy", "pillow", "safetensors",
                 "huggingface-hub", "accelerate")}
LOCKS = {"main": ("requirements-exp035-kaggle.lock.txt", "requirements-exp036-kaggle.txt",
                  "requirements-exp038-kaggle.txt"),
         "v1": ("requirements-exp041-v1-kaggle.lock.txt",), "v3": ("requirements-exp041-v3-kaggle.lock.txt",),
         "v4": ("requirements-exp041-v4-kaggle.lock.txt",)}
NUMERICS = ("FP16 forward in eval mode under inference_mode; pooling and L2 normalization in FP32; full "
            "dimension (no MRL truncation)")


def text_sha(path):
    """SHA-256 of a text file with LF line endings (git may check it out with CRLF on Windows)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def locked(names, root=ROOT):
    pins = {}
    for name in names:
        for line in (root / name).read_text(encoding="utf-8").splitlines():
            match = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s;#\\]+)", line)
            if match:
                pins[re.sub(r"[-_.]+", "-", match.group(1)).lower()] = match.group(2)
    return pins


def environments(root=ROOT):
    out = {}
    for name, files in LOCKS.items():
        pins = locked(files, root)
        out[name] = {"locks": list(files), "lock_text_sha256": {f: text_sha(root / f) for f in files},
                     "packages": {package: pins[package] for package in PROBED[name]}}
    return out


def between(text, start, stop):
    """The verbatim part of ``text`` from ``start`` up to ``stop`` (both must occur; ``stop`` is excluded)."""
    begin = text.index(start)
    return text[begin:text.index(stop, begin + len(start))].strip()


def licenses(pins):
    """Verbatim license statements at the pinned revisions, and a flag for the paper."""
    readme = {arm: (pins / arm / "files/README.md").read_text(encoding="utf-8") for arm in ("V1", "V3", "V4")}
    files = {arm: (pins / arm / "files/LICENSE").read_text(encoding="utf-8") for arm in ("V1", "V3")}
    return {
        "V1": {"license": "Apache-2.0", "license_flag": "permissive",
               "license_verbatim": between(files["V1"], "WeMM-Embedding-4B is licensed under", "Terms of Apache-2.0:"),
               "license_source": "LICENSE at the pinned revision (model card: license other, license_name "
                                 "apache-2.0); its only listed third-party component is Qwen3.5-4B (Apache-2.0)",
               "license_file_sha256": sha_file(pins / "V1/files/LICENSE")},
        "V2": {"license": "Apache-2.0", "license_flag": "permissive", "license_verbatim": "license: apache-2.0",
               "license_source": "model card metadata at the pinned revision (the repository has no LICENSE file)"},
        "V3": {"license": "Qwen RESEARCH LICENSE AGREEMENT", "license_flag": "non_commercial_research",
               "license_verbatim": files["V3"],
               "license_statement_verbatim": between(readme["V3"], "This model was initially released under",
                                                     "## Contact"),
               "license_source": "full LICENSE file and the model card's License section at the pinned revision",
               "license_notes": "Section 2a grants use FOR NON-COMMERCIAL PURPOSES ONLY, which the agreement defines "
                                "as research or evaluation. Flag it in the paper. Sections 3 and 4b set conditions "
                                "for redistributing the materials and for distributing models built with their "
                                "outputs.",
               "license_file_sha256": sha_file(pins / "V3/files/LICENSE")},
        "V4": {"license": "Apache-2.0, with model-card conditions", "license_flag": "permissive_with_conditions",
               "license_verbatim": "license: apache-2.0",
               "license_statement_verbatim": between(readme["V4"], "## Redistribution and Use", "## Cloud API"),
               "license_source": "model card metadata and its 'Redistribution and Use' section at the pinned "
                                 "revision (the repository has no LICENSE file)",
               "license_notes": "Beyond Apache-2.0, the card asks for 'Built with GME' on distributed products, and "
                                "for a 'GME' prefix on the name of any distributed model built with its outputs."}}


def new_arms(pins, e5):
    read = {arm: json.loads((pins / arm / "pins.json").read_text(encoding="utf-8")) for arm in ("V1", "V2", "V3", "V4")}
    for key in ("model", "revision", "weights_sha256", "metadata_git_blobs"):
        if read["V2"][key] != e5[key]:
            raise ValueError(f"V2 {key} differs from the EXP-039 E5 pin")
    terms = licenses(pins)
    specs = {
        "V1": {"kind": "wemm", "environment": "v1", "placement": "single", "width": 2560, "batch": 1,
               "attention": "sdpa", "dtype": "float16", "instruction": None, "min_pixels": 65536,
               "max_pixels": 262144,
               "input": "An image-only user message in the model's own chat template, whose final <embedding> token "
                        "is pooled (documented image usage; it needs no text). Minimum pixels are the pinned "
                        "processor's. The processor's 16.8 MP maximum is impractical, so the maximum is E3's."},
        "V2": {k: v for k, v in e5.items() if k not in ("single_gpu_fallback", "change_vs_E3", "license")} | {
               "environment": "main", "placement": "two_gpu",
               "input": "E3's exact formatting, instruction and pixel limits (EXP-039 E5); only the model size changes"},
        "V3": {"kind": "jina_v4", "environment": "v3", "placement": "single", "width": 2048, "batch": 1,
               "attention": "sdpa", "dtype": "float16", "task": "retrieval",
               "instruction": "Describe the image.", "min_pixels": 3136, "max_pixels": 602112,
               "input": "The model's own process_images text (fixed, language-free), the retrieval adapter and the "
                        "single-vector embedding (mean over the image span); pinned processor pixel limits. FP16 "
                        "autocast replaces the official BF16 autocast, which the T4 does not support natively."},
        "V4": {"kind": "gme", "environment": "v4", "placement": "single", "width": 1536, "batch": 1,
               "attention": "sdpa", "dtype": "float16", "instruction": "You are a helpful assistant.",
               "min_pixels": 256 * 28 * 28, "max_pixels": 1280 * 28 * 28,
               "input": "The official document-side image embedding (is_query=False, so the default system prompt) "
                        "with the model's own 256-1280 image-token limits and last-token pooling"}}
    out = {}
    for arm, spec in specs.items():
        pin = read[arm]
        out[arm] = spec | {"numerics": NUMERICS} | {k: pin[k] for k in (
            "model", "revision", "weights_sha256", "metadata_git_blobs", "download_bytes")} | terms[arm]
        out[arm]["card_license"] = pin["card_license"]
        out[arm]["readme_git_blob"] = pin["readme_git_blob"]
    return out


def build(exp040, exp039, pins, overlay40, handoff40, root=ROOT):
    if sha_file(overlay40) != handoff40["archive_sha256"]:
        raise ValueError("EXP-040 overlay ZIP differs from its handoff receipt")
    old = copy.deepcopy(exp040)
    e5 = exp039["arms"]["E5"] if "kind" in exp039["arms"]["E5"] else exp039["arms"]["E3"] | exp039["arms"]["E5"]
    base = {arm: old["arms"][arm] for arm in ("E1", "E2", "E3")}
    base["E1"]["license_flag"] = base["E3"]["license_flag"] = "permissive"
    base["E2"]["license_flag"] = "non_commercial"
    config = {
        "experiment": "EXP-041",
        "title": "Multi-family frozen VLM-embedding ensemble (score-first)",
        "owner_approval": "2026-12-01",
        "eligibility": old["eligibility"],
        "arms": base | new_arms(pins, e5),
        "environments": environments(root),
        "chunk_items": 64,
        "candidates": {
            "C2": ["E1", "E2", "E3"],
            "G1": "0.5 * Fixed Ridge + 0.5 * mean(E1, E2, E3, V*)",
            "G2": "(Fixed Ridge + round6(mean(E1, E2)) + round6(mean(E3, V*))) / 3, round6 (as EXP-039 D4)",
            "G3": "0.5 * Fixed Ridge + 0.5 * mean(E3, V*)",
            "V*": "every available new arm of V1, V2, V3, V4; no weight search and no arm-subset search"},
        "gate": {"reference": "C2", "rule": "score-first (owner, 2026-12-01)", "minimum_fold_wins": 3,
                 "maximum_log_loss_delta": 0.001, "tie_tolerance": 0.0005, "simplicity": ["G1", "G3", "G2"],
                 "accepted_if": "filtered Contrast delta > 0; >= 3/5 filtered fold wins; full Contrast delta >= 0; "
                                "Macro Log Loss delta <= +0.001 bits in both scopes",
                 "report_only": ["painting-paired bootstrap 95% CI", "5% trim"],
                 "bootstrap_seed": 204101, "bootstrap_draws": old["gate"]["bootstrap_draws"],
                 "trim_fraction": old["gate"]["trim_fraction"]},
        "diagnostic_seed": 204102,
        "smoke": {"images": 32, "passes": 2, "maximum_pass_difference": 1e-3},
        "parallel": {"max_gpus": 2, "rule": "single-GPU arms run as a queue, one child per GPU; V2 then uses both "
                                            "GPUs alone"},
        "disk": {"reserve_bytes": 4_000_000_000, "rule": "a snapshot is downloaded when needed; if the scratch disk is "
                                                         "short, idle EXP-041 snapshots are removed and downloaded "
                                                         "again when needed"},
        "evaluation_day_images": 342,
        "replay_tolerance": old["replay_tolerance"], "blends": old["blends"], "mix": old["mix"],
        "similarity": {"candidates": "Fixed Ridge's image encoders plus the candidate's image encoders; each block "
                                     "L2-normalized, concatenated and divided by sqrt(number of blocks)",
                       "R0": old["similarity"]["R0"]},
        "budget": {"session_hours": 10.5, "persistence_reserve_seconds": 1200, "forecast_margin": 1.15,
                   "progress_interval_seconds": 900, "mandatory": ["R0", "C2_replay"],
                   "on_forecast_over": "stop before extraction and report (no protocol shrinking)"},
        "runtime": old["runtime"],
        "references": old["references"] | {"exp040_overlay_zip_sha256": handoff40["archive_sha256"],
                                           "exp040_overlay_manifest_sha256": handoff40["manifest_sha256"]},
        "test_like_excluded": old["test_like_excluded"],
    }
    check_config_pins(config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pins", "exp040-overlay", "exp040-handoff"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "configs/exp041.json")
    args = parser.parse_args()

    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    config = build(read(ROOT / "configs/exp040.json"), read(ROOT / "configs/exp039.json"), args.pins,
                   args.exp040_overlay, read(args.exp040_handoff))
    args.output.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
