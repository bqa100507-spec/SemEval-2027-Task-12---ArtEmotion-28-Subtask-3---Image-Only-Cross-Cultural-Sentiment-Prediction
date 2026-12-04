#!/usr/bin/env python3
"""Build the private EXP-043 overlay beside the existing EXP-037 base dataset (pre-upload checklist).

Contents:
- every input member of the exact EXP-042 overlay (the sealed EXP-038 components, the reused V2 cache, the
  EXP-041 replay references), without its runtime;
- the reused EXP-042 outputs (P2 OOF, Development predictions, run.json and the B2_K1 ZIP e7a48d8f), read from the
  pinned EXP-042 results ZIP and checked against configs/exp043.json;
- the worker source at one commit.

Archive-like members are stored as .b64 text. The packager refuses archive extensions or ZIP magic, checks every
hash pin format, and verifies a full restore. No Evaluation data.
"""

import argparse
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from package_exp039 import digest  # noqa: E402
from package_exp042 import write_overlay as write_overlay42  # noqa: E402
from st3.contrast_study import new_output  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import check_config_pins, restore_overlay, unpack_overlay  # noqa: E402

MANIFEST = "exp043_manifest.json"
PREFIX = "exp043_inputs/"
SOURCES = ["src/st3", "configs", "scripts", "requirements-exp035-kaggle.lock.txt", "requirements-exp036-kaggle.txt",
           "requirements-exp038-kaggle.txt", "requirements-exp038-cpu-preflight.txt",
           "requirements-exp041-v1-kaggle.lock.txt", "requirements-exp041-v3-kaggle.lock.txt",
           "requirements-exp041-v4-kaggle.lock.txt"]
DROPPED = ("runtime/",)
DROPPED_FILES = {"exp042_manifest.json", "restore_receipt.json"}
REQUIRED = ("exp038/incumbent_submission.zip", "exp038/features/E1/features.npz", "exp038/features/E3/features.npz",
            "exp041/features/V2/features.npz", "exp041/features/V2/seal.json", "exp041/p2_oof.csv",
            "reference/exp037_c6_standalone/predictions.csv")


def reused_members(results_zip, config):
    """The EXP-042 results members EXP-043 reuses, each checked against its pin in the config."""
    from make_exp043_config import REUSED

    reuse = config["reuse"]["exp042"]
    if sha(results_zip) != reuse["exp042_results_zip_sha256"]:
        raise ValueError("EXP-042 results ZIP differs from its pin")
    members = {}
    with ZipFile(results_zip) as z:
        for source, target in REUSED.items():
            content = z.read(source)
            if digest(content) != reuse["files_sha256"][target]:
                raise ValueError(f"Reused EXP-042 member differs from its pin: {source}")
            members[target] = content
    if digest(members[reuse["best_submission"]]) != reuse["best_sha256"]:
        raise ValueError("The reused B2_K1 ZIP is not the pinned best ZIP")
    return members


def carried_members(restored):
    members = {}
    for path in sorted(Path(restored).rglob("*")):
        rel = path.relative_to(restored).as_posix()
        if path.is_file() and not rel.startswith(DROPPED) and rel not in DROPPED_FILES:
            members[rel] = path.read_bytes()
    for required in REQUIRED:
        if required not in members:
            raise ValueError(f"EXP-042 overlay lacks {required}")
    return members


def write_overlay(members, destination, manifest):
    import package_exp042

    old = package_exp042.PREFIX, package_exp042.MANIFEST
    package_exp042.PREFIX, package_exp042.MANIFEST = PREFIX, MANIFEST
    try:
        return write_overlay42(members, destination, manifest)
    finally:
        package_exp042.PREFIX, package_exp042.MANIFEST = old


def package(args):
    config = read(ROOT / "configs/exp043.json")
    check_config_pins(config)
    refs = config["references"]
    if sha(args.exp042_overlay) != refs["exp042_overlay_zip_sha256"]:
        raise ValueError("EXP-042 overlay ZIP differs from its pin")
    source = subprocess.check_output(["git", "rev-parse", f"{args.source}^{{commit}}"], cwd=ROOT, text=True).strip()
    tree = subprocess.check_output(["git", "archive", "--format=zip", source, *SOURCES], cwd=ROOT)
    with ZipFile(io.BytesIO(tree)) as runtime:
        if json.loads(runtime.read("configs/exp043.json")) != config:
            raise ValueError("Committed EXP-043 config differs from the working copy")
        runtime_members = {f"runtime/{n}": runtime.read(n) for n in runtime.namelist() if not n.endswith("/")}
    with tempfile.TemporaryDirectory() as scratch, new_output(args.output) as stage:
        mounted = unpack_overlay(args.exp042_overlay, Path(scratch) / "m42", refs["exp042_overlay_manifest_sha256"],
                                 refs["exp042_overlay_zip_sha256"], manifest_name="exp042_manifest.json",
                                 prefix="exp042_inputs/")
        restored = restore_overlay(mounted, refs["exp042_overlay_manifest_sha256"], refs["base_manifest_sha256"],
                                   Path(scratch) / "r42", manifest_name="exp042_manifest.json")
        manifest42 = read(restored / "exp042_manifest.json")
        if {k: v for k, v in refs.items() if not k.startswith("exp042_overlay")} != manifest42["references"]:
            raise ValueError("EXP-043 reference pins differ from the EXP-042 overlay's")
        members = carried_members(restored) | reused_members(args.exp042_results, config) | runtime_members
        models = {name: [s["model"], s["revision"], s["license"]] for name, s in config["snapshots"].items()}
        manifest = {"experiment": "EXP-043", "source": source, "packaging": "patch-2 rules: archive-like members as .b64",
                    "base": {"zip_sha256": refs["base_inputs_zip_sha256"], "manifest_sha256": refs["base_manifest_sha256"]},
                    "references": refs, "exp042_overlay_zip_sha256": sha(args.exp042_overlay),
                    "population": manifest42["population"], "models": models, "evaluation_data": "none"}
        archive = stage / "exp043_inputs.zip"
        manifest_sha, encoded = write_overlay(members, archive, manifest)
        with tempfile.TemporaryDirectory() as check:
            m43 = unpack_overlay(archive, Path(check) / "m", manifest_sha, sha(archive), manifest_name=MANIFEST,
                                 prefix=PREFIX)
            restored43 = restore_overlay(m43, manifest_sha, refs["base_manifest_sha256"], Path(check) / "r",
                                         manifest_name=MANIFEST)
            receipt = read(restored43 / "restore_receipt.json")["restored"]
            if sha(restored43 / config["reuse"]["exp042"]["best_submission"]) != config["reuse"]["exp042"]["best_sha256"]:
                raise ValueError("The restored B2_K1 ZIP is not byte-identical to its pin")
        with ZipFile(archive) as z:
            (stage / MANIFEST).write_bytes(z.read(PREFIX + MANIFEST))
            files = len(json.loads(z.read(PREFIX + MANIFEST))["files"])
        write(stage / "exp043_handoff.json", {"archive_sha256": sha(archive), "manifest_sha256": manifest_sha,
                                              "archive_bytes": archive.stat().st_size, "source": source,
                                              "files": files, "restored_archives": receipt,
                                              "base_zip_sha256": refs["base_inputs_zip_sha256"],
                                              "base_manifest_sha256": refs["base_manifest_sha256"],
                                              "models": models})
    print(json.dumps({k: v for k, v in read(args.output / "exp043_handoff.json").items() if k != "restored_archives"},
                     indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--exp042-overlay", type=Path, required=True, help="The exact EXP-042 overlay ZIP")
    parser.add_argument("--exp042-results", type=Path, required=True, help="The pinned EXP-042 results ZIP")
    parser.add_argument("--output", type=Path, required=True)
    package(parser.parse_args())
