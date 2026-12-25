#!/usr/bin/env python3
"""Build the private EXP-045 overlay beside the existing EXP-037 base dataset (pre-upload checklist).

Contents: every input member of the exact EXP-044 overlay except its runtime; the deployed EXP-037 C6-4B bundle; the
EXP-044 R1 ZIP; the official val annotation rows; the worker source at one commit. Archive-like members are stored as
.b64 text. Every pin of configs/exp045.json is checked and a full restore is verified. No Evaluation data.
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

MANIFEST = "exp045_manifest.json"
PREFIX = "exp045_inputs/"
SOURCES = ["src/st3", "configs", "scripts", "requirements-exp035-kaggle.lock.txt", "requirements-exp036-kaggle.txt",
           "requirements-exp038-kaggle.txt", "requirements-exp038-cpu-preflight.txt",
           "requirements-exp041-v1-kaggle.lock.txt", "requirements-exp041-v3-kaggle.lock.txt",
           "requirements-exp041-v4-kaggle.lock.txt", "requirements-exp045-clip.txt",
           "requirements-exp045-siglip2.txt"]
DROPPED = ("runtime/",)
DROPPED_FILES = {"exp044_manifest.json", "restore_receipt.json"}
REQUIRED = ("exp038/incumbent_submission.zip", "exp038/features/E1/features.npz", "exp038/features/E3/features.npz",
            "exp041/features/V2/features.npz", "exp041/features/V2/seal.json", "exp041/p2_oof.csv",
            "reference/exp037_c6_standalone/predictions.csv", "exp042/p2_oof.csv",
            "exp042/best_submission.zip", "exp043/captions/raw.npz")


def new_members(bundle, best, val_csv, config):
    """The members EXP-045 adds, each checked against its pin in the config."""
    reuse = config["reuse"]
    members = {name: (Path(bundle) / name[len("exp037/c6/"):]).read_bytes()
               for name in reuse["exp037_c6"]["files_sha256"]}
    members[reuse["exp044"]["best_submission"]] = Path(best).read_bytes()
    members[reuse["val_annotations"]["file"]] = Path(val_csv).read_bytes()
    for name, pin in pins(config).items():
        if digest(members[name]) != pin:
            raise ValueError(f"New overlay member differs from its pin: {name}")
    return members


def pins(config):
    reuse = config["reuse"]
    return reuse["exp037_c6"]["files_sha256"] | {
        reuse["exp044"]["best_submission"]: reuse["exp044"]["best_sha256"],
        reuse["val_annotations"]["file"]: reuse["val_annotations"]["val_annotations_sha256"]}


def carried_members(restored):
    members = {}
    for path in sorted(Path(restored).rglob("*")):
        rel = path.relative_to(restored).as_posix()
        if path.is_file() and not rel.startswith(DROPPED) and rel not in DROPPED_FILES:
            members[rel] = path.read_bytes()
    for required in REQUIRED:
        if required not in members:
            raise ValueError(f"EXP-044 overlay lacks {required}")
    return members


def write_overlay(members, destination, manifest):
    import package_exp042

    old = package_exp042.PREFIX, package_exp042.MANIFEST  # the EXP-042 writer, with EXP-045's names
    package_exp042.PREFIX, package_exp042.MANIFEST = PREFIX, MANIFEST
    try:
        return write_overlay42(members, destination, manifest)
    finally:
        package_exp042.PREFIX, package_exp042.MANIFEST = old


def package(args):
    config = read(ROOT / "configs/exp045.json")
    check_config_pins(config)
    refs = config["references"]
    if sha(args.exp044_overlay) != refs["exp044_overlay_zip_sha256"]:
        raise ValueError("EXP-044 overlay ZIP differs from its pin")
    source = subprocess.check_output(["git", "rev-parse", f"{args.source}^{{commit}}"], cwd=ROOT, text=True).strip()
    tree = subprocess.check_output(["git", "archive", "--format=zip", source, *SOURCES], cwd=ROOT)
    with ZipFile(io.BytesIO(tree)) as runtime:
        if json.loads(runtime.read("configs/exp045.json")) != config:
            raise ValueError("Committed EXP-045 config differs from the working copy")
        runtime_members = {f"runtime/{n}": runtime.read(n) for n in runtime.namelist() if not n.endswith("/")}
    with tempfile.TemporaryDirectory() as scratch, new_output(args.output) as stage:
        mounted = unpack_overlay(args.exp044_overlay, Path(scratch) / "m44", refs["exp044_overlay_manifest_sha256"],
                                 refs["exp044_overlay_zip_sha256"], manifest_name="exp044_manifest.json",
                                 prefix="exp044_inputs/")
        restored = restore_overlay(mounted, refs["exp044_overlay_manifest_sha256"], refs["base_manifest_sha256"],
                                   Path(scratch) / "r44", manifest_name="exp044_manifest.json")
        manifest44 = read(restored / "exp044_manifest.json")
        if {k: v for k, v in refs.items() if not k.startswith("exp044_overlay")} != manifest44["references"]:
            raise ValueError("EXP-045 reference pins differ from the EXP-044 overlay's")
        members = carried_members(restored) | new_members(
            args.exp037_bundle, args.exp044_best, args.val_annotations, config) | runtime_members
        models = {name: [s["model"], s["revision"], s["license"]] for name, s in config["snapshots"].items()}
        manifest = {"experiment": "EXP-045", "source": source, "packaging": "patch-2 rules: archive-like members as .b64",
                    "base": {"zip_sha256": refs["base_inputs_zip_sha256"], "manifest_sha256": refs["base_manifest_sha256"]},
                    "references": refs, "exp044_overlay_zip_sha256": sha(args.exp044_overlay),
                    "population": manifest44["population"], "models": models, "evaluation_data": "none"}
        archive = stage / "exp045_inputs.zip"
        manifest_sha, encoded = write_overlay(members, archive, manifest)
        with tempfile.TemporaryDirectory() as check:
            m45 = unpack_overlay(archive, Path(check) / "m", manifest_sha, sha(archive), manifest_name=MANIFEST,
                                 prefix=PREFIX)
            restored45 = restore_overlay(m45, manifest_sha, refs["base_manifest_sha256"], Path(check) / "r",
                                         manifest_name=MANIFEST)
            receipt = read(restored45 / "restore_receipt.json")["restored"]
            if sha(restored45 / config["reuse"]["exp042"]["best_submission"]) != config["reuse"]["exp042"]["best_sha256"]:
                raise ValueError("The restored B2_K1 ZIP is not byte-identical to its pin")
            for name, pin in pins(config).items():
                if sha(restored45 / name) != pin:
                    raise ValueError(f"The restored member differs from its pin: {name}")
        with ZipFile(archive) as z:
            (stage / MANIFEST).write_bytes(z.read(PREFIX + MANIFEST))
            files = len(json.loads(z.read(PREFIX + MANIFEST))["files"])
        write(stage / "exp045_handoff.json", {"archive_sha256": sha(archive), "manifest_sha256": manifest_sha,
                                              "archive_bytes": archive.stat().st_size, "source": source,
                                              "files": files, "restored_archives": receipt,
                                              "base_zip_sha256": refs["base_inputs_zip_sha256"],
                                              "base_manifest_sha256": refs["base_manifest_sha256"],
                                              "models": models})
    print(json.dumps({k: v for k, v in read(args.output / "exp045_handoff.json").items() if k != "restored_archives"},
                     indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--exp044-overlay", type=Path, required=True, help="The exact EXP-044 overlay ZIP")
    parser.add_argument("--exp037-bundle", type=Path, required=True, help="runs/exp037/deployment/C6")
    parser.add_argument("--exp044-best", type=Path, required=True, help="exp044_best_submission.zip (R1)")
    parser.add_argument("--val-annotations", type=Path, required=True, help="Written by make_exp045_config.py")
    parser.add_argument("--output", type=Path, required=True)
    package(parser.parse_args())
