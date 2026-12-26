#!/usr/bin/env python3
"""Build the private EXP-048 Kaggle overlay (H1 and H2) beside the existing EXP-037 base dataset.

It holds only what the two arms read: the sealed V2 features, the EXP-043 raw caption sums, the P2 folds, the official
val rows and the EXP-045 train+val caption targets, plus the worker source at one commit. No Evaluation data.
"""

import argparse
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import package_exp042  # noqa: E402
import run_exp038 as r38  # noqa: E402
import run_exp046 as r46  # noqa: E402
from st3.contrast_study import new_output  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import check_config_pins, restore_overlay, unpack_overlay  # noqa: E402

MANIFEST, PREFIX = "exp048_manifest.json", "exp048_inputs/"
SOURCES = ("src/st3", "configs", "scripts", "requirements-exp035-kaggle.lock.txt", "requirements-exp036-kaggle.txt",
           "requirements-exp038-kaggle.txt")
CARRIED = ("exp041/features/V2/features.npz", "exp041/features/V2/seal.json", "exp043/captions/raw.npz",
           "exp043/captions/captions.json", "exp045/val_annotations.csv")


def package(args):
    config, config45 = read(ROOT / "configs/exp048.json"), read(ROOT / "configs/exp045.json")
    check_config_pins(config)
    base45 = config45["references"]
    pins = config["inputs"]
    if sha(args.targets) != pins["trainval_targets_sha256"]:
        raise ValueError("The train+val caption targets differ from their pin")
    source = subprocess.check_output(["git", "rev-parse", f"{args.source}^{{commit}}"], cwd=ROOT, text=True).strip()
    tree = subprocess.check_output(["git", "archive", "--format=zip", source, *SOURCES], cwd=ROOT)
    with ZipFile(io.BytesIO(tree)) as runtime:
        if json.loads(runtime.read("configs/exp048.json")) != config:
            raise ValueError("The committed EXP-048 config differs from the working copy")
        members = {f"runtime/{n}": runtime.read(n) for n in runtime.namelist() if not n.endswith("/")}
    handoff45 = read(args.exp045_handoff / "exp045_handoff.json")
    with tempfile.TemporaryDirectory() as scratch, new_output(args.output) as stage:
        mounted = unpack_overlay(args.exp045_handoff / "exp045_inputs.zip", Path(scratch) / "m",
                                 r46.config()["inputs"]["overlay_manifest_sha256"], handoff45["archive_sha256"],
                                 manifest_name="exp045_manifest.json", prefix="exp045_inputs/")
        restored = restore_overlay(mounted, r46.config()["inputs"]["overlay_manifest_sha256"],
                                   base45["base_manifest_sha256"], Path(scratch) / "r",
                                   manifest_name="exp045_manifest.json")
        members |= {name: (restored / name).read_bytes() for name in CARRIED}
        gold = r38.population(r46.context(args.base, restored, Path(scratch) / "ctx"))["gold"]
        members["exp048/p2_gold.csv"] = gold.to_csv(index=False, lineterminator="\n").encode()
        members["exp048/trainval_targets.npz"] = args.targets.read_bytes()
        archive = stage / "exp048_inputs.zip"
        manifest = {"experiment": "EXP-048", "source": source, "evaluation_data": "none",
                    "packaging": "archive-like members as .b64",
                    "base": {"zip_sha256": base45["base_inputs_zip_sha256"],
                             "manifest_sha256": base45["base_manifest_sha256"]},
                    "p2": {"pairs": len(gold), "paintings": int(gold.painting.nunique())}}
        with mock.patch.multiple(package_exp042, PREFIX=PREFIX, MANIFEST=MANIFEST):
            manifest_sha, _ = package_exp042.write_overlay(members, archive, manifest)
        again = unpack_overlay(archive, Path(scratch) / "m48", manifest_sha, sha(archive), manifest_name=MANIFEST,
                               prefix=PREFIX)
        final = restore_overlay(again, manifest_sha, base45["base_manifest_sha256"], Path(scratch) / "r48",
                                manifest_name=MANIFEST)
        if sha(final / CARRIED[0]) != pins["v2_features_sha256"]:
            raise ValueError("The restored V2 features differ from their pin")
        with ZipFile(archive) as z:
            (stage / MANIFEST).write_bytes(z.read(PREFIX + MANIFEST))
            files = len(z.namelist()) - 1
        write(stage / "exp048_handoff.json", {
            "archive_sha256": sha(archive), "manifest_sha256": manifest_sha, "archive_bytes": archive.stat().st_size,
            "source": source, "files": files, "base_zip_sha256": base45["base_inputs_zip_sha256"],
            "base_manifest_sha256": base45["base_manifest_sha256"]})
    print(json.dumps(read(args.output / "exp048_handoff.json"), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--base", type=Path, required=True, help="The restored EXP-037 base inputs")
    p.add_argument("--exp045-handoff", type=Path, required=True)
    p.add_argument("--targets", type=Path, required=True, help="EXP-045 captions_trainval/targets.npz")
    p.add_argument("--output", type=Path, required=True)
    package(p.parse_args())
