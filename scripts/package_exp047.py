#!/usr/bin/env python3
"""Build ``exp047_january.b64``: the EXP-046 January package with another neighborhood bank in k1/trainval.

``fit`` (CPU, Linux): the n >= 1 banks of both populations. Heads and training features are the EXP-046 bundle files,
byte for byte. The n >= 5 banks built from the same inner fits must equal the EXP-046 banks exactly. ``build``: only
``k1/trainval/banks.npz``, its manifest and the two package manifests change. The runtime and its ``source`` pin stay,
so the EXP-046 January notebook runs the package.
"""

import argparse
import base64
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp047 as worker  # noqa: E402  (sets the BLAS thread variables first)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from audit_exp046 import members  # noqa: E402
from package_exp046 import META, as_json, zip_bytes  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3 import exp047 as plan  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp045 import digest  # noqa: E402

CHANGED = ("export_manifest.json", META, "k1/trainval/banks.npz", "k1/trainval/manifest.json")


def bank_arrays(bank_set):
    """The ``banks.npz`` layout of ``exp046.save_bundle``."""
    out = {}
    for system, bank in bank_set.items():
        out |= {f"{system}:paintings": bank.numerator.index.to_numpy(dtype=str),
                f"{system}:languages": bank.numerator.columns.to_numpy(dtype=str),
                f"{system}:numerator": bank.numerator.to_numpy(), f"{system}:votes": bank.votes.to_numpy()}
    return out


def rebank(source, target, banks, row, provenance):
    """A copy of an EXP-046 bundle with other banks."""
    meta = read(source / "manifest.json")
    shutil.copytree(source, target)
    (target / "manifest.json").unlink()
    np.savez_compressed(target / "banks.npz", **bank_arrays(banks))
    write(target / "manifest.json", meta | {"experiment": "EXP-047", "bank_row": row, "bank_votes": "n >= 1",
                                            "bank": provenance,
                                            "files": {p.name: sha(p) for p in sorted(target.iterdir())}})


def fit(args):
    cfg, run = worker.config(), read(args.run / "run.json")
    worker.check(args.run, run["files"])
    row = read(args.run / "p2/p2.json")["decision"]["selected"]
    if row == plan.REFERENCE:
        raise ValueError("EXP-047 is NO_CHANGE: nothing to package")
    if cfg["grid"][row] != {"bank": "n1", "C6": .2}:
        raise ValueError(f"{row} changes the C6 weight; this packager only replaces the bank")
    ctx = worker.r46.context(args.base, args.overlay, args.output / "work")
    worker.run_jobs(ctx, [("inner", "trainval", s, False) for s in worker.INNER], args.workers)
    visual, info = science.spaces(worker.r46.r42.features_for(ctx), plan46.K1), {"row": row}
    for name, folder in (("trainval", ctx.root / "inner"), ("trainonly", args.run / "inner")):
        train, table, _, _ = worker.population(ctx, name)
        inner = pd.concat([worker.stored(folder, name, s) for s in worker.INNER], ignore_index=True)
        banks = {b: plan.make_banks(plan.bank_rows(train, table, b), inner, visual,
                                    ctx.neighborhood["minimum_bank_languages"]) for b in plan.BANKS}
        with np.load(args.bundles46 / name / "banks.npz", allow_pickle=False) as old:
            mine = bank_arrays(banks["n5"])
            if set(old.files) != set(mine) or not all(np.array_equal(old[k], mine[k]) for k in mine):
                raise ValueError(f"{name}: the n >= 5 bank differs from the EXP-046 bundle")
        shutil.rmtree(args.output / name, ignore_errors=True)
        summary = worker.bank_summary(ctx, name)
        rebank(args.bundles46 / name, args.output / name, banks["n1"], row, summary["n1"])
        info[name] = summary | {"n5_bank_equals_exp046": True, "manifest_sha256": sha(args.output / name / "manifest.json")}
    # What check_exp046_wiring.py compares with: its column names, the selected row's values.
    mine = pd.read_csv(args.run / "development/predictions.csv", dtype=worker.r46.KEY_TYPES)
    old = pd.read_csv(args.run46 / "development/predictions.csv", dtype=worker.r46.KEY_TYPES)
    expected = mine[KEYS].assign(K1_ABC=mine.K1_n1, ABC=mine[row]).merge(old[[*KEYS, "R1"]], on=KEYS,
                                                                         validate="one_to_one")
    (args.output / "expected/development").mkdir(parents=True, exist_ok=True)
    expected.to_csv(args.output / "expected/development/predictions.csv", index=False, lineterminator="\n",
                    float_format="%.6f")
    write(args.output / "fit.json", info)
    print(json.dumps(info, indent=1))


def package_files(parent, bundle):
    """{member: bytes}; raises when anything besides the bank would change."""
    old = json.loads(parent[META])
    files = {n: c for n, c in parent.items() if n not in (META, "export_manifest.json")}
    if {n: digest(c) for n, c in files.items()} != old["files"]:
        raise ValueError("The EXP-046 package does not match its own manifest")
    files |= {f"k1/trainval/{n}": c for n, c in bundle.items()}
    manifest = json.loads(bundle["manifest.json"])
    files[META] = as_json(old | {"experiment": "EXP-047", "bank_row": manifest["bank_row"],
                                 "parent": {"experiment": "EXP-046", "source": old["source"]},
                                 "files": {n: digest(files[n]) for n in sorted(files)}})
    identity = json.loads(parent["export_manifest.json"])["identity"]
    files["export_manifest.json"] = as_json({"identity": identity,
                                             "files": {n: digest(c) for n, c in sorted(files.items())}})
    changed = tuple(sorted(n for n in files.keys() | parent.keys() if files.get(n) != parent.get(n)))
    if changed != tuple(sorted(CHANGED)):
        raise ValueError(f"Unexpected package changes: {changed}")
    return files


def build(args):
    receipt = read(args.parent.with_suffix(".json"))
    if receipt["zip_sha256"] != worker.config()["inputs"]["exp046_january_zip_sha256"]:
        raise ValueError("The parent is not the pinned EXP-046 package")
    bundle = {p.name: p.read_bytes() for p in sorted((args.bundles / "trainval").iterdir())}
    files = package_files(members(args.parent), bundle)
    packed = zip_bytes(files)
    args.output.mkdir(parents=True, exist_ok=True)
    encoded = args.output / "exp047_january.b64"
    encoded.write_bytes(base64.encodebytes(packed))
    write(encoded.with_suffix(".json"), {
        "zip_sha256": digest(packed), "b64_sha256": sha(encoded), "zip_bytes": len(packed),
        "source": receipt["source"], "k1_row": receipt["k1_row"], "bank_row": json.loads(files[META])["bank_row"],
        "composition": json.loads(files[META])["composition"], "parent_zip_sha256": receipt["zip_sha256"],
        "members": len(files), "changed_members": list(CHANGED),
        "next": "Create one private dataset from exp047_january.b64. In ST3_January_EXP046_Kaggle.ipynb set "
                "PACKAGE_SHA256 to zip_sha256 and PACKAGE_INPUT to the file's path under /kaggle/input."})
    print(encoded.with_suffix(".json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    f, b = commands.add_parser("fit"), commands.add_parser("build")
    for option in ("base", "overlay", "run", "run46", "bundles46", "output"):
        f.add_argument(f"--{option}", type=Path, required=True)
    f.add_argument("--workers", type=int, default=3)
    for option in ("parent", "bundles", "output"):
        b.add_argument(f"--{option}", type=Path, required=True)
    parsed = parser.parse_args()
    (fit if parsed.command == "fit" else build)(parsed)
