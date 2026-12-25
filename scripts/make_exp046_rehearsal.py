#!/usr/bin/env python3
"""Input and check for the owner's January rehearsal on Kaggle (4-8 January). Never submit its output.

The January notebook refuses every training painting, and Development is training data for the primary system. ``build``
therefore stores the 85 Development images as PNG files with the same pixels under rehearsal names, shuffles the pairs
and adds decoy pairs. It writes ``january_inputs.zip``. ``check`` compares the two Kaggle ZIPs with the Linux reference
written by ``check_exp046_wiring.py``. The PNG trick exists for this rehearsal only.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from st3 import data, submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

LIMITS = {"p_fallback": 0.002917, "p_primary": 0.01}  # fallback: the EXP-045 limit; primary: set before any GPU run
DECOYS = ("English", "IsiXhosa", "Kazakh")


def build(args):
    from package_january_inputs import package
    from PIL import Image

    from st3.exp038_io import artwork

    manifest = read(args.base / "exp037_manifest.json")
    dev = data.read_dev_input(args.base)
    names = {p: f"rehearsal_{i:03d}" for i, p in enumerate(sorted(dev.painting.unique()))}
    args.output.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as scratch:
        for painting, image in dev[["painting", "image"]].drop_duplicates().itertuples(index=False):
            target = Path(scratch) / "images/rehearsal" / f"{names[painting]}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(artwork(args.base, manifest, image)[0]) as source:
                pixels = source.convert("RGB")
            pixels.save(target)
            with Image.open(target) as again:
                if not np.array_equal(np.asarray(again), np.asarray(pixels)):
                    raise ValueError(f"PNG changed the pixels of {image}")
        real = dev[KEYS].assign(painting=dev.painting.map(names))
        decoys = pd.DataFrame([(p, language) for p in list(names.values())[::7] for language in DECOYS], columns=KEYS)
        pairs = pd.concat([real, decoys]).drop_duplicates(KEYS).sample(frac=1., random_state=46)
        pairs["image"] = "rehearsal/" + pairs.painting + ".png"
        csv = Path(scratch) / "st3_test.csv"
        pairs.to_csv(csv, index=False, lineterminator="\n")
        receipt = package(csv, scratch, args.output / "january_inputs.zip")
        pairs.to_csv(args.output / "pairs.csv", index=False, lineterminator="\n")
    write(args.output / "rehearsal.json", receipt | {"names": names, "limits": LIMITS, "submit": False})
    print(json.dumps(receipt, indent=1))


def check(args):
    names, pairs = read(args.rehearsal / "rehearsal.json")["names"], pd.read_csv(args.rehearsal / "pairs.csv", dtype=str)
    reference = pd.read_csv(args.reference, dtype={"painting": str})
    reference["painting"] = reference.painting.map(names)
    out = {}
    for name, column in (("st3_primary_submission.zip", "p_primary"), ("st3_fallback_submission.zip", "p_fallback")):
        frame = submission.validate_archive(args.downloads / name, pairs)
        both = reference.merge(frame, on=KEYS, validate="one_to_one")
        difference = (both.p_positive - both[column]).abs()
        out[name] = {"sha256": sha(args.downloads / name), "pairs": len(frame), "compared": len(both),
                     "max_abs_difference": float(difference.max()), "mean_abs_difference": float(difference.mean()),
                     "limit": LIMITS[column],
                     "passed": len(both) == len(reference) and bool(difference.max() <= LIMITS[column])}
    print(json.dumps(out, indent=1))
    return 0 if all(v["passed"] for v in out.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    b, c = commands.add_parser("build"), commands.add_parser("check")
    b.add_argument("--base", type=Path, required=True)
    b.add_argument("--output", type=Path, required=True)
    for option in ("rehearsal", "reference", "downloads"):
        c.add_argument(f"--{option}", type=Path, required=True)
    arguments = parser.parse_args()
    sys.exit(build(arguments) if arguments.command == "build" else check(arguments))
