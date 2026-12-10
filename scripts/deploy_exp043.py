#!/usr/bin/env python3
"""EXP-043 January path: compose the selected row from its component predictions, deterministically.

The selected row is ``selection.json`` from ``exp043_results.zip``:
- W0 = round6(0.80 * round6(0.75 * K + 0.25 * CS-CVA-3) + 0.20 * C6) (the EXP-042 B2 recipe);
- every other row = round6(wK * K + wCS * CS-CVA-3 + wC6 * C6).

K is the core: K1 (run ``scripts/deploy_exp042.py`` from pixels and take its K1 ZIP) or K1r (``prepare`` writes a
deploy_exp042 bundle from this run's K1r heads and banks; run ``deploy_exp042.py infer`` on it and take its K1 ZIP).
CS-CVA-3 (one ZIP, or the three seed ZIPs, averaged and rounded) and C6 come from their own January paths.

``compose --selected-only`` writes only ``exp043_best_submission.zip``. The writer is deterministic (fixed time,
permissions, compression, member order), so identical predictions give identical bytes. For NO_CHANGE the best ZIP
is EXP-042's B2_K1; it is written with that archive's recorded member time and mode, so the same predictions
reproduce e7a48d8f byte for byte.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pandas as pd  # noqa: E402

from st3 import exp038 as science  # noqa: E402
from st3 import exp043 as plan  # noqa: E402
from st3 import submission  # noqa: E402
from st3.contrast_study import new_output  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

BEST = "exp043_best_submission.zip"


def prepare(args):
    """Hash-checked selection, decision and run records; for K1r also a deploy_exp042-layout K bundle."""
    with ZipFile(args.results) as z, new_output(args.output) as stage:
        manifest = json.loads(z.read("export_manifest.json"))
        if args.identity and manifest["identity"] != args.identity:
            raise ValueError("Results archive belongs to a different EXP-043 handoff")
        files = manifest["files"]

        def take(name, target):
            content = z.read(name)
            if hashlib.sha256(content).hexdigest() != files[name]:
                raise ValueError(f"Corrupt results member {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)

        for name in ("selection.json", "decision.json", "run.json", "configs_used.json"):
            if name in files:
                take(name, stage / name)
        selection = read(stage / "selection.json")
        if selection["core"] == "K1r":
            bundle = [n for n in files if n.startswith("development/bundle/")]
            if not bundle:
                raise ValueError("K1r was selected but the results archive has no K1r bundle")
            for name in bundle:
                take(name, stage / "k_bundle" / name.replace("development/bundle/", "bundle/"))
            take("development/bundle_k1r.json", stage / "k_bundle" / "bundle_k1r.json")
            write(stage / "k_bundle" / "selection.json", {"selected_candidate": "K1", "submission": "K1",
                                                          "note": "EXP-043 K1r heads in the EXP-042 layout"})
            for name in ("decision.json", "run.json"):
                (stage / "k_bundle" / name).write_bytes((stage / name).read_bytes())
            k_files = {p.relative_to(stage / "k_bundle").as_posix(): sha(p)
                       for p in sorted((stage / "k_bundle").rglob("*")) if p.is_file()}
            write(stage / "k_bundle" / "deployment_index.json", {"results_identity": manifest["identity"],
                                                                 "results_sha256": sha(args.results),
                                                                 "files": k_files})
        write(stage / "deployment_index.json", {
            "results_identity": manifest["identity"], "results_sha256": sha(args.results),
            "files": {p.relative_to(stage).as_posix(): sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}})


def load(path, keys):
    path = Path(path)
    frame = submission.validate_archive(path, keys) if path.suffix == ".zip" else submission.read_predictions(path, keys)
    return science.canonical(frame, keys)


def components(args, keys):
    cscva = [load(p, keys) for p in args.cscva]
    if len(cscva) not in (1, 3):
        raise ValueError("Supply CS-CVA-3 as one ZIP, or the three seed ZIPs (original, 203836, 203936)")
    return {"K": load(args.k, keys), "CSCVA3": cscva[0] if len(cscva) == 1 else science.mean_of(cscva, keys),
            "C6": load(args.c6, keys)}


def compose(args):
    selection, config = read(args.selection), read(args.config)
    keys = pd.read_csv(args.keys, dtype={"painting": str, "language": str})[KEYS] if args.keys else None
    if keys is None:  # The keys of the K predictions, in their official order.
        k = Path(args.k)
        with ZipFile(k) if k.suffix == ".zip" else open(k, "rb") as source:
            raw = source.read(submission.FILENAME) if k.suffix == ".zip" else source.read()
        keys = pd.read_csv(__import__("io").BytesIO(raw), dtype={"painting": str, "language": str})[KEYS]
    rows = plan.row_weights(config)
    frames = components(args, keys)
    names = [selection["selected_row"]] if args.selected_only else list(rows)
    legacy = config["reuse"]["exp042"]["legacy_member"]
    with new_output(args.output) as stage:
        archives = {}
        for name in names:
            prediction = plan.compose(name, rows[name], frames, keys, config)
            folder = stage / "submissions" / f"exp043_{name}_submission"
            folder.mkdir(parents=True)
            csv = folder / submission.FILENAME
            prediction[submission.COLUMNS].to_csv(csv, index=False, lineterminator="\n", float_format="%.6f")
            archive = stage / "submissions" / f"exp043_{name}_submission.zip"
            submission.pack(csv, archive, keys)
            archives[name] = sha(archive)
        best_name = selection["selected_row"]
        csv = stage / "submissions" / f"exp043_{best_name}_submission" / submission.FILENAME
        if selection["decision"] == "NO_CHANGE":  # B2_K1: EXP-042's recorded member time and mode.
            submission.pack(csv, stage / BEST, keys, date_time=tuple(legacy["date_time"]), mode=int(legacy["mode"], 8))
        else:
            submission.pack(csv, stage / BEST, keys)
        receipt = {"selection": selection["selected_row"], "decision": selection["decision"],
                   "core": selection["core"], "weights": rows[best_name], "best_sha256": sha(stage / BEST),
                   "expected_best_sha256": selection["best_sha256"],
                   "byte_identical_to_archived_best": sha(stage / BEST) == selection["best_sha256"],
                   "archives": archives, "inputs": {"k": sha(args.k), "cscva": [sha(p) for p in args.cscva],
                                                    "c6": sha(args.c6)},
                   "pairs": len(keys), "eligibility": config["eligibility"]["unconfirmed_label"]}
        write(stage / "compose_receipt.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("selection", "decision", "core", "best_sha256",
                                              "byte_identical_to_archived_best")}, indent=1))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--identity", help="Expected overlay manifest SHA-256 of the run")
    c = sub.add_parser("compose")
    c.add_argument("--selection", type=Path, required=True, help="selection.json from exp043_results.zip")
    c.add_argument("--config", type=Path, default=ROOT / "configs/exp043.json")
    c.add_argument("--k", type=Path, required=True, help="K core predictions (ZIP or predictions.csv)")
    c.add_argument("--cscva", type=Path, nargs="+", required=True)
    c.add_argument("--c6", type=Path, required=True)
    c.add_argument("--keys", type=Path, help="CSV with the official painting,language order (default: K's order)")
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--selected-only", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "compose": compose}[args.command](args)


if __name__ == "__main__":
    main()
