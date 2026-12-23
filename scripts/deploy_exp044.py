#!/usr/bin/env python3
"""EXP-044 January path: compose the selected row from its component predictions, deterministically.

The selected row is ``selection.json`` from ``exp044_results.zip``:
- R0 = round6(0.80 * round6(0.75 * K1 + 0.25 * CS-CVA-3) + 0.20 * C6-4B) (the EXP-042 B2 recipe, the incumbent);
- R1..R4 = round6(wK * K1 + wC6 * C6-4B + wC6_8B * C6-8B) (no CS-CVA-3).

Component predictions come from their own January paths, each from pixels and the target language only:
- K1: ``scripts/deploy_exp042.py`` (take its K1 ZIP);
- CS-CVA-3 (R0 only): one ZIP, or the three seed ZIPs, averaged and rounded;
- C6-4B: ``scripts/run_exp037.py infer`` with the EXP-037 C bundle;
- C6-8B: ``scripts/run_exp037.py infer`` with the bundle ``prepare`` extracts from this run
  (``c6_8b_bundle/``, Qwen3-VL-8B-Instruct at the pinned revision; take its standalone ZIP).

``prepare`` extracts the hash-checked selection records and the C6-8B bundle. ``compose --selected-only`` writes only
``exp044_best_submission.zip``. The writer is deterministic (fixed time, permissions, compression, member order), so
identical predictions give identical bytes. For NO_CHANGE the best ZIP is EXP-042's B2_K1, written with that
archive's recorded member time and mode, so the same predictions reproduce e7a48d8f byte for byte.
"""

import argparse
import hashlib
import io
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
from st3 import exp044 as plan  # noqa: E402
from st3 import submission  # noqa: E402
from st3.contrast_study import new_output  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

BEST = "exp044_best_submission.zip"
BUNDLE = "oof/C6_8B_full/bundle/"


def prepare(args):
    """Hash-checked selection, decision and run records, and the C6-8B inference bundle when present."""
    with ZipFile(args.results) as z, new_output(args.output) as stage:
        manifest = json.loads(z.read("export_manifest.json"))
        if args.identity and manifest["identity"] != args.identity:
            raise ValueError("Results archive belongs to a different EXP-044 handoff")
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
        bundle = [n for n in files if n.startswith(BUNDLE)]
        if selection["weights"][plan.NEW] > 0 and not bundle:
            raise ValueError("C6-8B was selected but the results archive has no C6-8B bundle")
        for name in bundle:
            take(name, stage / "c6_8b_bundle" / name[len(BUNDLE):])
        write(stage / "deployment_index.json", {
            "results_identity": manifest["identity"], "results_sha256": sha(args.results),
            "files": {p.relative_to(stage).as_posix(): sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}})


def load(path, keys):
    path = Path(path)
    frame = submission.validate_archive(path, keys) if path.suffix == ".zip" else submission.read_predictions(path, keys)
    return science.canonical(frame, keys)


def official_keys(args):
    if args.keys:
        return pd.read_csv(args.keys, dtype={"painting": str, "language": str})[KEYS]
    k = Path(args.k)  # The keys of the K predictions, in their official order.
    with ZipFile(k) if k.suffix == ".zip" else open(k, "rb") as source:
        raw = source.read(submission.FILENAME) if k.suffix == ".zip" else source.read()
    return pd.read_csv(io.BytesIO(raw), dtype={"painting": str, "language": str})[KEYS]


def components(args, keys):
    frames = {"K": load(args.k, keys)}
    if args.cscva:
        cscva = [load(p, keys) for p in args.cscva]
        if len(cscva) not in (1, 3):
            raise ValueError("Supply CS-CVA-3 as one ZIP, or the three seed ZIPs (original, 203836, 203936)")
        frames["CSCVA3"] = cscva[0] if len(cscva) == 1 else science.mean_of(cscva, keys)
    if args.c6:
        frames["C6"] = load(args.c6, keys)
    if args.c6_8b:
        frames[plan.NEW] = load(args.c6_8b, keys)
    return frames


def compose(args):
    selection, config = read(args.selection), read(args.config)
    keys = official_keys(args)
    rows = plan.row_weights(config)
    frames = components(args, keys)
    best_name = selection["selected_row"]
    missing = sorted(set(plan.needs(rows[best_name])) - set(frames))
    if missing:
        raise ValueError(f"The selected row {best_name} needs {missing}")
    names = [best_name] if args.selected_only else [n for n in rows if set(plan.needs(rows[n])) <= set(frames)]
    legacy = config["reuse"]["exp042"]["legacy_member"]
    with new_output(args.output) as stage:
        archives = {}
        for name in names:
            prediction = plan.compose(name, rows[name], frames, keys, config)
            folder = stage / "submissions" / f"exp044_{name}_submission"
            folder.mkdir(parents=True)
            csv = folder / submission.FILENAME
            prediction[submission.COLUMNS].to_csv(csv, index=False, lineterminator="\n", float_format="%.6f")
            archive = stage / "submissions" / f"exp044_{name}_submission.zip"
            submission.pack(csv, archive, keys)
            archives[name] = sha(archive)
        csv = stage / "submissions" / f"exp044_{best_name}_submission" / submission.FILENAME
        if selection["decision"] == "NO_CHANGE":  # B2_K1: EXP-042's recorded member time and mode.
            submission.pack(csv, stage / BEST, keys, date_time=tuple(legacy["date_time"]), mode=int(legacy["mode"], 8))
        else:
            submission.pack(csv, stage / BEST, keys)
        receipt = {"selection": best_name, "decision": selection["decision"], "weights": rows[best_name],
                   "best_sha256": sha(stage / BEST), "expected_best_sha256": selection["best_sha256"],
                   "byte_identical_to_archived_best": sha(stage / BEST) == selection["best_sha256"],
                   "archives": archives,
                   "inputs": {name: [sha(p) for p in value] if isinstance(value, list) else sha(value)
                              for name, value in (("k", args.k), ("cscva", args.cscva), ("c6", args.c6),
                                                  ("c6_8b", args.c6_8b)) if value},
                   "pairs": len(keys), "eligibility": config["eligibility"]["label"]}
        write(stage / "compose_receipt.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("selection", "decision", "best_sha256",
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
    c.add_argument("--selection", type=Path, required=True, help="selection.json from exp044_results.zip")
    c.add_argument("--config", type=Path, default=ROOT / "configs/exp044.json")
    c.add_argument("--k", type=Path, required=True, help="K1 predictions (ZIP or predictions.csv)")
    c.add_argument("--cscva", type=Path, nargs="+", help="CS-CVA-3 (R0 only)")
    c.add_argument("--c6", type=Path, help="C6-4B predictions")
    c.add_argument("--c6-8b", type=Path, help="C6-8B predictions")
    c.add_argument("--keys", type=Path, help="CSV with the official painting,language order (default: K's order)")
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--selected-only", action="store_true")
    args = parser.parse_args()
    {"prepare": prepare, "compose": compose}[args.command](args)


if __name__ == "__main__":
    main()
