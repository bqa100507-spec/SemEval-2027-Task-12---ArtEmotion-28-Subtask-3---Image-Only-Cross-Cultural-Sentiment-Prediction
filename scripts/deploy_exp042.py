#!/usr/bin/env python3
"""EXP-042 January path: prepare the sealed bundle and infer the selected candidate from pixels and language.

V2 runs through the unchanged EXP-042 Backend and child process, in the main interpreter, split over two GPUs. Images
are embedded in a fixed order (sorted by image name) and in fixed batches of 4, the order the EXP-042 live check
measured (owner decision, 2026-12-02).


``prepare`` copies the hash-checked Development bundle out of ``exp042_results.zip``. ``infer --selected-only``
extracts only what the selected candidate needs: the Fixed Ridge base features, its E1-E3 arms with the pinned
encoders, and its V arms through the same Backend, child process and per-arm interpreters as the Kaggle run. It
applies the candidate mix and its neighbor bank, then composes
B2 = round6(0.80 * round6(0.75 * G + 0.25 * CS-CVA-3) + 0.20 * C6) with externally supplied CS-CVA and C6 ZIPs for
the same keys. It writes ZIPs plus a receipt with each arm's measured wall time and the flagged licenses. For
NO_GO the best ZIP is the EXP-038 incumbent: use scripts/deploy_exp038.py instead.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(_path))

import deploy_exp038 as d38
import deploy_exp039 as d39
import run_exp041 as worker
from st3 import submission
from st3 import exp038 as science
from st3 import exp041 as plan
from st3.contrast_study import new_output
from st3.e50_inference import read_input, safe_image_path
from st3.exp036_io import check, read, sha, write
from st3.exp038_io import Clock, load_features, write_submission


def prepare(args):
    with ZipFile(args.results) as z, new_output(args.output) as stage:
        manifest = json.loads(z.read("export_manifest.json"))
        if args.identity and manifest["identity"] != args.identity:
            raise ValueError("Results archive belongs to a different EXP-042 handoff")
        files = manifest["files"]
        wanted = [n for n in files if n.startswith("development/bundle/")] + ["decision.json", "selection.json",
                                                                              "run.json"]
        for name in wanted:
            content = z.read(name)
            if hashlib.sha256(content).hexdigest() != files[name]:
                raise ValueError(f"Corrupt results member {name}")
            target = stage / name.replace("development/bundle/", "bundle/")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        write(stage / "deployment_index.json", {
            "results_identity": manifest["identity"], "results_sha256": sha(args.results),
            "files": {p.relative_to(stage).as_posix(): sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}})


def extract_new(arms, images, config, interpreters, snapshots, scratch, identity, hours=3.):
    """arm -> (features, wall seconds), one arm at a time on the GPUs it needs, through the worker's Backend."""
    ctx = SimpleNamespace(config=config, interpreters={"main": {"python": sys.executable}} | interpreters,
                          root=Path(scratch), models={}, snapshots=snapshots, clock=Clock(time.time(), hours, 0),
                          log=lambda message: print(message, flush=True), script=Path(worker.__file__))
    backend = worker.Backend(ctx)
    gpus = backend.gpus()
    out = {}
    for arm in arms:
        use = gpus if worker.is_split(ctx, arm) else gpus[:1]
        folder, mine = Path(scratch) / "features" / arm, identity | {"arm": arm, "spec": config["arms"][arm]}
        tick = time.time()
        worker.environment_check(ctx, backend, arm, gpus)
        backend.extract(arm, images, folder, mine, ctx.clock.work_deadline(), use)
        out[arm] = load_features(folder, mine, [i[0] for i in images]), time.time() - tick
    return out


def extract(inputs, args, keep, config):
    """Fixed Ridge base features and E1-E3 as in EXP-038, then the V arms in their own interpreters."""
    base = [a for a in keep if a in plan.BASE]
    tick = time.time()
    features, _, hashes = d38.extract_features(inputs, args, base, config)
    seconds = {"base_features_and_" + "_".join(base): time.time() - tick}
    new = [a for a in keep if a in plan.NEW]
    if new:
        unique = inputs[["painting", "image"]].drop_duplicates().set_index("painting")
        paths = {hashes[image]: str(safe_image_path(args.images, image)) for image in unique.image}
        names = {hashes[image]: image for image in unique.image}
        images = sorted(paths.items(), key=lambda item: names[item[0]])  # Fixed order: by image name.
        row = {digest: i for i, (digest, _) in enumerate(images)}
        snapshots = {a: s for a in new if (s := getattr(args, f"{a.lower()}_snapshot")) is not None}
        with TemporaryDirectory(prefix=".exp042-arms-", dir=args.output.parent) as scratch:
            extracted = extract_new(new, images, config, worker.load_interpreters(args.interpreters), snapshots,
                                    scratch, {"deploy": sha(args.bundle / "deployment_index.json")})
        positions = [row[hashes[image]] for image in unique.image]
        for arm, (values, wall) in extracted.items():
            features[arm] = pd.DataFrame(values[positions], index=unique.index)
            seconds[arm] = wall
    return features, hashes, seconds


def infer(args):
    check(args.bundle, read(args.bundle / "deployment_index.json")["files"])
    bundle = args.bundle / "bundle"
    manifest, selection = read(bundle / "manifest.json"), read(args.bundle / "selection.json")
    selected = selection.get("selected_candidate")
    if not selected:
        raise ValueError("EXP-042 was NO_GO; its best ZIP is the EXP-038 incumbent (use deploy_exp038.py)")
    keep = tuple(d39.parse_candidates(manifest)[selected]) if args.selected_only else tuple(manifest["arms"])
    inputs = read_input(args.input, read(ROOT / "configs/e50_inference.json")["official_languages"])
    if args.features:
        with np.load(args.features, allow_pickle=False) as saved:
            names = saved["paintings"].tolist()
            test = {n: pd.DataFrame(saved[n], index=names) for n in saved.files if n != "paintings"}
        source, seconds = {"precomputed": sha(args.features)}, None
    else:
        test, hashes, seconds = extract(inputs, args, keep, manifest["config"])
        source = {"image_sha256": hashes}
    frame, config, used = d39.predict(bundle, inputs, test, keep)
    if args.selected_only:  # A candidate may be a subset of the selected one's arms; keep only the selected one.
        used = {selected: used[selected]}
    outputs = {name: science.system_frame(frame, name) for name in ["R0_fixed", "R0_corrected", *keep, *used]}
    frames = [submission.validate_archive(path, inputs) for path in args.cscva]
    if len(frames) not in (1, 3):
        raise ValueError("Supply CS-CVA-3 as one ZIP, or the three seed ZIPs (original, 203836, 203936)")
    cscva3 = frames[0] if len(frames) == 1 else science.mean_of(frames, inputs)
    c6 = submission.validate_archive(args.c6, inputs)
    outputs |= science.blends({name: outputs[name] for name in used}, {"cscva3": cscva3}, c6, inputs, config)
    with new_output(args.output) as stage:
        archives = {}
        for name, prediction in outputs.items():
            archive = write_submission(science.canonical(prediction, inputs), inputs, stage / "submissions",
                                       f"exp042_{name}_submission")
            archives[name] = {"sha256": sha(archive), "eligibility": config["eligibility"]["unconfirmed_label"],
                              "flagged_licenses": plan.licenses(config, worker.arms_in(name, used, keep))}
        best = stage / "submissions" / f"exp042_{selection['submission']}_submission.zip"
        (stage / "exp042_best_submission.zip").write_bytes(best.read_bytes())
        write(stage / "inference_receipt.json", {
            "bundle_index_sha256": sha(args.bundle / "deployment_index.json"), "input_sha256": sha(args.input),
            "pairs": len(inputs), "images": int(inputs.image.nunique()), "features": source,
            "arms_extracted": list(keep), "extraction_wall_seconds": seconds,
            "extraction_total_seconds": sum(seconds.values()) if seconds else None,
            "external_components": {"cscva": [sha(p) for p in args.cscva], "c6": sha(args.c6)},
            "selection": selection, "archives": archives, "inputs_used": "artwork pixels and target language only"})
    print(f"Validated {len(inputs)} pairs; outputs in {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--identity")
    i = sub.add_parser("infer")
    for name in ("bundle", "input", "images", "output", "c6"):
        i.add_argument(f"--{name}", type=Path, required=True)
    i.add_argument("--cscva", type=Path, action="append", required=True)
    i.add_argument("--interpreters", type=Path, help="The launcher's interpreter table (needed for V1, V3 and V4)")
    i.add_argument("--features", type=Path, help="Precomputed features (tests)")
    i.add_argument("--selected-only", action="store_true")
    i.add_argument("--device", default="cuda")
    i.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    i.add_argument("--siglip2-python", type=Path, default=ROOT / ".venv-siglip2" /
                   ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))
    for arm in ("e1", "e2", "e3", "v1", "v2", "v3", "v4"):
        i.add_argument(f"--{arm}-snapshot", type=Path)
    args = parser.parse_args()
    (prepare if args.command == "prepare" else infer)(args)
