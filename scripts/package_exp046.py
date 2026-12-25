#!/usr/bin/env python3
"""Refit the selected EXP-046 row (train-only and train+val, CPU, Linux) and build ``exp046_january.b64``.

``fit``: the row's heads and neighborhood bank on both populations, saved as K1 bundles. The train-only outer fit must
reproduce the predictions stored by the P2 run. ``build``: the EXP-045 January package with k1/trainval replaced and
the runtime extended; everything else keeps its bytes. The ZIP is deterministic (sorted members, fixed dates).
"""

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd

import run_exp046 as worker
from st3 import exp038 as science
from st3 import exp046 as plan
from st3.exp036_io import read, sha, write
from st3.exp045 import digest

NEW_RUNTIME = ("src/st3/exp046.py", "configs/exp046.json", "scripts/deploy_exp046.py",
               "scripts/january_kaggle_exp046.py", "scripts/deploy_exp045.py", "scripts/january_kaggle.py")
META = "january_package.json"


def _fit(job):
    """One population/split of the selected row's head family."""
    from threadpoolctl import threadpool_limits

    name, split, row = job
    ctx = worker._CTX["ctx"]
    train, table, offset, query = worker.population(ctx, name)
    if split != "outer":
        train, query = plan.inner_splits(train, ctx.track1, offset)[split]
    all_pairs, parts = plan.RECIPES[row]
    features = worker.r42.features_for(ctx)
    with threadpool_limits(limits=worker.config()["threads"]):
        heads, receipts = plan.fit_family(train, table, features, ctx.track1, worker.config(), all_pairs,
                                          (*plan.ENCODERS, *parts))
        out = plan.head_predictions(heads, query, features) if query is not None else None
    return job, (heads if split == "outer" else None), out, receipts


def fit(args):
    ctx = worker.context(args.base, args.overlay, args.run)
    row = read(args.run / "p2/p2.json")["decision"]["selected"]
    if row == plan.REFERENCE:
        raise ValueError("EXP-046 is NO_CHANGE: nothing to package")
    jobs = [(name, split, row) for name in ("trainval", "trainonly") for split in worker.SPLITS]
    done = {}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=worker._start,
                             initargs=((ctx.base, ctx.overlay, ctx.root),)) as pool:
        for (name, split, _), heads, out, receipts in pool.map(_fit, jobs):
            done[name, split] = (heads, out, receipts)
            print(f"[{time.strftime('%H:%M:%S')}] refitted {name}/{split}", flush=True)
    features = worker.r42.features_for(ctx)
    visual, info = science.spaces(features, plan.K1), {"row": row}
    family = "n1" if plan.RECIPES[row][0] else "n5"
    for name in ("trainval", "trainonly"):
        train, table, _, _ = worker.population(ctx, name)
        used = plan.training_rows(table, train, plan.RECIPES[row][0])
        if name == "trainonly":
            for split in worker.SPLITS:
                old = worker.job_frame(ctx, name, split, family)
                new = done[name, split][1]
                if not new.reset_index(drop=True).equals(old[list(new.columns)]):
                    raise ValueError(f"The train-only refit differs from the P2 run at {split}")
        inner = pd.concat([done[name, s][1] for s in worker.SPLITS[1:]], ignore_index=True)
        parts = plan.RECIPES[row][1]
        banks = plan.k1_banks(train, inner, parts, visual, ctx.neighborhood["minimum_bank_languages"])
        folder = args.output / name
        shutil.rmtree(folder, ignore_errors=True)
        summary = {"population": name, "paintings": int(train.painting.nunique()), "pairs_n5": len(train),
                   "pairs_fitted": len(used), "votes_fitted": int(used.n.sum()),
                   "config_sha256": sha(ROOT / "configs/exp046.json")}
        plan.save_bundle(folder, row, done[name, "outer"][0], banks, features, sorted(train.painting.unique()),
                         ctx.neighborhood, summary)
        info[name] = summary | {"manifest_sha256": sha(folder / "manifest.json"), "optimizers": {
            h: {k: v for k, v in r.items() if k != "seconds" and "sub5" not in k}
            for h, r in done[name, "outer"][2].items()}}
    write(args.output / "fit.json", info)
    print(json.dumps({k: v if k == "row" else {x: y for x, y in v.items() if x != "optimizers"}
                      for k, v in info.items()}, indent=1))


def git_bytes(revision, name):
    return subprocess.run(["git", "show", f"{revision}:{name}"], cwd=ROOT, check=True, capture_output=True).stdout


def zip_bytes(files):
    """Deterministic ZIP: sorted members, 1980 dates, fixed attributes."""
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in sorted(files):
            info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr, info.create_system = ZIP_DEFLATED, 0o644 << 16, 3
            archive.writestr(info, files[name], compresslevel=6)
    return buffer.getvalue()


def as_json(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def package_files(parent, bundle, runtime, source):
    """{member: bytes} from the EXP-045 package, the new K1 bundle and the new runtime files."""
    old = json.loads(parent[META])
    files = {n: c for n, c in parent.items() if n not in (META, "export_manifest.json")
             and not n.startswith("k1/trainval/")}
    if {n: digest(c) for n, c in parent.items() if n not in (META, "export_manifest.json")} != old["files"]:
        raise ValueError("The EXP-045 package does not match its own manifest")
    files |= {f"k1/trainval/{n}": c for n, c in bundle.items()} | {f"runtime/{n}": c for n, c in runtime.items()}
    nested = [n for n, c in files.items() if n.endswith((".zip", ".b64")) and not n.startswith("c6/")]
    if nested:
        raise ValueError(f"Nested archives in the package: {nested}")
    manifest = json.loads(bundle["manifest.json"])
    meta = old | {"experiment": "EXP-046", "source": source, "parent": {"experiment": "EXP-045",
                                                                        "source": old["source"]},
                  "k1_row": manifest["row"], "files": {n: digest(files[n]) for n in sorted(files)}}
    return files | {META: as_json(meta)}


def build(args):
    receipt = read(args.parent.with_suffix(".json"))
    content = base64.b64decode(b"".join(args.parent.read_bytes().split()), validate=True)
    if digest(content) != receipt["zip_sha256"]:
        raise ValueError("The EXP-045 January package differs from its receipt")
    with ZipFile(io.BytesIO(content)) as archive:
        parent = {n: archive.read(n) for n in archive.namelist()}
    source = subprocess.run(["git", "rev-parse", args.revision], cwd=ROOT, check=True, capture_output=True,
                            text=True).stdout.strip()
    bundle = {p.name: p.read_bytes() for p in sorted((args.bundles / "trainval").iterdir())}
    # C6's two archived EXP-037 submission ZIPs belong to its sealed bundle and stay (the C6 seal lists them).
    files = package_files(parent, bundle, {n: git_bytes(source, n) for n in NEW_RUNTIME}, source)
    identity = json.loads(parent["export_manifest.json"])["identity"]
    files["export_manifest.json"] = as_json({"identity": identity, "files": {n: digest(c) for n, c in
                                                                           sorted(files.items())}})
    packed = zip_bytes(files)
    args.output.mkdir(parents=True, exist_ok=True)
    encoded = args.output / "exp046_january.b64"
    encoded.write_bytes(base64.encodebytes(packed))
    write(args.output / "exp046_january.json", {
        "zip_sha256": digest(packed), "b64_sha256": sha(encoded), "zip_bytes": len(packed), "source": source,
        "k1_row": json.loads(bundle["manifest.json"])["row"], "composition": json.loads(files[META])["composition"],
        "parent_zip_sha256": receipt["zip_sha256"], "members": len(files),
        "next": "Create one private dataset from exp046_january.b64. In ST3_January_EXP046_Kaggle.ipynb set "
                "PACKAGE_SHA256 to zip_sha256."})
    print(json.dumps(read(args.output / "exp046_january.json"), indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    f = commands.add_parser("fit")
    for option in ("base", "overlay", "run", "output"):
        f.add_argument(f"--{option}", type=Path, required=True)
    f.add_argument("--workers", type=int, default=4)
    b = commands.add_parser("build")
    for option in ("parent", "bundles", "output"):
        b.add_argument(f"--{option}", type=Path, required=True)
    b.add_argument("--revision", default="HEAD")
    parsed = parser.parse_args()
    (fit if parsed.command == "fit" else build)(parsed)
