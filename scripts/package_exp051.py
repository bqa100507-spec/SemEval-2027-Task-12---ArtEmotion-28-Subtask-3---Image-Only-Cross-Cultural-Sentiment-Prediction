#!/usr/bin/env python3
"""EXP-051 January package. ``inner``: the inner encoder predictions of the ABC bank (Linux). ``build``: the private
dataset folder with ``exp051_january.b64`` (code, config, votes, blocked competition pictures) and the four external
files (features and votes; no fitted external model). Deterministic: the same inputs give the same bytes.
"""

import argparse
import base64
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import package_exp046 as p46  # noqa: E402
from deploy_exp051 import EXTERNAL, META  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

POPULATIONS = ("trainval", "trainonly")
SOURCES = ("src/st3", "configs", "scripts/deploy_exp051.py")


def inner(args):
    """Refit the ABC inner heads; their bank must equal the one inside the EXP-046 bundle, bit for bit."""
    worker = p46.worker
    ctx = worker.context(args.base, args.overlay, args.output)
    jobs, frames = [(n, s, "ABC") for n in POPULATIONS for s in worker.SPLITS[1:]], {}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=worker._start,
                             initargs=((ctx.base, ctx.overlay, ctx.root),)) as pool:
        for (name, split, _), _, out, _ in pool.map(p46._fit, jobs):
            frames.setdefault(name, []).append(out)
            print(f"{name}/{split}", flush=True)
    visual = science.spaces(worker.r42.features_for(ctx), plan46.K1)
    for name in POPULATIONS:
        train, table, _, _ = worker.population(ctx, name)
        got = pd.concat(frames[name], ignore_index=True)
        mine = plan46.k1_banks(train, got, plan46.RECIPES["ABC"][1], visual, ctx.neighborhood["minimum_bank_languages"])
        _, _, sealed, _ = plan46.load_bundle(args.bundles / name)
        for system, bank in sealed.items():
            for part in ("numerator", "votes"):
                a, b = getattr(mine[system], part), getattr(bank, part)
                if not np.array_equal(a.to_numpy(), b.reindex(index=a.index, columns=a.columns).to_numpy()):
                    raise ValueError(f"{name}: the refitted {system} bank differs from the EXP-046 bundle")
        rows = plan46.training_rows(table, train, True)
        rows[[*KEYS, *plan46.EMOTIONS]].to_csv(args.output / f"{name}_votes.csv", index=False, lineterminator="\n")
        got[[*KEYS, *plan46.ENCODERS]].sort_values(KEYS, ignore_index=True).to_csv(
            args.output / f"{name}_inner_encoders.csv", index=False, lineterminator="\n", float_format="%.6f")
        print(f"{name}: {len(rows)} vote rows, {train.painting.nunique()} paintings, bank equal to the bundle", flush=True)
    write(args.output / "inner.json", {"bank_equals_exp046_bundle": True, "files": {
        f.name: sha(f) for f in sorted(args.output.glob("*.csv"))}})


def external_files(args):
    """The kept paintings in id order: FP16 V2, CLIP-L, names and binary votes."""
    from fit_exp051_external import load_chunks

    cfg = read(ROOT / "configs/exp051.json")
    parts = [load_chunks(args.chunks, [int(i) for i in f.read_text().split()], cfg) for f in args.ids]
    order = np.array(sum((p[0] for p in parts), []))
    if any(p[2] != parts[0][2] for p in parts):
        raise ValueError("The selections were embedded differently")
    table = pd.read_csv(args.table, keep_default_na=False).set_index("id")
    if table.loc[order].reason.ne("").any() or len(order) != table.reason.eq("").sum():
        raise ValueError("The chunks do not hold exactly the kept paintings")
    sort = np.argsort(order)
    values = np.concatenate([p[1] for p in parts])[sort]
    half = values.astype(np.float16)
    if not np.array_equal(half.astype(np.float32), values):
        raise ValueError("The V2 chunks are not FP16")
    names = table.loc[order[sort]].painting.astype(str).to_numpy()
    with np.load(args.clip) as z:
        clip = z["values"][pd.Index(z["ids"]).get_indexer(order[sort])]
    votes = pd.read_csv(args.votes, keep_default_na=False)
    np.save(args.output / EXTERNAL["v2"], half)
    np.save(args.output / EXTERNAL["clip"], clip)
    pd.DataFrame({"painting": names}).to_csv(args.output / EXTERNAL["paintings"], index=False, lineterminator="\n")
    votes[votes.painting.isin(set(names))].to_csv(args.output / EXTERNAL["votes"], index=False, lineterminator="\n")
    return {n: sha(args.output / n) for n in sorted(EXTERNAL.values())}, len(names)


def seal(files):
    """The ZIP bytes with the member list that the notebook's ``unpack_package`` requires."""
    files = files | {"export_manifest.json": p46.as_json({"files": {n: p46.digest(files[n]) for n in sorted(files)}})}
    return p46.zip_bytes(files)


def build(args):
    source = subprocess.check_output(["git", "rev-parse", args.revision], cwd=ROOT, text=True).strip()
    names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", source, *SOURCES], cwd=ROOT, text=True).split()
    names = [n for n in names if n.endswith((".py", ".json"))]
    files = {f"runtime/{n}": p46.git_bytes(source, n) for n in names}
    for name in (f"{p}_{k}.csv" for p in POPULATIONS for k in ("votes", "inner_encoders")):
        files[name] = (args.inner / name).read_bytes()
        if p46.digest(files[name]) != read(args.inner / "inner.json")["files"][name]:
            raise ValueError(f"{name} differs from its receipt")
    files["competition_clip.npz"] = args.blocked.read_bytes()
    args.output.mkdir(parents=True)
    external, kept = external_files(args)
    abc = args.exp046 / "january_package.json"
    meta = {"experiment": "EXP-051", "source": source, "row": "NE", "contains_fitted_external_model": False,
            "config_sha256": p46.digest(files["runtime/configs/exp051.json"]), "abc_zip_sha256": args.abc_zip_sha,
            "abc_package_json_sha256": sha(abc), "external_paintings": kept, "external_files": external,
            "files": {n: p46.digest(files[n]) for n in sorted(files)}}
    files[META] = p46.as_json(meta)
    packed = seal(files)
    target = args.output / "exp051_january.b64"
    target.write_bytes(base64.encodebytes(packed))
    receipt = {"zip_sha256": p46.digest(packed), "b64_sha256": sha(target), "zip_bytes": len(packed), "source": source,
               "package_json_sha256": p46.digest(files[META]), "members": len(files), "external_files": external,
               "external_paintings": kept, "abc_zip_sha256": args.abc_zip_sha}
    write(args.output.with_suffix(".json"), receipt)
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    i, b = commands.add_parser("inner"), commands.add_parser("build")
    for option in ("base", "overlay", "bundles", "output"):
        i.add_argument(f"--{option}", type=Path, required=True)
    i.add_argument("--workers", type=int, default=3)
    for option in ("inner", "blocked", "chunks", "table", "clip", "votes", "exp046", "output"):
        b.add_argument(f"--{option}", type=Path, required=True)
    b.add_argument("--ids", type=Path, nargs="+", required=True)
    b.add_argument("--abc-zip-sha", required=True)
    b.add_argument("--revision", default="HEAD")
    parsed = parser.parse_args()
    if parsed.command == "inner":
        parsed.output.mkdir(parents=True)
    (inner if parsed.command == "inner" else build)(parsed)
