#!/usr/bin/env python3
"""EXP-046 worker (CPU, Linux for the decisive run): Validate -> Fits -> P2 decision -> Development report.

Every fit is a job (population, split): the five outer P2 folds and the train-only population, each with its outer
heads (split "outer") and the three inner fits that feed the neighborhood bank. One job fits both head families (n >= 5
and n >= 1) and stores only six-decimal predictions, so all rows are composed from the same fits. R1 composed here must
equal the sealed EXP-044 R1 OOF exactly, otherwise nothing is scored.
"""

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "2")
ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import run_exp038 as r38
import run_exp042 as r42
import run_exp045 as r45
from st3 import exp038 as science
from st3 import exp045 as plan45
from st3 import exp046 as plan
from st3.data import KEYS
from st3.exp036_io import check, read, sha, write
from st3.exp038_io import Clock
from st3.exp041 import language_deltas

FOLDS = (1, 2, 3, 4, 5)
SPLITS = ("outer", 0, 1, 2)
KEY_TYPES = {"painting": str, "language": str}


def config():
    return read(ROOT / "configs/exp046.json")


def context(base, overlay, root):
    pins = config()["inputs"]
    return r45.Context(base=Path(base), overlay=Path(overlay), root=Path(root), output=Path(root),
                       base_sha=pins["base_manifest_sha256"], overlay_sha=pins["overlay_manifest_sha256"],
                       clock=Clock(time.time(), 24, 0))


def population(ctx, name):
    """(fitting pairs with n >= 5, vote table, bank split seed offset, outer query pairs)."""
    if name == "trainval":
        pop = r45.trainval(ctx)["population"]
        return pop.pairs, plan.vote_table(pop.annotations), 0, None
    table = plan.vote_table(r45.base_annotations(ctx))
    if name == "trainonly":
        return r38.population(ctx)["train"], table, 0, r45.dev_pairs(ctx)
    gold = r38.population(ctx)["gold"]
    return gold.loc[gold.fold.ne(name)], table, int(name), gold.loc[gold.fold.eq(name)]


def fit_job(ctx, name, split, heads=plan.HEADS):
    """{family: predictions} on the split's query pairs, the fitted heads and the receipts."""
    train, table, offset, query = population(ctx, name)
    if split != "outer":
        train, query = plan.inner_splits(train, ctx.track1, offset)[split]
    if query is not None and set(train.painting) & set(query.painting):
        raise ValueError(f"{name}/{split}: a query painting is in the fitting set")
    features, out, receipts, fitted = r42.features_for(ctx), {}, {}, {}
    with threadpool_limits(limits=config()["threads"]):
        for family, all_pairs in (("n5", False), ("n1", True)):
            fitted[family], receipts[family] = plan.fit_family(train, table, features, ctx.track1, config(), all_pairs,
                                                               heads)
            if query is not None:
                out[family] = plan.head_predictions(fitted[family], query, features)
    receipts["fit_paintings"] = int(train.painting.nunique())
    return out, fitted, receipts


_CTX = {}


def _start(arguments):
    _CTX["ctx"] = context(*arguments)


def _run(job):
    name, split = job
    folder = _CTX["ctx"].root / "jobs" / f"{name}_{split}"
    if not (folder / "receipt.json").is_file():
        tick = time.time()
        out, _, receipts = fit_job(_CTX["ctx"], name, split)
        folder.mkdir(parents=True, exist_ok=True)
        for family, frame in out.items():
            frame.to_csv(folder / f"{family}.csv", index=False, lineterminator="\n", float_format="%.6f")
        write(folder / "receipt.json", receipts | {"seconds": time.time() - tick,
                                                   "files": {f"{n}.csv": sha(folder / f"{n}.csv") for n in out}})
    return job


def run_jobs(ctx, jobs, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_start,
                             initargs=((ctx.base, ctx.overlay, ctx.root),)) as pool:
        for job in pool.map(_run, jobs):
            print(f"[{time.strftime('%H:%M:%S')}] fitted {job[0]}/{job[1]}", flush=True)


def job_frame(ctx, name, split, family):
    folder = ctx.root / "jobs" / f"{name}_{split}"
    check(folder, read(folder / "receipt.json")["files"])
    return pd.read_csv(folder / f"{family}.csv", dtype=KEY_TYPES)


def compose_core(ctx, name):
    """{row: K1 frame} on the population's query pairs, from the stored fits."""
    train, _, _, query = population(ctx, name)
    visual = science.spaces(r42.features_for(ctx), plan.K1)
    out = {}
    for row, (all_pairs, parts) in plan.RECIPES.items():
        family = "n1" if all_pairs else "n5"
        inner = pd.concat([job_frame(ctx, name, s, family) for s in SPLITS[1:]], ignore_index=True)
        banks = plan.k1_banks(train, inner, parts, visual, ctx.neighborhood["minimum_bank_languages"])
        out[row] = plan.corrected_k1(banks, query[KEYS], job_frame(ctx, name, "outer", family), parts, visual,
                                     ctx.neighborhood)
    return out


def final_row(k1, c6, keys):
    keys = keys[KEYS].sort_values(KEYS, ignore_index=True)
    return plan45.final(science.system_frame(k1, "K1"), c6, keys, {"final": {"weights": config()["final_weights"]}})


def sealed(path, digest):
    if sha(path) != digest or read(path.parent / "seal.json")["files"].get(path.name) != digest:
        raise ValueError(f"{path} differs from its pin or seal")
    return pd.read_csv(path, dtype=KEY_TYPES)


def add(table, name, frame, column="p_positive"):
    table[name] = table[KEYS].merge(frame[[*KEYS, column]], on=KEYS, validate="one_to_one")[column].to_numpy()


def exactness(mine, reference):
    difference = np.abs(mine.to_numpy(dtype=float) - reference.to_numpy(dtype=float))
    return {"rows": len(difference), "rows_differing": int((difference > 0).sum()),
            "max_abs_difference": float(difference.max())}


def stage_p2(ctx, exp043, exp044, require_exact):
    gold, cfg, pins = r38.population(ctx)["gold"], config(), config()["inputs"]
    archived = sealed(exp044 / "p2/rows.csv", pins["exp044_rows_sha256"])
    c6 = sealed(exp043 / "p2/C6_oof.csv", pins["exp043_c6_oof_sha256"])
    old_k1 = sealed(exp043 / "p2/k1_k1r.csv", pins["exp043_k1_sha256"])
    pieces = {row: [] for row in plan.RECIPES}
    for fold in FOLDS:
        for row, frame in compose_core(ctx, fold).items():
            pieces[row].append(frame)
    table = gold[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    c6 = science.canonical(c6, table)
    core = table.copy()
    for row, frames in pieces.items():
        frame = pd.concat(frames, ignore_index=True)
        add(core, row, frame, "K1")
        add(core, f"{row}_mix", frame, "K1_mix")
        add(table, row, final_row(frame, c6, table))
    order = table[KEYS]
    replay = {"R1": exactness(table.R1, order.merge(archived, on=KEYS, validate="one_to_one").R1),
              "K1": exactness(core.R1, order.merge(old_k1, on=KEYS, validate="one_to_one").K1)}
    if require_exact and any(r["rows_differing"] for r in replay.values()):
        raise ValueError(f"The R1 replay is not exact on Linux; nothing is scored: {replay}")
    gate = cfg | {"gate": cfg["decision"]}
    report, paintings, _ = science.p2_report(gold, table, [plan.REFERENCE, *plan.ROWS], {}, gate)
    rows = plan.decide_rows(report, cfg["decision"])
    nested = plan.nested_crossfit(gold, table, cfg)
    alone, _, _ = science.p2_report(gold, core, [plan.REFERENCE, *plan.ROWS], {}, gate)
    mix, _, _ = science.p2_report(gold, core.drop(columns=[*plan.RECIPES]).rename(
        columns={f"{r}_mix": r for r in plan.RECIPES}), [plan.REFERENCE, *plan.ROWS], {}, gate)
    folder = ctx.root / "p2"
    folder.mkdir(exist_ok=True)
    table.to_csv(folder / "rows.csv", index=False, lineterminator="\n", float_format="%.6f")
    core.to_csv(folder / "k1.csv", index=False, lineterminator="\n", float_format="%.6f")
    paintings.to_csv(folder / "painting_contrast.csv", index=False, lineterminator="\n")
    language_deltas(gold, table, list(plan.ROWS), reference=plan.REFERENCE,
                    excluded=cfg["test_like_excluded"]).to_csv(folder / "language_deltas.csv", index=False,
                                                               lineterminator="\n")
    result = {"replay": replay, "decision": plan.final_decision(rows, nested), "rows": rows, "nested": nested,
              "report": report, "standalone_k1": alone, "standalone_k1_before_correction": mix}
    write(folder / "p2.json", result)
    return result


def stage_development(ctx, require_exact):
    """Report only: the train-only versions on Development. Nothing here feeds the decision."""
    dev, gold = r45.dev_pairs(ctx), r45.dev_gold(ctx)
    cores = compose_core(ctx, "trainonly")
    table = dev[KEYS].sort_values(KEYS, ignore_index=True)
    archived = pd.read_csv(ctx.overlay / "exp042/development_predictions.csv", dtype=KEY_TYPES)
    add(table, "archived_K1", archived, "K1")
    c6 = science.canonical(r45.archived_c6(ctx), table)
    systems = {}
    for row, frame in cores.items():
        add(table, f"K1_{row}", frame, "K1")
        systems[f"K1_{row}"] = science.system_frame(frame, "K1")
        systems[row] = final_row(frame, c6, table)
        add(table, row, systems[row])
    replay = exactness(table.K1_R1, table.archived_K1)
    if require_exact and replay["rows_differing"]:
        raise ValueError(f"The train-only K1 replay is not exact on Linux: {replay}")
    result = {"replay_K1": replay, "scores": science.development_scores(gold, systems, config()["test_like_excluded"]),
              "used_for_selection": False}
    folder = ctx.root / "development"
    folder.mkdir(exist_ok=True)
    table.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
    write(folder / "development.json", result)
    return result


def sub5_table(ctx):
    receipt = read(ctx.root / "jobs/trainonly_outer/receipt.json")["n1"]
    names = [n for n in plan.HEADS if n != plan.EMOTION8]
    return {n: receipt[n]["sub5_intercepts"] for n in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "output", "exp043", "exp044"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--source", default="unknown", help="Git revision, recorded only")
    args = parser.parse_args()
    exact = sys.platform == "linux"
    args.output.mkdir(parents=True, exist_ok=True)
    ctx, tick = context(args.base, args.overlay, args.output), time.time()
    run_jobs(ctx, [(n, s) for s in SPLITS for n in (*FOLDS, "trainonly")], args.workers)
    p2 = stage_p2(ctx, args.exp043, args.exp044, exact)
    development = stage_development(ctx, exact)
    write(args.output / "sub5_intercepts.json", sub5_table(ctx))
    files = {p.relative_to(args.output).as_posix(): sha(p) for p in sorted(args.output.rglob("*"))
             if p.is_file() and p.name != "run.json"}
    write(args.output / "run.json", {
        "experiment": "EXP-046", "source": args.source, "config_sha256": sha(ROOT / "configs/exp046.json"),
        "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
        "exact_required": exact, "seconds": time.time() - tick, "files": files})
    print(json.dumps({"replay": p2["replay"], "development_replay": development["replay_K1"],
                      "decision": p2["decision"], "seconds": time.time() - tick}, indent=1))


if __name__ == "__main__":
    main()
