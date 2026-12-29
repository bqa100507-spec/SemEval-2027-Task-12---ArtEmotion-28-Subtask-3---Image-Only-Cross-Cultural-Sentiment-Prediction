#!/usr/bin/env python3
"""EXP-051 CPU worker (Linux) for arms E and M. ``--root`` already holds the ABC fits (``jobs/abc``).

``gate``: ABC replay, leak test, rows E and M on P2 and the frozen pilot gate. ``score``: all seven rows, the rule and
Development. Fits are resumable jobs; one root belongs to one external model (the hash of phi is checked).
"""

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp050 as r50  # noqa: E402  (sets the BLAS thread variables)
import run_exp051 as r51  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from st3 import exp051 as plan  # noqa: E402
from st3 import exp051_model as model  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import check, read, sha, write  # noqa: E402

r46, r48, r49, science = r50.r46, r50.r48, r50.r49, r50.science
plan46, plan48, plan49 = r50.plan46, r50.plan48, r50.plan49
SPLITS = ("outer", *r50.INNER)
_CTX = {}


def config():
    return read(ROOT / "configs/exp051.json")


def phi_table(root):
    with np.load(root / "phi.npz") as z:
        return pd.DataFrame(z["values"], index=z["names"])


def block(ctx, scale):
    v2 = r46.r42.features_for(ctx)[plan46.ARM]
    return model.with_block(v2, phi_table(ctx.root), scale)


# Jobs: (kind, population, split, scrambled).

def scale_job(ctx, name, split, scrambled):
    """The mean of the three V2 heads for every scale, on one inner fold of the population's training paintings."""
    cfg = config()["E"]
    train, table, offset, _ = r48.population(ctx, name, scrambled)
    fit, query = plan48.rank_splits(train, cfg["inner_seed"] + offset, cfg["inner_folds"])[split]
    if set(fit.painting) & set(query.painting) or not set(query.painting) <= set(train.painting):
        raise ValueError("The scale choice left the training paintings")
    rows, out, receipts = plan46.training_rows(table, fit, True), query[[*KEYS, "k", "n"]].reset_index(drop=True), {}
    for scale in cfg["scales"]:
        features = block(ctx, scale)
        heads, receipts[str(scale)] = plan49.fit_model(rows, features, ctx.track1["ridge"], r46.config()["kernel"])
        got = plan49.model_predictions(heads, out, features, "E")
        out[str(scale)] = got[list(plan.E_COLUMNS)].mean(axis=1).round(6)
    return out, receipts


def heads_job(ctx, name, split, scrambled):
    rows, query = r50.outer_rows(ctx, name, split, scrambled)
    features = block(ctx, read(ctx.root / scale_file(scrambled))[str(name)]["scale"])
    heads, receipts = plan49.fit_model(rows, features, ctx.track1["ridge"], r46.config()["kernel"])
    return plan49.model_predictions(heads, query, features, "E"), receipts


JOBS = {"scales": scale_job, "E": heads_job}


def scale_file(scrambled):
    return f"{'leak_' if scrambled else ''}scales.json"


def folder_of(root, job):
    kind, name, split, scrambled = job
    return root / ("leak" if scrambled else "jobs") / kind / f"{name}_{split}"


def _start(arguments):
    _CTX["ctx"] = r46.context(*arguments)


def _run(job):
    ctx, folder = _CTX["ctx"], folder_of(_CTX["ctx"].root, job)
    if not (folder / "receipt.json").is_file():
        with threadpool_limits(limits=config()["threads"]):
            out, receipts = JOBS[job[0]](ctx, *job[1:])
        folder.mkdir(parents=True, exist_ok=True)
        out.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
        write(folder / "receipt.json", receipts | {"files": {"predictions.csv": sha(folder / "predictions.csv")}})
    return job


def run_jobs(ctx, jobs, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_start,
                             initargs=((ctx.base, ctx.overlay, ctx.root),)) as pool:
        for i, job in enumerate(pool.map(_run, jobs)):
            print(f"[{time.strftime('%H:%M:%S')}] {i + 1}/{len(jobs)} {'/'.join(map(str, job))}", flush=True)


def stored(ctx, *job, scrambled=False):
    folder = folder_of(ctx.root, (*job, scrambled))
    check(folder, read(folder / "receipt.json")["files"])
    return pd.read_csv(folder / "predictions.csv", dtype=r46.KEY_TYPES)


def fits(ctx, populations, workers):
    """Scale choices, heads and the leak test (scrambled votes outside the training paintings change nothing)."""
    cfg = config()
    cases = [(n, x) for x in (False, True) for n in (r50.FOLDS if x else populations)]
    run_jobs(ctx, [("scales", n, s, x) for n, x in cases for s in range(cfg["E"]["inner_folds"])], workers)
    chosen = {}
    for x in (False, True):
        chosen[x] = {}
        for n in [n for n, y in cases if y == x]:
            frame = pd.concat([stored(ctx, "scales", n, s, scrambled=x) for s in range(cfg["E"]["inner_folds"])],
                              ignore_index=True)
            scores = {s: plan48.filtered_contrast(frame[[*KEYS, "k", "n"]], frame[str(s)].to_numpy(),
                                                  cfg["test_like_excluded"]) for s in cfg["E"]["scales"]}
            chosen[x][str(n)] = {"scale": model.choose_scale(scores),
                                 "inner_filtered_contrast": {str(s): v for s, v in scores.items()}}
        write(ctx.root / scale_file(x), chosen[x])
    if any(chosen[True][str(n)] != chosen[False][str(n)] for n in r50.FOLDS):
        raise ValueError("The leak test failed for the scale choice; nothing is scored")
    run_jobs(ctx, [("E", n, s, False) for n in populations for s in SPLITS]
             + [("E", n, "outer", True) for n in r50.FOLDS], workers)
    leak = max(float(np.abs(stored(ctx, "E", n, "outer")[list(plan.E_COLUMNS)].to_numpy()
                            - stored(ctx, "E", n, "outer", scrambled=True)[list(plan.E_COLUMNS)].to_numpy()).max())
               for n in r50.FOLDS)
    if leak:
        raise ValueError(f"The leak test failed for the heads; nothing is scored: {leak}")
    zero = {}
    for n in populations:  # scale 0 is ABC
        if chosen[False][str(n)]["scale"] == 0:
            a = r50.joined(ctx, [plan.REFERENCE], n, "outer").merge(stored(ctx, "E", n, "outer"), on=KEYS)
            zero[str(n)] = float(np.abs(a[list(plan49.PARTS)].to_numpy() - a[list(plan.E_COLUMNS)].to_numpy()).max())
    if any(zero.values()):
        raise ValueError(f"Scale 0 differs from ABC: {zero}")
    return {"scales": chosen[False], "leak": leak, "scale_zero_gap": zero}


def cores(ctx, cfg, name, rows):
    train, _, _, query = r48.population(ctx, name)
    visual = science.spaces(r46.r42.features_for(ctx), plan46.K1)["K1"]
    space = model.five_block_space(visual, phi_table(ctx.root))
    joined = {s: r50.joined(ctx, [plan.REFERENCE], name, s).merge(stored(ctx, "E", name, s), on=KEYS,
                                                                  validate="one_to_one") for s in SPLITS}
    inner = pd.concat([joined[s] for s in r50.INNER], ignore_index=True)
    out = query[KEYS].sort_values(KEYS, ignore_index=True)
    for row in rows:
        r46.add(out, row, plan.corrected(train, inner, joined["outer"], visual, ctx.neighborhood, cfg, row, space))
    return out


def finals(core, keys, c6, rows):
    core, table = keys[KEYS].merge(core, on=KEYS, validate="one_to_one"), keys.copy()
    for row in rows:
        r46.add(table, row, r46.final_row(core.rename(columns={row: "K1"}), c6, keys))
    return table, core


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "overlay", "root", "output", "exp043", "exp046", "external"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage", choices=("gate", "score"), required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--source", default="unknown", help="Git revision, recorded only")
    a = parser.parse_args()
    cfg, tick = config(), time.time()
    if sys.platform != "linux":
        raise SystemExit("ABC replays exactly on Linux only")
    if sha(a.exp046 / "run.json") != cfg["inputs"]["exp046_run_sha256"]:
        raise ValueError("The EXP-046 run differs from its pin")
    check(a.exp046, read(a.exp046 / "run.json")["files"])
    receipt = read(a.external / "receipt.json")
    check(a.external, receipt["files"])
    if not (a.root / "phi.npz").is_file():
        (a.root / "phi.npz").write_bytes((a.external / "phi.npz").read_bytes())
    if sha(a.root / "phi.npz") != receipt["files"]["phi.npz"]:
        raise ValueError("This root belongs to another external model")
    r50._CTX.update(exp043=a.exp043, exp046=a.exp046)
    ctx = r46.context(a.base, a.overlay, a.root)
    gold = r46.r38.population(ctx)["gold"].sort_values(KEYS, ignore_index=True)
    rows = [plan.REFERENCE, *(cfg["pilot_gate"]["rows"] if a.stage == "gate" else cfg["rows"])]
    populations = r50.FOLDS if a.stage == "gate" else r50.POPULATIONS
    with threadpool_limits(limits=cfg["threads"]):  # ABC first, before anything new is fitted
        first = pd.concat([r51.cores(ctx, cfg, f) for f in r50.FOLDS], ignore_index=True)
    table, core = r51.finals(first, gold[[*KEYS, "fold"]], r50.c6_of(ctx))
    replay = r51.exact(r49.abc_replay(ctx, a.exp046, table, core.ABC, "p2", ("rows", "k1")))
    fitted = fits(ctx, populations, a.workers)
    with threadpool_limits(limits=cfg["threads"]):
        core = pd.concat([cores(ctx, cfg, f, rows) for f in r50.FOLDS], ignore_index=True)
    table, core = finals(core, gold[[*KEYS, "fold"]], r50.c6_of(ctx), rows)
    r51.exact(r49.abc_replay(ctx, a.exp046, table, core.ABC, "p2", ("rows", "k1")))
    report, paintings, _ = science.p2_report(gold, table, rows, {}, cfg | {"gate": cfg["decision"]})
    checks = plan48.decide_rows(report, rows[1:], cfg["decision"] | {
        "tie_order": [r for r in cfg["decision"]["tie_order"] if r in rows]})
    a.output.mkdir(parents=True)
    result = {"stage": a.stage, "label": "NOT_FOR_SUBMISSION", "external": receipt["fit"], "replay": replay, "fits": fitted,
              "checks": checks, "report": report}
    if a.stage == "gate":
        numbers = {r: checks["checks"][r]["numbers"] for r in rows[1:]}
        result["pilot_gate"] = plan.pilot_gate(
            {r: (n["filtered_contrast_delta"], n["filtered_fold_wins"]) for r, n in numbers.items()}, cfg)
    if a.stage == "score":
        nested = plan48.nested_crossfit(gold, table, rows[1:], cfg)
        result |= {"nested": nested, "decision": plan48.final_decision(checks, nested)}
        with threadpool_limits(limits=cfg["threads"]):
            dev_core = cores(ctx, cfg, "trainonly", rows)
        keys = r46.r45.dev_pairs(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
        dev, _ = finals(dev_core, keys, science.canonical(r46.r45.archived_c6(ctx), keys), rows)
        dev_replay = r51.exact(r49.abc_replay(ctx, a.exp046, dev, None, "development", ("predictions",)))
        scores = science.development_scores(r46.r45.dev_gold(ctx), {
            r: dev[KEYS].assign(p_positive=dev[r]) for r in rows}, cfg["test_like_excluded"])
        dev.to_csv(a.output / "development.csv", index=False, lineterminator="\n", float_format="%.6f")
        write(a.output / "development.json", {"used_for_selection": False, "replay": dev_replay, "scores": scores,
              "stop_and_look_for_a_bug": plan48.development_stop(scores, result["decision"]["selected"],
                                                                 cfg["development_stop"])})
    for name, frame in (("rows", table), ("k1", core)):
        frame.to_csv(a.output / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6f")
    paintings.to_csv(a.output / "painting_contrast.csv", index=False, lineterminator="\n")
    write(a.output / "p2.json", result)
    write(a.output / "run.json", {
        "experiment": "EXP-051", "stage": a.stage, "source": a.source, "config_sha256": sha(ROOT / "configs/exp051.json"),
        "platform": platform.platform(), "numpy": np.__version__, "seconds": time.time() - tick,
        "files": {p.name: sha(p) for p in sorted(a.output.iterdir())}})
    print(json.dumps({"checks": checks["checks"], "pilot_gate": result.get("pilot_gate"), "scales": {k: v["scale"] for k, v in fitted["scales"].items()}}, indent=1))


if __name__ == "__main__":
    main()
