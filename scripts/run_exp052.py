#!/usr/bin/env python3
"""EXP-052 CPU worker (Linux). The fits are resumable jobs under ``--root``.

``replay``: refit the NE heads from zero; NE composed from them must equal the stored EXP-051 rows exactly.
``fits``: the inner choices, heads and leak tests of the blocks behind ``--rows``. No row is scored.
``score``: every row, the frozen rule, the nested check, Development and the standalone scores (report only).

``--rows F T FT`` scores without arm R; that is allowed only with ``--r-missing`` (the 3 January rule).
"""

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp050 as r50  # noqa: E402  (sets the BLAS thread variables)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from st3 import exp051 as plan51  # noqa: E402
from st3 import exp051_model as model51  # noqa: E402
from st3 import exp052 as plan  # noqa: E402
from st3 import exp052_model as model  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import check, read, sha, write  # noqa: E402

r46, r48, science = r50.r46, r50.r48, r50.science
plan46, plan48, plan49 = r50.plan46, r50.plan48, r50.plan49
SPLITS = ("outer", *r50.INNER)
_CTX = {}


@lru_cache(maxsize=1)
def config():
    return read(ROOT / "configs/exp052.json")


# Features.

@lru_cache(maxsize=1)
def tables(root):
    """phi and psi of the competition paintings."""
    with np.load(root / "phi.npz") as z:
        phi = pd.DataFrame(z["values"], index=z["names"])
    if not (root / "psi.npz").is_file():
        return phi, None
    with np.load(root / "psi.npz") as z:
        return phi, {k: pd.DataFrame(z[k], index=z["names"]) for k in model.SOURCES}


def raw_features(ctx, block):
    if block == plan.LOOKS:
        values, items, _ = r46.r42.sealed_v2(ctx)
        return r46.r38.arm_frame(ctx, np.load(ctx.root / "looks.npy"), items)
    return r46.r42.features_for(ctx)[plan46.ARM if block == plan.V else block]


def with_phi(ctx, block, scale):
    return model51.with_block(raw_features(ctx, block), tables(ctx.root)[0], scale)


def with_psi(ctx, features, option):
    source, scale = plan.split_option(option)
    return features if scale == 0 else model51.with_block(features, model.psi_block(tables(ctx.root)[1], source), scale)


def fit_predict(ctx, block, rows, query, features, names):
    """The heads of one block on ``features``; the prediction columns are called ``names``."""
    rule = ctx.track1["ridge"]
    if block in (plan.V, plan.LOOKS):
        heads, receipts = plan49.fit_model(rows, features, rule, r46.config()["kernel"])
        got = plan49.model_predictions(heads, query, features, "x")
        return {n: got[f"x_{h}"].to_numpy() for n, h in zip(names, plan49.HEADS)}, receipts
    x = np.ascontiguousarray(features.loc[sorted(rows.painting.unique())].to_numpy(dtype=np.float64))
    head, receipt = plan46.fit_sub5_head(rows, x, rule)
    got = r50.plan46.component_predictions({block: head}, query[KEYS].reset_index(drop=True), {block: features})
    return {names[0]: got[block].to_numpy()}, receipt


# Jobs: (kind, block, population, split, scrambled).

def choice_file(kind, block, scrambled=False):
    return f"choices/{'leak_' if scrambled else ''}{kind}_{block}.json"


def chosen(ctx, kind, block, name, scrambled):
    return read(ctx.root / choice_file(kind, block, scrambled))[str(name)]["choice"]


def inner_fold(ctx, name, split, scrambled):
    cfg = config()["inner_choice"]
    train, table, offset, _ = r48.population(ctx, name, scrambled)
    fit, query = plan48.rank_splits(train, cfg["seed"] + offset, cfg["folds"])[split]
    if set(fit.painting) & set(query.painting) or not set(query.painting) <= set(train.painting):
        raise ValueError("An inner choice left the training paintings")
    return plan46.training_rows(table, fit, True), query[[*KEYS, "k", "n"]].reset_index(drop=True)


def options_of(kind):
    return [f"{s:g}" for s in config()["phi"]["scales"]] if kind == "phi" else plan.psi_options(config()["psi"])


def choice_job(ctx, kind, block, name, split, scrambled):
    """The block's prediction (mean of the three heads for V2) for every option on one inner fold."""
    rows, query = inner_fold(ctx, name, split, scrambled)
    out, receipts = query.copy(), {}
    base = None if kind == "phi" else with_phi(ctx, block, chosen(ctx, "phi", block, name, scrambled))
    for option in options_of(kind):
        features = with_phi(ctx, block, float(option)) if kind == "phi" else with_psi(ctx, base, option)
        got, receipts[option] = fit_predict(ctx, block, rows, query, features, plan.columns(block, kind))
        out[option] = np.mean(list(got.values()), axis=0).round(6)
    return out, receipts


def heads_job(ctx, kind, block, name, split, scrambled):
    rows, query = r50.outer_rows(ctx, name, split, scrambled)
    features = with_phi(ctx, block, chosen(ctx, "phi", block, name, scrambled))
    if kind == "psi":
        features = with_psi(ctx, features, chosen(ctx, "psi", block, name, scrambled))
    got, receipts = fit_predict(ctx, block, rows, query, features, plan.columns(block, kind))
    return query[KEYS].reset_index(drop=True).assign(**got), receipts


def folder_of(root, job):
    kind, block, name, split, scrambled = job
    return root / ("leak" if scrambled else "jobs") / kind / f"{block}_{name}_{split}"


def _start(arguments):
    _CTX["ctx"] = r46.context(*arguments)


def _run(job):
    ctx, folder = _CTX["ctx"], folder_of(_CTX["ctx"].root, job)
    if not (folder / "receipt.json").is_file():
        kind, tick = job[0], time.time()
        with threadpool_limits(limits=config()["threads"]):
            out, receipts = (choice_job if kind.endswith("_choice") else heads_job)(ctx, kind.removesuffix("_choice"), *job[1:])
        folder.mkdir(parents=True, exist_ok=True)
        out.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
        write(folder / "receipt.json", {"fits": receipts, "seconds": time.time() - tick, "files": {
            "predictions.csv": sha(folder / "predictions.csv")}})
    return job


def run_jobs(ctx, jobs, workers):
    todo = [j for j in jobs if not (folder_of(ctx.root, j) / "receipt.json").is_file()]
    if not todo:
        return
    with ProcessPoolExecutor(min(workers, len(todo)), mp_context=get_context("spawn"), initializer=_start,
                             initargs=((ctx.base, ctx.overlay, ctx.root),)) as pool:
        for i, job in enumerate(pool.map(_run, todo), 1):
            if i % 5 == 0 or i == len(todo):
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} {'/'.join(map(str, job))}", flush=True)


def stored(ctx, *job, scrambled=False):
    folder = folder_of(ctx.root, (*job, scrambled))
    receipt = read(folder / "receipt.json")
    check(folder, receipt["files"])
    return pd.read_csv(folder / "predictions.csv", dtype=r46.KEY_TYPES)


def fit_block(ctx, kind, block, workers, leak=True):
    """Inner choice, heads and both leak tests of one block."""
    cfg = config()
    cases = [(n, False) for n in r50.POPULATIONS] + [(n, True) for n in r50.FOLDS if leak]
    run_jobs(ctx, [(f"{kind}_choice", block, n, s, x) for n, x in cases for s in range(cfg["inner_choice"]["folds"])], workers)
    found = {False: {}, True: {}}
    for n, x in cases:
        frame = pd.concat([stored(ctx, f"{kind}_choice", block, n, s, scrambled=x)
                           for s in range(cfg["inner_choice"]["folds"])], ignore_index=True)
        scores = {o: plan48.filtered_contrast(frame[[*KEYS, "k", "n"]], frame[o].to_numpy(), cfg["test_like_excluded"])
                  for o in options_of(kind)}
        best = plan.choose_option(scores, options_of(kind))
        found[x][str(n)] = {"choice": float(best) if kind == "phi" else best, "inner_filtered_contrast": scores}
    (ctx.root / "choices").mkdir(exist_ok=True)
    for x in found:
        if found[x]:
            write(ctx.root / choice_file(kind, block, x), found[x])
    if any(found[True][n] != found[False][n] for n in found[True]):
        raise ValueError(f"The leak test failed for the choice {kind}/{block}; nothing is scored")
    run_jobs(ctx, [(kind, block, n, s, False) for n in r50.POPULATIONS for s in SPLITS]
             + [(kind, block, n, "outer", True) for n in r50.FOLDS if leak], workers)
    names, gap = plan.columns(block, kind), None
    if leak:
        gap = max(float(np.abs(stored(ctx, kind, block, n, "outer")[names].to_numpy()
                               - stored(ctx, kind, block, n, "outer", scrambled=True)[names].to_numpy()).max()) for n in r50.FOLDS)
        if gap:
            raise ValueError(f"The leak test failed for the heads {kind}/{block}; nothing is scored: {gap}")
    return {"choices": found[False], "leak": gap}


def joined(ctx, rows, name, split):
    frame = r50.stored(ctx, "abc", "ABC", name, split)[0]
    for kind, block in plan.needed(rows):
        frame = frame.merge(stored(ctx, kind, block, name, split), on=KEYS, validate="one_to_one")
    return frame


def cores(ctx, name, rows):
    """K1' of ``rows`` on one population's query pairs. The neighbour space and the bank are those of NE."""
    train, _, _, query = r48.population(ctx, name)
    visual = science.spaces(r46.r42.features_for(ctx), plan46.K1)["K1"]
    rule = plan51.correction_rule(ctx.neighborhood, read(ROOT / "configs/exp051.json"), "NE")
    outer = joined(ctx, rows, name, "outer")
    inner = pd.concat([joined(ctx, rows, name, s) for s in r50.INNER], ignore_index=True)
    out = query[KEYS].sort_values(KEYS, ignore_index=True)
    for row in rows:
        r46.add(out, row, plan.corrected(train, inner, outer, visual, rule, row))
    return out


def finals(core, keys, c6, rows):
    core, table = keys[KEYS].merge(core, on=KEYS, validate="one_to_one"), keys.copy()
    for row in rows:
        r46.add(table, row, r46.final_row(core.rename(columns={row: "K1"}), c6, keys))
    return table, core


def p2_table(ctx, rows):
    keys = r46.r38.population(ctx)["gold"][[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    with threadpool_limits(limits=config()["threads"]):
        core = pd.concat([cores(ctx, f, rows) for f in r50.FOLDS], ignore_index=True)
    return finals(core, keys, r50.c6_of(ctx), rows)


def development_table(ctx, rows):
    keys = r46.r45.dev_pairs(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    with threadpool_limits(limits=config()["threads"]):
        core = cores(ctx, "trainonly", rows)
    return finals(core, keys, science.canonical(r46.r45.archived_c6(ctx), keys), rows)[0]


def exact(mine, path, column="NE"):
    old = mine[KEYS].merge(pd.read_csv(path, dtype=r46.KEY_TYPES), on=KEYS, validate="one_to_one")
    got = r46.exactness(mine.NE, old[column])
    if got["rows_differing"] or len(old) != len(pd.read_csv(path)):
        raise ValueError(f"NE does not replay against {path.name}; nothing is scored: {got}")
    return got


def replay(ctx, exp051):
    """NE from the heads fitted here against the stored EXP-051 rows."""
    table, core = p2_table(ctx, [plan.REFERENCE])
    found = {"P2": exact(table, exp051 / "rows.csv"), "P2 K1": exact(core, exp051 / "k1.csv"),
             "Development": exact(development_table(ctx, [plan.REFERENCE]), exp051 / "development.csv")}
    write(ctx.root / "replay.json", found)
    print(f"NE replay: {found}", flush=True)
    return found


def standalone(ctx, rows, gold):
    """Report only: Fixed Ridge and the V part of every kind alone on P2."""
    frame = pd.concat([joined(ctx, rows, f, "outer") for f in r50.FOLDS], ignore_index=True)
    out = {}
    for label, row, part in (("fixed", "NE", plan.fixed_part), ("fixed+phi", "F", plan.fixed_part),
                             ("fixed+phi+psi", "FR", plan.fixed_part), ("V+phi", "NE", plan.v_part),
                             ("V+phi+psi", "R", plan.v_part), ("looks+phi", "T", plan.v_part),
                             ("looks+phi+psi", "RT", plan.v_part)):
        if row in rows:
            out[label] = r48.metrics_of(gold, frame[KEYS].assign(p_positive=part(frame, row)), config()["test_like_excluded"])
    return out


def score(ctx, a, rows, fitted):
    cfg, tick = config(), time.time()
    done = {"P2": replay(ctx, a.exp051)}
    gold = r46.r38.population(ctx)["gold"].sort_values(KEYS, ignore_index=True)
    every = [plan.REFERENCE, *rows]
    table, core = p2_table(ctx, every)
    exact(table, a.exp051 / "rows.csv")
    report, paintings, _ = science.p2_report(gold, table, every, {}, cfg | {"gate": cfg["decision"]})
    choice = plan.decide_rows(report, rows, cfg["decision"])
    nested = plan.nested_crossfit(gold, table, rows, cfg)
    decision = plan.final_decision(choice, nested)
    dev = development_table(ctx, every)
    exact(dev, a.exp051 / "development.csv")
    scores = science.development_scores(r46.r45.dev_gold(ctx), {r: dev[KEYS].assign(p_positive=dev[r]) for r in every},
                                        cfg["test_like_excluded"])
    a.output.mkdir(parents=True)
    for name, frame in (("rows", table), ("k1", core), ("development", dev)):
        frame.to_csv(a.output / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6f")
    paintings.to_csv(a.output / "painting_contrast.csv", index=False, lineterminator="\n")
    write(a.output / "p2.json", {"label": "NOT_FOR_SUBMISSION", "replay": done["P2"], "fits": fitted, "checks": choice,
                                 "nested": nested, "decision": decision, "report": report,
                                 "standalone": standalone(ctx, every, gold)})
    write(a.output / "development.json", {
        "used_for_selection": False, "scores": scores,
        "stop_and_look_for_a_bug": plan.development_stop(scores, decision["selected"], cfg["development_stop"])})
    write(a.output / "run.json", {
        "experiment": "EXP-052", "source": a.source, "rows": rows, "r_missing": a.r_missing,
        "config_sha256": sha(ROOT / "configs/exp052.json"), "platform": platform.platform(), "numpy": np.__version__,
        "seconds": time.time() - tick, "files": {p.name: sha(p) for p in sorted(a.output.iterdir())}})
    print(json.dumps({"filtered": choice["filtered_contrast"], "passing": choice["passing"], "decision": decision,
                      "nested": nested["mean_filtered_delta"]}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "overlay", "root", "output", "exp043", "exp046", "exp051"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage", choices=("replay", "fits", "score"), required=True)
    parser.add_argument("--rows", nargs="+", choices=plan.ROWS, default=list(plan.ROWS))
    parser.add_argument("--r-missing", action="store_true", help="Arm R was not complete by 3 January")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--source", default="unknown", help="Git revision, recorded only")
    a = parser.parse_args()
    cfg = config()
    rows = [r for r in plan.ROWS if r in a.rows]
    if sys.platform != "linux":
        raise SystemExit("NE replays exactly on Linux only")
    if a.stage == "score" and rows != (["F", "T", "FT"] if a.r_missing else list(plan.ROWS)):
        parser.error("The rule is applied to all seven rows, or to F, T and FT with --r-missing")
    for file, digest in ((a.exp046 / "run.json", cfg["inputs"]["exp046_run_sha256"]),
                         (a.exp051 / "run.json", cfg["inputs"]["exp051_run_sha256"]),
                         (a.root / "phi.npz", cfg["inputs"]["phi_sha256"]),
                         (a.root / "looks.npy", cfg["inputs"]["looks_sha256"])):
        if sha(file) != digest:
            raise ValueError(f"{file} differs from its pin")
    check(a.exp051, read(a.exp051 / "run.json")["files"])
    if any("R" in r for r in rows) and a.stage != "replay":
        receipt = read(a.root / "psi_receipt.json")
        if sha(a.root / "psi.npz") != receipt["files"]["psi.npz"]:
            raise ValueError("psi differs from its receipt")
    r50._CTX.update(exp043=a.exp043, exp046=a.exp046)
    ctx = r46.context(a.base, a.overlay, a.root)
    fitted = {"phi/V": fit_block(ctx, "phi", plan.V, a.workers)}
    if not (a.root / "replay.json").is_file():
        replay(ctx, a.exp051)
    if a.stage == "replay":
        return
    for kind, block in sorted(plan.needed(rows)):  # every phi block before every psi block
        fitted[f"{kind}/{block}"] = fit_block(ctx, kind, block, a.workers)
        print(f"{kind}/{block}: { {n: c['choice'] for n, c in fitted[f'{kind}/{block}']['choices'].items()} }", flush=True)
    if a.stage == "score":
        score(ctx, a, rows, fitted)


if __name__ == "__main__":
    main()
