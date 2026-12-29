#!/usr/bin/env python3
"""EXP-050 CPU worker (Linux). The fits are resumable jobs shared by both stages.

``fits``: the fits that the given arms need, the inner choices and the leak test. No score of a new row is computed.
``score``: every row, the frozen rule, the report-only scores and Development.

ABC recomputed here must equal the sealed EXP-046 rows exactly before any new row is scored. ``--arms T2`` needs no
Kaggle output; scoring it alone is allowed only with ``--t2-alone`` (the 2 January rule of the config).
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

import run_exp046 as r46  # noqa: E402  (sets the BLAS thread variables)
import run_exp048 as r48  # noqa: E402
import run_exp049 as r49  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from st3 import exp038 as science  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3 import exp048 as plan48  # noqa: E402
from st3 import exp049 as plan49  # noqa: E402
from st3 import exp050 as plan  # noqa: E402
from st3 import exp050_gpu as gpu  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import check, read, sha, write  # noqa: E402
from st3.exp037_diagnostics import pair_diversity  # noqa: E402
from st3.metrics import painting_scores  # noqa: E402

FOLDS, INNER = r46.FOLDS, (0, 1, 2)
POPULATIONS = (*FOLDS, "trainonly")
BLOCK_OF = {"T1": plan.VIEW, "T2": plan.ORIGINAL, "T3": plan.LOOKS}
_CTX = {}


@lru_cache(maxsize=1)
def config():
    return read(ROOT / "configs/exp050.json")


# Features.

def assemble(folder, sealed_keys, sealed):
    """{view: rows} and the looks feature from the downloaded pieces; the original 100_last is the sealed V2 row."""
    cfg, run = config(), read(folder / "run.json")
    if read(folder / "keys.json") != list(sealed_keys) or run["result"]["missing"]:
        raise ValueError("The Kaggle output is incomplete or belongs to other images")
    looks = {}
    for look in plan.LOOK_NAMES:
        parts = []
        for start in range(0, cfg["images"], cfg["chunk_images"]):
            name = gpu.piece_name(look, start)
            if not gpu.finished(folder, name, {"experiment": "EXP-050", "overlay": run["overlay"]}):
                raise ValueError(f"Missing piece {name}")
            parts.append(np.load(folder / f"{name}.npy"))
        looks[look] = np.concatenate(parts)
    views = dict(zip(cfg["T1"]["views"], np.moveaxis(looks["original"], 1, 0)))
    gap = float(np.abs(views["100_last"] - sealed).max())
    if gap > cfg["gate"]["tolerance"]:
        raise ValueError(f"The live V2 embeddings differ from the sealed ones by {gap}")
    views["100_last"] = sealed
    stack = np.stack([sealed, *(looks[n] for n in plan.LOOK_NAMES[1:])])
    if stack.shape != (len(cfg["T3"]["looks"]), cfg["images"], sealed.shape[1]):
        raise ValueError("Unexpected feature shape")
    return views | {plan.LOOKS: plan.mean_look(stack)}, gap


def prepare_features(ctx, folder):
    """Write one checked npy per feature under the run root, once."""
    target = ctx.root / "features"
    if not (target / "receipt.json").is_file():
        values, items, _ = r46.r42.sealed_v2(ctx)
        arrays, gap = assemble(folder, [i[0] for i in items], values)
        target.mkdir(parents=True, exist_ok=True)
        for name, rows in arrays.items():
            np.save(target / f"{name}.npy", rows)
        write(target / "receipt.json", {"max_live_v2_difference": gap, "files": {
            f"{n}.npy": sha(target / f"{n}.npy") for n in arrays}})
    receipt = read(target / "receipt.json")
    check(target, receipt["files"])
    return receipt


def feature(ctx, name):
    """One feature table by painting; ``original`` is the sealed V2 feature."""
    values, items, _ = r46.r42.sealed_v2(ctx)
    return r46.r38.arm_frame(ctx, values if name == plan.ORIGINAL else np.load(ctx.root / f"features/{name}.npy"), items)


def design(ctx, block, name, scrambled):
    """(feature table, ridge recipe) of one block on one population: the view block uses its chosen view and factor."""
    if block != plan.VIEW:
        return feature(ctx, block), ctx.track1["ridge"]
    choice = read(ctx.root / choice_file("view", scrambled))[str(name)]
    return feature(ctx, choice["view"]), plan.scaled_rule(ctx.track1["ridge"], choice["factor"])


# Jobs: (kind, block, population, split, scrambled).

def matrix(rows, features):
    return np.ascontiguousarray(features.loc[sorted(rows.painting.unique())].to_numpy(dtype=np.float64))


def inner_fold(ctx, name, split, scrambled):
    cfg = config()
    train, table, offset, _ = r48.population(ctx, name, scrambled)
    fit, query = plan48.rank_splits(train, cfg["inner_seed"] + offset, cfg["inner_folds"])[split]
    if set(fit.painting) & set(query.painting) or not set(query.painting) <= set(train.painting):
        raise ValueError("An inner choice left the training paintings")
    return plan46.training_rows(table, fit, True), query[[*KEYS, "k", "n"]].reset_index(drop=True)


def abc_job(ctx, block, name, split, scrambled):
    return r49.abc_job(ctx, None, name, split, scrambled)


def view_job(ctx, block, name, split, scrambled):
    cfg = config()["T1"]
    rows, out = inner_fold(ctx, name, split, scrambled)
    receipts = {}
    for view in cfg["views"]:
        features = feature(ctx, plan.ORIGINAL if view == "100_last" else view)
        x = matrix(rows, features)
        for factor in cfg["ridge_factors"]:
            label = f"{view}@{factor}"
            head, receipts[label] = plan46.fit_sub5_head(rows, x, plan.scaled_rule(ctx.track1["ridge"], factor))
            out[label] = plan49.linear_predictions(head, out, features)
    return out, receipts


def option_job(ctx, block, name, split, scrambled):
    rows, out = inner_fold(ctx, name, split, scrambled)
    features, rule = design(ctx, block, name, scrambled)
    fits, receipts = plan.MetricFit(rows, matrix(rows, features), rule, config()["T2"]["pearson_epsilon"]), {}
    for option in plan.options_of(config()["T2"]):
        head, receipts[option_label(option)] = fits.fit(option)
        out[option_label(option)] = plan49.linear_predictions(head, out, features)
    return out, receipts


def outer_rows(ctx, name, split, scrambled):
    train, table, offset, query = r48.population(ctx, name, scrambled)
    train, query = r48.split_of(ctx, train, offset, query, split)
    return plan46.training_rows(table, train, True), query


def block_job(ctx, block, name, split, scrambled):
    rows, query = outer_rows(ctx, name, split, scrambled)
    features, rule = design(ctx, block, name, scrambled)
    heads, receipts = plan49.fit_model(rows, features, rule, r46.config()["kernel"])
    return plan49.model_predictions(heads, query, features, block), receipts


def metric_job(ctx, block, name, split, scrambled):
    rows, query = outer_rows(ctx, name, split, scrambled)
    features, rule = design(ctx, block, name, scrambled)
    option = tuple(read(ctx.root / choice_file(f"option_{block}", scrambled))[str(name)]["option"])
    head, receipt = plan.MetricFit(rows, matrix(rows, features), rule, config()["T2"]["pearson_epsilon"]).fit(option)
    out = query[KEYS].reset_index(drop=True)
    return out.assign(**{f"{block}_metric": plan49.linear_predictions(head, out, features)}), receipt


def core_job(ctx, rows, name, split, scrambled):
    """K1' of ``rows`` ("ABC+T1+...") on one population's query pairs; the neighbor space is that of ABC."""
    rows = rows.split("+")
    train, _, _, query = r48.population(ctx, name)
    visual = science.spaces(r46.r42.features_for(ctx), plan46.K1)["K1"]
    outer = joined(ctx, rows, name, "outer")
    inner = pd.concat([joined(ctx, rows, name, s) for s in INNER], ignore_index=True)
    out = query[KEYS].sort_values(KEYS, ignore_index=True)
    for row in rows:
        r46.add(out, row, plan.corrected(train, inner, outer, visual, ctx.neighborhood, row))
    return out, {}


JOBS = {"abc": abc_job, "views": view_job, "options": option_job, "heads": block_job, "metric": metric_job,
        "cores": core_job}


def option_label(option):
    return f"{'painting' if option[0] else 'votes'}@{option[1]}"


def choice_file(kind, scrambled=False):
    return f"choices/{'leak_' if scrambled else ''}{kind}.json"


def folder_of(root, job):
    kind, block, name, split, scrambled = job
    return root / ("leak" if scrambled else "jobs") / kind / f"{block}_{name}_{split}"


def _start(arguments):
    _CTX["ctx"] = r46.context(*arguments)


def _run(job):
    folder = folder_of(_CTX["ctx"].root, job)
    if not (folder / "receipt.json").is_file():
        tick = time.time()
        with threadpool_limits(limits=config()["threads"]):
            out, receipts = JOBS[job[0]](_CTX["ctx"], *job[1:])
        folder.mkdir(parents=True, exist_ok=True)
        out.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
        write(folder / "receipt.json", receipts | {"seconds": time.time() - tick, "files": {
            "predictions.csv": sha(folder / "predictions.csv")}})
    return job


def run_jobs(ctx, jobs, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_start,
                             initargs=((ctx.base, ctx.overlay, ctx.root),)) as pool:
        for i, job in enumerate(pool.map(_run, jobs)):
            print(f"[{time.strftime('%H:%M:%S')}] {i + 1}/{len(jobs)} {'/'.join(map(str, job))}", flush=True)


def stored(ctx, *job, scrambled=False):
    folder = folder_of(ctx.root, (*job, scrambled))
    receipt = read(folder / "receipt.json")
    check(folder, receipt["files"])
    return pd.read_csv(folder / "predictions.csv", dtype=r46.KEY_TYPES), receipt


def joined(ctx, rows, name, split):
    """All head columns that ``rows`` read, on one split's query pairs."""
    on = set().union(*(plan.arms(r) for r in rows))
    frame = stored(ctx, "abc", "ABC", name, split)[0]
    for kind, block in needed(on):
        frame = frame.merge(stored(ctx, kind, block, name, split)[0], on=KEYS, validate="one_to_one")
    return frame


def needed(on):
    """[(kind, block)] of the head jobs for a set of arms."""
    blocks = [b for a, b in BLOCK_OF.items() if a[1] in on and a != "T2"]
    out = [("heads", b) for b in blocks]
    return out + [("metric", b) for b in (plan.ORIGINAL, *blocks)] if "2" in on else out


# Fits, choices and the leak test.

def choose(ctx, kind, block, name, scrambled):
    cfg = config()
    frame = pd.concat([stored(ctx, kind, block, name, s, scrambled=scrambled)[0] for s in range(cfg["inner_folds"])],
                      ignore_index=True)

    def score(label):
        return plan48.filtered_contrast(frame[[*KEYS, "k", "n"]], frame[label].to_numpy(), cfg["test_like_excluded"])

    if kind == "views":
        views, factors = cfg["T1"]["views"], cfg["T1"]["ridge_factors"]
        scores = {(v, f): score(f"{v}@{f}") for v in views for f in factors}
        view, factor = plan.choose_view(scores, views, factors)
        return {"view": plan.ORIGINAL if view == "100_last" else view, "factor": factor,
                "inner_filtered_contrast": {f"{v}@{f}": s for (v, f), s in scores.items()}}
    options = plan.options_of(cfg["T2"])
    scores = {o: score(option_label(o)) for o in options}
    return {"option": list(plan.choose_option(scores, options)),
            "inner_filtered_contrast": {option_label(o): s for o, s in scores.items()}}


def choice_stage(ctx, kind, block, workers):
    """The inner fits of one choice for every population and for the scrambled folds; both choices are stored."""
    cases = [(n, x) for x in (False, True) for n in (FOLDS if x else POPULATIONS)]
    run_jobs(ctx, [(kind, block, n, s, x) for n, x in cases for s in range(config()["inner_folds"])], workers)
    label = "view" if kind == "views" else f"option_{block}"
    (ctx.root / "choices").mkdir(exist_ok=True)
    out = {}
    for x in (False, True):
        out[x] = {str(n): choose(ctx, kind, block, n, x) for n, y in cases if y == x}
        write(ctx.root / choice_file(label, x), out[x])
    same = all(out[True][str(n)] == out[False][str(n)] for n in FOLDS)
    if not same:
        raise ValueError(f"The leak test failed for the choice {label}; nothing is scored")
    return label


def head_stage(ctx, pairs, workers):
    """The outer and bank fits of [(kind, block)], and the outer fits again with scrambled outside annotations."""
    run_jobs(ctx, [(k, b, n, s, False) for k, b in pairs for s in ("outer", *INNER) for n in POPULATIONS]
             + [(k, b, n, "outer", True) for k, b in pairs for n in FOLDS], workers)
    gaps = {}
    for k, b in pairs:
        gaps[f"{k}/{b}"] = max(float(np.abs(
            stored(ctx, k, b, n, "outer")[0].drop(columns=KEYS)
            - stored(ctx, k, b, n, "outer", scrambled=True)[0].drop(columns=KEYS)).to_numpy().max()) for n in FOLDS)
    if any(gaps.values()):
        raise ValueError(f"The leak test failed; nothing is scored: {gaps}")
    return gaps


def fit_everything(ctx, on, workers):
    run_jobs(ctx, [("abc", "ABC", n, s, False) for s in ("outer", *INNER) for n in POPULATIONS], workers)
    replay = replay_abc(ctx, workers)
    if "1" in on:
        choice_stage(ctx, "views", plan.VIEW, workers)
    if "2" in on:
        for block in [b for k, b in needed(on) if k == "metric"]:
            choice_stage(ctx, "options", block, workers)
    leak = head_stage(ctx, needed(on), workers)
    write(ctx.root / f"leak_{''.join(sorted(on))}.json", {"choices_identical": True, "max_head_difference": leak})
    return replay, leak


# Scores.

def c6_of(ctx):
    pins = r46.config()["inputs"]
    keys = r46.r38.population(ctx)["gold"][[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    return science.canonical(r46.sealed(_CTX["exp043"] / "p2/C6_oof.csv", pins["exp043_c6_oof_sha256"]), keys)


def final_rows(ctx, rows, names, keys, c6):
    label = "+".join(rows)
    cores = pd.concat([stored(ctx, "cores", label, n, "outer")[0] for n in names], ignore_index=True)
    core = keys[KEYS].merge(cores, on=KEYS, validate="one_to_one")
    table = keys.copy()
    for row in rows:
        r46.add(table, row, r46.final_row(core.rename(columns={row: "K1"}), c6, keys))
    return table, core


def replay_abc(ctx, workers):
    """ABC from the new fits against the sealed EXP-046 rows, before anything else is fitted or scored."""
    run_jobs(ctx, [("cores", plan.REFERENCE, n, "outer", False) for n in FOLDS], workers)
    keys = r46.r38.population(ctx)["gold"][[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    table, core = final_rows(ctx, [plan.REFERENCE], FOLDS, keys, c6_of(ctx))
    replay = r49.abc_replay(ctx, _CTX["exp046"], table, core.ABC, "p2", ("rows", "k1"))
    write(ctx.root / "replay.json", replay)
    print(f"ABC replay: {replay}", flush=True)
    return replay


def convergence(ctx, blocks):
    """Per block: how many chosen metric fits stopped above the gradient limit, and the largest gradient."""
    out = {}
    for block in blocks:
        got = [stored(ctx, "metric", block, n, s)[1] for n in POPULATIONS for s in ("outer", *INNER)]
        out[block] = {"fits": len(got), "converged": sum(r["converged"] for r in got),
                      "max_abs_gradient": max(r["max_abs_gradient"] for r in got)}
    return out


def standalone(ctx, rows, gold):
    """Report only: every new head and V part alone, and the centred residual correlation with the ABC V part."""
    frame = pd.concat([joined(ctx, rows, f, "outer") for f in FOLDS], ignore_index=True)
    for row in (plan.REFERENCE, *(r for r in rows if r != plan.REFERENCE)):
        frame[f"V_{row}"] = plan.v_part(frame, row)
    if f"{plan.VIEW}_linear" in frame:
        frame["V_view_block"] = frame[plan.block_columns(plan.VIEW, False)].mean(axis=1).round(6)
    names = [c for c in frame if c not in KEYS and c not in plan46.ENCODERS]
    excluded = config()["test_like_excluded"]
    scores = {n: r48.metrics_of(gold, frame[KEYS].assign(p_positive=frame[n]), excluded) for n in names}
    block = gold[[*KEYS, "k", "n"]].merge(frame, on=KEYS, validate="one_to_one")
    block = block.loc[~block.language.isin(excluded)].assign(p=lambda x: x.k / x.n)
    scored = painting_scores(block, prediction="V_ABC")
    usable = set(scored.loc[scored.status.eq("scored"), "painting"])
    diversity = {n: {k: v for k, v in pair_diversity(block, ["V_ABC", n], usable)[0].items() if k not in "ab"}
                 for n in names if n != "V_ABC"}
    return {"scores": scores, "filtered_diversity_with_V_ABC": diversity}


def stage_score(ctx, args, rows):
    cfg = config()
    run_jobs(ctx, [("cores", "+".join(rows), n, "outer", False) for n in POPULATIONS], args.workers)
    gold = r46.r38.population(ctx)["gold"].sort_values(KEYS, ignore_index=True)
    table, core = final_rows(ctx, rows, FOLDS, gold[[*KEYS, "fold"]], c6_of(ctx))
    replay = r49.abc_replay(ctx, args.exp046, table, core.ABC, "p2", ("rows", "k1"))
    new = [r for r in rows if r != plan.REFERENCE]
    report, paintings, _ = science.p2_report(gold, table, rows, {}, cfg | {"gate": cfg["decision"]})
    checks = plan48.decide_rows(report, new, cfg["decision"])
    nested = plan48.nested_crossfit(gold, table, new, cfg)
    folder = args.output / "p2"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "rows.csv", index=False, lineterminator="\n", float_format="%.6f")
    core.to_csv(folder / "k1.csv", index=False, lineterminator="\n", float_format="%.6f")
    paintings.to_csv(folder / "painting_contrast.csv", index=False, lineterminator="\n")
    result = {"replay": replay, "decision": plan48.final_decision(checks, nested), "rows": checks, "nested": nested,
              "report": report}
    write(folder / "p2.json", result)
    write(folder / "standalone.json", standalone(ctx, rows, gold))
    return result


def stage_development(ctx, args, rows, selected):
    """Bug check only: the train-only rows on Development. It never selects or vetoes a row."""
    cfg, gold = config(), r46.r45.dev_gold(ctx)
    keys = r46.r45.dev_pairs(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    table, _ = final_rows(ctx, rows, ("trainonly",), keys, science.canonical(r46.r45.archived_c6(ctx), keys))
    replay = r49.abc_replay(ctx, args.exp046, table, None, "development", ("predictions",))
    scores = science.development_scores(gold, {n: table[KEYS].assign(p_positive=table[n]) for n in rows},
                                        cfg["test_like_excluded"])
    result = {"used_for_selection": False, "replay": replay, "scores": scores,
              "stop_and_look_for_a_bug": plan48.development_stop(scores, selected, cfg["development_stop"])}
    folder = args.output / "development"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
    write(folder / "development.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "overlay", "root", "output", "exp043", "exp046"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage", choices=("fits", "score"), required=True)
    parser.add_argument("--arms", nargs="+", choices=("T1", "T2", "T3"), default=["T1", "T2", "T3"])
    parser.add_argument("--views", type=Path, help="The unpacked exp050_views folder of the Kaggle job")
    parser.add_argument("--t2-alone", action="store_true", help="Kaggle was not finished by 2 January")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--source", default="unknown", help="Git revision, recorded only")
    args = parser.parse_args()
    cfg, tick, on = config(), time.time(), {a[1] for a in args.arms}
    if sys.platform != "linux":
        raise SystemExit("ABC replays exactly on Linux only")
    if on - {"2"} and not args.views:
        parser.error("T1 and T3 need --views")
    if args.stage == "score" and on != ({"2"} if args.t2_alone else {"1", "2", "3"}):
        parser.error("The rule is applied to all seven rows, or to T2 alone with --t2-alone")
    if sha(args.exp046 / "run.json") != cfg["inputs"]["exp046_run_sha256"]:
        raise ValueError("The EXP-046 run differs from its pin")
    check(args.exp046, read(args.exp046 / "run.json")["files"])
    args.root.mkdir(parents=True, exist_ok=True)
    _CTX.update(exp043=args.exp043, exp046=args.exp046)
    ctx = r46.context(args.base, args.overlay, args.root)
    features = prepare_features(ctx, args.views) if on - {"2"} else None
    replay, leak = fit_everything(ctx, on, args.workers)
    if args.stage == "fits":
        return print(json.dumps({"replay": replay, "leak": leak}, indent=1))
    rows = [plan.REFERENCE, *(r for r in plan.ROWS if plan.arms(r) <= on)]
    if not args.t2_alone and rows[1:] != cfg["rows"]:
        raise ValueError("The rows differ from the config")
    args.output.mkdir(parents=True, exist_ok=True)
    result = stage_score(ctx, args, rows)
    development = stage_development(ctx, args, rows, result["decision"]["selected"])
    write(args.output / "fits.json", {
        "features": features, "leak": leak, "metric_convergence": convergence(ctx, [
            b for k, b in needed(on) if k == "metric"]),
        "choices": {p.stem: read(p) for p in sorted((ctx.root / "choices").glob("*.json"))
                    if not p.stem.startswith("leak_")}})
    write(args.output / "run.json", {
        "experiment": "EXP-050", "source": args.source, "arms": args.arms, "t2_alone": args.t2_alone,
        "config_sha256": sha(ROOT / "configs/exp050.json"), "platform": platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__, "seconds": time.time() - tick,
        "files": {p.relative_to(args.output).as_posix(): sha(p) for p in sorted(args.output.rglob("*"))
                  if p.is_file() and p.name != "run.json"}})
    print(json.dumps({"decision": result["decision"], "filtered_contrast": result["rows"]["filtered_contrast"],
                      "nested": result["nested"], "development": development["scores"]}, indent=1))


if __name__ == "__main__":
    main()
