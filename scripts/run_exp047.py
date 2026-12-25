#!/usr/bin/env python3
"""EXP-047 worker (CPU, Linux): inner refits -> leak test -> P2 decision -> Development report.

The sealed EXP-046 run supplies the outer ABC predictions. Its inner fits are repeated only to also predict the pairs
with 1-4 votes; on the n >= 5 pairs they must equal the stored predictions exactly. Q0 must equal the EXP-046 ABC rows
exactly, otherwise nothing is scored. The leak test repeats every fit of every fold with random annotations on all
paintings outside the training fold; heads, banks and predictions may not change at all.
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

import run_exp046 as r46  # noqa: E402  (sets the BLAS thread variables)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from st3 import exp038 as science  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3 import exp047 as plan  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import check, read, sha, write  # noqa: E402
from st3.exp041 import language_deltas  # noqa: E402

FOLDS, INNER = r46.FOLDS, (0, 1, 2)


def config():
    return read(ROOT / "configs/exp047.json")


def population(ctx, name, scrambled=False):
    """``run_exp046.population``; ``scrambled`` randomizes every annotation of the paintings outside the fitting set."""
    train, table, offset, query = r46.population(ctx, name)
    if not scrambled:
        return train, table, offset, query
    rng, raw = np.random.default_rng(204700 + offset), r46.r45.base_annotations(ctx)
    outside = ~raw.painting.isin(set(train.painting))
    raw.loc[outside, "emotion"] = rng.choice([*plan46.EMOTIONS, "something else"], int(outside.sum()))
    changed = plan46.vote_table(raw)
    if changed.equals(table):
        raise ValueError("The scrambled annotations equal the original ones")
    n = rng.integers(1, 30, len(query))
    return train, changed, offset, query.assign(n=n, k=rng.integers(0, n + 1))


def fit_job(ctx, name, split, scrambled=False):
    """ABC heads of one split and their six-decimal predictions; inner splits predict every voted pair."""
    train, table, offset, query = population(ctx, name, scrambled)
    if split != "outer":
        train, query = plan46.inner_splits(train, ctx.track1, offset)[split]
        query = plan.bank_rows(query, table, "n1")
    if query is not None and set(train.painting) & set(query.painting):
        raise ValueError(f"{name}/{split}: a query painting is in the fitting set")
    features = r46.r42.features_for(ctx)
    with threadpool_limits(limits=r46.config()["threads"]):
        heads, receipts = plan46.fit_family(train, table, features, ctx.track1, r46.config(), True, plan46.HEADS)
        return None if query is None else plan46.head_predictions(heads, query, features), heads, receipts


def _run(job):
    folder, name, split, scrambled = job
    ctx = r46._CTX["ctx"]
    target = ctx.root / folder / f"{name}_{split}"
    if not (target / "receipt.json").is_file():
        tick = time.time()
        out, _, receipts = fit_job(ctx, name, split, scrambled)
        target.mkdir(parents=True, exist_ok=True)
        out.to_csv(target / "n1.csv", index=False, lineterminator="\n", float_format="%.6f")
        write(target / "receipt.json", receipts | {"seconds": time.time() - tick,
                                                   "files": {"n1.csv": sha(target / "n1.csv")}})
    return job


def run_jobs(ctx, jobs, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=r46._start,
                             initargs=((ctx.base, ctx.overlay, ctx.root),)) as pool:
        for job in pool.map(_run, jobs):
            print(f"[{time.strftime('%H:%M:%S')}] {'/'.join(map(str, job[:3]))}", flush=True)


def stored(folder, name, split, family="n1"):
    folder = folder / f"{name}_{split}"
    check(folder, read(folder / "receipt.json")["files"])
    return pd.read_csv(folder / f"{family}.csv", dtype=r46.KEY_TYPES)


def verify_parent(run46):
    if sha(run46 / "run.json") != config()["inputs"]["exp046_run_sha256"]:
        raise ValueError("The EXP-046 run differs from its pin")
    check(run46, read(run46 / "run.json")["files"])


def verify_inner(ctx, run46, name):
    """Rows of the repeated inner fits that differ from the EXP-046 predictions on the n >= 5 pairs."""
    differing = 0
    for split in INNER:
        old = stored(run46 / "jobs", name, split)
        new = old[KEYS].merge(stored(ctx.root / "inner", name, split), on=KEYS, validate="one_to_one")
        if len(new) != len(old):
            raise ValueError(f"{name}/{split}: pairs are missing from the repeated inner fit")
        differing += int((new[list(plan46.HEADS)].to_numpy() != old[list(plan46.HEADS)].to_numpy()).any(1).sum())
    return differing


def compose(ctx, name, inner_folder, outer_folder, scrambled=False):
    """{bank: (K1' frame, bank set)} on the population's query pairs."""
    train, table, _, query = population(ctx, name, scrambled)
    visual = science.spaces(r46.r42.features_for(ctx), plan46.K1)
    inner = pd.concat([stored(inner_folder, name, s) for s in INNER], ignore_index=True)
    outer, out = stored(outer_folder, name, "outer"), {}
    for bank in plan.BANKS:
        banks = plan.make_banks(plan.bank_rows(train, table, bank), inner, visual,
                                ctx.neighborhood["minimum_bank_languages"])
        out[bank] = plan46.corrected_k1(banks, query[KEYS], outer, plan.PARTS, visual, ctx.neighborhood), banks
    return out


def leak_test(ctx, run46):
    """Every fold, every head: scrambled annotations outside the training fold against the real run."""
    result = {}
    for fold in FOLDS:
        real = compose(ctx, fold, ctx.root / "inner", run46 / "jobs")
        fake = compose(ctx, fold, ctx.root / "leak", ctx.root / "leak", scrambled=True)
        jobs = {str(s): stored(ctx.root / "leak", fold, s).equals(
            stored(run46 / "jobs" if s == "outer" else ctx.root / "inner", fold, s)) for s in (*INNER, "outer")}
        record = {"head_predictions_equal": jobs}
        for bank in plan.BANKS:
            (a, x), (b, y) = real[bank], fake[bank]
            record[bank] = {"k1_equal": a.equals(b), "bank_equal": all(
                getattr(x[s], part).equals(getattr(y[s], part)) for s in x for part in ("visual", "numerator", "votes"))}
        record["passed"] = all(jobs.values()) and all(v for b in plan.BANKS for v in record[b].values())
        result[fold] = record
    result = {"passed": all(r["passed"] for r in result.values()), "folds": result}
    write(ctx.root / "leak.json", result)
    return result


def add_rows(table, cores, c6):
    for row, cell in config()["grid"].items():
        r46.add(table, row, plan.final_row(cores[cell["bank"]], c6, table, cell["C6"]))


def bank_summary(ctx, name):
    train, table, _, _ = population(ctx, name)
    rows = {b: plan.bank_rows(train, table, b) for b in plan.BANKS}
    return {b: {"pairs": len(r), "votes": int(r.n.sum()), "paintings": int(r.painting.nunique()),
                "languages": int(r.language.nunique())} for b, r in rows.items()}


def stage_p2(ctx, run46, exp043):
    gold, cfg, cfg46 = r46.r38.population(ctx)["gold"], config(), r46.config()
    c6 = r46.sealed(exp043 / "p2/C6_oof.csv", cfg46["inputs"]["exp043_c6_oof_sha256"])
    table = gold[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    c6, core = science.canonical(c6, table), table.copy()
    pieces = [compose(ctx, fold, ctx.root / "inner", run46 / "jobs") for fold in FOLDS]
    cores = {b: pd.concat([p[b][0] for p in pieces], ignore_index=True) for b in plan.BANKS}
    r46.add(core, "mix", cores["n5"], "K1_mix")
    for bank, frame in cores.items():
        r46.add(core, bank, frame, "K1")
    add_rows(table, cores, c6)
    old = {n: table[KEYS].merge(pd.read_csv(run46 / f"p2/{n}.csv", dtype=r46.KEY_TYPES), on=KEYS,
                                validate="one_to_one").ABC for n in ("rows", "k1")}
    replay = {"Q0": r46.exactness(table.Q0, old["rows"]), "K1": r46.exactness(core.n5, old["k1"])}
    if any(r["rows_differing"] for r in replay.values()):
        raise ValueError(f"The EXP-046 replay is not exact; nothing is scored: {replay}")
    gate = {"gate": cfg["decision"], "test_like_excluded": cfg46["test_like_excluded"]}
    report, paintings, _ = science.p2_report(gold, table, [plan.REFERENCE, *plan.ROWS], {}, gate)
    nested = plan.nested_crossfit(gold, table, cfg | gate)
    rows, decision = plan.decide(report, nested, cfg["decision"])
    alone, _, _ = science.p2_report(gold, core, ["n5", "n1", "mix"], {},
                                    gate | {"gate": cfg["decision"] | {"reference": "n5"}})
    folder = ctx.root / "p2"
    folder.mkdir(exist_ok=True)
    table.to_csv(folder / "rows.csv", index=False, lineterminator="\n", float_format="%.6f")
    core.to_csv(folder / "k1.csv", index=False, lineterminator="\n", float_format="%.6f")
    paintings.to_csv(folder / "painting_contrast.csv", index=False, lineterminator="\n")
    language_deltas(gold, table, list(plan.ROWS), reference=plan.REFERENCE,
                    excluded=cfg46["test_like_excluded"]).to_csv(folder / "language_deltas.csv", index=False,
                                                                 lineterminator="\n")
    result = {"replay": replay, "decision": decision, "rows": rows, "nested": nested, "report": report,
              "standalone_k1": alone, "banks": {str(n): bank_summary(ctx, n) for n in (*FOLDS, "trainonly")}}
    write(folder / "p2.json", result)
    return result


def stage_development(ctx, run46):
    """Report only: the train-only versions on Development. Nothing here feeds the decision."""
    dev, gold = r46.r45.dev_pairs(ctx), r46.r45.dev_gold(ctx)
    table = dev[KEYS].sort_values(KEYS, ignore_index=True)
    c6 = science.canonical(r46.r45.archived_c6(ctx), table)
    cores = {b: f for b, (f, _) in compose(ctx, "trainonly", ctx.root / "inner", run46 / "jobs").items()}
    for bank, frame in cores.items():
        r46.add(table, f"K1_{bank}", frame, "K1")
    add_rows(table, cores, c6)
    old = table[KEYS].merge(pd.read_csv(run46 / "development/predictions.csv", dtype=r46.KEY_TYPES), on=KEYS,
                            validate="one_to_one")
    replay = r46.exactness(table.Q0, old.ABC)
    if replay["rows_differing"]:
        raise ValueError(f"The Development replay is not exact: {replay}")
    systems = {n: table[KEYS].assign(p_positive=table[n]) for n in (plan.REFERENCE, *plan.ROWS)}
    result = {"replay_Q0": replay, "used_for_selection": False,
              "scores": science.development_scores(gold, systems, r46.config()["test_like_excluded"])}
    folder = ctx.root / "development"
    folder.mkdir(exist_ok=True)
    table.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
    write(folder / "development.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "output", "exp043", "exp046"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--source", default="unknown", help="Git revision, recorded only")
    args = parser.parse_args()
    if sys.platform != "linux":
        raise SystemExit("K1 replays exactly on Linux only")
    verify_parent(args.exp046)
    args.output.mkdir(parents=True, exist_ok=True)
    ctx, tick = r46.context(args.base, args.overlay, args.output), time.time()
    run_jobs(ctx, [*(("inner", n, s, False) for s in INNER for n in (*FOLDS, "trainonly")),
                   *(("leak", n, s, True) for s in ("outer", *INNER) for n in FOLDS)], args.workers)
    differing = {str(n): verify_inner(ctx, args.exp046, n) for n in (*FOLDS, "trainonly")}
    if any(differing.values()):
        raise ValueError(f"The repeated inner fits differ from EXP-046: {differing}")
    leak = leak_test(ctx, args.exp046)
    if not leak["passed"]:
        raise ValueError("The leak test failed; nothing is scored")
    p2, development = stage_p2(ctx, args.exp046, args.exp043), stage_development(ctx, args.exp046)
    files = {p.relative_to(args.output).as_posix(): sha(p) for p in sorted(args.output.rglob("*"))
             if p.is_file() and p.name != "run.json"}
    write(args.output / "run.json", {
        "experiment": "EXP-047", "source": args.source, "config_sha256": sha(ROOT / "configs/exp047.json"),
        "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
        "inner_rows_differing_from_exp046": differing, "seconds": time.time() - tick, "files": files})
    print(json.dumps({"inner": differing, "leak": leak["passed"], "replay": p2["replay"],
                      "development_replay": development["replay_Q0"], "decision": p2["decision"],
                      "seconds": time.time() - tick}, indent=1))


if __name__ == "__main__":
    main()
