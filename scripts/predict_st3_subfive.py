#!/usr/bin/env python3
"""ST2-002, Linux CPU: out-of-fold K1' of EXP-046 ABC and EXP-051 NE for the pairs with fewer than five votes too.

The outer heads of every P2 fold and of the train-only population are fitted again exactly as in EXP-046/EXP-051 (same
rows, features, scale choice, inner fits and correction) and asked for more languages of the same held-out paintings.
Stored predictions of the n >= 5 pairs must come back unchanged. ``--keys`` holds painting and language only: no vote of
a queried pair is read here. C6 has no fold model left for the new pairs, so its column is empty there.
"""

import argparse
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp051_external as r51e  # noqa: E402  (sets the BLAS thread variables)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from st3 import exp051 as plan  # noqa: E402
from st3 import exp051_model as model  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

r46, r48, r50, science = r51e.r46, r51e.r48, r51e.r50, r51e.science
plan46, plan49 = r51e.plan46, r51e.plan49
ROWS = (plan.REFERENCE, "NE")
_CTX = {}


def _start(arguments, keys):
    _CTX.update(ctx=r46.context(*arguments), keys=keys)


def _fit(job):
    kind, name = job
    ctx, cfg, tick = _CTX["ctx"], r51e.config(), time.time()
    train, table, _, query = r48.population(ctx, name)
    keys = _CTX["keys"]
    keys = keys[keys.painting.isin(set(query.painting))].sort_values(KEYS, ignore_index=True)
    if set(train.painting) & set(keys.painting):
        raise ValueError("A queried painting is in the fitting set")
    with threadpool_limits(limits=cfg["threads"]):
        if kind == "abc":
            features = r46.r42.features_for(ctx)
            heads, _ = plan46.fit_family(train, table, features, ctx.track1, r46.config(), True, plan46.HEADS)
            out = plan46.head_predictions(heads, keys, features)
        else:
            features = r51e.block(ctx, read(ctx.root / r51e.scale_file(False))[str(name)]["scale"])
            heads, _ = plan49.fit_model(plan46.training_rows(table, train, True), features, ctx.track1["ridge"],
                                        r46.config()["kernel"])
            out = plan49.model_predictions(heads, keys, features, "E")
    return job, out, time.time() - tick


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "overlay", "root", "keys", "output", "exp043", "exp046", "scores"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    if sys.platform != "linux":
        raise SystemExit("The stored predictions replay exactly on Linux only")
    cfg, wanted = r51e.config(), pd.read_csv(a.keys, dtype=str, keep_default_na=False)[KEYS]
    r50._CTX.update(exp043=a.exp043, exp046=a.exp046)
    ctx = r46.context(a.base, a.overlay, a.root)
    pools, results = [(k, n) for n in r50.POPULATIONS for k in ("abc", "E")], {}
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn"), initializer=_start,
                             initargs=((ctx.base, ctx.overlay, ctx.root), wanted)) as pool:
        for job, out, seconds in pool.map(_fit, pools):
            results[job] = out
            print(f"[{time.strftime('%H:%M:%S')}] {job}: {seconds:.0f}s", flush=True)
    visual = science.spaces(r46.r42.features_for(ctx), plan46.K1)["K1"]
    c6_p2, dev_keys = r50.c6_of(ctx), r46.r45.dev_pairs(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    c6 = pd.concat([c6_p2[[*KEYS, "p_positive"]],
                    science.canonical(r46.r45.archived_c6(ctx), dev_keys)[[*KEYS, "p_positive"]]])
    tables, gaps = [], {}
    with threadpool_limits(limits=cfg["threads"]):
        for name in r50.POPULATIONS:
            train = r48.population(ctx, name)[0]
            outer = results["abc", name].merge(results["E", name], on=KEYS, validate="one_to_one")
            joined = {s: r50.joined(ctx, [plan.REFERENCE], name, s).merge(r51e.stored(ctx, "E", name, s), on=KEYS,
                                                                          validate="one_to_one") for s in r51e.SPLITS}
            both = joined["outer"].merge(outer, on=KEYS, validate="one_to_one", suffixes=("_old", ""))
            columns = [c for c in outer if c not in KEYS]
            gaps[f"heads_{name}"] = float(max(np.abs(both[c] - both[f"{c}_old"]).max() for c in columns))
            if len(both) != len(joined["outer"]):
                raise ValueError("The keys do not cover the stored pairs")
            inner = pd.concat([joined[s] for s in r50.INNER], ignore_index=True)
            table = outer[KEYS].assign(population=str(name))
            for row in ROWS:
                r46.add(table, f"K1_{row}", plan.corrected(train, inner, outer, visual, ctx.neighborhood, cfg, row))
            tables.append(table)
    table = pd.concat(tables, ignore_index=True).merge(c6.rename(columns={"p_positive": "C6"}), on=KEYS, how="left",
                                                       validate="one_to_one")
    a.output.mkdir(parents=True)
    known = table.C6.notna()
    for file, part in (("rows", known & table.population.ne("trainonly")), ("development", known & table.population.eq("trainonly"))):
        old = pd.read_csv(a.scores / f"{file}.csv", dtype=r46.KEY_TYPES)
        mine = table.loc[part].merge(old, on=KEYS, validate="one_to_one")
        if len(mine) != len(old) or len(mine) != part.sum():
            raise ValueError(f"{file}: other pairs than the stored scores")
        for row in ROWS:
            value = r46.final_row(mine[KEYS].assign(K1=mine[f"K1_{row}"]), mine[KEYS].assign(p_positive=mine.C6), mine[KEYS])
            check = mine[[*KEYS, row]].merge(value[[*KEYS, "p_positive"]], on=KEYS, validate="one_to_one")
            gaps[f"final_{file}_{row}"] = float(np.abs(check[row] - check.p_positive).max())
    table.to_csv(a.output / "subfive.csv", index=False, lineterminator="\n", float_format="%.6f")
    write(a.output / "receipt.json", {
        "label": "NOT_FOR_SUBMISSION" if not (a.root / "evaluation_day.json").is_file() else "EVALUATION_DAY",
        "pairs": len(table), "pairs_with_c6": int(known.sum()), "max_abs_differences_to_the_stored_scores": gaps,
        "phi_sha256": sha(a.root / "phi.npz"), "scores_sha256": {n: sha(a.scores / f"{n}.csv") for n in ("rows", "development")},
        "platform": platform.platform(), "numpy": np.__version__, "files": {"subfive.csv": sha(a.output / "subfive.csv")}})
    print(gaps)
    if any(v > 1e-9 for v in gaps.values()):
        raise SystemExit("The stored predictions did not come back")


if __name__ == "__main__":
    main()
