#!/usr/bin/env python3
"""EXP-051 CPU worker (Linux), arm N: exact ABC replay, then row N on P2 and on Development.

``--root`` holds the ABC head fits (``jobs/abc``, made by run_exp049/run_exp050). They count only if ABC composed from
them equals the sealed EXP-046 rows exactly. The output is an interim score. The rule needs all seven rows, or N alone
from 4 January on (``--n-alone``).
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp050 as r50  # noqa: E402  (sets the BLAS thread variables)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from st3 import exp051 as plan  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import check, read, sha, write  # noqa: E402

r46, r48, r49, science = r50.r46, r50.r48, r50.r49, r50.science
ROWS = [plan.REFERENCE, "N"]


def cores(ctx, cfg, name):
    """K1' of ABC and N on one population's query pairs."""
    train, _, _, query = r48.population(ctx, name)
    visual = science.spaces(r46.r42.features_for(ctx), r50.plan46.K1)["K1"]
    outer = r50.joined(ctx, [plan.REFERENCE], name, "outer")
    inner = pd.concat([r50.joined(ctx, [plan.REFERENCE], name, s) for s in r50.INNER], ignore_index=True)
    out = query[KEYS].sort_values(KEYS, ignore_index=True)
    for row in ROWS:
        r46.add(out, row, plan.corrected(train, inner, outer, visual, ctx.neighborhood, cfg, row))
    return out


def finals(core, keys, c6):
    core = keys[KEYS].merge(core, on=KEYS, validate="one_to_one")
    table = keys.copy()
    for row in ROWS:
        r46.add(table, row, r46.final_row(core.rename(columns={row: "K1"}), c6, keys))
    return table, core


def exact(replay):
    if any(part["rows_differing"] for part in replay.values()):
        raise ValueError(f"ABC does not replay; nothing is scored: {replay}")
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "overlay", "root", "output", "exp043", "exp046"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--n-alone", action="store_true", help="E and M were not complete by 4 January: decide")
    parser.add_argument("--source", default="unknown", help="Git revision, recorded only")
    args = parser.parse_args()
    cfg, tick = read(ROOT / "configs/exp051.json"), time.time()
    if sys.platform != "linux":
        raise SystemExit("ABC replays exactly on Linux only")
    if sha(args.exp046 / "run.json") != cfg["inputs"]["exp046_run_sha256"]:
        raise ValueError("The EXP-046 run differs from its pin")
    check(args.exp046, read(args.exp046 / "run.json")["files"])
    r50._CTX.update(exp043=args.exp043, exp046=args.exp046)
    ctx = r46.context(args.base, args.overlay, args.root)
    args.output.mkdir(parents=True)
    with threadpool_limits(limits=cfg["threads"]):
        core = pd.concat([cores(ctx, cfg, f) for f in r50.FOLDS], ignore_index=True)
        dev_core = cores(ctx, cfg, "trainonly")

    gold = r46.r38.population(ctx)["gold"].sort_values(KEYS, ignore_index=True)
    table, core = finals(core, gold[[*KEYS, "fold"]], r50.c6_of(ctx))
    replay = exact(r49.abc_replay(ctx, args.exp046, table, core.ABC, "p2", ("rows", "k1")))
    dev_keys = r46.r45.dev_pairs(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    dev, _ = finals(dev_core, dev_keys, science.canonical(r46.r45.archived_c6(ctx), dev_keys))
    dev_replay = exact(r49.abc_replay(ctx, args.exp046, dev, None, "development", ("predictions",)))

    report, paintings, _ = science.p2_report(gold, table, ROWS, {}, cfg | {"gate": cfg["decision"]})
    rule = cfg["decision"] | {"tie_order": ["N"]}
    checks = r50.plan48.decide_rows(report, ["N"], rule)
    result = {"status": "decision with N alone" if args.n_alone else "interim, no decision", "replay": replay,
              "checks": checks["checks"], "report": report}
    if args.n_alone:
        nested = r50.plan48.nested_crossfit(gold, table, ["N"], cfg | {"decision": rule})
        result |= {"nested": nested, "decision": r50.plan48.final_decision(checks, nested)}
    scores = science.development_scores(r46.r45.dev_gold(ctx), {
        r: dev[KEYS].assign(p_positive=dev[r]) for r in ROWS}, cfg["test_like_excluded"])
    development = {"used_for_selection": False, "replay": dev_replay, "scores": scores}
    for name, frame in (("rows", table), ("k1", core), ("development", dev), ("painting_contrast", paintings)):
        frame.to_csv(args.output / f"{name}.csv", index=False, lineterminator="\n",
                     **({} if name == "painting_contrast" else {"float_format": "%.6f"}))
    write(args.output / "p2.json", result)
    write(args.output / "development.json", development)
    write(args.output / "run.json", {
        "experiment": "EXP-051", "source": args.source, "rows": ROWS[1:],
        "config_sha256": sha(ROOT / "configs/exp051.json"), "platform": platform.platform(),
        "numpy": np.__version__, "seconds": time.time() - tick,
        "files": {p.name: sha(p) for p in sorted(args.output.iterdir())}})
    print(json.dumps({"replay": replay, "development_replay": dev_replay, "checks": checks["checks"],
                      "development": scores}, indent=1))


if __name__ == "__main__":
    main()
