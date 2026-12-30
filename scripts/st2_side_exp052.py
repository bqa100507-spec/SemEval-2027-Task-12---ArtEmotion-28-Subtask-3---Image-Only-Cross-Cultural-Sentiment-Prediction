#!/usr/bin/env python3
"""EXP-052 side report: the ST2 log loss of plain kriging S4N with every ST3 row as its mean. Report only.

The kappa choice and the scenarios are those of ST2-002. Only pairs with at least five votes enter S4N.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import st2_002_run as st2  # noqa: E402  (sets the BLAS thread variables)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from st2 import core, fit, study  # noqa: E402

KEYS = ["painting", "language"]


def with_row(data, frame, row):
    """NE of the stored pairs replaced by ``row``; other pairs are never read by S4N."""
    place = {p: i for i, p in enumerate(data.paintings)}
    use = frame[frame.painting.isin(place)]
    values = data.mean["NE"].copy()
    values[use.painting.map(place).to_numpy(), use.language.map(core.INDEX).to_numpy()] = core.clip(use[row].to_numpy())
    covered = np.zeros(values.shape, bool)
    covered[use.painting.map(place).to_numpy(), use.language.map(core.INDEX).to_numpy()] = True
    if (data.seen & ~covered).any():
        raise ValueError(f"{row} does not cover every scored pair")
    data.mean["NE"] = values
    return data


def s4n(data, train, shown, drop):
    base = st2.BASE["kappa_grid"]
    options = fit.grid(st2.CONFIG, "")
    table = fit.tables(data, train, shown, drop, options, base)
    return options[0], fit.best(table, "NE", 1, base)[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=ROOT.parents[1])
    p.add_argument("--scores", type=Path, required=True)
    a = p.parse_args()
    scores = pd.read_csv(a.scores / "rows.csv", dtype={k: str for k in KEYS})
    rows, primary, out = [c for c in scores if c not in (*KEYS, "fold")], st2.CONFIG["primary"], {}
    for row in rows:
        p2 = with_row(st2.load(a.runs)[0], scores, row)
        shown, off = st2.reveals(p2)[primary], st2.drops()[primary]
        q, everything = np.full((len(shown), *p2.seen.shape), np.nan), np.ones(len(p2.paintings), bool)
        for fold in range(1, 6):
            held = p2.fold == fold
            option, kappa = s4n(p2, ~held, shown, off)
            q[:, held] = fit.predict_kriging(p2, ~held, shown, "NE", option, kappa, held)[:, held]
        out[row] = {"cv_test_like": float(study.score(p2, shown, q, everything, off))}
        out[row]["folds"] = [float(study.score(p2, shown, q, p2.fold == f, off)) for f in range(1, 6)]
        print(row, out[row], flush=True)
    for row in rows:
        out[row]["gain_over_NE"] = out["NE"]["cv_test_like"] - out[row]["cv_test_like"]
        out[row]["fold_wins"] = int(sum(b > r for b, r in zip(out["NE"]["folds"], out[row]["folds"])))
    st2.write(a.scores / "st2_side.json", {"used_for_the_decision": False, "scenario": primary, "rows": out})


if __name__ == "__main__":
    main()
