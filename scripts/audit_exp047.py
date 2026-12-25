#!/usr/bin/env python3
"""Independent CPU audit of EXP-047 (Linux).

Recounts the bank votes from the annotation rows, rebuilds the n >= 1 bank and the correction with plain loops,
recomposes every row, and recomputes metrics, bootstrap, rule, nested cross-fit and Development scores without the
run's metric JSON. It adds a paired Development bootstrap (report only), compares the package with the EXP-046 one
member by member and writes the train-only Development ZIP.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp047 as worker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import audit_exp043 as a43  # noqa: E402
from audit_exp038 import Audit, pooled, scoped  # noqa: E402
from audit_exp046 import members, recount  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import write_submission  # noqa: E402

ROWS = ("Q3", "Q1", "Q2", "Q4", "Q5")  # tie order
GRID = {"Q0": ("n5", .2), "Q1": ("n5", .1), "Q2": ("n5", .3), "Q3": ("n1", .2), "Q4": ("n1", .1), "Q5": ("n1", .3)}
TYPES = {"painting": str, "language": str}


def mixed_k1(frame):
    base = a43.round6(.5 * (frame["clip"].to_numpy() + frame.siglip2.to_numpy()))
    fixed = a43.round6(.5 * base + .5 * frame.clip_large.to_numpy())
    v2 = a43.round6(frame[["V2", "V2_kernel", "V2_emotion8"]].to_numpy().mean(1))
    return a43.round6(.5 * fixed + .5 * v2)


def corrected(votes, inner, outer, spaces):
    """K1' with the n >= 1 bank, one query pair at a time."""
    inner = inner.assign(q=mixed_k1(inner)).merge(votes, on=KEYS, validate="one_to_one")
    bank = {}
    for painting, block in inner.groupby("painting"):
        error = block.k.to_numpy() - block.n.to_numpy() * block.q.to_numpy()
        if len(block) >= 2:
            error = error - block.n.to_numpy() * error.sum() / block.n.sum()
            bank[painting] = {l: (e, n) for l, e, n in zip(block.language, error, block.n)}
    names, out = sorted(bank), []
    vectors = spaces.loc[names].to_numpy()
    outer = outer.assign(q=mixed_k1(outer))
    for painting, block in outer.groupby("painting"):
        similarity = np.clip(vectors @ spaces.loc[painting].to_numpy(), -1, 1)
        near = np.argsort(-similarity, kind="stable")[:64]
        weight = np.exp((similarity[near] - 1) / .1)
        for language, q in zip(block.language, block.q):
            cells = [(w, *bank[names[i]].get(language, (0., 0))) for i, w in zip(near, weight)]
            shift = sum(w * e for w, e, _ in cells) / (sum(w * n for w, _, n in cells) + 20)
            out.append((painting, language, min(max(q + shift, 0), 1)))
    out = pd.DataFrame(out, columns=[*KEYS, "p"])
    return out.assign(p=a43.round6(out.p.to_numpy()))


def choose(filtered, checks, tolerance):
    passing = [n for n in ROWS if all(checks[n].values())]
    if not passing:
        return "Q0"
    best = max(filtered[n] for n in passing)
    return next(n for n in passing if best - filtered[n] <= tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "run", "run46", "exp043", "package", "parent", "bundles", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    tick, audit, cfg = time.time(), Audit(), worker.config()
    rule, excluded = cfg["decision"], worker.r46.config()["test_like_excluded"]
    run, p2 = read(args.run / "run.json"), read(args.run / "p2/p2.json")
    audit.require("run files", all(sha(args.run / n) == d for n, d in run["files"].items()))
    ctx = worker.r46.context(args.base, args.overlay, args.output / "tmp_ctx")
    gold = worker.r46.r38.population(ctx)["gold"]
    votes = recount(pd.read_csv(args.base / "training/annotations.csv", dtype=str, keep_default_na=False))
    votes = votes.loc[votes.painting.isin(votes.loc[votes.n.ge(5), "painting"])]
    space = worker.science.spaces(worker.r46.r42.features_for(ctx), plan46.K1)["K1"]

    def k1_of(name):
        inner = pd.concat([worker.stored(args.run / "inner", name, s) for s in (0, 1, 2)], ignore_index=True)
        outer = worker.stored(args.run46 / "jobs", name, "outer")
        used = votes.loc[votes.painting.isin(set(inner.painting))]
        audit.require(f"{name} bank recount", (len(used), int(used.n.sum())) == tuple(
            p2["banks"][str(name)]["n1"][k] for k in ("pairs", "votes")) and len(used) == len(inner))
        audit.require(f"{name} bank is disjoint", not set(inner.painting) & set(outer.painting))
        return corrected(used, inner, outer, space)

    k1 = pd.read_csv(args.run / "p2/k1.csv", dtype=TYPES)
    stored = pd.read_csv(args.run / "p2/rows.csv", dtype=TYPES)
    mine = k1[KEYS].merge(pd.concat([k1_of(f) for f in (1, 2, 3, 4, 5)]), on=KEYS, validate="one_to_one").p
    rebuilt = {"P2": float(np.abs(mine - k1.n1).max())}
    dev = worker.r46.r45.dev_pairs(ctx)
    saved = pd.read_csv(args.run / "development/predictions.csv", dtype=TYPES)
    mine = saved[KEYS].merge(k1_of("trainonly"), on=KEYS, validate="one_to_one").p
    rebuilt["Development"] = float(np.abs(mine - saved.K1_n1).max())
    audit.require(f"plain-loop K1' within one rounding unit: {rebuilt}", max(rebuilt.values()) <= 1.000001e-6)

    c6 = k1[KEYS].merge(pd.read_csv(args.exp043 / "p2/C6_oof.csv", dtype=TYPES), on=KEYS, validate="one_to_one")
    keys = gold[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    audit.require("P2 keys", keys.equals(k1[[*KEYS, "fold"]].astype(keys.dtypes.to_dict())))
    rows = {n: a43.round6((1 - w) * k1[b].to_numpy() + w * c6.p_positive.to_numpy()) for n, (b, w) in GRID.items()}
    for name, values in rows.items():
        audit.same(f"{name} composition", np.abs(values - stored[name].to_numpy()).max(), 0.)
    joined, report = a43.joined_table(gold, keys, rows), p2["report"]
    result = {"systems": {}, "against_Q0": {}, "checks": {}}
    for scope, block in scoped(joined, excluded):
        for name in GRID:
            found = pooled(block, name)
            for key, value in found.items():
                audit.same(f"{scope} {name} {key}", value, report[scope]["systems"][name]["pooled"][key])
            result["systems"].setdefault(name, {})[scope] = found
    for name in ROWS:
        found = result["against_Q0"][name] = a43.comparison(joined, name, "Q0", rule, excluded)
        for scope in ("full", "filtered"):
            m, t = found[scope], report[scope]["comparisons"][f"{name}_minus_Q0"]
            for a, b in (("delta", "pooled_contrast_delta"), ("log_loss_delta",) * 2,
                         ("trimmed_delta", "trimmed_contrast_delta"), ("fold_wins",) * 2):
                audit.same(f"{scope} {name} {a}", m[a], t[b])
            for i in range(2):
                audit.same(f"{scope} {name} bootstrap", m["bootstrap_95"][i], t["bootstrap_95"][i])
        result["checks"][name] = a43.checks_of(found, rule)
    selected = choose({n: result["systems"][n]["filtered"]["cultural_contrast"] for n in ROWS}, result["checks"],
                      rule["tie_tolerance"])
    nested = []
    for held in sorted(joined.fold.unique()):
        inner, checks, filtered = joined.loc[joined.fold.ne(held)], {}, {}
        for name in ROWS:
            record = {}
            for scope, block in scoped(inner, excluded):
                a, b = pooled(block, name), pooled(block, "Q0")
                wins = sum(pooled(p, name)["cultural_contrast"] > pooled(p, "Q0")["cultural_contrast"]
                           for _, p in block.groupby("fold"))
                record[scope] = {"delta": a["cultural_contrast"] - b["cultural_contrast"], "fold_wins": wins,
                                 "log_loss_delta": a["log_loss"] - b["log_loss"]}
                if scope == "filtered":
                    filtered[name] = a["cultural_contrast"]
            checks[name] = a43.checks_of(record, rule)
        pick = choose(filtered, checks, rule["tie_tolerance"])
        out = joined.loc[joined.fold.eq(held) & ~joined.language.isin(excluded)]
        delta = pooled(out, pick)["cultural_contrast"] - pooled(out, "Q0")["cultural_contrast"]
        theirs = p2["nested"]["folds"][len(nested)]
        audit.require(f"nested {held} choice", pick == theirs["selected_on_other_folds"])
        audit.same(f"nested {held} delta", delta, theirs["held_out_filtered_delta"])
        nested.append({"held_out_fold": int(held), "selected": pick, "delta": delta})
    mean = float(np.mean([n["delta"] for n in nested]))
    audit.require("decision", (selected if mean > 0 else "Q0") == p2["decision"]["selected"])

    dev_c6 = saved[KEYS].merge(worker.r46.r45.archived_c6(ctx), on=KEYS, validate="one_to_one").p_positive.to_numpy()
    theirs, scores = read(args.run / "development/development.json")["scores"], {}
    dev_gold = worker.r46.r45.dev_gold(ctx).assign(fold=1)
    joined = a43.joined_table(dev_gold, saved[KEYS].assign(fold=1), {
        n: a43.round6((1 - w) * saved[f"K1_{b}"].to_numpy() + w * dev_c6) for n, (b, w) in GRID.items()})
    for scope, block in scoped(joined, excluded):
        for name in GRID:
            found = pooled(block, name)
            for key, value in found.items():
                audit.same(f"Development {scope} {name} {key}", value,
                           theirs[name]["full" if scope == "full" else "evaluation_like"][key])
            scores.setdefault(name, {})[scope] = found
    row = p2["decision"]["selected"]
    paired = {} if row == "Q0" else a43.comparison(joined, row, "Q0", rule, excluded)
    frame = dev[KEYS].merge(saved[[*KEYS, row]].rename(columns={row: "p_positive"}), on=KEYS, validate="one_to_one")
    archive = write_submission(frame, dev, args.output / "submissions", f"exp047_{row}_trainonly_submission")
    audit.require("Development ZIP coverage", len(submission.validate_archive(archive, dev)) == 849)

    new, old = members(args.package), members(args.parent)
    changed = sorted(n for n in new.keys() | old.keys() if new.get(n) != old.get(n))
    audit.require(f"only the bank and manifests change: {changed}", changed == [
        "export_manifest.json", "january_package.json", "k1/trainval/banks.npz", "k1/trainval/manifest.json"])
    audit.require("the package holds the fitted bank", all(
        (args.bundles / "trainval" / p).read_bytes() == new[f"k1/trainval/{p}"] for p in ("banks.npz", "manifest.json")))
    write(args.output / "audit.json", {
        "status": "PASS" if not audit.mismatches else "FAIL", "mismatches": audit.mismatches,
        "largest_metric_difference": audit.largest, "plain_loop_k1_max_difference": rebuilt, "source": run["source"],
        "selected": selected, "p2": result, "nested": {"folds": nested, "mean": mean}, "development": scores,
        "development_selected_minus_Q0": paired, "package": {"members": len(new), "changed": changed},
        "development_zip": {"name": archive.name, "sha256": sha(archive)}, "seconds": time.time() - tick})
    done = read(args.output / "audit.json")
    print(json.dumps({k: done[k] for k in ("status", "mismatches", "largest_metric_difference", "nested",
                                           "plain_loop_k1_max_difference", "development_selected_minus_Q0", "package",
                                           "development_zip", "seconds")}, indent=1))
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
