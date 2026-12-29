#!/usr/bin/env python3
"""Independent CPU audit of EXP-050 (Linux).

Starts from the Kaggle pieces and the stored head predictions. Rebuilds the features, repeats every inner choice with
its own loops, rebuilds the correction pair by pair for all rows, recomposes them, and recomputes metrics, bootstrap,
rule, nested cross-fit and Development without the run's metric code. Writes one validated train-only Development ZIP
per row (never uploaded).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp050 as worker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import audit_exp043 as a43  # noqa: E402
from audit_exp038 import Audit, pooled, scoped  # noqa: E402
from audit_exp046 import recount  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import write_submission  # noqa: E402

round6 = a43.round6
FOLDS, POPULATIONS = (1, 2, 3, 4, 5), (1, 2, 3, 4, 5, "trainonly")
TIE_ORDER = ("T2", "T3", "T1", "T23", "T12", "T13", "T123")
VIEWS = ("50_last", "50_image", "75_last", "75_image", "100_last", "100_image")
LOOKS = ("original", "flip", "top_left", "top_right", "bottom_left", "bottom_right", "centre")
OPTIONS = [(w, l) for l in (0, .1, .3, 1) for w in ("votes", "painting")]
TYPES = {"painting": str, "language": str}


def mean_of(frame, columns):
    return round6(frame[columns].to_numpy().mean(1))


def mixed_k1(frame, row):
    """Every row spelled out: T1 adds the view block, T2 changes the linear heads, T3 changes the ABC block."""
    one, two, three = ("1" in row, "2" in row, "3" in row)
    if three:
        block = ["looks_metric" if two else "looks_linear", "looks_kernel", "looks_emotion8"]
    else:
        block = ["original_metric" if two else "V2", "V2_kernel", "V2_emotion8"]
    v = mean_of(frame, block)
    if one:
        other = mean_of(frame, ["view_metric" if two else "view_linear", "view_kernel", "view_emotion8"])
        v = round6(.5 * v + .5 * other)
    base = round6(.5 * (frame["clip"].to_numpy() + frame.siglip2.to_numpy()))
    fixed = round6(.5 * base + .5 * frame.clip_large.to_numpy())
    return round6(.5 * fixed + .5 * v)


def corrected(votes, inner, outer, spaces, row):
    """K1' with the n >= 5 bank, one query pair at a time."""
    inner = inner.assign(q=mixed_k1(inner, row)).merge(votes, on=KEYS, validate="one_to_one")
    bank = {}
    for painting, block in inner.groupby("painting"):
        error = block.k.to_numpy() - block.n.to_numpy() * block.q.to_numpy()
        if len(block) >= 2:
            error = error - block.n.to_numpy() * error.sum() / block.n.sum()
            bank[painting] = {l: (e, n) for l, e, n in zip(block.language, error, block.n)}
    names, out = sorted(bank), []
    vectors = spaces.loc[names].to_numpy()
    for painting, block in outer.assign(q=mixed_k1(outer, row)).groupby("painting"):
        similarity = np.clip(vectors @ spaces.loc[painting].to_numpy(), -1, 1)
        near = np.argsort(-similarity, kind="stable")[:64]
        weight = np.exp((similarity[near] - 1) / .1)
        for language, q in zip(block.language, block.q):
            cells = [(w, *bank[names[i]].get(language, (0., 0))) for i, w in zip(near, weight)]
            shift = sum(w * e for w, e, _ in cells) / (sum(w * n for w, _, n in cells) + 20)
            out.append((painting, language, min(max(q + shift, 0), 1)))
    out = pd.DataFrame(out, columns=[*KEYS, "p"])
    return out.assign(p=round6(out.p.to_numpy()))


def features_audit(args, audit):
    """The Kaggle pieces against their receipts, and the feature tables the fits used."""
    folder, used = args.views, args.root / "features"
    keys, run = read(folder / "keys.json"), read(folder / "run.json")
    parts = {look: [] for look in LOOKS}
    for look in LOOKS:
        for start in range(0, len(keys), 64):
            name = f"{look}_{start:05d}"
            audit.require(f"piece {name}", read(folder / f"{name}.json")["sha256"] == sha(folder / f"{name}.npy"))
            parts[look].append(np.load(folder / f"{name}.npy"))
    parts = {look: np.concatenate(rows) for look, rows in parts.items()}
    with np.load(args.overlay / "exp041/features/V2/features.npz", allow_pickle=False) as saved:
        sealed = saved["values"]
        audit.require("image order", saved["keys"].tolist() == keys)
    gap = float(np.abs(parts["original"][:, 4] - sealed).max())
    audit.require(f"live V2 within the gate: {gap}", gap <= 1e-3 and run["result"]["gate"]["max_abs_difference"] <= 1e-3)
    for i, view in enumerate(VIEWS):
        audit.require(f"view {view}", np.array_equal(np.load(used / f"{view}.npy"),
                                                     sealed if i == 4 else parts["original"][:, i]))
    total = sealed.astype(np.float64) + sum(parts[n].astype(np.float64) for n in LOOKS[1:])
    total /= np.sqrt((total ** 2).sum(1, keepdims=True))
    looks = float(np.abs(total - np.load(used / "looks.npy")).max())
    audit.require(f"looks feature: {looks}", looks < 1e-6)
    return {"live_v2_max_difference": gap, "looks_max_difference": looks, "pieces": sum(len(range(0, len(keys), 64))
                                                                                       for _ in LOOKS)}


def choices_audit(args, cfg, gold, audit, on):
    """The inner choices from the stored inner predictions, by the official scorer."""
    archived, out = read(args.run / "fits.json")["choices"], {}
    kinds = [("views", "view", "view")] if "1" in on else []
    if "2" in on:
        blocks = ["original", *(["view"] if "1" in on else []), *(["looks"] if "3" in on else [])]
        kinds += [("options", b, f"option_{b}") for b in blocks]
    for kind, block, label in kinds:
        for name in POPULATIONS:
            frame = pd.concat([pd.read_csv(args.root / f"jobs/{kind}/{block}_{name}_{s}/predictions.csv", dtype=TYPES)
                               for s in range(4)], ignore_index=True)
            held = set() if name == "trainonly" else set(gold.painting[gold.fold.eq(name)])
            audit.require(f"{label} {name} inner pairs", not frame.duplicated(KEYS).any() and not held & set(frame.painting))
            frame = frame.loc[frame.n.ge(5) & ~frame.language.isin(cfg["test_like_excluded"])]
            theirs, best = archived[label][str(name)], None
            if kind == "views":
                order = [(v, f) for f in (1, .5, 2, .25) for v in VIEWS]  # 0.5 is listed before 2
                order.sort(key=lambda o: (abs(np.log2(o[1])), VIEWS.index(o[0])))
            else:
                order = OPTIONS
            for a, b in order:
                column = f"{a}@{b}"
                value = pooled(frame, column)["cultural_contrast"]
                audit.same(f"{label} {name} {column}", value, theirs["inner_filtered_contrast"][column])
                if best is None or value > best[0]:
                    best = value, a, b
            if kind == "views":
                pick = ["original" if best[1] == "100_last" else best[1], best[2]]
                audit.require(f"{label} {name} pick", pick == [theirs["view"], theirs["factor"]])
            else:
                pick = [best[1] == "painting", best[2]]
                audit.require(f"{label} {name} pick", pick == theirs["option"])
            out.setdefault(label, {})[str(name)] = pick
    return out


def checks_of(record, rule):
    return a43.checks_of(record, rule) | {"bootstrap_lower_positive": record["filtered"]["bootstrap_95"][0] > 0}


def choose(filtered, checks, rows, tolerance):
    passing = [n for n in TIE_ORDER if n in rows and all(checks[n].values())]
    if not passing:
        return "ABC"
    best = max(filtered[n] for n in passing)
    return next(n for n in passing if best - filtered[n] <= tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "root", "run", "exp043", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--views", type=Path)
    args = parser.parse_args()
    tick, audit, cfg = time.time(), Audit(), worker.config()
    rule, excluded, run = cfg["decision"], cfg["test_like_excluded"], read(args.run / "run.json")
    p2, on = read(args.run / "p2/p2.json"), {a[1] for a in run["arms"]}
    rows = [r for r in ("T1", "T2", "T3", "T12", "T13", "T23", "T123") if set(r[1:]) <= on]
    audit.require("run files", all(sha(args.run / n) == d for n, d in run["files"].items()))
    audit.require("config", run["config_sha256"] == sha(ROOT / "configs/exp050.json"))
    audit.require("tie order", tuple(rule["tie_order"]) == TIE_ORDER and rule["tie_tolerance"] == .0005)
    features = features_audit(args, audit) if args.views else None
    ctx = worker.r46.context(args.base, args.overlay, args.output / "tmp_ctx")
    gold = worker.r46.r38.population(ctx)["gold"].sort_values(KEYS, ignore_index=True)
    votes = recount(pd.read_csv(args.base / "training/annotations.csv", dtype=str, keep_default_na=False))
    votes = votes.loc[votes.n.ge(5)]
    same = gold[KEYS].merge(votes, on=KEYS, validate="one_to_one")
    audit.require("votes recount", (same[["k", "n"]].to_numpy() == gold[["k", "n"]].to_numpy()).all())
    choices = choices_audit(args, cfg, gold, audit, on)

    # The correction, with plain loops, for every row and population.
    space = worker.science.spaces(worker.r46.r42.features_for(ctx), worker.plan46.K1)["K1"]
    sources = ["abc/ABC", *(f"{k}/{b}" for k, b in worker.needed(on))]

    def heads(name, split):
        frame = None
        for source in sources:
            part = pd.read_csv(args.root / f"jobs/{source}_{name}_{split}/predictions.csv", dtype=TYPES)
            frame = part if frame is None else frame.merge(part, on=KEYS, validate="one_to_one")
        return frame

    def k1_of(names, keys):
        parts = {r: [] for r in ("ABC", *rows)}
        for name in names:
            inner, outer = pd.concat([heads(name, s) for s in (0, 1, 2)], ignore_index=True), heads(name, "outer")
            audit.require(f"{name} bank is disjoint", not set(inner.painting) & set(outer.painting))
            for row in parts:
                parts[row].append(corrected(votes, inner, outer, space, "" if row == "ABC" else row))
        return {r: keys[KEYS].merge(pd.concat(p), on=KEYS, validate="one_to_one").p.to_numpy() for r, p in parts.items()}

    def stored_k1(names, keys):
        label = "+".join(("ABC", *rows))
        frame = pd.concat([pd.read_csv(args.root / f"jobs/cores/{label}_{n}_outer/predictions.csv", dtype=TYPES)
                           for n in names])
        return keys[KEYS].merge(frame, on=KEYS, validate="one_to_one")

    def composed(k1, c6):
        return {r: round6(.8 * k1[r].to_numpy() + .2 * c6) for r in ("ABC", *rows)}

    dev = worker.r46.r45.dev_pairs(ctx)
    dev_keys = dev[KEYS].sort_values(KEYS, ignore_index=True)
    loops, tables = {}, {}
    for label, names, keys in (("P2", FOLDS, gold), ("Development", ("trainonly",), dev_keys)):
        mine, tables[label] = k1_of(names, keys), stored_k1(names, keys)
        loops[label] = {r: float(np.abs(v - tables[label][r].to_numpy()).max()) for r, v in mine.items()}
    audit.require(f"plain-loop K1' within one rounding unit: {loops}",
                  max(v for part in loops.values() for v in part.values()) <= 1.000001e-6)
    c6 = pd.read_csv(args.exp043 / "p2/C6_oof.csv", dtype=TYPES)
    values = composed(tables["P2"], round6(gold[KEYS].merge(c6, on=KEYS, validate="one_to_one").p_positive.to_numpy()))
    stored = gold[KEYS].merge(pd.read_csv(args.run / "p2/rows.csv", dtype=TYPES), on=KEYS, validate="one_to_one")
    audit.require("P2 composition", all(np.array_equal(v, stored[n]) for n, v in values.items()))

    # Metrics, rule and nested cross-fit.
    joined, report = a43.joined_table(gold, gold[[*KEYS, "fold"]], values), p2["report"]
    systems = {}
    for scope, block in scoped(joined, excluded):
        for name in values:
            found = systems.setdefault(name, {})[scope] = pooled(block, name)
            for key, value in found.items():
                audit.same(f"{scope} {name} {key}", value, report[scope]["systems"][name]["pooled"][key])
    against = {n: a43.comparison(joined, n, "ABC", rule, excluded) for n in rows}
    checks = {n: checks_of(against[n], rule) for n in rows}
    for name in rows:
        for scope in ("full", "filtered"):
            theirs = report[scope]["comparisons"][f"{name}_minus_ABC"]
            audit.same(f"{scope} {name} delta", against[name][scope]["delta"], theirs["pooled_contrast_delta"])
            audit.same(f"{scope} {name} Log Loss", against[name][scope]["log_loss_delta"], theirs["log_loss_delta"])
            for i in range(2):
                audit.same(f"{scope} {name} bootstrap", against[name][scope]["bootstrap_95"][i], theirs["bootstrap_95"][i])
        audit.require(f"{name} checks", all(checks[name].values()) == p2["rows"]["checks"][name]["passed"])
    selected = choose({n: systems[n]["filtered"]["cultural_contrast"] for n in rows}, checks, rows, rule["tie_tolerance"])
    audit.require("selected row", selected == p2["rows"]["selected"])
    nested = []
    for i, held in enumerate(FOLDS):
        part = joined.loc[joined.fold.ne(held)]
        records = {n: a43.comparison(part, n, "ABC", rule, excluded) for n in rows}
        scored = part.loc[~part.language.isin(excluded)]
        pick = choose({n: pooled(scored, n)["cultural_contrast"] for n in rows},
                      {n: checks_of(r, rule) for n, r in records.items()}, rows, rule["tie_tolerance"])
        out = joined.loc[joined.fold.eq(held) & ~joined.language.isin(excluded)]
        delta = pooled(out, pick)["cultural_contrast"] - pooled(out, "ABC")["cultural_contrast"]
        audit.require(f"nested {held} choice", pick == p2["nested"]["folds"][i]["selected_on_other_folds"])
        audit.same(f"nested {held} delta", delta, p2["nested"]["folds"][i]["held_out_filtered_delta"])
        nested.append({"held_out_fold": held, "selected": pick, "delta": delta})
    mean = float(np.mean([n["delta"] for n in nested]))
    final = selected if mean > 0 else "ABC"
    audit.require("decision", final == p2["decision"]["selected"])

    # Development, report only.
    dev_c6 = round6(dev_keys.merge(worker.r46.r45.archived_c6(ctx), on=KEYS, validate="one_to_one").p_positive.to_numpy())
    dev_rows = composed(tables["Development"], dev_c6)
    saved = dev_keys.merge(pd.read_csv(args.run / "development/predictions.csv", dtype=TYPES), on=KEYS,
                           validate="one_to_one")
    audit.require("Development composition", all(np.array_equal(v, saved[n]) for n, v in dev_rows.items()))
    joined = a43.joined_table(worker.r46.r45.dev_gold(ctx).assign(fold=1), dev_keys.assign(fold=1), dev_rows)
    theirs, scores, archives = read(args.run / "development/development.json")["scores"], {}, {}
    for scope, block in scoped(joined, excluded):
        for name in dev_rows:
            found = scores.setdefault(name, {})[scope] = pooled(block, name)
            for key, value in found.items():
                audit.same(f"Development {scope} {name} {key}", value,
                           theirs[name]["full" if scope == "full" else "evaluation_like"][key])
    for name in rows:
        frame = dev[KEYS].merge(dev_keys.assign(p_positive=dev_rows[name]), on=KEYS, validate="one_to_one")
        archive = write_submission(frame, dev, args.output / "submissions", f"exp050_{name}_trainonly_submission")
        audit.require(f"{name} Development ZIP", len(submission.validate_archive(archive, dev)) == 849)
        archives[name] = {"name": archive.name, "sha256": sha(archive)}
    result = {
        "status": "PASS" if not audit.mismatches else "FAIL", "mismatches": audit.mismatches,
        "largest_metric_difference": audit.largest, "source": run["source"], "features": features, "choices": choices,
        "plain_loop_k1_max_difference": loops, "systems": systems, "against_ABC": against, "checks": checks,
        "selected_before_nested": selected, "nested": {"folds": nested, "mean": mean}, "decision": final,
        "development": scores, "development_zips": archives, "seconds": time.time() - tick}
    write(args.output / "audit.json", result)
    print(json.dumps({k: result[k] for k in ("status", "mismatches", "largest_metric_difference", "features",
                                             "plain_loop_k1_max_difference", "nested", "decision", "seconds")}, indent=1))
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
