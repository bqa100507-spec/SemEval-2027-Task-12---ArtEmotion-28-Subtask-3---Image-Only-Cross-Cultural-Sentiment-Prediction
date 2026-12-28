#!/usr/bin/env python3
"""Independent CPU audit of EXP-049 (Linux).

Starts from the sealed GPU jobs, the organizer's votes and the stored head predictions. Repeats the view choice,
enumerates the grid with its own loops, recomposes all rows, scores them with its own scorer (one dense painting by
language table), repeats the candidate and the nested choice, and checks the correction with plain loops for ABC, the
candidate, every nested pick and a few random variants. The official scorer confirms the rows that matter.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp049 as worker  # noqa: E402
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
HEADS = ("linear", "kernel", "emotion8")
ABC = ("none", 0., .5, "C6_4B", 0., .2)
TYPES = {"painting": str, "language": str}
FOLDS = (1, 2, 3, 4, 5)
SCORE_TOLERANCE = 2e-8  # grid.csv keeps eight decimals


# The grid, enumerated without the run's code.

def variants(models, grid):
    news = [(m,) for m in models] + list(itertools.combinations(models, 2)) + ([tuple(models)] if len(models) > 2 else [])
    out = [("none", 0., float(f)) for f in grid["f"]]
    return out + [("+".join(v), float(a), float(f)) for v in news for a in grid["a"] if a > 0 for f in grid["f"]]


def grid_rows(models, grid, c32):
    parts = {(c if b < 1 else "", float(b)) for c in grid["C_old"] for b in grid["b"] if c32 or b == 0}
    return {(*v, *c, float(w)) for v in variants(models, grid) for w in grid["w"]
            for c in (parts if w else {("", 0.)})}


def new_models(row):
    return (0 if row[0] == "none" else row[0].count("+") + 1) + (row[4] > 0)


# Composition.

def mixed_k1(frame, row):
    v = round6(frame[["V2", "V2_kernel", "V2_emotion8"]].to_numpy().mean(1))
    if row[1]:
        parts = [round6(frame[[f"{m}_{h}" for h in HEADS]].to_numpy().mean(1)) for m in row[0].split("+")]
        new = parts[0] if len(parts) == 1 else round6(np.mean(parts, axis=0))
        v = round6((1 - row[1]) * v + row[1] * new)
    base = round6(.5 * (frame["clip"].to_numpy() + frame.siglip2.to_numpy()))
    fixed = round6(.5 * base + .5 * frame.clip_large.to_numpy())
    return round6(row[2] * fixed + (1 - row[2]) * v)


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


def final_row(k1, row, components):
    if not row[5]:
        return np.asarray(k1, dtype=np.float64)
    if row[4] == 1:
        c = components["C32"]
    else:
        c = components[row[3]]
        c = round6((1 - row[4]) * c + row[4] * components["C32"]) if row[4] else c
    return round6((1 - row[5]) * k1 + row[5] * c)


# An independent scorer.

class Dense:
    """Paintings x languages tables of one scope; the empty cells are NaN."""

    def __init__(self, gold, excluded):
        self.use = ~gold.language.isin(excluded).to_numpy()
        block = gold.loc[self.use]
        self.rows, names = pd.factorize(block.painting)
        self.columns, languages = pd.factorize(block.language)
        self.shape = len(names), len(languages)
        self.p = self.table((block.k / block.n).to_numpy()[None])[0]
        self.fold = block.groupby("painting", sort=False).fold.first().loc[names].to_numpy()
        spread = np.nanmax(self.p, 1) - np.nanmin(self.p, 1)
        self.scored = (np.isfinite(self.p).sum(1) >= worker.plan.MIN_CONTRAST_LANGUAGES) & (spread > 0)

    def table(self, values):
        out = np.full((len(values), *self.shape), np.nan)
        out[:, self.rows, self.columns] = values
        return out

    def contrast(self, values):
        """rows x scored paintings"""
        q, p = self.table(values[:, self.use])[:, self.scored], self.p[self.scored]
        flat = np.nanmax(q, 2) == np.nanmin(q, 2)
        dq, dp = q - np.nanmean(q, 2, keepdims=True), p - np.nanmean(p, 1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.nansum(dq * dp, 2) / np.sqrt(np.nansum(dq ** 2, 2) * np.nansum(dp ** 2, 1))
        return np.where(flat, 0, r)

    def loss(self, values, folds):
        """Macro Log Loss of every row on some folds."""
        at = np.isin(self.fold, folds)
        q, p = np.clip(self.table(values[:, self.use])[:, at], .01, .99), self.p[at]
        cell = -(p * np.log2(q) + (1 - p) * np.log2(1 - q))
        enough = np.isfinite(p).sum(0) >= worker.plan.MIN_LOSS_PAIRS
        return np.nanmean(cell[:, :, enough], 1).mean(1)


def choose(rows, stats, reference, rule, tolerance, order):
    """stats: {scope: (Contrast, Log Loss)} arrays; the pre-registered choice, one row at a time."""
    (cf, lf), (cu, lu) = stats["filtered"], stats["full"]
    cap = rule["maximum_log_loss_delta"]
    ok = [i for i in range(len(rows)) if i == reference or (
        cu[i] >= cu[reference] and lf[i] - lf[reference] <= cap and lu[i] - lu[reference] <= cap)]
    best = max(cf[i] for i in ok)
    tied = [i for i in ok if cf[i] >= best - tolerance]
    return min(tied, key=lambda i: (new_models(rows[i]), -cf[i], order[i]))


def parsed(path):
    frame = pd.read_csv(path, index_col="row", keep_default_na=False, na_values=[])
    keys = [(r.V_new, float(r.a), float(r.f), r.C_old, float(r.b), float(r.w)) for r in frame.itertuples()]
    return frame, keys


def views_audit(args, models, cfg, audit):
    """The view choice from the stored inner predictions, by the official scorer."""
    archived, out = read(args.run / "standalone.json")["views"], {}
    for model in models:
        for name in (*FOLDS, "trainonly"):
            frame = pd.concat([pd.read_csv(args.root / f"jobs/views/{model}_{name}_{s}/predictions.csv", dtype=TYPES)
                               for s in range(cfg["V"]["view_folds"])], ignore_index=True)
            audit.require(f"{model} {name} inner pairs once", not frame.duplicated(KEYS).any())
            frame = frame.loc[frame.n.ge(5) & ~frame.language.isin(cfg["test_like_excluded"])]
            theirs = archived[model][str(name)]
            scores = {v: pooled(frame, v)["cultural_contrast"] for v in worker.views_of(model)}
            for v, value in scores.items():
                audit.same(f"{model} {name} view {v}", value, theirs["inner_filtered_contrast"][v])
            pick = max(scores, key=scores.get)
            audit.require(f"{model} {name} view", pick == theirs["view"])
            out.setdefault(model, {})[str(name)] = pick
    return out


def c32_oof(folder, gold, audit):
    parts = []
    for fold in FOLDS:
        job = folder / f"C32_fold{fold}"
        seal, train, result = (read(job / f"{n}.json") for n in ("seal", "train", "result"))
        audit.require(f"C32 fold {fold} seal", all(sha(job / n) == d for n, d in seal["files"].items()))
        frame, held = pd.read_csv(job / "heldout.csv", dtype=TYPES), gold.loc[gold.fold.eq(fold)]
        audit.require(f"C32 fold {fold} pairs", set(zip(frame.painting, frame.language))
                      == set(zip(held.painting, held.language)) and len(frame) == len(held))
        audit.require(f"C32 fold {fold} leakage", train["fold"] == fold and result["leakage"]["fold"] == fold
                      and not any(v for k, v in result["leakage"].items() if k.startswith("held_out_in")))
        parts.append(frame)
    return round6(gold[KEYS].merge(pd.concat(parts), on=KEYS, validate="one_to_one").p_positive.to_numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "overlay", "root", "run", "exp043", "exp044", "c6", "gpu", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    tick, audit, cfg = time.time(), Audit(), worker.config()
    grid, rule, excluded = cfg["grid"], cfg["decision"], cfg["test_like_excluded"]
    run, theirs = read(args.run / "run.json"), read(args.run / "search/decision.json")
    models, tolerance = run["models"], grid["tie_tolerance"]
    audit.require("run files", all(sha(args.run / n) == d for n, d in run["files"].items()))
    audit.require("config", run["config_sha256"] == sha(ROOT / "configs/exp049.json"))
    for model in models:
        folder = args.gpu / f"V_{model}"
        audit.require(f"{model} seal", all(sha(folder / n) == d for n, d in read(folder / "seal.json")["files"].items()))
    ctx = worker.r46.context(args.base, args.overlay, args.output / "tmp_ctx")
    gold = worker.r46.r38.population(ctx)["gold"].sort_values(KEYS, ignore_index=True)
    votes = recount(pd.read_csv(args.base / "training/annotations.csv", dtype=str, keep_default_na=False))
    votes = votes.loc[votes.n.ge(5)]
    same = gold[KEYS].merge(votes, on=KEYS, validate="one_to_one")
    audit.require("votes recount", len(same) == len(gold) and (same[["k", "n"]].to_numpy()
                                                              == gold[["k", "n"]].to_numpy()).all())
    views = views_audit(args, models, cfg, audit)

    # Components.
    oof = [pd.read_csv(args.exp043 / "p2/C6_oof.csv", dtype=TYPES)] + [
        pd.concat([pd.read_csv(args.c6 / f"C6_seed{s}_fold{f}/heldout.csv", dtype=TYPES) for f in FOLDS])
        for s in (204811, 204812)]
    seeds = [round6(gold[KEYS].merge(f, on=KEYS, validate="one_to_one").p_positive.to_numpy()) for f in oof]
    eight = pd.read_csv(args.exp044 / "p2/C6_8B_oof.csv", dtype=TYPES)
    components = {"C6_4B": seeds[0], "C6_4B_3seed": round6(np.mean(seeds, axis=0)),
                  "C6_8B": round6(gold[KEYS].merge(eight, on=KEYS, validate="one_to_one").p_positive.to_numpy())}
    if run["c32"]:
        components["C32"] = c32_oof(args.gpu, gold, audit)

    # The whole grid.
    table, rows = parsed(args.run / "search/grid.csv")
    audit.require("grid rows", len(rows) == len(set(rows)) == theirs["rows"]
                  and set(rows) == grid_rows(models, grid, run["c32"]))
    audit.require("new models", [new_models(r) for r in rows] == table.new_models.tolist())
    reference, order = rows.index(ABC), {i: i for i in range(len(rows))}

    def stored_cores(names, keys):
        label = "+".join(models) or "none"
        frame = pd.concat([pd.read_csv(args.root / f"jobs/cores/{label}_{n}_outer/predictions.csv", dtype=TYPES)
                           for n in names])
        frame = keys[KEYS].merge(frame, on=KEYS, validate="one_to_one")
        return {v: frame[f"core{i}"].to_numpy() for i, v in enumerate(variants(models, grid))}

    cores = stored_cores(FOLDS, gold)
    dense = {"full": Dense(gold, []), "filtered": Dense(gold, excluded)}
    contrast = {s: np.empty((len(rows), int(d.scored.sum()))) for s, d in dense.items()}
    subsets = {0: FOLDS} | {f: tuple(g for g in FOLDS if g != f) for f in FOLDS}
    loss = {s: {h: np.empty(len(rows)) for h in subsets} for s in dense}
    for start in range(0, len(rows), 100):
        at = range(start, min(start + 100, len(rows)))
        values = np.stack([final_row(cores[rows[i][:3]], rows[i], components) for i in at])
        for s, d in dense.items():
            contrast[s][start:start + 100] = d.contrast(values)
            for held, folds in subsets.items():
                loss[s][held][start:start + 100] = d.loss(values, folds)

    def stats(held):
        return {s: (contrast[s][:, d.fold[d.scored] != held].mean(1), loss[s][held]) for s, d in dense.items()}

    whole, largest = stats(0), 0.
    for s in dense:
        for i, key in enumerate(("contrast", "log_loss")):
            largest = max(largest, float(np.abs(whole[s][i] - table[f"{s}_{key}"].to_numpy(dtype=float)).max()))
    audit.require(f"every grid score: {largest}", largest <= SCORE_TOLERANCE)

    # The choice, in sample and nested.
    candidate = choose(rows, whole, reference, rule, tolerance, order)
    audit.require("candidate", candidate == theirs["candidate"]["row"])
    picks, joined_delta = [], np.full(contrast["filtered"].shape[1], np.nan)
    fold_of = dense["filtered"].fold[dense["filtered"].scored]
    for i, held in enumerate(FOLDS):
        pick = choose(rows, stats(held), reference, rule, tolerance, order)
        at = fold_of == held
        joined_delta[at] = contrast["filtered"][pick, at] - contrast["filtered"][reference, at]
        archived = theirs["nested"]["folds"][i]
        audit.require(f"nested {held} choice", pick == archived["row"] and archived["held_out_fold"] == held)
        picks.append({"held_out_fold": held, "row": pick, "choice": rows[pick], "delta": audit.same(
            f"nested {held} delta", joined_delta[at].mean(), archived["held_out_filtered_delta"])})
    # The bootstrap needs the run's painting order (sorted names).
    interval = a43.compare(joined_delta, rule)["bootstrap_95"]
    audit.same("nested delta", joined_delta.mean(), theirs["nested"]["filtered"]["contrast_delta"])
    for i in range(2):
        audit.same("nested bootstrap", interval[i], theirs["nested"]["filtered"]["bootstrap_95"][i])
    wins = sum(p["delta"] > 0 for p in picks)
    accepted = candidate != reference and interval[0] > 0 and wins >= rule["minimum_fold_wins"]
    audit.require("decision", theirs["decision"] == ("CHANGED" if accepted else "NO_CHANGE"))

    # The official scorer on the rows that matter.
    important = {"ABC": reference, "candidate": candidate} | {f"nested{p['held_out_fold']}": p["row"] for p in picks}
    joined = a43.joined_table(gold, gold[[*KEYS, "fold"]], {
        n: final_row(cores[rows[i][:3]], rows[i], components) for n, i in important.items()})
    official = {}
    for scope, block in scoped(joined, excluded):
        for name, i in important.items():
            found = official.setdefault(name, {})[scope] = pooled(block, name)
            audit.same(f"official {scope} {name} Contrast", found["cultural_contrast"], whole[scope][0][i])
            audit.same(f"official {scope} {name} Log Loss", found["log_loss"], whole[scope][1][i])
    against = a43.comparison(joined, "candidate", "ABC", rule, excluded)
    for scope in ("full", "filtered"):
        archived = theirs["in_sample"][scope]
        audit.same(f"in-sample {scope} delta", against[scope]["delta"], archived["contrast_delta"])
        audit.same(f"in-sample {scope} Log Loss", against[scope]["log_loss_delta"], archived["log_loss_delta"])
        for i in range(2):
            audit.same(f"in-sample {scope} bootstrap", against[scope]["bootstrap_95"][i], archived["bootstrap_95"][i])

    # The correction, with plain loops.
    space = worker.science.spaces(worker.r46.r42.features_for(ctx), worker.plan46.K1)["K1"]
    others = [v for v in cores if v[1]]
    chosen = {rows[i][:3] for i in important.values()} | {
        others[i] for i in np.random.default_rng(49).choice(len(others), min(3, len(others)), replace=False)}

    def heads(name, split):
        frame = pd.read_csv(args.root / f"jobs/abc/ABC_{name}_{split}/predictions.csv", dtype=TYPES)
        for m in models:
            frame = frame.merge(pd.read_csv(args.root / f"jobs/model/{m}_{name}_{split}/predictions.csv", dtype=TYPES),
                                on=KEYS, validate="one_to_one")
        return frame

    def rebuilt(names, keys, archived):
        parts = {v: [] for v in chosen}
        for name in names:
            inner, outer = pd.concat([heads(name, s) for s in (0, 1, 2)], ignore_index=True), heads(name, "outer")
            audit.require(f"{name} bank is disjoint", not set(inner.painting) & set(outer.painting))
            for v in chosen:
                parts[v].append(corrected(votes, inner, outer, space, v))
        return {str(v): float(np.abs(keys[KEYS].merge(pd.concat(p), on=KEYS, validate="one_to_one").p.to_numpy()
                                     - archived[v]).max()) for v, p in parts.items()}

    dev = worker.r46.r45.dev_pairs(ctx)
    dev_keys = dev[KEYS].sort_values(KEYS, ignore_index=True)
    dev_cores = stored_cores(("trainonly",), dev_keys)
    loops = {"P2": rebuilt(FOLDS, gold, cores), "Development": rebuilt(("trainonly",), dev_keys, dev_cores)}
    audit.require(f"plain-loop K1' within one rounding unit: {loops}",
                  max(v for part in loops.values() for v in part.values()) <= 1.000001e-6)

    # Development, report only.
    dev_c6 = round6(dev_keys.merge(worker.r46.r45.archived_c6(ctx), on=KEYS, validate="one_to_one").p_positive.to_numpy())
    dev_seeds = [dev_c6] + [round6(dev_keys.merge(pd.read_csv(args.c6 / f"C6_seed{s}_trainonly/heldout.csv", dtype=TYPES),
                                                  on=KEYS, validate="one_to_one").p_positive.to_numpy())
                            for s in (204811, 204812)]
    dev_parts = {"C6_4B": dev_c6, "C6_4B_3seed": round6(np.mean(dev_seeds, axis=0))}
    saved = dev_keys.merge(pd.read_csv(args.run / "development/predictions.csv", dtype=TYPES), on=KEYS,
                           validate="one_to_one")
    dev_rows = {"ABC": final_row(dev_cores[ABC[:3]], ABC, dev_parts)}
    if "candidate" in saved:
        dev_rows["candidate"] = final_row(dev_cores[rows[candidate][:3]], rows[candidate], dev_parts)
    dev_rows |= {c: saved[c].to_numpy() for c in saved if c.startswith("K1_")}
    joined = a43.joined_table(worker.r46.r45.dev_gold(ctx).assign(fold=1), dev_keys.assign(fold=1), dev_rows)
    archived, development, archives = read(args.run / "development/development.json")["scores"], {}, {}
    for name, values in dev_rows.items():
        audit.same(f"Development {name} predictions", np.abs(values - saved[name].to_numpy()).max(), 0.)
        for scope, block in scoped(joined, excluded):
            found = development.setdefault(name, {})[scope] = pooled(block, name)
            for key, value in found.items():
                audit.same(f"Development {scope} {name} {key}", value,
                           archived[name]["full" if scope == "full" else "evaluation_like"][key])
        if name != "ABC":  # the ABC ZIP exists already (EXP-046)
            frame = dev[KEYS].merge(dev_keys.assign(p_positive=values), on=KEYS, validate="one_to_one")
            archive = write_submission(frame, dev, args.output / "submissions", f"exp049_{name}_trainonly_submission")
            audit.require(f"{name} Development ZIP", len(submission.validate_archive(archive, dev)) == 849)
            archives[name] = {"name": archive.name, "sha256": sha(archive)}
    result = {
        "status": "PASS" if not audit.mismatches else "FAIL", "mismatches": audit.mismatches,
        "largest_metric_difference": audit.largest, "largest_grid_difference": largest, "source": run["source"],
        "rows": len(rows), "views": views, "candidate": {"row": candidate, "choice": rows[candidate]},
        "against_ABC": against, "official": official,
        "nested": {"folds": picks, "delta": float(joined_delta.mean()), "bootstrap_95": interval, "fold_wins": wins},
        "decision": "CHANGED" if accepted else "NO_CHANGE", "plain_loop_k1_max_difference": loops,
        "development": development, "development_zips": archives, "seconds": time.time() - tick}
    write(args.output / "audit.json", result)
    print(json.dumps(result, indent=1))
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
