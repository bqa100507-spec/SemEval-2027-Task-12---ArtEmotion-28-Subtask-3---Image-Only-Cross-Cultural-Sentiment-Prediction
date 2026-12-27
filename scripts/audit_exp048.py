#!/usr/bin/env python3
"""Independent CPU audit of EXP-048 (Linux).

Starts from the three Kaggle ZIPs and the stored head predictions. Checks u against the raw embeddings, rebuilds the
correction with plain loops for every K1' variant, averages the C6 seeds, recomposes every row and recomputes metrics,
bootstrap, rule, nested cross-fit and Development scores without the run's metric JSON. Writes a validated train-only
Development ZIP for each row (never uploaded).
"""

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp048 as worker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import audit_exp043 as a43  # noqa: E402
from audit_exp038 import Audit, pooled, scoped  # noqa: E402
from audit_exp046 import recount  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import write_submission  # noqa: E402

ABC = ("V2", "V2_kernel", "V2_emotion8")
CORES = {"ABC": ABC, "H1": (*ABC, "V2_language"), "H3": (*ABC, "V2_lowrank"),
         "H1+H3": (*ABC, "V2_language", "V2_lowrank"), "control": (*ABC, "V2_shuffled_language")}
ROWS = {"H3": ("H3", 0), "H2": ("ABC", 1), "H1": ("H1", 0), "H2+H3": ("H3", 1), "H1+H3": ("H1+H3", 0),
        "H1+H2": ("H1", 1), "H1+H2+H3": ("H1+H3", 1)}  # tie order; (K1' variant, seed ensemble)
EXTRA = {"H1_shuffled": ("control", 0), "H2_w03": ("ABC", 1)}
SEEDS = (204811, 204812)
TYPES = {"painting": str, "language": str}


def mixed_k1(frame, parts):
    base = a43.round6(.5 * (frame["clip"].to_numpy() + frame.siglip2.to_numpy()))
    fixed = a43.round6(.5 * base + .5 * frame.clip_large.to_numpy())
    return a43.round6(.5 * fixed + .5 * a43.round6(frame[list(parts)].to_numpy().mean(1)))


def corrected(votes, inner, outer, spaces, parts):
    """K1' with the n >= 5 bank, one query pair at a time."""
    inner = inner.assign(q=mixed_k1(inner, parts)).merge(votes, on=KEYS, validate="one_to_one")
    bank = {}
    for painting, block in inner.groupby("painting"):
        error = block.k.to_numpy() - block.n.to_numpy() * block.q.to_numpy()
        if len(block) >= 2:
            error = error - block.n.to_numpy() * error.sum() / block.n.sum()
            bank[painting] = {l: (e, n) for l, e, n in zip(block.language, error, block.n)}
    names, out = sorted(bank), []
    vectors = spaces.loc[names].to_numpy()
    for painting, block in outer.assign(q=mixed_k1(outer, parts)).groupby("painting"):
        similarity = np.clip(vectors @ spaces.loc[painting].to_numpy(), -1, 1)
        near = np.argsort(-similarity, kind="stable")[:64]
        weight = np.exp((similarity[near] - 1) / .1)
        for language, q in zip(block.language, block.q):
            cells = [(w, *bank[names[i]].get(language, (0., 0))) for i, w in zip(near, weight)]
            shift = sum(w * e for w, e, _ in cells) / (sum(w * n for w, _, n in cells) + 20)
            out.append((painting, language, min(max(q + shift, 0), 1)))
    out = pd.DataFrame(out, columns=[*KEYS, "p"])
    return out.assign(p=a43.round6(out.p.to_numpy()))


def c6_member(path, seed, job):
    """One held-out file, read straight from the Kaggle ZIP and checked against its own seal."""
    prefix = f"exp048_H2_seed{seed}/C6_seed{seed}_{job}/"
    with ZipFile(path) as z:
        content, seal = z.read(prefix + "heldout.csv"), json.loads(z.read(prefix + "seal.json"))
    if hashlib.sha256(content).hexdigest() != seal["files"]["heldout.csv"]:
        raise ValueError(f"Damaged {prefix}")
    return pd.read_csv(io.BytesIO(content), dtype=TYPES)


def language_check(archive, folder, images):
    """u of 40 random paintings from the raw per-language files."""
    receipt, u = read(folder / "receipt.json"), np.load(folder / "u.npy", mmap_mode="r")
    pick, largest = np.random.default_rng(1).choice(len(u), 40, replace=False), 0.
    with ZipFile(archive) as z:
        keys = json.loads(z.read("exp048_H1/keys.json"))
        at = [keys.index(images[receipt["paintings"][i]]) for i in pick]
        z25 = np.stack([np.load(io.BytesIO(z.read(f"exp048_H1/{l}.npy")))[at] for l in receipt["languages"]], 1)
    z25 = z25.astype(np.float64)
    largest = float(np.abs(z25 - z25.mean(1, keepdims=True) - u[np.sort(pick)][np.argsort(np.argsort(pick))]).max())
    return largest


def checks_of(record, rule):
    return a43.checks_of(record, rule) | {"bootstrap_lower_positive": record["filtered"]["bootstrap_95"][0] > 0}


def choose(filtered, checks, tolerance):
    passing = [n for n in ROWS if all(checks[n].values())]
    if not passing:
        return "ABC"
    best = max(filtered[n] for n in passing)
    return next(n for n in passing if best - filtered[n] <= tolerance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "run", "label", "exp043", "language", "h1", "h2a", "h2b", "output"):
        parser.add_argument(f"--{name}", type=str if name == "label" else Path, required=True)
    args = parser.parse_args()
    tick, audit, cfg = time.time(), Audit(), worker.config()
    rule, excluded = cfg["decision"], cfg["test_like_excluded"]
    folder = args.run / args.label
    run, p2 = read(folder / "run.json"), read(folder / "p2/p2.json")
    audit.require("run files", all(sha(folder / n) == d for n, d in run["files"].items()))
    audit.require("config", run["config_sha256"] == sha(ROOT / "configs/exp048.json"))
    ctx = worker.r46.context(args.base, args.overlay, args.output / "tmp_ctx")
    pop = worker.r46.r38.population(ctx)
    gold = pop["gold"]
    images = dict(zip(pop["paintings"].painting, pop["paintings"].image_sha256))
    u_difference = language_check(args.h1, args.language, images)
    audit.require(f"u from the raw embeddings: {u_difference}", u_difference <= 1e-6)

    votes = recount(pd.read_csv(args.base / "training/annotations.csv", dtype=str, keep_default_na=False))
    votes = votes.loc[votes.n.ge(5)]
    space = worker.science.spaces(worker.r46.r42.features_for(ctx), plan46.K1)["K1"]

    def heads(name, split):
        a, b = (pd.read_csv(args.run / f"jobs/{k}/{name}_{split}/predictions.csv", dtype=TYPES)
                for k in ("heads", "language"))
        return a.merge(b, on=KEYS, validate="one_to_one")

    def k1_of(name):
        inner = pd.concat([heads(name, s) for s in (0, 1, 2)], ignore_index=True)
        outer = heads(name, "outer")
        audit.require(f"{name} bank is disjoint", not set(inner.painting) & set(outer.painting))
        parts = [corrected(votes, inner, outer, space, p).rename(columns={"p": c}).set_index(KEYS)
                 for c, p in CORES.items()]
        return pd.concat(parts, axis=1).reset_index()

    stored_k1 = pd.read_csv(folder / "p2/k1.csv", dtype=TYPES)
    stored = pd.read_csv(folder / "p2/rows.csv", dtype=TYPES)
    saved = pd.read_csv(folder / "development/predictions.csv", dtype=TYPES)
    mine = stored_k1[KEYS].merge(pd.concat([k1_of(f) for f in (1, 2, 3, 4, 5)]), on=KEYS, validate="one_to_one")
    dev_mine = saved[KEYS].merge(k1_of("trainonly"), on=KEYS, validate="one_to_one")
    rebuilt = {f"P2 {c}": float(np.abs(mine[c] - stored_k1[c]).max()) for c in CORES} | {
        f"Development {c}": float(np.abs(dev_mine[c] - saved[f"K1_{c}"]).max()) for c in CORES}
    audit.require(f"plain-loop K1' within one rounding unit: {rebuilt}", max(rebuilt.values()) <= 1.000001e-6)

    zips = dict(zip(SEEDS, (args.h2a, args.h2b)))

    def ensemble(keys, original, jobs):
        columns = [keys[KEYS].merge(original, on=KEYS, validate="one_to_one").p_positive.to_numpy()]
        for seed in SEEDS:
            new = pd.concat([c6_member(zips[seed], seed, j) for j in jobs], ignore_index=True)
            audit.require(f"C6 {seed} {jobs[0]} coverage", len(new) == len(keys))
            columns.append(keys[KEYS].merge(new, on=KEYS, validate="one_to_one").p_positive.to_numpy())
        columns = [a43.round6(c) for c in columns]
        return columns[0], a43.round6(np.mean(columns, axis=0))

    def composed(k1, prefix, c6):
        out = {"ABC": a43.round6(.8 * k1[f"{prefix}ABC"].to_numpy() + .2 * c6[0])}
        for name, (core, many) in (ROWS | EXTRA).items():
            w = .3 if name == "H2_w03" else .2
            out[name] = a43.round6((1 - w) * k1[f"{prefix}{core}"].to_numpy() + w * c6[many])
        return out

    keys = gold[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    audit.require("P2 keys", keys.equals(stored[[*KEYS, "fold"]].astype(keys.dtypes.to_dict())))
    original = pd.read_csv(args.exp043 / "p2/C6_oof.csv", dtype=TYPES)
    rows = composed(stored_k1, "", ensemble(keys, original, [f"fold{f}" for f in range(1, 6)]))
    composition = {n: float(np.abs(v - stored[n].to_numpy()).max()) for n, v in rows.items()}
    audit.require(f"P2 composition: {composition}", max(composition.values()) == 0)

    joined, report = a43.joined_table(gold, keys, rows), p2["report"]
    result = {"systems": {}, "against_ABC": {}, "checks": {}}
    for scope, block in scoped(joined, excluded):
        for name in rows:
            found = pooled(block, name)
            for key, value in found.items():
                audit.same(f"{scope} {name} {key}", value, report[scope]["systems"][name]["pooled"][key])
            result["systems"].setdefault(name, {})[scope] = found
    for name in (*ROWS, *EXTRA):
        found = result["against_ABC"][name] = a43.comparison(joined, name, "ABC", rule, excluded)
        for scope in ("full", "filtered"):
            m, t = found[scope], report[scope]["comparisons"][f"{name}_minus_ABC"]
            for a, b in (("delta", "pooled_contrast_delta"), ("log_loss_delta",) * 2,
                         ("trimmed_delta", "trimmed_contrast_delta"), ("fold_wins",) * 2):
                audit.same(f"{scope} {name} {a}", m[a], t[b])
            for i in range(2):
                audit.same(f"{scope} {name} bootstrap", m["bootstrap_95"][i], t["bootstrap_95"][i])
        if name in ROWS:
            result["checks"][name] = checks_of(found, rule)
            audit.require(f"{name} checks", result["checks"][name] == p2["rows"]["checks"][name]["checks"])
    selected = choose({n: result["systems"][n]["filtered"]["cultural_contrast"] for n in ROWS}, result["checks"],
                      rule["tie_tolerance"])
    nested = []
    for i, held in enumerate(sorted(joined.fold.unique())):
        inner = joined.loc[joined.fold.ne(held)]
        records = {n: a43.comparison(inner, n, "ABC", rule, excluded) for n in ROWS}
        test_like = inner.loc[~inner.language.isin(excluded)]
        pick = choose({n: pooled(test_like, n)["cultural_contrast"] for n in ROWS},
                      {n: checks_of(r, rule) for n, r in records.items()}, rule["tie_tolerance"])
        out = joined.loc[joined.fold.eq(held) & ~joined.language.isin(excluded)]
        delta = pooled(out, pick)["cultural_contrast"] - pooled(out, "ABC")["cultural_contrast"]
        audit.require(f"nested {held} choice", pick == p2["nested"]["folds"][i]["selected_on_other_folds"])
        audit.same(f"nested {held} delta", delta, p2["nested"]["folds"][i]["held_out_filtered_delta"])
        nested.append({"held_out_fold": int(held), "selected": pick, "delta": delta})
    mean = float(np.mean([n["delta"] for n in nested]))
    final = selected if mean > 0 else "ABC"
    audit.require("decision", final == p2["decision"]["selected"])

    dev = worker.r46.r45.dev_pairs(ctx)
    dev_c6 = ensemble(saved, worker.r46.r45.archived_c6(ctx), ["trainonly"])
    dev_rows = composed(saved, "K1_", dev_c6)
    composition = {n: float(np.abs(v - saved[n].to_numpy()).max()) for n, v in dev_rows.items()}
    audit.require(f"Development composition: {composition}", max(composition.values()) == 0)
    joined = a43.joined_table(worker.r46.r45.dev_gold(ctx).assign(fold=1), saved[KEYS].assign(fold=1), dev_rows)
    theirs, scores = read(folder / "development/development.json")["scores"], {}
    for scope, block in scoped(joined, excluded):
        for name in dev_rows:
            found = pooled(block, name)
            for key, value in found.items():
                audit.same(f"Development {scope} {name} {key}", value,
                           theirs[name]["full" if scope == "full" else "evaluation_like"][key])
            scores.setdefault(name, {})[scope] = found
    paired, archives = {n: a43.comparison(joined, n, "ABC", rule, excluded) for n in ROWS}, {}
    for name in ROWS:
        frame = dev[KEYS].merge(saved[[*KEYS, name]].rename(columns={name: "p_positive"}), on=KEYS,
                                validate="one_to_one")
        archive = write_submission(frame, dev, args.output / "submissions",
                                   f"exp048_{name.replace('+', '_')}_trainonly_submission")
        audit.require(f"{name} Development ZIP", len(submission.validate_archive(archive, dev)) == 849)
        archives[name] = {"name": archive.name, "sha256": sha(archive)}
    write(args.output / "audit.json", {
        "status": "PASS" if not audit.mismatches else "FAIL", "mismatches": audit.mismatches,
        "largest_metric_difference": audit.largest, "u_max_difference": u_difference,
        "plain_loop_k1_max_difference": rebuilt, "source": run["source"], "selected": final, "p2": result,
        "nested": {"folds": nested, "mean": mean}, "development": scores, "development_minus_ABC": paired,
        "kaggle_zips": {p.name: sha(p) for p in (args.h1, args.h2a, args.h2b)}, "development_zips": archives,
        "seconds": time.time() - tick})
    done = read(args.output / "audit.json")
    print(json.dumps({k: done[k] for k in ("status", "mismatches", "largest_metric_difference", "u_max_difference",
                                           "plain_loop_k1_max_difference", "selected", "nested", "development_zips",
                                           "seconds")}, indent=1))
    for name, found in done["development_minus_ABC"].items():
        print(name, {s: (round(found[s]["delta"], 6), [round(v, 6) for v in found[s]["bootstrap_95"]]) for s in found})
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
