#!/usr/bin/env python3
"""Independent CPU audit of EXP-052 (Linux).

``external``: caption and vote paintings against the exclusion, psi-mlp from the stored nets with its own formula and
psi-text fitted again from the caption embeddings with separate code. ``rows``: every inner choice, the correction pair
by pair, all rows, the metrics, bootstrap, rule, nested check and Development, from the stored head predictions. Writes
validated Development ZIPs (NOT_FOR_SUBMISSION, never uploaded).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp050 as r50  # noqa: E402  (sets the BLAS thread variables)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import audit_exp043 as a43  # noqa: E402
from audit_exp038 import Audit, pooled, scoped  # noqa: E402
from audit_exp046 import recount  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import write_submission  # noqa: E402

r46, science, round6 = r50.r46, r50.science, a43.round6
FOLDS, POPULATIONS = (1, 2, 3, 4, 5), (1, 2, 3, 4, 5, "trainonly")
TIE_ORDER = ("F", "T", "R", "FT", "FR", "RT", "FRT")
ENCODERS, HEADS = ("clip", "siglip2", "clip_large"), ("linear", "kernel", "emotion8")
TYPES = {"painting": str, "language": str}


def mixed(frame, row):
    """The uncorrected K1 mix; the weights are written out here."""
    kind = "psi" if "R" in row else "phi"
    c, s, l = (frame[f"{e}_{kind}" if "F" in row else e].to_numpy() for e in ENCODERS)
    v = round6(frame[[f"{'VL' if 'T' in row else 'V'}_{kind}_{h}" for h in HEADS]].to_numpy().mean(1))
    return round6(.5 * round6(.5 * round6(.5 * (c + s)) + .5 * l) + .5 * v)


def corrected(votes, inner, outer, space, row):
    """The NE correction (128 neighbours, 0.05, 5 pseudo-votes), one query pair at a time."""
    inner, bank = inner.assign(q=mixed(inner, row)).merge(votes, on=KEYS, validate="one_to_one"), {}
    for painting, block in inner.groupby("painting"):
        error = block.k.to_numpy() - block.n.to_numpy() * block.q.to_numpy()
        if len(block) >= 2:
            error = error - block.n.to_numpy() * error.sum() / block.n.sum()
            bank[painting] = {l: (e, n) for l, e, n in zip(block.language, error, block.n)}
    names, out = sorted(bank), []
    vectors = space.loc[names].to_numpy()
    for painting, block in outer.assign(q=mixed(outer, row)).groupby("painting"):
        similarity = np.clip(vectors @ space.loc[painting].to_numpy(), -1, 1)
        near = np.argsort(-similarity, kind="stable")[:128]
        weight = np.exp((similarity[near] - 1) / .05)
        for language, q in zip(block.language, block.q):
            cells = [(w, *bank[names[i]].get(language, (0., 0))) for i, w in zip(near, weight)]
            shift = sum(w * e for w, e, _ in cells) / (sum(w * n for w, _, n in cells) + 5)
            out.append((painting, language, min(max(q + shift, 0), 1)))
    out = pd.DataFrame(out, columns=[*KEYS, "p"])
    return out.assign(p=round6(out.p.to_numpy()))


# External part.

def text_again(x, seen, target, penalty, components, held):
    """psi-text of one language with plain formulas: (coefficients, intercept, held-out R2 with a PCA that saw no held-out row)."""
    def axes(y):
        values, vectors = np.linalg.eigh(np.cov(y.T))
        top = vectors[:, np.argsort(-values)[:components]]
        return top * np.where(top[np.abs(top).argmax(0), range(components)] < 0, -1, 1)

    def solve(rows, y):
        a = x[rows].astype(np.float64)
        centre, level = a.mean(0), y.mean(0)
        a -= centre
        w = np.linalg.solve(a.T @ a / len(a) + penalty * np.eye(a.shape[1]), a.T @ (y - level) / len(a))
        return w, level - centre @ w

    out = held[seen]
    base = target[~out].mean(0)
    top = axes(target[~out])
    fit_y, held_y = (target[~out] - base) @ top, (target[out] - base) @ top
    w, b = solve(seen[~out], fit_y)
    r2 = 1 - ((held_y - x[seen[out]].astype(np.float64) @ w - b) ** 2).sum() / ((held_y - fit_y.mean(0)) ** 2).sum()
    y = (target - target.mean(0)) @ axes(target)
    return *solve(seen, y), float(r2)


def external_audit(a, cfg, audit):
    from fit_exp052_external import load_external

    receipt = read(a.external / "receipt.json")
    audit.require("research label", receipt["label"] == "NOT_FOR_SUBMISSION" and not receipt["fitted_after_evaluation_filter"])
    audit.require("files", all(sha(a.external / n) == d for n, d in receipt["files"].items()))
    table = pd.read_csv(a.table, keep_default_na=False)
    kept = set(table.painting[table.reason.eq("")])
    index = pd.read_parquet(a.captions / "index.parquet")
    simple = lambda s: "".join(c for c in s.lower().split("(")[0] if c.isalnum())  # noqa: E731
    with np.load(a.competition_v2) as z:
        paintings, v2 = z["names"].tolist(), z["values"].astype(np.float64)
    with np.load(a.competition_clip) as z:
        blocked = {simple(n) for n in z["names"].tolist()}
    audit.require("captions of kept paintings only", set(index.painting) <= kept and len(kept) == 69514)
    audit.require("no competition painting in the captions", not blocked & {simple(n) for n in index.painting.unique()}
                  and {simple(n) for n in paintings} <= blocked)
    x, names, _, _, _ = load_external(a, read(ROOT / "configs/exp051.json"))
    audit.require("external rows are the kept paintings", set(names) == kept)
    with np.load(a.external / "psi.npz") as z:
        psi = {k: z[k] for k in ("mlp", "text")}
        audit.require("psi names", z["names"].tolist() == paintings)
    with np.load(a.external / "model_NOT_FOR_SUBMISSION.npz") as z:
        m = {k: z[k].astype(np.float64) for k in z.files}

    def hidden(values):
        parts = []
        for i in range(3):
            t = values @ (64 * m[f"net{i}_w1"].T) + m[f"net{i}_b1"]
            parts.append(t * .5 * (1 + np.vectorize(math.erf, otypes=[float])(t / math.sqrt(2))))
        return np.hstack(parts)

    gap = float(np.abs((hidden(v2) - m["pca_mean"]) @ m["pca_axes"] - psi["mlp"]).max())
    audit.require(f"psi-mlp: {gap}", gap < 1e-6)
    some = hidden(x[::23].astype(np.float64))
    audit.require("the PCA of the hidden layer is orthonormal and centred on external paintings",
                  np.abs(m["pca_axes"].T @ m["pca_axes"] - np.eye(96)).max() < 1e-9
                  and np.abs(some.mean(0) - m["pca_mean"]).max() < .2 * some.std(0).max())
    values = np.load(a.captions / "values.npy", mmap_mode="r")
    place = {p: i for i, p in enumerate(names)}
    row = index.painting.map(place).to_numpy()
    held = np.zeros(len(x), bool)
    held[np.random.default_rng(cfg["external_model"]["split_seed"]).permutation(len(x))[:round(.2 * len(x))]] = True
    predicted, shift, r2 = [], [], {}
    for language in ("english", "arabic", "chinese"):
        at = np.flatnonzero(index.language.eq(language))
        total = np.zeros((len(x), values.shape[1]))
        order = at[np.argsort(row[at], kind="stable")]  # reduceat over the sorted captions
        block = np.asarray(values[at.min():at.max() + 1], dtype=np.float32)[order - at.min()].astype(np.float64)
        seen, start, size = np.unique(row[order], return_index=True, return_counts=True)
        total = np.add.reduceat(block, start) / size[:, None]
        del block
        found = receipt["text"][language]
        w, b, r2[language] = text_again(x, seen, total, found["penalty"], 32, held)
        audit.require(f"{language} held-out R2", abs(r2[language] - found["held_out_r2"][f"{found['penalty']:g}"]) < 1e-6)
        audit.require(f"{language} best penalty", max(found["held_out_r2"].values()) == found["held_out_r2"][f"{found['penalty']:g}"])
        predicted.append(v2 @ w + b)
        shift.append(x.mean(0, dtype=np.float64) @ w + b)
    gap_text = float(np.abs(np.hstack(predicted) - np.concatenate(shift) - psi["text"]).max())
    audit.require(f"psi-text: {gap_text}", gap_text < 1e-5)
    return {"psi_mlp_max_difference": gap, "psi_text_max_difference": gap_text, "held_out_r2": r2,
            "caption_rows": len(index), "kept": len(kept)}


# Rows.

def rows_audit(a, cfg, audit):
    rule, excluded, run, rows = cfg["decision"], cfg["test_like_excluded"], read(a.run / "run.json"), cfg["rows"]
    p2, every = read(a.run / "p2.json"), ("NE", *cfg["rows"])
    audit.require("rows", sorted(rows) == sorted(TIE_ORDER) == sorted(run["rows"]) and not run["r_missing"])
    audit.require("run files", all(sha(a.run / n) == d for n, d in run["files"].items()))
    audit.require("config", run["config_sha256"] == sha(ROOT / "configs/exp052.json"))
    audit.require("tie order", tuple(rule["tie_order"]) == TIE_ORDER)
    audit.require("the fits used this psi", sha(a.root / "psi.npz") == sha(a.external / "psi.npz"))
    ctx = r46.context(a.base, a.overlay, a.output / "tmp_ctx")
    gold = r46.r38.population(ctx)["gold"].sort_values(KEYS, ignore_index=True)
    votes = recount(pd.read_csv(a.base / "training/annotations.csv", dtype=str, keep_default_na=False))
    votes = votes.loc[votes.n.ge(5)]
    same = gold[KEYS].merge(votes, on=KEYS, validate="one_to_one")
    audit.require("votes recount", (same[["k", "n"]].to_numpy() == gold[["k", "n"]].to_numpy()).all())
    blocks, choices = ("V", "VL", *ENCODERS), {}
    options = {"phi": ["0", "0.5", "1", "2"], "psi": ["0", *(f"{s}@{c}" for s in ("mlp", "text", "both") for c in ("0.5", "1"))]}
    for kind in ("phi", "psi"):
        for block in blocks:
            theirs = read(a.root / f"choices/{kind}_{block}.json")
            for name in POPULATIONS:
                frame = pd.concat([pd.read_csv(a.root / f"jobs/{kind}_choice/{block}_{name}_{s}/predictions.csv", dtype=TYPES)
                                   for s in range(4)], ignore_index=True)
                held = set() if name == "trainonly" else set(gold.painting[gold.fold.eq(name)])
                audit.require(f"{kind} {block} {name} inner pairs", not frame.duplicated(KEYS).any() and not held & set(frame.painting))
                frame, best = frame.loc[frame.n.ge(5) & ~frame.language.isin(excluded)], None
                for option in options[kind]:
                    value = pooled(frame, option)["cultural_contrast"]
                    audit.same(f"{kind} {block} {name} {option}", value, theirs[str(name)]["inner_filtered_contrast"][option])
                    if best is None or value > best[0]:
                        best = value, option
                got = theirs[str(name)]["choice"]
                audit.require(f"{kind} {block} {name} choice", (f"{got:g}" if kind == "phi" else got) == best[1])
                choices.setdefault(f"{kind}/{block}", {})[str(name)] = best[1]
                if kind == "psi" and best[1] == "0":  # scale 0 is the phi head itself
                    for s in ("outer", 0, 1, 2):
                        one, two = (pd.read_csv(a.root / f"jobs/{k}/{block}_{name}_{s}/predictions.csv", dtype=TYPES) for k in ("phi", "psi"))
                        audit.require(f"{block} {name} {s} psi scale 0", np.array_equal(one.iloc[:, 2:], two.iloc[:, 2:]))

    space = science.spaces(r46.r42.features_for(ctx), r50.plan46.K1)["K1"]

    def heads(name, split):
        frame = pd.read_csv(a.root / f"jobs/abc/ABC_{name}_{split}/predictions.csv", dtype=TYPES)
        for kind in ("phi", "psi"):
            for block in blocks:
                part = pd.read_csv(a.root / f"jobs/{kind}/{block}_{name}_{split}/predictions.csv", dtype=TYPES)
                frame = frame.merge(part, on=KEYS, validate="one_to_one")
        return frame

    def k1_of(names, keys):
        parts = {r: [] for r in every}
        for name in names:
            inner, outer = pd.concat([heads(name, s) for s in (0, 1, 2)], ignore_index=True), heads(name, "outer")
            audit.require(f"{name} bank is disjoint", not set(inner.painting) & set(outer.painting))
            for row in every:
                parts[row].append(corrected(votes, inner, outer, space, "" if row == "NE" else row))
        return keys[KEYS].assign(**{r: keys[KEYS].merge(pd.concat(p), on=KEYS, validate="one_to_one").p.to_numpy() for r, p in parts.items()})

    def composed(k1, c6):
        return {r: round6(.8 * k1[r].to_numpy() + .2 * c6) for r in every}

    dev = r46.r45.dev_pairs(ctx)
    dev_keys = dev[KEYS].sort_values(KEYS, ignore_index=True)
    core = gold[KEYS].merge(pd.read_csv(a.run / "k1.csv", dtype=TYPES), on=KEYS, validate="one_to_one")
    mine = k1_of(FOLDS, gold)
    loops = {r: float(np.abs(core[r] - mine[r]).max()) for r in every}
    audit.require(f"plain-loop K1' within one rounding unit: {loops}", max(loops.values()) <= 1.000001e-6)
    c6 = pd.read_csv(a.exp043 / "p2/C6_oof.csv", dtype=TYPES)
    values = composed(core, round6(gold[KEYS].merge(c6, on=KEYS, validate="one_to_one").p_positive.to_numpy()))
    stored = gold[KEYS].merge(pd.read_csv(a.run / "rows.csv", dtype=TYPES), on=KEYS, validate="one_to_one")
    audit.require("P2 composition", all(np.array_equal(v, stored[n]) for n, v in values.items()))
    old = gold[KEYS].merge(pd.read_csv(a.exp051 / "rows.csv", dtype=TYPES), on=KEYS, validate="one_to_one")
    audit.require("NE is the stored EXP-051 row", np.array_equal(old.NE, values["NE"]))

    joined, report = a43.joined_table(gold, gold[[*KEYS, "fold"]], values), p2["report"]
    systems = {}
    for scope, block in scoped(joined, excluded):
        for name in values:
            found = systems.setdefault(name, {})[scope] = pooled(block, name)
            for key, value in found.items():
                audit.same(f"{scope} {name} {key}", value, report[scope]["systems"][name]["pooled"][key])

    def judge(table, wins):
        against = {n: a43.comparison(table, n, "NE", rule, excluded) for n in rows}
        passing = {n: {"gain": v["filtered"]["delta"] >= .0010, "bound": v["filtered"]["bootstrap_95"][0] > 0,
                       "folds": v["filtered"]["fold_wins"] >= wins, "full": v["full"]["delta"] >= 0,
                       "loss": max(v[s]["log_loss_delta"] for s in ("full", "filtered")) <= .003} for n, v in against.items()}
        block = table.loc[~table.language.isin(excluded)]
        contrast = {n: pooled(block, n)["cultural_contrast"] for n in rows}
        good = [n for n in TIE_ORDER if all(passing[n].values())]
        pick = next((n for n in good if max(contrast[g] for g in good) - contrast[n] <= .0005), "NE")
        return against, passing, pick

    against, checks, selected = judge(joined, 4)
    for name in rows:
        for scope in ("full", "filtered"):
            theirs = report[scope]["comparisons"][f"{name}_minus_NE"]
            audit.same(f"{scope} {name} delta", against[name][scope]["delta"], theirs["pooled_contrast_delta"])
            audit.same(f"{scope} {name} Log Loss", against[name][scope]["log_loss_delta"], theirs["log_loss_delta"])
            for i in range(2):
                audit.same(f"{scope} {name} bootstrap", against[name][scope]["bootstrap_95"][i], theirs["bootstrap_95"][i])
        audit.require(f"{name} checks", all(checks[name].values()) == p2["checks"]["checks"][name]["passed"])
    audit.require("selected row", selected == p2["checks"]["selected"])
    nested = []
    for i, held in enumerate(FOLDS):
        _, _, pick = judge(joined.loc[joined.fold.ne(held)], 4)
        out = joined.loc[joined.fold.eq(held) & ~joined.language.isin(excluded)]
        delta = pooled(out, pick)["cultural_contrast"] - pooled(out, "NE")["cultural_contrast"]
        audit.require(f"nested {held} choice", pick == p2["nested"]["folds"][i]["selected_on_other_folds"])
        audit.same(f"nested {held} delta", delta, p2["nested"]["folds"][i]["held_out_filtered_delta"])
        nested.append({"held_out_fold": held, "selected": pick, "delta": delta})
    mean = float(np.mean([n["delta"] for n in nested]))
    final = selected if mean > 0 else "NE"
    audit.require("decision", final == p2["decision"]["selected"])

    # Development, report only.
    saved = dev_keys.merge(pd.read_csv(a.run / "development.csv", dtype=TYPES), on=KEYS, validate="one_to_one")
    dev_c6 = round6(dev_keys.merge(r46.r45.archived_c6(ctx), on=KEYS, validate="one_to_one").p_positive.to_numpy())
    dev_rows = composed(k1_of(("trainonly",), dev_keys), dev_c6)
    gaps = {n: float(np.abs(v - saved[n].to_numpy()).max()) for n, v in dev_rows.items()}
    audit.require(f"Development composition: {gaps}", max(gaps.values()) <= 1.000001e-6)
    joined = a43.joined_table(r46.r45.dev_gold(ctx).assign(fold=1), dev_keys.assign(fold=1), {n: saved[n].to_numpy() for n in every})
    theirs, archives, scores = read(a.run / "development.json")["scores"], {}, {}
    for scope, block in scoped(joined, excluded):
        for name in every:
            found = scores.setdefault(name, {})[scope] = pooled(block, name)
            for key, value in found.items():
                audit.same(f"Development {scope} {name} {key}", value, theirs[name]["full" if scope == "full" else "evaluation_like"][key])
    for name in rows:
        frame = dev[KEYS].merge(dev_keys.assign(p_positive=saved[name]), on=KEYS, validate="one_to_one")
        archive = write_submission(frame, dev, a.output / "submissions", f"exp052_{name}_research_NOT_FOR_SUBMISSION")
        audit.require(f"{name} Development ZIP", len(submission.validate_archive(archive, dev)) == 849)
        archives[name] = {"name": archive.name, "sha256": sha(archive)}
    return {"source": run["source"], "choices": choices, "plain_loop_k1_max_difference": loops, "systems": systems,
            "against_NE": against, "checks": checks, "selected_before_nested": selected,
            "nested": {"folds": nested, "mean": mean}, "decision": final, "development": scores, "development_zips": archives}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("external", "rows"))
    for name in ("base", "overlay", "root", "run", "exp043", "exp051", "output", "external", "table", "clip", "chunks", "votes",
                 "competition-clip", "competition-v2", "captions"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ids", type=Path, nargs="+", required=True)
    a = parser.parse_args()
    tick, audit, cfg = time.time(), Audit(), read(ROOT / "configs/exp052.json")
    result = {"external": external_audit, "rows": rows_audit}[a.part](a, cfg, audit)
    result = {"part": a.part, "status": "PASS" if not audit.mismatches else "FAIL", "mismatches": audit.mismatches,
              "largest_metric_difference": audit.largest, **result, "seconds": time.time() - tick}
    write(a.output / f"audit_{a.part}.json", json.loads(json.dumps(result, default=lambda v: v.item())))
    print(json.dumps({k: result.get(k) for k in ("status", "mismatches", "psi_mlp_max_difference", "psi_text_max_difference",
                                                 "held_out_r2", "nested", "decision", "seconds")}, indent=1, default=str))
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
