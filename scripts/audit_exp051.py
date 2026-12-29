#!/usr/bin/env python3
"""Independent CPU audit of EXP-051 (Linux).

Starts from the external chunks, votes and the stored head predictions. Repeats the exclusion check, the external
standardization, phi and every scale choice, rebuilds the correction pair by pair for all rows, recomposes them, and
recomputes metrics, bootstrap, rule, nested cross-fit and Development without the run's metric code. Writes validated
Development ZIPs (never uploaded); the rows with E or M carry NOT_FOR_SUBMISSION.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp051_external as worker  # noqa: E402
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
TIE_ORDER = ("N", "M", "E", "NM", "NE", "EM", "NEM")
TYPES = {"painting": str, "language": str}


def mean_of(frame, columns):
    return round6(frame[columns].to_numpy().mean(1))


def mixed_k1(frame, row):
    v = mean_of(frame, ["E_linear", "E_kernel", "E_emotion8"] if "E" in row else ["V2", "V2_kernel", "V2_emotion8"])
    base = round6(.5 * (frame["clip"].to_numpy() + frame.siglip2.to_numpy()))
    fixed = round6(.5 * base + .5 * frame.clip_large.to_numpy())
    return round6(.5 * fixed + .5 * v)


def corrected(votes, inner, outer, spaces, phi, row):
    """K1' with the n >= 5 bank, one query pair at a time."""
    inner = inner.assign(q=mixed_k1(inner, row)).merge(votes, on=KEYS, validate="one_to_one")
    bank = {}
    for painting, block in inner.groupby("painting"):
        error = block.k.to_numpy() - block.n.to_numpy() * block.q.to_numpy()
        if len(block) >= 2:
            error = error - block.n.to_numpy() * error.sum() / block.n.sum()
            bank[painting] = {l: (e, n) for l, e, n in zip(block.language, error, block.n)}
    names, out = sorted(bank), []
    count, temperature, pseudo = (128, .05, 5) if "N" in row else (64, .1, 20)
    unit = phi.div(np.sqrt((phi ** 2).sum(axis=1)), axis=0)
    vectors = spaces.loc[names].to_numpy()
    for painting, block in outer.assign(q=mixed_k1(outer, row)).groupby("painting"):
        similarity = vectors @ spaces.loc[painting].to_numpy()
        if "M" in row:
            similarity = (4 * similarity + unit.loc[names].to_numpy() @ unit.loc[painting].to_numpy()) / 5
        similarity = np.clip(similarity, -1, 1)
        near = np.argsort(-similarity, kind="stable")[:count]
        weight = np.exp((similarity[near] - 1) / temperature)
        for language, q in zip(block.language, block.q):
            cells = [(w, *bank[names[i]].get(language, (0., 0))) for i, w in zip(near, weight)]
            shift = sum(w * e for w, e, _ in cells) / (sum(w * n for w, _, n in cells) + pseudo)
            out.append((painting, language, min(max(q + shift, 0), 1)))
    out = pd.DataFrame(out, columns=[*KEYS, "p"])
    return out.assign(p=round6(out.p.to_numpy()))


def external_audit(args, cfg, audit):
    """phi and the external data: exclusion, no competition name, stationarity of the fit, standardization."""
    ext, folder = args.external, args.exclusion
    receipt, limit = read(ext / "receipt.json"), cfg["external"]["near_duplicate_clip_cosine"]
    audit.require("research label", receipt["label"] == "NOT_FOR_SUBMISSION" and not receipt["fitted_after_evaluation_filter"])
    table = pd.read_csv(folder / "table.csv", keep_default_na=False)
    kept = table[table.reason.eq("")].sort_values("id")
    simple = lambda s: "".join(c for c in s.lower().split("(")[0] if c.isalnum())  # noqa: E731
    with np.load(folder / "blocked_clip.npz") as z:
        names, blocked = z["names"].tolist(), z["values"].astype(np.float64)
    audit.require("1,658 competition paintings", len(set(names)) == 1658)
    audit.require("no competition name is left", not {simple(n) for n in names} & {simple(n) for n in kept.painting})
    with np.load(args.clip) as z:
        order = np.argsort(z["ids"])
        clip = z["values"][order][np.searchsorted(z["ids"][order], kept.id)].astype(np.float64)
    highest = max(float((clip[s:s + 5000] @ blocked.T).max()) for s in range(0, len(clip), 5000))
    audit.require(f"highest cosine left: {highest}", highest < limit + 1e-6)
    rows = {}
    for path in sorted(args.chunks.glob("*.json")):
        seal, values = read(path), np.load(path.with_suffix(".npy"))
        audit.require(f"chunk {path.stem}", sha(path.with_suffix(".npy")) == seal["sha256"])
        rows |= dict(zip(seal["ids"], values))
    audit.require("the chunks hold exactly the kept paintings", sorted(rows) == kept.id.tolist())
    x = np.stack([rows[i] for i in kept.id]).astype(np.float32)
    votes = pd.read_csv(args.votes, keep_default_na=False)
    audit.require("votes of kept paintings only", set(votes.painting) <= set(kept.painting))
    with np.load(ext / "model_NOT_FOR_SUBMISSION.npz") as z:
        w, b, mean, sd = z["weights"], z["intercepts"], z["mean"], z["sd"]
    place = {p: i for i, p in enumerate(kept.painting)}
    logits, worst = [], 0.
    for i, language in enumerate(("english", "arabic", "chinese")):
        part, n = votes[votes.language.eq(language)], np.zeros((len(x), 8))
        for p, e, v in zip(part.painting, part.emotion, part.votes):
            n[place[p], worker.plan46.EMOTIONS.index(e)] += v
        z = (x @ w[i].T.astype(np.float32)).astype(np.float64) + b[i]
        logits.append(z)
        q = np.exp(z - z.max(1, keepdims=True))
        residual = (n.sum(1, keepdims=True) * q / q.sum(1, keepdims=True) - n) / n.sum()
        gradient = residual.T.astype(np.float32) @ x + receipt["fit"][language]["penalty"] * w[i]
        worst = max(worst, float(np.abs(gradient).max()), float(np.abs(residual.sum(0)).max()))
    logits = np.hstack(logits)
    audit.require(f"the external fit is stationary: {worst}", worst < 1e-4)
    gap = max(float(np.abs(logits.mean(0) - mean).max()), float(np.abs(logits.std(0) - sd).max()))
    audit.require(f"external mean and SD: {gap}", gap < 1e-4)
    with np.load(args.competition_v2) as z:
        paintings, v2 = z["names"].tolist(), z["values"].astype(np.float64)
    phi = (np.hstack([v2 @ w[i].T + b[i] for i in range(3)]) - mean) / sd
    with np.load(ext / "phi.npz") as z:
        difference = float(np.abs(phi - z["values"]).max())
        audit.require(f"phi: {difference}", difference < 1e-9 and z["names"].tolist() == paintings)
    audit.require("the fits used this phi", sha(args.root / "phi.npz") == sha(ext / "phi.npz"))
    return pd.DataFrame(phi, index=paintings), {
        "kept": len(kept), "highest_cosine_left": highest, "largest_gradient": worst, "phi_max_difference": difference}


def scales_audit(args, cfg, gold, audit):
    theirs, out = read(args.root / "scales.json"), {}
    for name in POPULATIONS:
        frame = pd.concat([pd.read_csv(args.root / f"jobs/scales/{name}_{s}/predictions.csv", dtype=TYPES)
                           for s in range(4)], ignore_index=True)
        held = set() if name == "trainonly" else set(gold.painting[gold.fold.eq(name)])
        audit.require(f"{name} inner pairs", not frame.duplicated(KEYS).any() and not held & set(frame.painting))
        frame, best = frame.loc[frame.n.ge(5) & ~frame.language.isin(cfg["test_like_excluded"])], None
        for scale in (0, .5, 1, 2):
            value = pooled(frame, str(scale))["cultural_contrast"]
            audit.same(f"{name} scale {scale}", value, theirs[str(name)]["inner_filtered_contrast"][str(scale)])
            if best is None or value > best[0]:
                best = value, scale
        audit.require(f"{name} scale", best[1] == theirs[str(name)]["scale"])
        out[str(name)] = best[1]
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
    for name in ("base", "overlay", "root", "run", "exp043", "output", "external", "exclusion", "clip", "chunks", "votes",
                 "competition-v2"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    tick, audit, cfg = time.time(), Audit(), worker.config()
    rule, excluded, run = cfg["decision"], cfg["test_like_excluded"], read(args.run / "run.json")
    p2, rows = read(args.run / "p2.json"), cfg["rows"]
    audit.require("rows", sorted(rows) == sorted(TIE_ORDER) and run["stage"] == "score")
    audit.require("run files", all(sha(args.run / n) == d for n, d in run["files"].items()))
    audit.require("config", run["config_sha256"] == sha(ROOT / "configs/exp051.json"))
    audit.require("tie order", tuple(rule["tie_order"]) == TIE_ORDER and rule["tie_tolerance"] == .0005)
    phi, features = external_audit(args, cfg, audit)
    ctx = worker.r46.context(args.base, args.overlay, args.output / "tmp_ctx")
    gold = worker.r46.r38.population(ctx)["gold"].sort_values(KEYS, ignore_index=True)
    votes = recount(pd.read_csv(args.base / "training/annotations.csv", dtype=str, keep_default_na=False))
    votes = votes.loc[votes.n.ge(5)]
    same = gold[KEYS].merge(votes, on=KEYS, validate="one_to_one")
    audit.require("votes recount", (same[["k", "n"]].to_numpy() == gold[["k", "n"]].to_numpy()).all())
    choices = scales_audit(args, cfg, gold, audit)

    # The correction, with plain loops, for every row and population.
    space = worker.science.spaces(worker.r46.r42.features_for(ctx), worker.plan46.K1)["K1"]
    sources = ["abc/ABC", "E/"]

    def heads(name, split):
        frame = None
        for source in sources:
            part = pd.read_csv(args.root / f"jobs/{source}{"" if source.endswith("/") else "_"}{name}_{split}/predictions.csv", dtype=TYPES)
            frame = part if frame is None else frame.merge(part, on=KEYS, validate="one_to_one")
        return frame

    def k1_of(names, keys):
        parts = {r: [] for r in ("ABC", *rows)}
        for name in names:
            inner, outer = pd.concat([heads(name, s) for s in (0, 1, 2)], ignore_index=True), heads(name, "outer")
            audit.require(f"{name} bank is disjoint", not set(inner.painting) & set(outer.painting))
            for row in parts:
                parts[row].append(corrected(votes, inner, outer, space, phi, "" if row == "ABC" else row))
        return {r: keys[KEYS].merge(pd.concat(p), on=KEYS, validate="one_to_one").p.to_numpy() for r, p in parts.items()}

    def composed(k1, c6):
        return {r: round6(.8 * k1[r].to_numpy() + .2 * c6) for r in ("ABC", *rows)}

    dev = worker.r46.r45.dev_pairs(ctx)
    dev_keys = dev[KEYS].sort_values(KEYS, ignore_index=True)
    tables, saved = {}, dev_keys.merge(pd.read_csv(args.run / "development.csv", dtype=TYPES), on=KEYS, validate="one_to_one")
    for label, names, keys in (("P2", FOLDS, gold), ("Development", ("trainonly",), dev_keys)):
        tables[label] = keys[KEYS].assign(**k1_of(names, keys))
    core = gold[KEYS].merge(pd.read_csv(args.run / "k1.csv", dtype=TYPES), on=KEYS, validate="one_to_one")
    loops = {r: float(np.abs(core[r] - tables["P2"][r]).max()) for r in ("ABC", *rows)}
    audit.require(f"plain-loop K1' within one rounding unit: {loops}", max(loops.values()) <= 1.000001e-6)
    tables["P2"] = core
    c6 = pd.read_csv(args.exp043 / "p2/C6_oof.csv", dtype=TYPES)
    values = composed(tables["P2"], round6(gold[KEYS].merge(c6, on=KEYS, validate="one_to_one").p_positive.to_numpy()))
    stored = gold[KEYS].merge(pd.read_csv(args.run / "rows.csv", dtype=TYPES), on=KEYS, validate="one_to_one")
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
        audit.require(f"{name} checks", all(checks[name].values()) == p2["checks"]["checks"][name]["passed"])
    selected = choose({n: systems[n]["filtered"]["cultural_contrast"] for n in rows}, checks, rows, rule["tie_tolerance"])
    audit.require("selected row", selected == p2["checks"]["selected"])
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
    gaps = {n: float(np.abs(v - saved[n].to_numpy()).max()) for n, v in dev_rows.items()}
    audit.require(f"Development composition: {gaps}", max(gaps.values()) <= 1.000001e-6)
    dev_rows = {n: saved[n].to_numpy() for n in dev_rows}
    joined = a43.joined_table(worker.r46.r45.dev_gold(ctx).assign(fold=1), dev_keys.assign(fold=1), dev_rows)
    theirs, scores, archives = read(args.run / "development.json")["scores"], {}, {}
    for scope, block in scoped(joined, excluded):
        for name in dev_rows:
            found = scores.setdefault(name, {})[scope] = pooled(block, name)
            for key, value in found.items():
                audit.same(f"Development {scope} {name} {key}", value,
                           theirs[name]["full" if scope == "full" else "evaluation_like"][key])
    for name in rows:
        frame = dev[KEYS].merge(dev_keys.assign(p_positive=dev_rows[name]), on=KEYS, validate="one_to_one")
        archive = write_submission(frame, dev, args.output / "submissions", f"exp051_{name}_research_NOT_FOR_SUBMISSION" if set(name) & {"E", "M"} else f"exp051_{name}_trainonly_submission")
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
