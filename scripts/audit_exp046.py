#!/usr/bin/env python3
"""Independent CPU audit of EXP-046.

Checks the run's file hashes, recounts the training votes from the annotation rows, recomposes every final row from the
K1 table and the sealed C6 OOF with plain numpy, and recomputes metrics, bootstrap, rule, nested cross-fit and
Development scores without the run's metric JSON. It also compares the package with the EXP-045 one member by member,
and rebuilds the train-only Development ZIP. Any metric difference above 1e-9 is a mismatch.
"""

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import audit_exp043 as a43  # noqa: E402
import run_exp046 as worker  # noqa: E402
from audit_exp038 import Audit, pooled, scoped  # noqa: E402
from st3 import data, submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import write_submission  # noqa: E402
from st3.exp045 import digest  # noqa: E402

ROWS = ("C", "A", "B", "ABC")  # tie order, simplest first
TYPES = {"painting": str, "language": str}


def choose(filtered, checks, tolerance):
    passing = [n for n in ROWS if all(checks[n].values())]
    if not passing:
        return "R1"
    best = max(filtered[n] for n in passing)
    return next(n for n in passing if best - filtered[n] <= tolerance)


def recount(rows):
    kept = rows.loc[rows.emotion.isin(data.POSITIVE | data.NEGATIVE)]
    return kept.assign(k=kept.emotion.isin(data.POSITIVE)).groupby(KEYS).k.agg(k="sum", n="size").reset_index()


def members(path):
    content = base64.b64decode(b"".join(path.read_bytes().split()), validate=True)
    if digest(content) != read(path.with_suffix(".json"))["zip_sha256"]:
        raise ValueError(f"{path} differs from its receipt")
    with ZipFile(io.BytesIO(content)) as archive:
        return {n: archive.read(n) for n in archive.namelist()}


def package_audit(args, audit):
    new, old = members(args.package), members(args.parent)
    listed = json.loads(new["export_manifest.json"])["files"]
    audit.require("package members match the manifest",
                  listed == {n: digest(c) for n, c in new.items() if n != "export_manifest.json"})
    changed = sorted(n for n in new.keys() | old.keys() if new.get(n) != old.get(n))
    meta = {"january_package.json", "export_manifest.json"}
    unexpected = [n for n in changed if not n.startswith(("k1/trainval/", "runtime/")) and n not in meta]
    audit.require(f"only K1 train+val, runtime and manifests change: {unexpected}", not unexpected)
    parts = ("c6/", "k1/trainonly/")
    same = {p: sum(n.startswith(p) for n in new) for p in parts}
    audit.require("C6 and the R1 fallback are present", all(same.values()))
    bundle = {p.name: digest(p.read_bytes()) for p in (args.bundles / "trainval").iterdir()}
    audit.require("K1 train+val is the fitted bundle", bundle == {
        n.split("/")[-1]: digest(c) for n, c in new.items() if n.startswith("k1/trainval/")})
    return {"members": len(new), "unchanged_members": same,
            "changed_runtime": [n for n in changed if n.startswith("runtime/")],
            "nested_archives": [n for n in new if n.endswith(".zip")]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "run", "exp043", "package", "parent", "bundles", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    tick, audit, cfg = time.time(), Audit(), worker.config()
    rule, excluded = cfg["decision"], cfg["test_like_excluded"]
    run, p2 = read(args.run / "run.json"), read(args.run / "p2/p2.json")
    audit.require("run files", all(sha(args.run / n) == d for n, d in run["files"].items()))
    audit.require("run config", run["config_sha256"] == sha(ROOT / "configs/exp046.json") or run["config_sha256"]
                  == digest((ROOT / "configs/exp046.json").read_bytes().replace(b"\r\n", b"\n")))
    args.output.mkdir(parents=True, exist_ok=True)
    ctx = worker.context(args.base, args.overlay, args.output / "tmp_ctx")
    pop = worker.r38.population(ctx)
    gold = pop["gold"]

    train = pd.read_csv(args.base / "training/annotations.csv", dtype=str, keep_default_na=False)
    votes = recount(train)
    used = votes.loc[votes.painting.isin(votes.loc[votes.n.ge(5), "painting"])]
    receipt = read(args.bundles / "trainonly/manifest.json")["provenance"]
    audit.require("training rows recount", (len(used), int(used.n.sum()), int(used.n.ge(5).sum()),
                                            used.painting.nunique())
                  == tuple(receipt[k] for k in ("pairs_fitted", "votes_fitted", "pairs_n5", "paintings")))

    k1 = pd.read_csv(args.run / "p2/k1.csv", dtype=TYPES)
    stored = pd.read_csv(args.run / "p2/rows.csv", dtype=TYPES)
    c6 = k1[KEYS].merge(pd.read_csv(args.exp043 / "p2/C6_oof.csv", dtype=TYPES), on=KEYS, validate="one_to_one")
    keys = gold[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    audit.require("P2 keys", keys.equals(k1[[*KEYS, "fold"]].astype(keys.dtypes.to_dict())))
    rows = {n: a43.round6(.8 * k1[n].to_numpy() + .2 * c6.p_positive.to_numpy()) for n in ("R1", *ROWS)}
    for name, values in rows.items():
        audit.same(f"{name} composition", np.abs(values - stored[name].to_numpy()).max(), 0.)
    result = {}
    for table, label, report in ((rows, "final", p2["report"]),
                                 ({n: k1[n].to_numpy() for n in rows}, "k1", p2["standalone_k1"])):
        joined = a43.joined_table(gold, keys, table)
        found = result[label] = {"systems": {}, "against_R1": {}, "checks": {}}
        for scope, block in scoped(joined, excluded):
            for name in table:
                mine = pooled(block, name)
                for key, value in mine.items():
                    audit.same(f"{label} {scope} {name} {key}", value, report[scope]["systems"][name]["pooled"][key])
                found["systems"].setdefault(name, {})[scope] = mine
        for name in ROWS:
            mine = found["against_R1"][name] = a43.comparison(joined, name, "R1", rule, excluded)
            for scope in ("full", "filtered"):
                m, t = mine[scope], report[scope]["comparisons"][f"{name}_minus_R1"]
                for a, b in (("delta", "pooled_contrast_delta"), ("log_loss_delta",) * 2,
                             ("trimmed_delta", "trimmed_contrast_delta"), ("fold_wins",) * 2):
                    audit.same(f"{label} {scope} {name} {a}", m[a], t[b])
                for i in range(2):
                    audit.same(f"{label} {scope} {name} bootstrap", m["bootstrap_95"][i], t["bootstrap_95"][i])
            found["checks"][name] = a43.checks_of(mine, rule)
        if label == "final":
            final = joined
    systems = result["final"]["systems"]
    selected = choose({n: systems[n]["filtered"]["cultural_contrast"] for n in ROWS}, result["final"]["checks"],
                      rule["tie_tolerance"])
    nested = []
    for held in sorted(final.fold.unique()):
        inner, checks, filtered = final.loc[final.fold.ne(held)], {}, {}
        for name in ROWS:
            record = {}
            for scope, block in scoped(inner, excluded):
                a, b = pooled(block, name), pooled(block, "R1")
                wins = sum(pooled(p, name)["cultural_contrast"] > pooled(p, "R1")["cultural_contrast"]
                           for _, p in block.groupby("fold"))
                record[scope] = {"delta": a["cultural_contrast"] - b["cultural_contrast"], "fold_wins": wins,
                                 "log_loss_delta": a["log_loss"] - b["log_loss"]}
                if scope == "filtered":
                    filtered[name] = a["cultural_contrast"]
            checks[name] = a43.checks_of(record, rule)
        pick = choose(filtered, checks, rule["tie_tolerance"])
        out = final.loc[final.fold.eq(held) & ~final.language.isin(excluded)]
        delta = pooled(out, pick)["cultural_contrast"] - pooled(out, "R1")["cultural_contrast"]
        theirs = p2["nested"]["folds"][len(nested)]
        audit.require(f"nested {held} choice", pick == theirs["selected_on_other_folds"])
        audit.same(f"nested {held} delta", delta, theirs["held_out_filtered_delta"])
        nested.append({"held_out_fold": int(held), "selected": pick, "delta": delta})
    mean = float(np.mean([n["delta"] for n in nested]))
    audit.same("nested mean", mean, p2["nested"]["mean_filtered_delta"])
    audit.require("decision", (selected if mean > 0 else "R1") == p2["decision"]["selected"])

    dev = worker.r45.dev_pairs(ctx)
    dev_gold = worker.r45.dev_gold(ctx).assign(fold=1)
    saved = pd.read_csv(args.run / "development/predictions.csv", dtype=TYPES)
    dev_c6 = saved[KEYS].merge(worker.r45.archived_c6(ctx), on=KEYS, validate="one_to_one").p_positive.to_numpy()
    theirs, scores = read(args.run / "development/development.json")["scores"], {}
    joined = a43.joined_table(dev_gold, saved[KEYS].assign(fold=1), {
        n: a43.round6(.8 * saved[f"K1_{n}"].to_numpy() + .2 * dev_c6) for n in rows})
    for scope, block in scoped(joined, excluded):
        for name in rows:
            mine = pooled(block, name)
            for key, value in mine.items():
                audit.same(f"Development {scope} {name} {key}", value,
                           theirs[name]["full" if scope == "full" else "evaluation_like"][key])
            scores.setdefault(name, {})[scope] = mine
    row = p2["decision"]["selected"]
    frame = dev[KEYS].merge(saved[[*KEYS, row]].rename(columns={row: "p_positive"}), on=KEYS, validate="one_to_one")
    archive = write_submission(frame, dev, args.output / "submissions", f"exp046_{row}_trainonly_submission")
    back = submission.validate_archive(archive, dev)
    audit.require("Development ZIP coverage", len(back) == 849)
    write(args.output / "audit.json", {
        "status": "PASS" if not audit.mismatches else "FAIL", "mismatches": audit.mismatches,
        "largest_metric_difference": audit.largest, "source": run["source"], "selected": selected, "p2": result,
        "nested": {"folds": nested, "mean": mean}, "development": scores, "package": package_audit(args, audit),
        "development_zip": {"name": archive.name, "sha256": sha(archive)}, "seconds": time.time() - tick})
    done = read(args.output / "audit.json")
    if audit.mismatches:
        write(args.output / "audit.json", done | {"status": "FAIL", "mismatches": audit.mismatches})
    print(json.dumps({k: done[k] for k in ("largest_metric_difference", "selected", "nested", "package",
                                           "development_zip", "seconds")} | {"mismatches": audit.mismatches}, indent=1))
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
