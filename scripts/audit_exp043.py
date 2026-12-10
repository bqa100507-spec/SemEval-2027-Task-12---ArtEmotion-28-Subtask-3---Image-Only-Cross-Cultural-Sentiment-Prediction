#!/usr/bin/env python3
"""Independent CPU audit of the EXP-043 full Kaggle run (one SESSION="ALL" session).

Verifies the archives, every seal, the run identity, the environment, the pinned worker hashes and the 20 OOF jobs
(done, none failed, leakage receipts zero). Then recomputes, without reusing the run's metric JSON:
- CS-CVA-3 (round6 mean of the three seeds) and C6 from the sealed fold jobs' held-out predictions;
- K1 from the sealed EXP-042 P2 OOF;
- every row W0-W6 (own numpy composition) and its pooled and per-fold metrics in both scopes;
- every comparison against W0 (painting-paired bootstrap with the run's seed, 5% trim, fold wins, Log Loss);
- the decision rule (own implementation), K1r's gate from the K1/K1r OOF, the nested cross-fit, the C6 gate, the
  component standalone metrics and the centred residual correlations;
- the Development scores of every row from the sealed Development components (report only), byte-checked
  against the archived row ZIPs, and the best ZIP against the EXP-042 B2_K1 ZIP.

It also writes post-hoc comparisons that the run did not make (W2 - W1, W3 - W1, W0 - W1 and the best row among
rows that pass every check) with the same bootstrap rule. They are labelled post hoc and change nothing.
Any metric difference above 1e-9 is a mismatch.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(_path))

from audit_exp038 import Audit, contrasts, pooled, scoped  # noqa: E402
from st3 import data, submission  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3.competition_stack import compare  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402
from st3.exp038_io import restore_overlay, unpack_overlay, zip_member  # noqa: E402

FILES = {"exp043_results.zip": "a75ea2c1ddee2dc12f2a5e91d9973c50bc5357ea779a866ab5bec63733ab3d31",
         "exp043_best_submission.zip": "e7a48d8f9fa0189dbd1714771fe9f7114985bb5cfcb5c39cb125161b02736d6e",
         "exp043_progress.zip": "6a1d5ec18b9954cac071099c154215da361ef63df85bae82e8ac110d21d60233",
         "c6_scaling_gate.json": "e2ff3c192be50f2c5e6919d224d1303ab71f29788aea9a80ebbea0e963752240"}
EXPECTED = {"overlay_manifest_sha256": "3339976972d8ed9630dd68e1d95fada71edf94390bdd9dd610e8d8e8dc200cfb",
            "base_manifest_sha256": "026720f406c02236aeaf5bfdc806853816323b66267f81f0e3e2dbbfe1ce7e0e",
            "source": "afa48bc0d7e73e1526f5f2c1a4b2b30fe2fd2142", "python": "3.12.10", "gpu": "Tesla T4"}
OVERLAY_ZIP_SHA256 = "02f4e5249a9ed43e0778a5865f1f3307bbba8763e5d7ee1f1ba2395cb96530d7"
B2_K1 = "e7a48d8f9fa0189dbd1714771fe9f7114985bb5cfcb5c39cb125161b02736d6e"
RUN_SEALS = {"validate", "p2", "development"}
JOB_SEALS = {"captions", "benchmark"}
COMPONENTS = ("K", "CSCVA3", "C6")
LEAKAGE = ("held_out_in_training_list", "held_out_in_caption_targets", "held_out_in_sampler", "held_out_in_statistics")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def round6(values):
    return np.round(np.asarray(values, dtype=np.float64), 6)


# Archives, seals, identity and environment.

def verify_archive(path, root, audit, label):
    with ZipFile(path) as z:
        manifest = json.loads(z.read("export_manifest.json"))
        audit.require(f"{label} export coverage",
                      sorted(z.namelist()) == sorted([*manifest["files"], "export_manifest.json"]))
        for name, expected in manifest["files"].items():
            audit.require(f"{label} export member {name}", hashlib.sha256(z.read(name)).hexdigest() == expected)
    audit.require(f"{label} export identity", manifest["identity"] == EXPECTED["overlay_manifest_sha256"])
    return len(manifest["files"])


def verify_seals(root, audit, label):
    run = read(root / "run.json")
    job_base = {k: run[k] for k in ("overlay_manifest_sha256", "base_manifest_sha256", "source", "python", "gpu",
                                    "packages", "config_sha256")}
    seals = {}
    for path in sorted(root.rglob("seal.json")):
        meta, name = read(path), path.parent.relative_to(root).as_posix()
        identity = meta["identity"]
        if name in RUN_SEALS:
            expected = run | {"mode": "full"}
        else:
            spec = identity.get("job", {})
            expected = job_base | {"job": spec}
            audit.require(f"{label} seal {name} job name", spec.get("name") == path.parent.name)
        files_ok = all(digest(path.parent / n) == d for n, d in meta["files"].items())
        seals[name] = identity == expected and files_ok
        audit.require(f"{label} seal {name}", seals[name])
    return seals


def identity_and_environment(root, audit):
    run = read(root / "run.json")
    for key, value in EXPECTED.items():
        audit.require(f"identity {key}", run[key] == value)
    audit.require("transformers 4.57.6", run["packages"]["transformers"] == "4.57.6")
    config = read(ROOT / "configs/exp043.json")
    audit.require("run config is the committed config", read(root / "configs_used.json")["exp043"] == config)
    validate = read(root / "validate/validate.json")
    statuses = {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v}
    audit.require("every Validate check PASS", all(v == "PASS" for v in statuses.values()))
    pins = validate["worker_pins"]["result"]["files_sha256"]
    expected_pins = config["worker_pins"]["files_sha256"] | config["worker_pins"].get("runtime_only_sha256", {})
    audit.require("worker pins equal the committed pins", pins == expected_pins)
    for rel, value in expected_pins.items():
        audit.require(f"worker pin {rel} equals this checkout", sha(ROOT / rel) == value)
    audit.require("two T4s", validate["gpu_list"] == [0, 1])
    return {"run": run, "validate": statuses, "worker_pins": len(pins), "config": config}


def oof_jobs(progress, config, gold, audit):
    status = read(progress / "oof_status.json")
    seeds = config["oof"]["cscva_seeds"]
    folds = sorted(int(f) for f in gold.fold.unique())
    names = [f"C6_fold{f}" for f in folds] + [f"CSCVA_fold{f}_seed{s}" for f in folds for s in seeds]
    audit.require("20 OOF jobs done", sorted(status["done"]) == sorted(names) and len(names) == 20)
    audit.require("no OOF job failed or remaining", not status["failed"] and not status["remaining"]
                  and not status["failed_components"] and not status["skipped"])
    jobs = {}
    for name in names:
        folder = progress / "oof" / name
        train, job = read(folder / "train.json"), read(folder / "job.json")
        leak = train["leakage"]
        fold = int(train["fold"])
        held = set(gold.loc[gold.fold.eq(fold), "painting"])
        clean = all(leak[k] == 0 for k in LEAKAGE)
        audit.require(f"{name} leakage zero", clean)
        audit.require(f"{name} fold sizes", leak["held_out_paintings"] == len(held)
                      and leak["training_paintings"] == gold.painting.nunique() - len(held))
        prediction = pd.read_csv(folder / "heldout.csv", dtype={"painting": str, "language": str})
        audit.require(f"{name} held-out keys", set(prediction.painting) == held
                      and len(prediction) == int(gold.fold.eq(fold).sum()))
        jobs[name] = {"fold": fold, "seconds": job["seconds"], "gpu": job["gpu"], "leakage": leak,
                      "fold_targets": train.get("fold_targets")}
    return {"done": len(names), "jobs": jobs,
            "C6_seconds": [jobs[f"C6_fold{f}"]["seconds"] for f in folds],
            "CSCVA_seconds_range": [min(v["seconds"] for k, v in jobs.items() if k.startswith("CSCVA")),
                                    max(v["seconds"] for k, v in jobs.items() if k.startswith("CSCVA"))]}


# Components and rows.

def components(progress, results, overlay, gold, config, audit):
    keys = gold[data.KEYS + ["fold"]].sort_values(data.KEYS, ignore_index=True)
    seeds = config["oof"]["cscva_seeds"]
    parts = {"CSCVA3": [], "C6": []}
    for fold in sorted(int(f) for f in gold.fold.unique()):
        block = keys.loc[keys.fold.eq(fold), data.KEYS]
        heldout = lambda name: block.merge(pd.read_csv(progress / "oof" / name / "heldout.csv",  # noqa: E731
                                                       dtype={"painting": str, "language": str}),
                                           on=data.KEYS, validate="one_to_one").p_positive.to_numpy()
        mean = sum(heldout(f"CSCVA_fold{fold}_seed{s}") for s in seeds) / len(seeds)
        parts["CSCVA3"].append(block.assign(p_positive=round6(mean)))
        parts["C6"].append(block.assign(p_positive=round6(heldout(f"C6_fold{fold}"))))
    frames = {}
    for name, pieces in parts.items():
        mine = pd.concat(pieces).sort_values(data.KEYS, ignore_index=True)
        archived = keys[data.KEYS].merge(pd.read_csv(results / f"p2/{name}_oof.csv"), on=data.KEYS,
                                         validate="one_to_one")
        difference = float(np.abs(mine.p_positive.to_numpy() - archived.p_positive.to_numpy()).max())
        audit.same(f"{name} OOF rebuilt from the fold jobs", difference, 0.)
        frames[name] = mine.p_positive.to_numpy()
    sealed = keys[data.KEYS].merge(pd.read_csv(overlay / "exp042/p2_oof.csv")[[*data.KEYS, "K1"]], on=data.KEYS,
                                   validate="one_to_one")
    run_k = keys[data.KEYS].merge(pd.read_csv(results / "p2/k1_k1r.csv"), on=data.KEYS, validate="one_to_one")
    audit.same("K1 equals the sealed EXP-042 K1", float(np.abs(sealed.K1 - run_k.K1).max()), 0.)
    frames["K"] = sealed.K1.to_numpy()
    frames["K1r"] = run_k.K1r.to_numpy()
    return keys, frames


def compose_rows(frames, config):
    blends = config["blends"]
    out = {}
    for name, spec in config["rows"].items():
        if spec.get("nested"):
            b1 = round6((1 - blends["B1_cscva_weight"]) * frames["K"] + blends["B1_cscva_weight"] * frames["CSCVA3"])
            out[name] = round6((1 - blends["B2_c6_weight"]) * b1 + blends["B2_c6_weight"] * frames["C6"])
        else:
            out[name] = round6(sum(float(spec[c]) * frames[c] for c in COMPONENTS if float(spec[c]) > 0))
    return out


def joined_table(gold, keys, columns):
    table = keys.copy()
    for name, values in columns.items():
        table[name] = values
    joined = gold[data.KEYS + ["fold", "k", "n"]].merge(table.drop(columns="fold"), on=data.KEYS,
                                                        validate="one_to_one")
    joined["p"] = joined.k / joined.n
    return joined


def comparison(joined, a, b, rule, excluded):
    out = {}
    for scope, block in scoped(joined, excluded):
        table = contrasts(block, [a, b])
        stats = compare(table[a] - table[b], rule)
        pa, pb = pooled(block, a), pooled(block, b)
        folds = {int(f): pooled(part, a)["cultural_contrast"] - pooled(part, b)["cultural_contrast"]
                 for f, part in block.groupby("fold")}
        out[scope] = {"delta": pa["cultural_contrast"] - pb["cultural_contrast"],
                      "log_loss_delta": pa["log_loss"] - pb["log_loss"], "fold_deltas": folds,
                      "fold_wins": sum(v > 0 for v in folds.values()), "bootstrap_95": stats["bootstrap_95"],
                      "trimmed_delta": stats["trimmed_contrast_delta"], "paintings": len(table)}
    return out


def checks_of(record, rule):
    f, u = record["filtered"], record["full"]
    return {"filtered_gain_positive": f["delta"] > 0, "filtered_fold_wins": f["fold_wins"] >= rule["minimum_fold_wins"],
            "full_no_regression": u["delta"] >= 0,
            "log_loss_full": u["log_loss_delta"] <= rule["maximum_log_loss_delta"],
            "log_loss_filtered": f["log_loss_delta"] <= rule["maximum_log_loss_delta"]}


def rule_decision(filtered, checks, weights, reference, tolerance):
    """Own implementation of the pre-registered rule: the argmax row, tie group, then the checks."""
    order = list(weights)
    count = lambda n: sum(weights[n][c] > 0 for c in COMPONENTS)  # noqa: E731
    dist = lambda n: round(sum(abs(weights[n][c] - weights[reference][c]) for c in COMPONENTS), 12)  # noqa: E731
    top = max(filtered.values())
    group = [n for n in order if top - filtered[n] <= tolerance]
    pick = min(group, key=lambda n: (count(n), dist(n), -filtered[n], order.index(n)))
    if pick == reference or filtered[pick] - filtered[reference] <= tolerance or not all(checks[pick].values()):
        return reference, pick
    return pick, pick


def p2_audit(results, gold, keys, frames, config, audit):
    excluded, rule = config["test_like_excluded"], config["decision"]
    weights = {n: {c: float(s[c]) for c in COMPONENTS} for n, s in config["rows"].items()}
    rows = compose_rows(frames, config)
    archived_rows = keys[data.KEYS].merge(pd.read_csv(results / "p2/rows.csv"), on=data.KEYS, validate="one_to_one")
    for name, values in rows.items():
        audit.same(f"row {name} composition", float(np.abs(values - archived_rows[name].to_numpy()).max()), 0.)
    joined = joined_table(gold, keys, rows | {c: frames[c] for c in COMPONENTS})
    report = read(results / "p2/report.json")["rows"]
    p2 = read(results / "p2/p2.json")
    systems = {}
    for scope, block in scoped(joined, excluded):
        for name in rows:
            mine = pooled(block, name)
            theirs = report[scope]["systems"][name]
            for key in mine:
                audit.same(f"P2 {scope} {name} {key}", mine[key], theirs["pooled"][key])
            for fold, part in block.groupby("fold"):
                for key, value in pooled(part, name).items():
                    audit.same(f"P2 {scope} {name} fold {fold} {key}", value, theirs["folds"][str(int(fold))][key])
            systems.setdefault(name, {})[scope] = mine | {
                "folds": {int(f): pooled(part, name)["cultural_contrast"] for f, part in block.groupby("fold")}}
    records, checks = {}, {}
    for name in rows:
        if name == "W0":
            continue
        record = comparison(joined, name, "W0", rule, excluded)
        for scope in ("filtered", "full"):
            theirs = report[scope]["comparisons"][f"{name}_minus_W0"]
            mine = record[scope]
            audit.same(f"{name}-W0 {scope} delta", mine["delta"], theirs["pooled_contrast_delta"])
            audit.same(f"{name}-W0 {scope} LL delta", mine["log_loss_delta"], theirs["log_loss_delta"])
            audit.same(f"{name}-W0 {scope} trim", mine["trimmed_delta"], theirs["trimmed_contrast_delta"])
            for i in range(2):
                audit.same(f"{name}-W0 {scope} bootstrap {i}", mine["bootstrap_95"][i], theirs["bootstrap_95"][i])
            for fold, value in mine["fold_deltas"].items():
                audit.same(f"{name}-W0 {scope} fold {fold}", value, theirs["fold_deltas"][str(fold)])
            audit.require(f"{name}-W0 {scope} fold wins", mine["fold_wins"] == theirs["fold_wins"])
        records[name] = record
        checks[name] = checks_of(record, rule)
        audit.require(f"{name} checks", checks[name] == p2["decision"]["checks"][name]["checks"])
    filtered = {n: systems[n]["filtered"]["cultural_contrast"] for n in rows}
    selected, argmax = rule_decision(filtered, checks, weights, "W0", rule["tie_tolerance"])
    audit.require("decision W0 / NO_CHANGE", selected == "W0" == p2["decision"]["selected"]
                  and read(results / "decision.json")["decision"] == "NO_CHANGE")
    audit.require("the rule's tested row is W2 and it fails only Log Loss",
                  argmax == "W2" and [k for k, v in checks["W2"].items() if not v] == ["log_loss_full", "log_loss_filtered"])
    passing = {n: filtered[n] for n in checks if all(checks[n].values())}
    best_passing = max(passing, key=passing.get) if passing else None
    return {"rows": rows, "joined": joined, "systems": systems, "against_W0": records, "checks": checks,
            "selected": selected, "rule_tested_row": argmax, "passing_rows": passing,
            "post_hoc_best_passing_row": best_passing}


def nested(joined, config, weights, archived, audit):
    excluded, rule = config["test_like_excluded"], config["decision"]
    folds = sorted(int(f) for f in joined.fold.unique())
    rows = list(weights)
    out = []
    for held in folds:
        inner = joined.loc[joined.fold.isin([f for f in folds if f != held])]
        filtered_block = inner.loc[~inner.language.isin(excluded)]
        filtered = {n: pooled(filtered_block, n)["cultural_contrast"] for n in rows}
        checks = {}
        for name in rows:
            if name == "W0":
                continue
            record = {}
            for scope, block in scoped(inner, excluded):
                pa, pb = pooled(block, name), pooled(block, "W0")
                fd = {int(f): pooled(p, name)["cultural_contrast"] - pooled(p, "W0")["cultural_contrast"]
                      for f, p in block.groupby("fold")}
                record[scope] = {"delta": pa["cultural_contrast"] - pb["cultural_contrast"],
                                 "log_loss_delta": pa["log_loss"] - pb["log_loss"],
                                 "fold_wins": sum(v > 0 for v in fd.values())}
            checks[name] = checks_of(record, rule)
        choice, _ = rule_decision(filtered, checks, weights, "W0", rule["tie_tolerance"])
        block = joined.loc[joined.fold.eq(held) & ~joined.language.isin(excluded)]
        delta = pooled(block, choice)["cultural_contrast"] - pooled(block, "W0")["cultural_contrast"]
        theirs = archived["folds"][folds.index(held)]
        audit.require(f"nested fold {held} choice", choice == theirs["selected_on_other_folds"])
        audit.same(f"nested fold {held} delta", delta, theirs["held_out_filtered_delta"])
        out.append({"held_out_fold": held, "selected": choice, "delta": delta})
    mean = float(np.mean([o["delta"] for o in out]))
    audit.same("nested mean", mean, archived["mean_filtered_delta"])
    return {"folds": out, "mean_filtered_delta": mean}


def gate_audit(joined, keys, gold, frames, config, archived, audit):
    excluded, rule = config["test_like_excluded"], config["c6_gate"]
    w0 = config["rows"]["W0"]
    twin = {"K": float(w0["K"]) + float(w0["C6"]), "CSCVA3": float(w0["CSCVA3"]), "C6": 0.}
    no_c6 = round6(sum(twin[c] * frames[c] for c in COMPONENTS if twin[c] > 0))
    table = joined_table(gold, keys, {"W0": joined_rows(joined, keys, "W0"), "no_c6": no_c6})
    block = table.loc[~table.language.isin(excluded)]
    cost = pooled(block, "W0")["cultural_contrast"] - pooled(block, "no_c6")["cultural_contrast"]
    folds = {int(f): pooled(p, "W0")["cultural_contrast"] - pooled(p, "no_c6")["cultural_contrast"]
             for f, p in block.groupby("fold")}
    wins = sum(v > 0 for v in folds.values())
    go = float(w0["C6"]) >= rule["minimum_weight"] and cost >= rule["minimum_cost"] and wins >= rule["minimum_fold_wins"]
    audit.same("C6 gate cost", cost, archived["filtered_cost_of_removing_c6"])
    for fold, value in folds.items():
        audit.same(f"C6 gate fold {fold}", value, archived["fold_costs"][str(fold)])
    audit.require("C6 gate wins and decision", wins == archived["fold_wins"]
                  and ("GO" if go else "NO_GO") == archived["decision"] == "NO_GO")
    return {"filtered_cost_of_removing_c6_from_W0": cost, "fold_costs": folds, "fold_wins": wins,
            "decision": "GO" if go else "NO_GO", "twin_weights": twin}


def joined_rows(joined, keys, name):
    return keys[data.KEYS].merge(joined[[*data.KEYS, name]], on=data.KEYS, validate="one_to_one")[name].to_numpy()


def k1r_audit(gold, keys, frames, config, archived, audit):
    rule = config["decision"]
    joined = joined_table(gold, keys, {"K1": frames["K"], "K1r": frames["K1r"]})
    record = comparison(joined, "K1r", "K1", rule, config["test_like_excluded"])
    numbers = archived["numbers"]
    audit.same("K1r filtered delta", record["filtered"]["delta"], numbers["filtered_contrast_delta"])
    audit.same("K1r full delta", record["full"]["delta"], numbers["full_contrast_delta"])
    audit.same("K1r full LL delta", record["full"]["log_loss_delta"], numbers["full_log_loss_delta"])
    audit.same("K1r filtered LL delta", record["filtered"]["log_loss_delta"], numbers["filtered_log_loss_delta"])
    for i in range(2):
        audit.same(f"K1r bootstrap {i}", record["filtered"]["bootstrap_95"][i], numbers["filtered_bootstrap_95"][i])
    audit.same("K1r trim", record["filtered"]["trimmed_delta"], numbers["filtered_trimmed_delta"])
    for fold, value in record["filtered"]["fold_deltas"].items():
        audit.same(f"K1r fold {fold}", value, numbers["filtered_fold_deltas"][str(fold)])
    checks = checks_of(record, rule)
    audit.require("K1r checks and failure", checks == archived["checks"] and not all(checks.values())
                  and archived["passed"] is False)
    return record | {"checks": checks, "passed": all(checks.values())}


def standalone_audit(joined, config, archived, audit):
    out = {}
    for scope, block in scoped(joined, config["test_like_excluded"]):
        for name in COMPONENTS:
            mine = pooled(block, name)
            for key in mine:
                audit.same(f"standalone {scope} {name} {key}", mine[key], archived[scope][name][key])
            out.setdefault(scope, {})[name] = mine
    return out


def correlations_audit(joined, config, archived, audit):
    from st3.exp037_diagnostics import pair_diversity
    from st3.metrics import painting_scores

    out = {}
    for scope, block in scoped(joined, config["test_like_excluded"]):
        scored = painting_scores(block, prediction="K")
        eligible = set(scored.loc[scored.status.eq("scored"), "painting"])
        for name in ("CSCVA3", "C6"):
            value = pair_diversity(block, ["K", name], eligible)[0]["centered_residual_r"]
            audit.same(f"residual r {scope} {name}", value, archived[scope][name])
            out.setdefault(scope, {})[name] = value
    return out


def development_audit(results, overlay, base, config, closure, audit):
    dev = data.read_dev_input(base)
    gold = pd.read_csv(base / "scoring/dev_gold.csv")
    scores = read(results / "development/scores.json")
    k1 = pd.read_csv(overlay / "exp042/development_predictions.csv")
    k = science.canonical(dev[data.KEYS].merge(k1[[*data.KEYS, "K1"]], on=data.KEYS, validate="one_to_one")
                          .rename(columns={"K1": "p_positive"}), dev)
    cs = submission.validate_archive(overlay / "exp038/CSCVA_3_submission.zip", dev)
    c6 = submission.read_predictions(overlay / "reference/exp037_c6_standalone/predictions.csv", dev)
    parts = {"K": k, "CSCVA3": science.canonical(cs, dev), "C6": science.canonical(c6, dev)}
    values = {c: dev[data.KEYS].merge(f, on=data.KEYS, validate="one_to_one").p_positive.to_numpy()
              for c, f in parts.items()}
    rows = compose_rows(values, config)
    frames, identical = {}, {}
    for name, column in rows.items():
        frames[name] = dev[data.KEYS].assign(p_positive=column)
        archived = submission.validate_archive(results / scores["archives"][name]["zip"], dev)
        merged = dev[data.KEYS].merge(archived, on=data.KEYS, validate="one_to_one")
        audit.same(f"Dev row {name} predictions", float(np.abs(merged.p_positive.to_numpy() - column).max()), 0.)
        audit.require(f"Dev archive hash {name}", sha(results / scores["archives"][name]["zip"])
                      == scores["archives"][name]["sha256"])
        identical[name] = float(np.abs(merged.p_positive.to_numpy() - column).max()) == 0.
    recomputed = science.development_scores(gold, frames, config["test_like_excluded"])
    for name, value in recomputed.items():
        for scope in ("full", "evaluation_like"):
            for key in ("cultural_contrast", "log_loss"):
                audit.same(f"Dev {name} {scope} {key}", value[scope][key], scores["scores"][name][scope][key])
    best = closure / "exp043_best_submission.zip"
    audit.require("best ZIP is byte-identical to the EXP-042 B2_K1 ZIP",
                  digest(best) == B2_K1 == sha(overlay / "exp042/best_submission.zip")
                  == sha(results / "exp043_best_submission.zip"))
    audit.require("W0 Development member equals the B2_K1 member",
                  zip_member(results / scores["archives"]["W0"]["zip"]) == zip_member(best))
    return {"scores": recomputed, "rows_identical_to_archives": identical,
            "development_selection": scores["development_selection"]}


def post_hoc(joined, config):
    """Comparisons the run did not make, with the run's bootstrap rule. Report only."""
    rule, excluded = config["decision"], config["test_like_excluded"]
    pairs = [("W2", "W0"), ("W5", "W0"), ("W2", "W1"), ("W3", "W1"), ("W0", "W1"), ("W4", "W1"), ("W5", "W1")]
    return {f"{a}_minus_{b}": comparison(joined, a, b, rule, excluded) for a, b in pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closure", type=Path, required=True)
    parser.add_argument("--overlay-zip", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="Extracted EXP-037 base dataset root")
    args = parser.parse_args()
    closure, audit = args.closure, Audit()
    for name, expected in FILES.items():
        audit.require(f"{name} hash", digest(closure / name) == expected)
    audit.require("overlay ZIP hash", digest(args.overlay_zip) == OVERLAY_ZIP_SHA256)
    roots = {}
    for label in ("results", "progress"):
        roots[label] = closure / label
        shutil.rmtree(roots[label], ignore_errors=True)
        with ZipFile(closure / f"exp043_{label}.zip") as z:
            z.extractall(roots[label])
    results, progress = roots["results"], roots["progress"]
    exports = {label: verify_archive(closure / f"exp043_{label}.zip", roots[label], audit, label) for label in roots}
    seals = {label: verify_seals(roots[label], audit, label) for label in roots}
    jobs20 = {f"oof/{n}" for n in ([f"C6_fold{f}" for f in range(1, 6)]
                                   + [f"CSCVA_fold{f}_seed{s}" for f in range(1, 6) for s in (203036, 203836, 203936)])}
    audit.require("results seal coverage", set(seals["results"]) == RUN_SEALS | JOB_SEALS | jobs20)
    audit.require("progress seals cover the 20 jobs", sum(k.startswith("oof/") for k in seals["progress"]) == 20)
    audit.require("results and progress share the run", read(results / "run.json") == read(progress / "run.json"))
    for name in ("p2/p2.json", "p2/rows.csv", "p2/C6_oof.csv", "p2/CSCVA3_oof.csv", "p2/k1_k1r.csv"):
        audit.require(f"progress {name} equals results", sha(results / name) == sha(progress / name))
    audit.require("c6_scaling_gate.json equals the archived gate",
                  digest(closure / "c6_scaling_gate.json") == sha(results / "c6_scaling_gate.json")
                  == sha(results / "p2/c6_scaling_gate.json"))
    env = identity_and_environment(results, audit)
    config = env.pop("config")
    manifest = EXPECTED["overlay_manifest_sha256"]
    mounted = unpack_overlay(args.overlay_zip, closure / "tmp_m", manifest, digest(args.overlay_zip),
                             manifest_name="exp043_manifest.json", prefix="exp043_inputs/")
    overlay = restore_overlay(mounted, manifest, EXPECTED["base_manifest_sha256"], closure / "tmp_o",
                              manifest_name="exp043_manifest.json")
    gold = pd.read_csv(overlay / "p2/pairs.csv", dtype={"painting": str, "language": str}).sort_values(
        data.KEYS, ignore_index=True)
    jobs = oof_jobs(progress, config, gold, audit)
    keys, frames = components(progress, results, overlay, gold, config, audit)
    p2 = p2_audit(results, gold, keys, frames, config, audit)
    archived = read(results / "p2/p2.json")
    weights = {n: {c: float(s[c]) for c in COMPONENTS} for n, s in config["rows"].items()}
    nested_result = nested(p2["joined"], config, weights, archived["nested_crossfit"], audit)
    gate = gate_audit(p2["joined"], keys, gold, frames, config, archived["c6_gate"], audit)
    k1r = k1r_audit(gold, keys, frames, config, read(results / "decision.json")["k1r"], audit)
    audit.require("K1r inner choices", archived["k1r"]["choices"] == {"1": .5, "2": .5, "3": 1., "4": .5, "5": .5}
                  and archived["k1r"]["deployment_factor"] == .5)
    alone = standalone_audit(p2["joined"], config, archived["standalone"], audit)
    correlations = correlations_audit(p2["joined"], config, archived["centered_residual_r_vs_K"], audit)
    selection = read(results / "selection.json")
    audit.require("Development unused for selection", selection["development_used_for_selection"] is False
                  and archived["selection_uses_development"] is False)
    development = development_audit(results, overlay, args.base, config, closure, audit)
    extra = post_hoc(p2["joined"], config)
    status = read(results / "status.json")
    budget = read(results / "budget_plan.json")
    result = {
        "files": {n: {"bytes": (closure / n).stat().st_size, "sha256": digest(closure / n)}
                  for n in sorted(p.name for p in closure.iterdir() if p.is_file() and p.name != "audit.json")},
        "smoke_note": "exp043_smoke.json was not delivered; the smoke receipt is the one printed in the smoke "
                      "notebook log (notebookdafcca630d (20).log)",
        "exports": exports, "seals": seals, "environment": env | {"run": env["run"]},
        "oof": jobs, "p2": {"systems": p2["systems"], "against_W0": p2["against_W0"], "checks": p2["checks"],
                            "selected": p2["selected"], "rule_tested_row": p2["rule_tested_row"],
                            "passing_rows": p2["passing_rows"],
                            "post_hoc_best_passing_row": p2["post_hoc_best_passing_row"]},
        "nested_crossfit": nested_result, "c6_gate": gate, "k1r": k1r | {"choices": archived["k1r"]["choices"]},
        "standalone": alone, "centered_residual_r_vs_K": correlations, "development": development,
        "post_hoc_comparisons": extra,
        "budget": {"elapsed_seconds_status_json": status["elapsed_seconds"], "state_in_results": status["state"],
                   "full_run_plan": {k: budget[k] for k in budget if "seconds" in k or k == "plans"} if isinstance(
                       budget, dict) else budget},
        "decision": read(results / "decision.json")["decision"],
        "mismatches": audit.mismatches, "largest_metric_difference": audit.largest}
    for name in ("tmp_m", "tmp_o"):
        shutil.rmtree(closure / name, ignore_errors=True)
    (closure / "audit.json").write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"mismatches": audit.mismatches[:20], "count": len(audit.mismatches), "largest": audit.largest,
                      "decision": result["decision"]}, indent=1, default=float))
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    tick = time.time()
    code = main()
    print(f"audit seconds {time.time() - tick:.0f}")
    sys.exit(code)
