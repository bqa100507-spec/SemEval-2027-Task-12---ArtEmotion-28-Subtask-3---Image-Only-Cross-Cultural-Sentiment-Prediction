#!/usr/bin/env python3
"""Independent CPU audit of the EXP-042 full Kaggle run.

Recomputes, without reusing the run's metric JSON:
- pooled and per-fold P2 metrics of every reported system in both scopes;
- the K1/K2 decisions against on-platform C2 (bootstrap seed 204201, 20,000 draws, 5% trim), the tie rule and M0;
- the uncorrected mixes from components.csv (round6(0.5 FR + 0.5 arms));
- the per-language deltas (own implementation);
- the Development scores, the paired intervals against the incumbent, and every B1/B2 composition, byte-checked
  against the archived ZIPs;
- the Evaluation-day embedding differences from the archived live features;
- the January path: deploy_exp042.py --selected-only on the sealed Development features must rebuild the best ZIP
  byte for byte, and on the Evaluation-day features it must reproduce the run's Contrast effect.

It also verifies the export manifest, every seal, the run identity, the environment, the two T4s, the reused V2
cache, the R0/C2/V2 replay receipts and optimizer convergence.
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
from st3 import exp042 as plan  # noqa: E402
from st3.competition_stack import compare  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402
from st3.exp037_diagnostics import paired_bootstrap  # noqa: E402
from st3.exp038_io import Clock, restore_overlay, unpack_overlay, write_submission, zip_member  # noqa: E402

FILES = {"exp042_results.zip": "97e1a09398a6809969ba621217684a796e7d82b9599a9df065363dae87683168",
         "exp042_best_submission.zip": "e7a48d8f9fa0189dbd1714771fe9f7114985bb5cfcb5c39cb125161b02736d6e",
         "exp042_progress.zip": "75a08aa5407891a9abd3bae0943feab3426fedbbf3ef0cf84d7af52d6238befc"}
EXPECTED = {"overlay_manifest_sha256": "497156fca6aba13e432e01b3b1379434c4a617cec235f6b53b108c3e71d9d378",
            "base_manifest_sha256": "026720f406c02236aeaf5bfdc806853816323b66267f81f0e3e2dbbfe1ce7e0e",
            "source": "fe2bacc9bfaf710239edc43d200b19491ffef10a", "python": "3.12.10", "gpu": "Tesla T4"}
REUSED = {"exp041/features/V2/features.npz": "5dddf2dfb071c7ddea640e29125756b7680753402a0a14a132791b1e2de5185a",
          "exp041/features/V2/seal.json": "670b1f0ae52f4e8963a26f54501bf63c34bcd3d497948e9858d50e52ab755b69"}
SEALED = {"validate", "benchmark", "live", "p2", "development"}
GATED = ("K1", "K2")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_archive(results_zip, root, audit):
    with ZipFile(results_zip) as z:
        manifest = json.loads(z.read("export_manifest.json"))
        audit.require("export coverage", sorted(z.namelist()) == sorted([*manifest["files"], "export_manifest.json"]))
    for name, expected in manifest["files"].items():
        audit.require(f"export member {name}", sha(root / name) == expected)
    audit.require("export identity", manifest["identity"] == EXPECTED["overlay_manifest_sha256"])
    run = read(root / "run.json")
    identity = run | {"mode": "full"}
    seals = {}
    for path in sorted(root.rglob("seal.json")):
        meta = read(path)
        name = path.parent.relative_to(root).as_posix()
        seals[name] = meta["identity"] == identity and all(sha(path.parent / n) == d for n, d in meta["files"].items())
        audit.require(f"seal {name}", seals[name])
    audit.require("seal coverage", set(seals) == SEALED)
    for key, value in EXPECTED.items():
        audit.require(f"identity {key}", run[key] == value)
    audit.require("transformers 4.57.6", run["packages"]["transformers"] == "4.57.6")
    return {"export_files": len(manifest["files"]), "seals": seals, "run": run}


def environment(root, smoke, audit):
    validate = read(root / "validate/validate.json")
    probe = validate["V2_environment"]["result"]
    bench = read(root / "benchmark/benchmark.json")["V2"]
    key = validate["V2_key_audit"]["result"]
    audit.require("V2 environment", probe["python"] == "3.12.10" and probe["packages"]["transformers"] == "4.57.6"
                  and probe["packages"]["torch"] == "2.7.1+cu126")
    audit.require("V2 key audit live", key["status"] == "PASS" and key["live"]
                  and key["revision"] == "2c4565515e0f265c6511776e7193b22c0968ddc7")
    audit.require("two T4s", validate["gpu_list"] == [0, 1] and bench["gpu"] == ["Tesla T4", "Tesla T4"]
                  and bench["visible_gpus"] == [0, 1])
    audit.require("V2 split", bench["devices"]["inputs"] == ["cuda:0"] and bench["devices"]["hidden"] == ["cuda:1"])
    audit.require("V2 deterministic", bench["bitwise_deterministic"])
    audit.require("every Validate check PASS", all(v["status"] == "PASS" for v in validate.values()
                                                   if isinstance(v, dict) and "status" in v))
    return {"python": probe["python"], "packages": probe["packages"], "key_audit": key,
            "devices": bench["devices"], "images_per_second": bench["items_per_second"],
            "load_seconds": bench["load_seconds"],
            "peak_allocated_bytes": {g: m["allocated_bytes"] for g, m in bench["peak_memory"].items()},
            "smoke_environment_matches": smoke is not None and smoke["environment"] == probe}


def reused(overlay, root, audit):
    out = {}
    for name, expected in REUSED.items():
        out[name] = sha(overlay / name)
        audit.require(f"reused {name}", out[name] == expected)
    receipt = read(root / "validate/validate.json")["reused_v2"]["result"]
    audit.require("reused V2 receipt", receipt["rows"] == 1656 and receipt["width"] == 4096
                  and receipt["seal_sha256"] == REUSED["exp041/features/V2/seal.json"]
                  and receipt["features_sha256"] == REUSED["exp041/features/V2/features.npz"])
    return out | {"rows": receipt["rows"], "width": receipt["width"]}


def replays(root, audit):
    validate = read(root / "validate/validate.json")
    metrics, scores = read(root / "p2/metrics.json"), read(root / "development/scores.json")
    r0 = validate["r0_replay"]["result"]
    r0_checks = r0["p2"]["checks"] + r0["development"]["checks"]
    audit.require("R0 within threshold", all(c["max_abs_difference"] <= c["threshold"] for c in r0_checks))
    c2 = validate["c2_replay"]["result"]["checks"] + metrics["c2_replay"] + scores["c2_replay"]
    audit.require("C2 replay exact", all(c["exact"] for c in c2))
    v2_validate = validate["v2_replay"]["result"]
    v2 = v2_validate["checks"] + metrics["v2_replay"] + scores["v2_replay"]
    audit.require("V2 replay exact", v2_validate["exact"] and v2_validate["exact_required"]
                  and all(c["exact"] and c["rows_differing"] == 0 for c in v2))
    rows = {c["check"]: c["rows"] for c in v2_validate["checks"]}
    audit.require("V2 replay rows", rows == {"V2 replay P2 V2": 13600, "V2 replay Development V2": 849})
    return {"r0": {"checks": len(r0_checks), "exact": all(c["exact"] for c in r0_checks),
                   "max_ratio_to_threshold": max(c["max_abs_difference"] / c["threshold"] for c in r0_checks)},
            "c2": {"checks": len(c2), "exact": all(c["exact"] for c in c2)},
            "v2": {"checks": v2, "exact_required": v2_validate["exact_required"]}}


def convergence(root, audit):
    fits = []
    for fold, receipt in read(root / "p2/metrics.json")["fold_receipts"].items():
        fits += [(f"P2 fold {fold} outer {k}", v) for k, v in receipt["outer_fits"].items()]
        for inner in receipt["inner"]["inner_folds"]:
            fits += [(f"P2 fold {fold} inner {inner['inner_fold']} {k}", v) for k, v in inner["optimizers"].items()]
    development = read(root / "development/scores.json")["fit"]
    fits += [(f"Development {k}", v) for k, v in development["fits"].items()]
    for inner in development["crossfit"]["inner_folds"]:
        fits += [(f"Development inner {inner['inner_fold']} {k}", v) for k, v in inner["optimizers"].items()]
    failed = [name for name, fit in fits if not fit["converged"]]
    audit.require("every fit converged", not failed)
    return {"fits": len(fits), "not_converged": failed,
            "max_final_gradient": max(f["max_abs_gradient"] for _, f in fits)}


def gate_record(joined, name, rule, excluded):
    record = {}
    for scope, block in scoped(joined, excluded):
        table = contrasts(block, [name, "C2"])
        stats = compare(table[name] - table["C2"], rule)
        folds = {int(f): pooled(part, name)["cultural_contrast"] - pooled(part, "C2")["cultural_contrast"]
                 for f, part in block.groupby("fold")}
        a, b = pooled(block, name), pooled(block, "C2")
        record[scope] = {"contrast": a["cultural_contrast"], "delta": a["cultural_contrast"] - b["cultural_contrast"],
                         "fold_deltas": folds, "fold_wins": sum(v > 0 for v in folds.values()),
                         "log_loss": a["log_loss"], "log_loss_delta": a["log_loss"] - b["log_loss"],
                         "bootstrap_95": stats["bootstrap_95"], "trimmed_delta": stats["trimmed_contrast_delta"],
                         "paintings": len(table)}
    return record


def p2_audit(root, joined, config, audit):
    archived, gates = read(root / "p2/metrics.json"), read(root / "p2/gates.json")
    rule, excluded = config["gate"], config["test_like_excluded"]
    out = {"systems": {}, "decisions": {}}
    for scope, block in scoped(joined, excluded):
        reported = archived["report"][scope]["systems"]
        for name in reported:
            mine, theirs = pooled(block, name), reported[name]["pooled"]
            folds = {int(f): pooled(part, name) for f, part in block.groupby("fold")}
            for fold, value in folds.items():
                for key in value:
                    audit.same(f"P2 {scope} {name} fold {fold} {key}", value[key], reported[name]["folds"][str(fold)][key])
            out["systems"].setdefault(name, {})[scope] = {
                "pooled": {k: audit.same(f"P2 {scope} {name} {k}", mine[k], theirs[k]) for k in mine}, "folds": folds}
    for name in GATED:
        record = gate_record(joined, name, rule, excluded)
        f, u = record["filtered"], record["full"]
        checks = {"filtered_gain_positive": f["delta"] > 0,
                  "filtered_fold_wins": f["fold_wins"] >= rule["minimum_fold_wins"],
                  "full_no_regression": u["delta"] >= 0,
                  "log_loss_full": u["log_loss_delta"] <= rule["maximum_log_loss_delta"],
                  "log_loss_filtered": f["log_loss_delta"] <= rule["maximum_log_loss_delta"],
                  "bootstrap_lower_bound_positive": f["bootstrap_95"][0] > rule["bootstrap_lower_bound_above"]}
        gate = gates["gates"][name]
        numbers, report_only = gate["numbers"], gate["report_only"]
        for key, mine in (("filtered_contrast", f["contrast"]), ("filtered_contrast_delta", f["delta"]),
                          ("full_contrast_delta", u["delta"]), ("full_log_loss_delta", u["log_loss_delta"]),
                          ("filtered_log_loss_delta", f["log_loss_delta"])):
            audit.same(f"gate {name} {key}", mine, numbers[key])
        for fold, value in f["fold_deltas"].items():
            audit.same(f"gate {name} fold {fold}", value, numbers["filtered_fold_deltas"][str(fold)])
        for i in range(2):
            audit.same(f"gate {name} filtered bootstrap {i}", f["bootstrap_95"][i], numbers["filtered_bootstrap_95"][i])
            audit.same(f"gate {name} full bootstrap {i}", u["bootstrap_95"][i], report_only["full_bootstrap_95"][i])
        for scope in ("filtered", "full"):
            audit.same(f"gate {name} {scope} trim", record[scope]["trimmed_delta"], report_only[f"{scope}_trimmed_delta"])
        audit.require(f"gate {name} fold wins", f["fold_wins"] == numbers["filtered_fold_wins"])
        audit.require(f"gate {name} checks", checks == gate["checks"])
        out["decisions"][name] = record | {"checks": checks, "accepted": all(checks.values())}
    m0 = gate_record(joined, "M0", rule, excluded)
    theirs = gates["M0"]
    for key, mine in (("filtered_contrast", m0["filtered"]["contrast"]),
                      ("filtered_contrast_delta", m0["filtered"]["delta"]),
                      ("full_contrast_delta", m0["full"]["delta"]),
                      ("filtered_log_loss_delta", m0["filtered"]["log_loss_delta"]),
                      ("filtered_bootstrap_95_low", m0["filtered"]["bootstrap_95"][0]),
                      ("filtered_bootstrap_95_high", m0["filtered"]["bootstrap_95"][1])):
        source = theirs["filtered_bootstrap_95"][key.endswith("high")] if "bootstrap" in key else theirs[key]
        audit.same(f"M0 {key}", mine, source)
    audit.require("M0 fold wins", m0["filtered"]["fold_wins"] == theirs["filtered_fold_wins"])
    audit.require("M0 not selectable", theirs["selectable"] is False and theirs["status"] == "DIAGNOSTIC_ONLY")
    out["M0"] = m0
    accepted = {n: out["decisions"][n]["filtered"]["contrast"] for n in GATED if out["decisions"][n]["accepted"]}
    best = max(accepted, key=accepted.get) if accepted else None
    within = best is not None and "K1" in accepted and accepted[best] - accepted["K1"] <= rule["tie_tolerance"]
    selected = "K1" if within else best
    out["selection"] = {"accepted": accepted, "best_by_contrast": best, "k1_within_tie_tolerance": within,
                        "selected": selected}
    audit.require("selection", selected == gates["p2_selected"] == gates["selected"] == "K1"
                  and gates["decision"] == "ACCEPTED")
    audit.require("gate reference is on-platform C2", archived["gate_reference"].startswith("on-platform C2"))
    return out


def mixes(root, gold, audit):
    """The uncorrected mixes rebuilt from components.csv, and the correction's P2 effect."""
    parts = pd.read_csv(root / "p2/components.csv")
    oof = pd.read_csv(root / "p2/oof.csv")
    merged = parts.merge(oof[data.KEYS + [f"{c}_mix" for c in plan.CANDIDATES]], on=data.KEYS, validate="one_to_one")
    out = {}
    for name, arms in plan.CANDIDATES.items():
        rebuilt = (.5 * merged.fixed + .5 * merged[list(arms)].mean(axis=1)).round(6)
        out[name] = {"vs_oof_mix": float((rebuilt - merged[f"{name}_mix"]).abs().max()),
                     "vs_components": float((rebuilt - merged[name]).abs().max())}
        audit.require(f"mix {name} rebuilt", out[name]["vs_oof_mix"] <= 1e-6 + 1e-12)
    return out


def language_deltas(joined, names, excluded, archived, audit):
    """Painting-centred deviation r and Log Loss (bits) per language, own implementation, minus C2."""
    centered = joined.copy()
    systems = ["C2", *names]
    for column in ("p", *systems):
        centered[column] = joined[column] - joined.groupby("painting")[column].transform("mean")
    rows = []
    for language, part in centered.groupby("language"):
        raw = joined.loc[part.index]
        values = {}
        for name in systems:
            q = raw[name].clip(.01, .99)
            r = np.corrcoef(part[name], part.p)[0, 1] if part[name].std() > 0 and part.p.std() > 0 else np.nan
            values[name] = (r, float((-(raw.p * np.log2(q) + (1 - raw.p) * np.log2(1 - q))).mean()))
        for name in names:
            rows.append({"language": language, "test_like": language not in excluded, "system": name,
                         "deviation_r_delta": values[name][0] - values["C2"][0],
                         "log_loss_delta": values[name][1] - values["C2"][1]})
    mine = pd.DataFrame(rows)
    both = mine.merge(archived, on=["language", "system"], suffixes=("", "_archived"), validate="one_to_one")
    audit.require("language delta coverage", len(both) == len(mine) == len(archived))
    for column in ("deviation_r_delta", "log_loss_delta"):
        difference = (both[column] - both[f"{column}_archived"]).abs().max()
        audit.same(f"language {column}", difference, 0.)
    table = {}
    for name in names:
        part = mine.loc[mine.system.eq(name) & mine.test_like]
        table[name] = {"test_like_languages": len(part),
                       "deviation_r_positive": int((part.deviation_r_delta > 0).sum()),
                       "log_loss_lower": int((part.log_loss_delta < 0).sum()),
                       "median_deviation_r_delta": float(part.deviation_r_delta.median()),
                       "per_language": {r.language: {"deviation_r_delta": r.deviation_r_delta,
                                                     "log_loss_delta": r.log_loss_delta}
                                        for r in mine.loc[mine.system.eq(name)].itertuples()}}
    return table


def development_audit(root, overlay, base, config, audit):
    dev = data.read_dev_input(base)
    gold = pd.read_csv(base / "scoring/dev_gold.csv")
    scores = read(root / "development/scores.json")
    frames = {name: submission.validate_archive(root / item["zip"], dev) for name, item in scores["archives"].items()}
    for name, item in scores["archives"].items():
        audit.require(f"Dev archive hash {name}", sha(root / item["zip"]) == item["sha256"])
    incumbent = submission.validate_archive(overlay / "exp038/incumbent_submission.zip", dev)
    recomputed = science.development_scores(gold, frames | {"incumbent": incumbent}, config["test_like_excluded"])
    for name, value in recomputed.items():
        for scope in ("full", "evaluation_like"):
            for key in ("cultural_contrast", "log_loss"):
                audit.same(f"Dev {name} {scope} {key}", value[scope][key], scores["scores"][name][scope][key])
    joined = gold.assign(p=gold.k / gold.n)
    intervals = {}
    for scope, block in (("full", joined), ("filtered", joined.loc[~joined.language.isin(config["test_like_excluded"])])):
        frame = block.copy()
        names = {"B2_K1_cscva3": frames["B2_K1_cscva3"], "B2_K2_cscva3": frames["B2_K2_cscva3"], "incumbent": incumbent}
        for name, prediction in names.items():
            frame[name] = frame[data.KEYS].merge(prediction, on=data.KEYS, validate="one_to_one").p_positive.to_numpy()
        table = contrasts(frame.assign(fold=0), list(names))
        for name in ("B2_K1_cscva3", "B2_K2_cscva3"):
            mine = paired_bootstrap(table[name], table["incumbent"], seed=config["diagnostic_seed"])
            theirs = scores["intervals"][scope][f"{name}_minus_incumbent"]
            audit.same(f"Dev interval {scope} {name} delta", mine["delta"], theirs["delta"])
            for i in range(2):
                audit.same(f"Dev interval {scope} {name} ci {i}", mine["ci95"][i], theirs["ci95"][i])
            audit.require(f"Dev interval {scope} {name} wins", (mine["n"], mine["wins"], mine["losses"])
                          == (theirs["n"], theirs["wins"], theirs["losses"]))
            intervals.setdefault(scope, {})[name] = {k: mine[k] for k in ("n", "delta", "ci95", "wins", "losses")}
    cscva3 = submission.validate_archive(overlay / "exp038/CSCVA_3_submission.zip", dev)
    c6 = submission.read_predictions(overlay / "reference/exp037_c6_standalone/predictions.csv", dev)
    composed = science.blends({n: frames[n] for n in ("C2", *GATED)}, {"cscva3": cscva3}, c6, dev, config)
    scratch = root.parent / "tmp_recompose"
    shutil.rmtree(scratch, ignore_errors=True)
    identical = {}
    for name, frame in sorted(composed.items()):
        archive = write_submission(science.canonical(frame, dev), dev, scratch, name)
        identical[name] = zip_member(archive) == zip_member(root / scores["archives"][name]["zip"])
        audit.require(f"recompose {name}", identical[name])
    shutil.rmtree(scratch, ignore_errors=True)
    audit.require("B2(C2) member equals the incumbent's",
                  zip_member(root / scores["archives"]["B2_C2_cscva3"]["zip"])
                  == zip_member(overlay / "exp038/incumbent_submission.zip"))
    selection = read(root / "selection.json")
    audit.require("Development unused for selection", scores["development_selection"].startswith("none")
                  and selection["development_used_for_selection"] is False)
    best = frames["B2_K1_cscva3"]
    return {"scores": recomputed, "intervals": intervals, "recomposed_identical": identical, "archives": len(frames),
            "paintings": {"full": int(gold.painting.nunique()),
                          "filtered": int(gold.loc[~gold.language.isin(config["test_like_excluded"])].painting.nunique())},
            "best_zip": {"rows": len(best), "columns": list(best.columns), "nan": int(best.p_positive.isna().sum()),
                         "min": float(best.p_positive.min()), "max": float(best.p_positive.max())}}


def live_audit(root, overlay, ctx, audit):
    import run_exp042 as worker

    """Evaluation-day embedding differences recomputed from the archived live features and the sealed V2 rows."""
    live = read(root / "live/live.json")
    with np.load(overlay / "exp041/features/V2/features.npz", allow_pickle=False) as cache:
        sealed = dict(zip(cache["keys"].tolist(), cache["values"]))
    with np.load(root / "live/evaluation_day_features.npz", allow_pickle=False) as saved:
        keys, values = saved["keys"].tolist(), saved["values"]
    reference = np.stack([sealed[k] for k in keys]).astype(np.float64)
    values = values.astype(np.float64)
    difference = np.abs(values - reference)
    dot = (values * reference).sum(axis=1)  # The run's definition: rows are unit norm.
    cosine = dot / np.linalg.norm(values, axis=1) / np.linalg.norm(reference, axis=1)
    mine = {"rows": len(keys), "max_abs_difference": float(difference.max()), "min_cosine": float(dot.min()),
            "rows_bitwise_equal": int((difference.max(axis=1) == 0).sum()),
            "min_normalized_cosine": float(cosine.min())}
    theirs = live["evaluation_day_batches"]
    for key in ("rows", "max_abs_difference", "min_cosine", "rows_bitwise_equal"):
        audit.same(f"live evaluation-day {key}", mine[key], theirs[key])
    pop = worker.r38.population(ctx)
    names = dict(zip(pop["paintings"].image_sha256, pop["paintings"].image))
    order = [names[k] for k in keys]
    audit.require("live evaluation-day order is by image name", order == sorted(order))
    original = live["original_batches"]
    audit.require("live gate passed", live["passed"] and original["passed"] and original["rows"] == 85
                  and original["rows_bitwise_equal"] == 85 and original["max_abs_difference"] == 0
                  and original["images_embedded"] == 320)
    return {"original_batches": original, "evaluation_day_batches": theirs | {"recomputed": mine},
            "keys": keys, "values": values}


def deployment(root, overlay, base, ctx, live, scores, closure, audit):
    """deploy_exp042.py --selected-only on real Development inputs with precomputed features."""
    import deploy_exp042
    import run_exp042 as worker

    work = closure / "deploy"
    shutil.rmtree(work, ignore_errors=True)
    deploy_exp042.prepare(argparse.Namespace(results=closure / "exp042_results.zip", output=work / "bundle",
                                             identity=EXPECTED["overlay_manifest_sha256"]))
    dev = data.read_dev_input(base)
    c6_zip = write_submission(submission.read_predictions(
        overlay / "reference/exp037_c6_standalone/predictions.csv", dev), dev, work / "components", "c6")
    features = worker.features_for(ctx)
    names = sorted(dev.painting.unique())
    pop = worker.r38.population(ctx)
    painting_of = dict(zip(pop["paintings"].image_sha256, pop["paintings"].painting))
    receipts = {}
    for label in ("sealed", "evaluation_day"):
        chosen = {n: f.loc[names].to_numpy() for n, f in features.items()}
        if label == "evaluation_day":
            row = {painting_of[k]: i for i, k in enumerate(live["keys"])}
            chosen["V2"] = live["values"][[row[p] for p in names]]
        saved = work / f"features_{label}.npz"
        np.savez(saved, paintings=np.asarray(names, dtype=str), **chosen)
        args = argparse.Namespace(bundle=work / "bundle", input=base / data.DEV_INPUT, images=base,
                                  output=work / f"out_{label}", cscva=[overlay / "exp038/CSCVA_3_submission.zip"],
                                  c6=c6_zip, features=saved, selected_only=True, interpreters=None)
        tick = time.time()
        deploy_exp042.infer(args)
        out = args.output
        receipt = read(out / "inference_receipt.json")
        receipts[label] = {"seconds": time.time() - tick, "arms_extracted": receipt["arms_extracted"],
                           "best_zip_sha256": sha(out / "exp042_best_submission.zip"),
                           "best_member_sha256": hashlib.sha256(zip_member(out / "exp042_best_submission.zip")).hexdigest(),
                           "archives": {k: v["sha256"] for k, v in receipt["archives"].items()}}
    sealed = receipts["sealed"]
    audit.require("deploy arms", sealed["arms_extracted"] == ["V2"])
    best = closure / "exp042_best_submission.zip"
    identical = {"best": zip_member(work / "out_sealed/exp042_best_submission.zip") == zip_member(best)}
    for name in ("K1", "B1_K1_cscva3", "B2_K1_cscva3"):
        identical[name] = (zip_member(work / f"out_sealed/submissions/exp042_{name}_submission.zip")
                           == zip_member(root / scores["archives"][name]["zip"]))
    for name, same in identical.items():
        audit.require(f"deploy {name} predictions byte-identical", same)
    receipts["sealed"] |= {
        "predictions_byte_identical": identical,
        "archived_best_member_sha256": hashlib.sha256(zip_member(best)).hexdigest(),
        "zip_container_note": "the ZIP files differ only in the member's timestamp (write_submission stamps the "
                              "current time); the predictions.csv bytes are identical"}
    gold = pd.read_csv(base / "scoring/dev_gold.csv")
    frames = {f"{label}_{n}": submission.validate_archive(work / f"out_{label}/submissions/exp042_{n}_submission.zip", dev)
              for label in receipts for n in ("K1", "B2_K1_cscva3")}
    values = science.development_scores(gold, frames, ctx.config["test_like_excluded"])
    effect = read(root / "development/scores.json")["evaluation_day_effect"]
    recomputed = {}
    for name in ("K1", "B2_K1_cscva3"):
        for scope in ("full", "evaluation_like"):
            delta = (values[f"evaluation_day_{name}"][scope]["cultural_contrast"]
                     - values[f"sealed_{name}"][scope]["cultural_contrast"])
            recomputed.setdefault(name, {})[scope] = audit.same(f"evaluation-day effect {name} {scope}", delta,
                                                                effect["contrast_delta"][name][scope])
    probabilities = float(max(np.abs(frames[f"evaluation_day_{n}"].p_positive.to_numpy()
                                     - frames[f"sealed_{n}"].p_positive.to_numpy()).max() for n in ("K1",)))
    return {"receipts": receipts, "evaluation_day_effect": {"recomputed": recomputed,
                                                             "max_abs_K1_probability_delta": probabilities,
                                                             "archived": effect}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closure", type=Path, required=True)
    parser.add_argument("--overlay-zip", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    import run_exp042 as worker

    closure, audit = args.closure, Audit()
    for name, expected in FILES.items():
        audit.require(f"{name} hash", digest(closure / name) == expected)
    smoke_path = closure / "exp042_smoke.json"
    smoke = read(smoke_path) if smoke_path.is_file() else None
    root = closure / "results"
    shutil.rmtree(root, ignore_errors=True)
    with ZipFile(closure / "exp042_results.zip") as z:
        z.extractall(root)
    config = read(ROOT / "configs/exp042.json")
    audit.require("run config is the committed config", read(root / "configs_used.json")["exp042"] == config)
    manifest = EXPECTED["overlay_manifest_sha256"]
    mounted = unpack_overlay(args.overlay_zip, closure / "tmp_m", manifest, sha(args.overlay_zip),
                             manifest_name="exp042_manifest.json", prefix="exp042_inputs/")
    overlay = restore_overlay(mounted, manifest, EXPECTED["base_manifest_sha256"], closure / "tmp_o",
                              manifest_name="exp042_manifest.json")
    ctx = worker.Context(base=args.base, overlay=overlay, root=closure / "tmp_ctx", output=closure / "tmp_ctx_out",
                         base_sha=EXPECTED["base_manifest_sha256"], overlay_sha=manifest,
                         clock=Clock(time.time(), 10., 60), echo=False)
    gold = pd.read_csv(overlay / "p2/pairs.csv").sort_values(data.KEYS, ignore_index=True)
    oof = pd.read_csv(root / "p2/oof.csv")
    joined = gold[data.KEYS + ["fold", "k", "n"]].merge(oof, on=[*data.KEYS, "fold"], validate="one_to_one")
    audit.require("P2 coverage", len(joined) == len(gold) == len(oof))
    joined["p"] = joined.k / joined.n
    status, selection = read(root / "status.json"), read(root / "selection.json")
    scores = read(root / "development/scores.json")
    audit.require("best ZIP is B2_K1_cscva3", digest(closure / "exp042_best_submission.zip")
                  == sha(root / "exp042_best_submission.zip") == selection["best_sha256"]
                  == scores["archives"]["B2_K1_cscva3"]["sha256"])
    audit.require("selection", selection["selected_candidate"] == "K1" and selection["submission"] == "B2_K1_cscva3"
                  and selection["arms"] == ["V2"] and selection["eligibility"] == "UNCONFIRMED_QWEN_ST3")
    audit.require("live piece PASS", status["pieces"]["V2_live"]["state"] == "PASS")
    live = live_audit(root, overlay, ctx, audit)
    result = {"files": {n: {"bytes": (closure / n).stat().st_size, "sha256": digest(closure / n)}
                        for n in [*FILES, "exp042_smoke.json", "kaggle_smoke.log", "kaggle_full_run.log"]
                        if (closure / n).is_file()},
              "smoke_note": "exp042_smoke.json was rebuilt from the owner's pasted text (it matches the receipt in "
                            "kaggle_smoke.log); its hash is of that copy",
              "archive": verify_archive(closure / "exp042_results.zip", root, audit),
              "environment": environment(root, smoke, audit), "reused_v2": reused(overlay, root, audit),
              "replays": replays(root, audit), "convergence": convergence(root, audit),
              "p2": p2_audit(root, joined, config, audit), "mixes": mixes(root, gold, audit),
              "language_deltas": language_deltas(joined, ["K1", "K2", "M0", "V2"], config["test_like_excluded"],
                                                 pd.read_csv(root / "p2/language_deltas.csv"), audit),
              "development": development_audit(root, overlay, args.base, config, audit),
              "live": {k: v for k, v in live.items() if k not in ("keys", "values")},
              "deployment": deployment(root, overlay, args.base, ctx, live, scores, closure, audit),
              "budget": {"smoke_planned_run_seconds": (smoke or {}).get("forecast", {}).get("planned_run_seconds"),
                         "full_run_planned_seconds": read(root / "budget_plan.json")["planned_seconds"],
                         "elapsed_seconds_status_json": status["elapsed_seconds"],
                         "p2_seconds": read(root / "p2/metrics.json")["seconds"],
                         "live_seconds": live["original_batches"]["seconds"]
                         + live["evaluation_day_batches"]["seconds"],
                         "evaluation_day_V2_seconds_smoke": (smoke or {}).get("evaluation_day", {}).get("V2_seconds"),
                         "evaluation_day_V2_seconds_full": read(root / "benchmark/benchmark.json")["evaluation_day"][
                             "V2_seconds"]},
              "decision": read(root / "decision.json")["decision"],
              "mismatches": audit.mismatches, "largest_metric_difference": audit.largest}
    for name in ("tmp_m", "tmp_o", "tmp_ctx", "tmp_ctx_out"):
        shutil.rmtree(closure / name, ignore_errors=True)
    (closure / "audit.json").write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"mismatches": audit.mismatches, "largest": audit.largest, "decision": result["decision"]}, indent=1))
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
