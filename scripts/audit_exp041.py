#!/usr/bin/env python3
"""Independent CPU audit of the EXP-041 full Kaggle run.

Recomputes, without reusing the run's metric JSON:
- pooled and per-fold P2 metrics of every reported system in both scopes;
- the G1-G3 decisions under the owner's score-first rule against on-platform C2, with the 20,000-draw bootstrap
  and the 5% trim (report only);
- each arm's paired Contrast minus E3;
- the Development scores and every B1/B2 composition, byte-checked against the archived ZIPs.

It also verifies the export manifest, every seal, the run identity, each arm's environment and revision, the two
T4s, the replay receipts, optimizer convergence, and that the best ZIP is the incumbent. A separate, clearly
labelled section reproduces post-hoc mixes in the uncorrected mix space; they are not pre-registered and decide
nothing.
"""

import argparse
import hashlib
import json
import shutil
import sys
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
from st3 import exp041 as plan  # noqa: E402
from st3.competition_stack import compare  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402
from st3.exp037_diagnostics import paired_bootstrap  # noqa: E402
from st3.exp038_io import restore_overlay, unpack_overlay, write_submission, zip_member  # noqa: E402

FILES = {"exp041_results.zip": "69b6083bd26729a66ec999c1fde880fcfac322e4778219553b0775c78873f241",
         "exp041_progress.zip": "174e394effe7904add859c4c640fa0e57909d2dc2d0fe0e527c53685c19e6ec1",
         "exp041_best_submission.zip": "62093a31da2cd1d864bad7b7818adf082524c09180e75ca0953d5177250ee4e6"}
EXPECTED = {"overlay_manifest_sha256": "7e7e25f321d56bab95517dcb2a18c3b55ad5dae9a5446890e8dc0c392bd655e9",
            "base_manifest_sha256": "026720f406c02236aeaf5bfdc806853816323b66267f81f0e3e2dbbfe1ce7e0e",
            "source": "556174b3c17fc4fb649cb27a7cfa748d0ba93f3e", "python": "3.12.10", "gpu": "Tesla T4"}
ENVIRONMENTS = {"V1": ("5.2.0", None), "V2": ("4.57.6", None), "V3": ("4.52.4", "0.15.2"), "V4": ("4.51.3", None)}
SEALED = {"validate", "benchmark", "p2", "development", *[f"features/{a}" for a in plan.NEW]}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_archive(results_zip, root, config, audit):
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
        wanted = identity
        if name.startswith("features/"):  # Feature seals add the arm, its spec, chunk size and environment.
            arm = path.parent.name
            spec = config["arms"][arm]
            wanted = identity | {"arm": arm, "spec": spec, "chunk_items": config["chunk_items"],
                                 "environment": config["environments"][spec["environment"]]}
        seals[name] = meta["identity"] == wanted and all(sha(path.parent / n) == d for n, d in meta["files"].items())
        audit.require(f"seal {name}", seals[name])
    audit.require("seal coverage", set(seals) == SEALED)
    for key, value in EXPECTED.items():
        audit.require(f"identity {key}", run[key] == value)
    return {"export_files": len(manifest["files"]), "seals": seals, "run": run}


def environments(root, smoke, audit):
    """Each arm's interpreter, transformers (and peft), Python, torch, revision and devices on two T4s."""
    validate = read(root / "validate/validate.json")
    bench = read(root / "benchmark/benchmark.json")["arms"]
    out = {}
    for arm, (transformers, peft) in ENVIRONMENTS.items():
        probe = validate["optional"][f"{arm}_environment"]["result"]
        packages = probe["packages"]
        audit.require(f"{arm} environment", probe["python"] == "3.12.10" and packages["torch"] == "2.7.1+cu126"
                      and packages["transformers"] == transformers and packages.get("peft") == peft)
        key = validate["optional"][f"{arm}_key_audit"]["result"]
        audit.require(f"{arm} key audit live", key["status"] == "PASS" and key["live"])
        measured = bench[arm]
        two = arm == "V2"
        audit.require(f"{arm} devices", measured["gpu"] == ["Tesla T4"] * (2 if two else 1)
                      and len(measured["peak_memory"]) == (2 if two else 1) and measured["bitwise_deterministic"])
        out[arm] = {"python": probe["python"], "executable": probe["executable"], "packages": packages,
                    "revision": key["revision"], "model": key["model"], "devices": measured["devices"],
                    "visible_gpus": measured["visible_gpus"], "images_per_second": measured["items_per_second"],
                    "peak_allocated_bytes": {g: m["allocated_bytes"] for g, m in measured["peak_memory"].items()},
                    "smoke_matches": smoke is not None and smoke["environments"][arm]["result"] == probe}
    audit.require("two T4s", validate["gpus"] == [0, 1] and bench["V2"]["visible_gpus"] == [0, 1])
    audit.require("V2 split", bench["V2"]["devices"]["inputs"] == ["cuda:0"]
                  and bench["V2"]["devices"]["hidden"] == ["cuda:1"])
    return out


def replays(root, audit):
    validate = read(root / "validate/validate.json")["mandatory"]
    r0 = validate["r0_replay"]["result"]
    r0_checks = r0["p2"]["checks"] + r0["development"]["checks"]
    c2 = validate["c2_replay"]["result"]["checks"]
    p2_c2 = read(root / "p2/metrics.json")["c2_replay"]
    for label, checks in (("R0", r0_checks), ("C2 Validate", c2), ("C2 P2", p2_c2)):
        audit.require(f"{label} replay within threshold", all(c["max_abs_difference"] <= c["threshold"] for c in checks))
    base = [c for c in p2_c2 if c["check"].split()[-1] in plan.BASE]
    audit.require("C2 replay exact for E1/E2/E3", len(base) == 3 and all(c["exact"] for c in base))
    return {"r0": {"checks": len(r0_checks), "exact": all(c["exact"] for c in r0_checks),
                   "max_ratio_to_threshold": max(c["max_abs_difference"] / c["threshold"] for c in r0_checks)},
            "c2_validate": {"checks": len(c2), "exact": all(c["exact"] for c in c2)},
            "c2_p2": {"checks": len(p2_c2), "exact": all(c["exact"] for c in p2_c2),
                      "e1_e2_e3_exact": all(c["exact"] for c in base)}}


def convergence(root, audit):
    """Every L-BFGS fit: outer and inner P2 fits, the deployment fits and their cross-fit."""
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
                "pooled": {k: audit.same(f"P2 {scope} {name} {k}", mine[k], theirs[k]) for k in mine},
                "folds": folds}
    for name in ("G1", "G2", "G3"):
        record = {}
        for scope, block in scoped(joined, excluded):
            table = contrasts(block, [name, "C2"])
            stats = compare(table[name] - table["C2"], rule)
            folds = {int(f): pooled(part, name)["cultural_contrast"] - pooled(part, "C2")["cultural_contrast"]
                     for f, part in block.groupby("fold")}
            a, b = pooled(block, name), pooled(block, "C2")
            record[scope] = {"contrast": a["cultural_contrast"], "delta": a["cultural_contrast"] - b["cultural_contrast"],
                             "fold_deltas": folds, "fold_wins": sum(v > 0 for v in folds.values()),
                             "log_loss_delta": a["log_loss"] - b["log_loss"], "bootstrap_95": stats["bootstrap_95"],
                             "trimmed_delta": stats["trimmed_contrast_delta"]}
        f, u = record["filtered"], record["full"]
        checks = {"filtered_gain_positive": f["delta"] > 0, "filtered_fold_wins": f["fold_wins"] >= rule["minimum_fold_wins"],
                  "full_no_regression": u["delta"] >= 0,
                  "log_loss_full": u["log_loss_delta"] <= rule["maximum_log_loss_delta"],
                  "log_loss_filtered": f["log_loss_delta"] <= rule["maximum_log_loss_delta"]}
        gate = gates["gates"][name]
        numbers, report_only = gate["numbers"], gate["report_only"]
        for key, mine in (("filtered_contrast", f["contrast"]), ("filtered_contrast_delta", f["delta"]),
                          ("full_contrast_delta", u["delta"]), ("full_log_loss_delta", u["log_loss_delta"]),
                          ("filtered_log_loss_delta", f["log_loss_delta"])):
            audit.same(f"gate {name} {key}", mine, numbers[key])
        for fold, value in f["fold_deltas"].items():
            audit.same(f"gate {name} fold {fold}", value, numbers["filtered_fold_deltas"][str(fold)])
        for scope in ("filtered", "full"):
            for i in range(2):
                audit.same(f"gate {name} {scope} bootstrap {i}", record[scope]["bootstrap_95"][i],
                           report_only[f"{scope}_bootstrap_95"][i])
            audit.same(f"gate {name} {scope} trim", record[scope]["trimmed_delta"], report_only[f"{scope}_trimmed_delta"])
        audit.require(f"gate {name} fold wins", f["fold_wins"] == numbers["filtered_fold_wins"])
        audit.require(f"gate {name} checks", checks == gate["checks"])
        out["decisions"][name] = record | {"checks": checks, "accepted": all(checks.values())}
    audit.require("NO_GO", gates["selected"] is None and gates["decision"] == "NO_GO"
                  and not any(d["accepted"] for d in out["decisions"].values()))
    audit.require("gate reference is on-platform C2", archived["gate_reference"].startswith("on-platform C2"))
    return out


def arm_diagnostics(root, joined, config, audit):
    """Each arm's paired Contrast minus E3, recomputed (seed as in the run)."""
    archived = read(root / "p2/diagnostics.json")["diversity"]
    out = {}
    for scope, block in scoped(joined, config["test_like_excluded"]):
        for arm in plan.NEW:
            table = contrasts(block, [arm, "E3"])
            mine = paired_bootstrap(table[arm], table["E3"], seed=config["diagnostic_seed"])
            theirs = archived[scope][arm]["minus_E3"]
            audit.same(f"{scope} {arm} minus E3 delta", mine["delta"], theirs["delta"])
            for i in range(2):
                audit.same(f"{scope} {arm} minus E3 ci {i}", mine["ci95"][i], theirs["ci95"][i])
            out.setdefault(scope, {})[arm] = {
                "minus_E3": {k: mine[k] for k in ("n", "delta", "ci95", "wins", "losses")},
                "e3_fold_wins": sum(pooled(part, arm)["cultural_contrast"] > pooled(part, "E3")["cultural_contrast"]
                                    for _, part in block.groupby("fold")),
                "centered_residual_r_vs_E3": archived[scope][arm]["centered_residual_r_vs_E3"],
                "centered_residual_r_vs_fixed": archived[scope][arm]["centered_residual_r_vs_fixed"]}
        out[scope]["E3"] = {"centered_residual_r_vs_fixed": archived[scope]["E3"]["centered_residual_r_vs_fixed"]}
    return out


def development_audit(root, overlay, base, config, audit):
    dev = data.read_dev_input(base)
    gold = pd.read_csv(base / "scoring/dev_gold.csv")
    scores = read(root / "development/scores.json")
    frames = {name: submission.validate_archive(root / item["zip"], dev) for name, item in scores["archives"].items()}
    for name, item in scores["archives"].items():
        audit.require(f"Dev archive hash {name}", sha(root / item["zip"]) == item["sha256"])
    recomputed = science.development_scores(gold, frames, config["test_like_excluded"])
    for name, value in recomputed.items():
        for scope in ("full", "evaluation_like"):
            for key in ("cultural_contrast", "log_loss"):
                audit.same(f"Dev {name} {scope} {key}", value[scope][key], scores["scores"][name][scope][key])
    cscva3 = submission.validate_archive(overlay / "exp038/CSCVA_3_submission.zip", dev)
    c6 = submission.read_predictions(overlay / "reference/exp037_c6_standalone/predictions.csv", dev)
    composed = science.blends({n: frames[n] for n in ("C2", "G1", "G2", "G3")}, {"cscva3": cscva3}, c6, dev, config)
    scratch = root.parent / "tmp_recompose"
    shutil.rmtree(scratch, ignore_errors=True)
    identical = {}
    for name, frame in sorted(composed.items()):
        archive = write_submission(science.canonical(frame, dev), dev, scratch, name)
        identical[name] = zip_member(archive) == zip_member(root / scores["archives"][name]["zip"])
        audit.require(f"recompose {name}", identical[name])
    shutil.rmtree(scratch, ignore_errors=True)
    incumbent = overlay / "exp038/incumbent_submission.zip"
    b2c2 = root / scores["archives"]["B2_C2_cscva3"]["zip"]
    audit.require("B2(C2) member equals the incumbent's", zip_member(b2c2) == zip_member(incumbent))
    audit.require("Development unused for selection", scores["development_selection"].startswith("none")
                  and read(root / "selection.json")["development_used_for_selection"] is False)
    return {"scores": recomputed, "recomposed_identical": identical, "archives": len(frames)}


def post_hoc(root, gold, config):
    """NOT PRE-REGISTERED. Uncorrected mixes rebuilt from components.csv against C2_mix (no neighbor correction).

    Mix = round6(w * Fixed Ridge + (1 - w) * mean(arms)), as the C2 mix is built. Paired intervals use the run's
    diagnostic seed. This decides nothing; it motivates a successor only.
    """
    parts = pd.read_csv(root / "p2/components.csv")
    joined = gold[data.KEYS + ["fold", "k", "n"]].merge(parts.drop(columns="fold"), on=data.KEYS, validate="one_to_one")
    joined["p"] = joined.k / joined.n
    mixes = {"0.5 FR + 0.5 E3": (.5, ["E3"]), "0.5 FR + 0.5 V2": (.5, ["V2"]),
             "0.5 FR + 0.5 mean(E3, V2)": (.5, ["E3", "V2"]), "0.5 FR + 0.5 mean(E1, E2, V2)": (.5, ["E1", "E2", "V2"]),
             **{f"{w:.1f} FR + {1 - w:.1f} V2": (w, ["V2"]) for w in (.3, .4, .6)}}
    for name, (w, arms) in mixes.items():
        joined[name] = (w * joined.fixed + (1 - w) * joined[arms].mean(axis=1)).round(6)
    joined["C2_mix check"] = (.5 * joined.fixed + .5 * joined[list(plan.BASE)].mean(axis=1)).round(6)
    block = joined.loc[~joined.language.isin(config["test_like_excluded"])]
    reference = pooled(block, "C2")["cultural_contrast"]
    out = {"reference": "C2_mix (the C2 column of components.csv: the uncorrected 0.5 FR + 0.5 mean(E1, E2, E3))",
           "C2_mix_filtered": reference,
           "C2_mix_rebuilt_max_difference": float((joined["C2_mix check"] - joined.C2).abs().max()), "mixes": {}}
    for name in mixes:
        table = contrasts(block, [name, "C2"])
        folds = [pooled(p, name)["cultural_contrast"] - pooled(p, "C2")["cultural_contrast"] for _, p in block.groupby("fold")]
        boot = paired_bootstrap(table[name], table["C2"], seed=config["diagnostic_seed"])
        out["mixes"][name] = {"filtered": pooled(block, name)["cultural_contrast"],
                              "delta": pooled(block, name)["cultural_contrast"] - reference,
                              "fold_wins": sum(v > 0 for v in folds), "ci95": boot["ci95"]}
    out["label"] = "POST HOC, NOT PRE-REGISTERED, UNCORRECTED MIX SPACE; decides nothing"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closure", type=Path, required=True)
    parser.add_argument("--overlay-zip", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    closure, audit = args.closure, Audit()
    for name, expected in FILES.items():
        audit.require(f"{name} hash", digest(closure / name) == expected)
    smoke_path = closure / "exp041_smoke.json"
    smoke = read(smoke_path) if smoke_path.is_file() else None
    root = closure / "results"
    shutil.rmtree(root, ignore_errors=True)
    with ZipFile(closure / "exp041_results.zip") as z:
        z.extractall(root)
    config = read(ROOT / "configs/exp041.json")
    audit.require("run config is the committed config", read(root / "configs_used.json")["exp041"] == config)
    manifest = EXPECTED["overlay_manifest_sha256"]
    mounted = unpack_overlay(args.overlay_zip, closure / "tmp_m", manifest, sha(args.overlay_zip),
                             manifest_name="exp041_manifest.json", prefix="exp041_inputs/")
    overlay = restore_overlay(mounted, manifest, EXPECTED["base_manifest_sha256"], closure / "tmp_o",
                              manifest_name="exp041_manifest.json")
    gold = pd.read_csv(overlay / "p2/pairs.csv").sort_values(data.KEYS, ignore_index=True)
    oof = pd.read_csv(root / "p2/oof.csv")
    joined = gold[data.KEYS + ["fold", "k", "n"]].merge(oof, on=[*data.KEYS, "fold"], validate="one_to_one")
    audit.require("P2 coverage", len(joined) == len(gold) == len(oof))
    joined["p"] = joined.k / joined.n
    status, selection = read(root / "status.json"), read(root / "selection.json")
    audit.require("best ZIP is the incumbent", digest(closure / "exp041_best_submission.zip")
                  == sha(root / "exp041_best_submission.zip") == selection["best_sha256"]
                  == config["references"]["exp038_carried_sha256"]["incumbent_zip"])
    audit.require("every arm COMPLETE", all(p["state"] == "COMPLETE" for p in status["pieces"].values()))
    v2 = root / "features/V2"
    with np.load(v2 / "features.npz", allow_pickle=False) as cache:
        v2_rows, v2_width = cache["values"].shape
    result = {"files": {n: {"bytes": (closure / n).stat().st_size, "sha256": digest(closure / n)}
                        for n in [*FILES, "exp041_smoke.json"] if (closure / n).is_file()},
              "smoke_note": "exp041_smoke.json was rebuilt from the owner's pasted text; its hash is of that copy",
              "archive": verify_archive(closure / "exp041_results.zip", root, config, audit),
              "environments": environments(root, smoke, audit), "replays": replays(root, audit),
              "convergence": convergence(root, audit), "p2": p2_audit(root, joined, config, audit),
              "arms": arm_diagnostics(root, joined, config, audit),
              "development": development_audit(root, overlay, args.base, config, audit),
              "post_hoc": post_hoc(root, gold, config),
              "v2_features": {"rows": int(v2_rows), "width": int(v2_width), "features_npz_sha256": sha(v2 / "features.npz"),
                              "seal_sha256": sha(v2 / "seal.json")},
              "budget": {"smoke_planned_run_seconds": (smoke or {}).get("forecast", {}).get("planned_run_seconds"),
                         "full_run_planned_seconds": read(root / "budget_plan.json")["planned_seconds"],
                         "elapsed_at_export_seconds": status["elapsed_seconds"]},
              "decision": read(root / "decision.json")["decision"],
              "mismatches": audit.mismatches, "largest_metric_difference": audit.largest}
    for name in ("tmp_m", "tmp_o"):
        shutil.rmtree(closure / name, ignore_errors=True)
    (closure / "audit.json").write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"mismatches": audit.mismatches, "largest": audit.largest, "decision": result["decision"]}, indent=1))
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
