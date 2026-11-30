#!/usr/bin/env python3
"""Independent CPU audit of the EXP-040 full Kaggle run.

Recomputes P2 pooled metrics, the F1/F2 gates against on-platform C2 (20,000-draw painting bootstrap), Development
scores and every B1/B2 composition from the archived predictions, without reusing the run's metric JSON. Verifies
the export manifest, every seal, the run identity, the learned-file hashes, the epoch selections (from the archived
histories; inner predictions are not archived, so the inner Contrast values themselves cannot be recomputed), the
epoch-0 identities, and that the best ZIP is the incumbent. Adds descriptive evidence: per-fold deltas and, for any
adapted fold, E3L against E3 on held-out paintings.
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
from st3.competition_stack import compare  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3 import exp040 as plan  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402
from st3.exp037_diagnostics import decompose, paired_bootstrap  # noqa: E402
from st3.exp038_io import restore_overlay, unpack_overlay, write_submission, zip_member  # noqa: E402

RESULTS_SHA = "d880ee50776bc6b59479e3bf0c3f8d4b0ae915233e87faef44b3868d0f190371"
PROGRESS_SHA = "c954b6d00dd0d0a6d0ff5c2a11b320b24ba9c2f30149207e76d6b7942704c076"
EXPECTED = {"overlay_manifest_sha256": "aeb95714aed330c5b3e421e7546f984c428c65fa39adc792cc3cb2ad1690b10e",
            "base_manifest_sha256": "026720f406c02236aeaf5bfdc806853816323b66267f81f0e3e2dbbfe1ce7e0e",
            "source": "8dcfabdb16b43443ceae5fdd29e48041ed296c05", "python": "3.12.10", "gpu": "Tesla T4"}
SEALED = {"validate", "benchmark", "p2", "development", *[f"p2_folds/fold_{f}" for f in range(1, 6)]}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_archive(results_zip, root, audit):
    with ZipFile(results_zip) as z:
        manifest = json.loads(z.read("export_manifest.json"))
        audit.require("export coverage", sorted(z.namelist()) == sorted([*manifest["files"], "export_manifest.json"]))
    for name, expected in manifest["files"].items():  # The extracted members the audit reads, hashed one by one.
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
    return {"export_files": len(manifest["files"]), "export_identity": manifest["identity"], "seals": seals, "run": run}


def p2_audit(root, joined, config, audit):
    """Pooled metrics of every reported system and the complete F1/F2 gates against the run's own C2."""
    archived, gates = read(root / "p2/metrics.json"), read(root / "p2/gates.json")
    rule, excluded = config["gate"], config["test_like_excluded"]
    out = {"systems": {}, "gates": {}}
    for scope, block in scoped(joined, excluded):
        reported = archived["report"][scope]["systems"]
        audit.require(f"P2 {scope} systems", {"C2", "E3", "E3L", *plan.GATED} <= set(reported))
        for name in reported:
            mine, theirs = pooled(block, name), reported[name]["pooled"]
            out["systems"].setdefault(name, {})[scope] = {
                k: audit.same(f"P2 {scope} {name} {k}", mine[k], theirs[k]) for k in mine}
    audit.require("gated candidates", set(gates["gates"]) == set(plan.GATED) and rule["reference"] == "C2")
    for name, gate in gates["gates"].items():
        record = {}
        for scope, block in scoped(joined, excluded):
            table = contrasts(block, [name, "C2"])
            stats = compare(table[name] - table["C2"], rule)
            folds = {int(f): pooled(part, name)["cultural_contrast"] - pooled(part, "C2")["cultural_contrast"]
                     for f, part in block.groupby("fold")}
            a, b = pooled(block, name), pooled(block, "C2")
            record[scope] = {"contrast": a["cultural_contrast"],
                             "delta": a["cultural_contrast"] - b["cultural_contrast"],
                             "bootstrap_95": stats["bootstrap_95"], "fold_deltas": folds,
                             "fold_wins": sum(v > 0 for v in folds.values()),
                             "fold_ties": sum(v == 0 for v in folds.values()),
                             "trimmed_delta": stats["trimmed_contrast_delta"],
                             "log_loss_delta": a["log_loss"] - b["log_loss"]}
        f, u = record["filtered"], record["full"]
        checks = {"filtered_gain": f["delta"] >= rule["minimum_filtered_gain"],
                  "bootstrap_lower_positive": f["bootstrap_95"][0] > 0,
                  "filtered_fold_wins": f["fold_wins"] >= rule["minimum_fold_wins"],
                  "trimmed_gain_positive": f["trimmed_delta"] > 0, "full_no_regression": u["delta"] >= 0,
                  "log_loss_full": u["log_loss_delta"] <= rule["maximum_log_loss_delta"],
                  "log_loss_filtered": f["log_loss_delta"] <= rule["maximum_log_loss_delta"]}
        numbers = gate["numbers"]
        for key, mine in (("filtered_contrast_delta", f["delta"]), ("filtered_trimmed_delta", f["trimmed_delta"]),
                          ("full_contrast_delta", u["delta"]), ("full_log_loss_delta", u["log_loss_delta"]),
                          ("filtered_log_loss_delta", f["log_loss_delta"]), ("filtered_contrast", f["contrast"])):
            audit.same(f"gate {name} {key}", mine, numbers[key])
        for i in range(2):
            audit.same(f"gate {name} bootstrap {i}", f["bootstrap_95"][i], numbers["filtered_bootstrap_95"][i])
        audit.require(f"gate {name} folds", f["fold_wins"] == numbers["filtered_fold_wins"])
        audit.require(f"gate {name} checks", checks == gate["checks"])
        audit.require(f"gate {name} decision", all(checks.values()) == gate["passed"])
        out["gates"][name] = record | {"checks": checks, "passed": all(checks.values())}
    audit.require("NO_GO selection", gates["selected"] is None and not any(g["passed"] for g in out["gates"].values()))
    audit.require("gate reference is on-platform C2", archived["gate_reference"].startswith("on-platform C2"))
    out["gate_reference"] = archived["gate_reference"]
    out["c2_replay_in_p2"] = {"checks": len(archived["c2_replay"]),
                              "exact": all(c["exact"] for c in archived["c2_replay"]),
                              "max_abs_difference": max(c["max_abs_difference"] for c in archived["c2_replay"])}
    audit.require("C2 replay within tolerance",
                  all(c["max_abs_difference"] <= c["threshold"] for c in archived["c2_replay"]))
    return out


def folds_audit(root, joined, config, audit):
    """Epoch selection from the archived histories, learned-file hashes and the epoch-0 identities."""
    out = {}
    for fold in range(1, 6):
        folder = root / f"p2_folds/fold_{fold}"
        result = read(folder / "result.json")
        history = result["history"]
        selected = plan.choose_epoch(history)
        audit.require(f"fold {fold} selected epoch", selected == result["selected_epoch"])
        audit.require(f"fold {fold} epochs", [h["epoch"] for h in history] == [0, 1, 2, 3, 4])
        for h in history:
            audit.require(f"fold {fold} epoch {h['epoch']} weights", sha(folder / f"epochs/epoch_{h['epoch']}.pt")
                          == h["sha256"])
        audit.require(f"fold {fold} placement", result["placement"] == ["cuda:0"]
                      and result["gpu"]["visible_devices"] == str(result["gpu_index"]))
        part = joined.loc[joined.fold.eq(fold)]
        if selected == 0:
            audit.require(f"fold {fold} E3L == E3", np.array_equal(part.E3L, part.E3))
            audit.require(f"fold {fold} F1 == C2", np.array_equal(part.F1, part.C2))
        else:
            audit.require(f"fold {fold} embeddings", sha(folder / "embeddings.npz") == result["embeddings_sha256"])
            audit.require(f"fold {fold} held probabilities",
                          sha(folder / "held_probabilities.csv") == result["held_probabilities_sha256"])
            audit.require(f"fold {fold} selected weights",
                          sha(folder / f"epochs/epoch_{selected}.pt") == result["weights_sha256"])
            held = part[data.KEYS + ["E3L"]].merge(pd.read_csv(folder / "held_probabilities.csv"), on=data.KEYS,
                                                   validate="one_to_one")
            audit.require(f"fold {fold} E3L column", len(held) == len(part)
                          and np.array_equal(held.E3L, held.p_positive.round(6)))
        inner = [h["inner_test_like_contrast"] for h in history]
        out[fold] = {"selected_epoch": selected, "inner_test_like_contrast": inner,
                     "best_adapted_minus_epoch0": max(inner[1:]) - inner[0],
                     "last_epoch_minus_epoch0": inner[-1] - inner[0],
                     "train_nll": [h.get("train_nll") for h in history], "gpu_index": result["gpu_index"],
                     "peak_allocated_bytes": max(h.get("peak_allocated_bytes") or 0 for h in history)}
    return out


def mixes_audit(joined, audit):
    """F1/F2/C2 pre-correction mixes rebuilt from the archived columns."""
    fixed = joined.R0_fixed.to_numpy()
    for name, arms in plan.CANDIDATES.items():
        mine = (0.5 * fixed + 0.5 * joined[list(arms)].to_numpy(dtype=np.float64).mean(axis=1)).round(6)
        difference = float(np.abs(mine - joined[f"{name}_mix"].to_numpy()).max())
        audit.require(f"mix {name}", difference <= 1.5e-6)  # fixed is archived after rounding


def epoch_split(joined, folds, config):
    """Filtered gate deltas on the epoch-0 folds (E3L is E3: F1 is C2, F2 counts E3 twice) and on adapted folds."""
    block = joined.loc[~joined.language.isin(config["test_like_excluded"])]
    adapted = [f for f, r in folds.items() if r["selected_epoch"] > 0]
    out = {}
    for name in plan.GATED:
        for label, part in (("epoch0_folds", block.loc[~block.fold.isin(adapted)]),
                            ("adapted_folds", block.loc[block.fold.isin(adapted)])):
            table = contrasts(part, [name, "C2"])
            mine, reference = pooled(part, name), pooled(part, "C2")
            out.setdefault(name, {})[label] = {
                "paintings": len(table), "delta": mine["cultural_contrast"] - reference["cultural_contrast"],
                "bootstrap_95": compare(table[name] - table["C2"], config["gate"])["bootstrap_95"],
                "log_loss_delta": mine["log_loss"] - reference["log_loss"]}
    return out


def adapted_fold(joined, fold, config):
    """E3L against E3 on one adapted fold's held-out paintings: global fit and language deviation apart."""
    out = {}
    for scope, block in scoped(joined.loc[joined.fold.eq(fold)], config["test_like_excluded"]):
        table = contrasts(block, ["E3L", "E3"])
        record = {"paired_contrast": paired_bootstrap(table["E3L"], table["E3"], seed=config["diagnostic_seed"])}
        for name in ("E3", "E3L"):
            summary = decompose(block, name)[0]
            record[name] = pooled(block, name) | {k: v for k, v in summary.items() if np.isscalar(v)}
        out[scope] = record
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
    composed = science.blends({n: frames[n] for n in plan.CANDIDATES}, {"cscva3": cscva3}, c6, dev, config)
    scratch = root.parent / "tmp_recompose"
    shutil.rmtree(scratch, ignore_errors=True)
    identical = {}
    for name, frame in sorted(composed.items()):
        archive = write_submission(science.canonical(frame, dev), dev, scratch, name)
        identical[name] = zip_member(archive) == zip_member(root / scores["archives"][name]["zip"])
        audit.require(f"recompose {name}", identical[name])
    shutil.rmtree(scratch, ignore_errors=True)
    audit.require("recomposed all B1/B2", set(identical) == {n for n in frames if n.startswith(("B1_", "B2_"))})
    audit.require("Dev full refit is epoch 0", scores["full_refit"]["epoch"] == 0
                  == plan.median_epoch(scores["full_refit"]["selected_epochs"]))
    for a, b in (("E3L", "E3"), ("F1", "C2"), ("B2_F1_cscva3", "B2_C2_cscva3")):
        audit.require(f"Dev {a} == {b}", frames[a].equals(frames[b]))
    incumbent = overlay / "exp038/incumbent_submission.zip"
    b2c2 = root / scores["archives"]["B2_C2_cscva3"]["zip"]
    diff = np.abs(frames["B2_C2_cscva3"].p_positive.to_numpy()
                  - submission.validate_archive(incumbent, dev).p_positive.to_numpy())
    audit.require("Development unused for selection", scores["development_selection"].startswith("none")
                  and read(root / "selection.json")["development_used_for_selection"] is False)
    return {"scores": recomputed, "recomposed_identical": identical, "archives": len(frames),
            "b2_c2_vs_incumbent": {"rows_differing": int((diff > 0).sum()), "max_abs_difference": float(diff.max()),
                                   "member_identical": zip_member(b2c2) == zip_member(incumbent),
                                   "zip_identical": digest(b2c2) == digest(incumbent)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closure", type=Path, required=True)
    parser.add_argument("--overlay-zip", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    args = parser.parse_args()
    closure, audit = args.closure, Audit()
    results, root = closure / "exp040_results.zip", closure / "results"
    audit.require("results ZIP hash", sha(results) == RESULTS_SHA)
    audit.require("progress ZIP hash", sha(closure / "exp040_progress.zip") == PROGRESS_SHA)
    shutil.rmtree(root, ignore_errors=True)
    with ZipFile(results) as z:
        z.extractall(root)
    used = read(root / "configs_used.json")["exp040"]
    config = read(ROOT / "configs/exp040.json")
    audit.require("run config is the committed config", used == config)
    manifest = EXPECTED["overlay_manifest_sha256"]
    mounted = unpack_overlay(args.overlay_zip, closure / "tmp_m", manifest, sha(args.overlay_zip),
                             manifest_name="exp040_manifest.json", prefix="exp040_inputs/")
    overlay = restore_overlay(mounted, manifest, EXPECTED["base_manifest_sha256"], closure / "tmp_o",
                              manifest_name="exp040_manifest.json")
    gold = pd.read_csv(overlay / "p2/pairs.csv").sort_values(data.KEYS, ignore_index=True)
    archive = verify_archive(results, root, audit)
    oof = pd.read_csv(root / "p2/oof.csv")
    joined = gold[data.KEYS + ["fold", "k", "n"]].merge(oof, on=[*data.KEYS, "fold"], validate="one_to_one")
    audit.require("P2 coverage", len(joined) == len(gold) == len(oof))
    joined["p"] = joined.k / joined.n
    p2 = p2_audit(root, joined, config, audit)
    folds = folds_audit(root, joined, config, audit)
    mixes_audit(joined, audit)
    adapted = {f: adapted_fold(joined, f, config) for f, r in folds.items() if r["selected_epoch"] > 0}
    development = development_audit(root, overlay, args.base, config, audit)
    validate, status = read(root / "validate/validate.json"), read(root / "status.json")
    selection, decision = read(root / "selection.json"), read(root / "decision.json")
    checks = {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v}
    audit.require("Validate all PASS", set(checks.values()) == {"PASS"})
    audit.require("no failed piece", all(p["state"] == "COMPLETE" for p in status["pieces"].values()))
    incumbent = config["references"]["exp038_carried_sha256"]["incumbent_zip"]
    audit.require("best ZIP is the incumbent", sha(root / "exp040_best_submission.zip") == incumbent
                  == selection["best_sha256"] == digest(overlay / "exp038/incumbent_submission.zip"))
    audit.require("decision NO_GO", decision["decision"] == selection["decision"] == "NO_GO")
    budget = read(root / "budget_plan.json")
    result = {"files": {n: {"bytes": (closure / n).stat().st_size, "sha256": digest(closure / n)}
                        for n in ("exp040_results.zip", "exp040_progress.zip")},
              "best_submission_sha256": sha(root / "exp040_best_submission.zip"), "archive": archive, "p2": p2,
              "folds": folds, "gate_delta_epoch_split_filtered": epoch_split(joined, folds, config),
              "adapted_fold_E3L_vs_E3": adapted, "development": development, "validate": checks,
              "key_audit": validate["key_audit"]["result"], "vision_cache": validate["vision_cache"],
              "step0_max_abs_probability_difference":
                  validate["step0_gpu"]["result"]["max_abs_probability_difference"],
              "budget": {k: budget[k] for k in ("planned_seconds", "serial_planned_seconds", "fits", "pieces")},
              "elapsed_seconds_at_export": status["elapsed_seconds"], "decision": decision["decision"],
              "not_recomputable": "inner-split Contrast per epoch (inner predictions are not archived)",
              "mismatches": audit.mismatches, "largest_metric_difference": audit.largest}
    for name in ("tmp_m", "tmp_o"):
        shutil.rmtree(closure / name, ignore_errors=True)
    (closure / "audit.json").write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"mismatches": audit.mismatches, "largest": audit.largest, "decision": result["decision"]}, indent=1))
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
