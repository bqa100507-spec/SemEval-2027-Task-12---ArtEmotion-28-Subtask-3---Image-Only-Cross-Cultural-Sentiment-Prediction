#!/usr/bin/env python3
"""Independent CPU audit of the EXP-044 full Kaggle run (Session A, then Session B).

Verifies the archives, every seal (the C6-8B bundle's own seal included), the run identity, the environment, the
worker pins, the leakage receipts of the six C6-8B jobs, and that Session B carries Session A's jobs byte for byte.
Then recomputes, without reusing the run's metric JSON:
- C6-8B OOF from the five sealed fold jobs; K1, CS-CVA-3 and C6-4B from the sealed EXP-043 outputs;
- every row R0-R4 (own numpy composition) with its pooled and per-fold metrics in both scopes;
- every comparison against R0 and against bare K1, and C6-8B minus C6-4B (painting-paired bootstrap, trim, folds);
- the decision rule and the nested cross-fit (own implementation), standalone metrics, residual correlations;
- the Development scores of every row and of C6-8B, with byte checks of every ZIP: each one is rebuilt with the
  deterministic writer and must equal the archived bytes, and R0's member must equal B2_K1's.

Any metric difference above 1e-9 is a mismatch.
"""

import argparse
import base64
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

import audit_exp043 as a43  # noqa: E402
from audit_exp038 import Audit, pooled, scoped  # noqa: E402
from st3 import data, submission  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402
from st3.exp038_io import restore_overlay, unpack_overlay, zip_member  # noqa: E402

FILES = {"exp044_results.zip": "eba6406771ba38cd09b02e9a0740199c6434dccc6a16226a7201ecd95c9c0c82",
         "exp044_best_submission.zip": "61246ae3964a1b0bb7c27e623de13b37f3ff3bcb15472b8ee86e158b5eb7dd86",
         "exp044_progress.zip": "0443bb47644db3cc1dbffc327738cbde0bd1022ccae8d8137274f25625b97cbc",
         "exp044_session_a.zip": "4135b3c29b1f38d9d3f7067d5707a19d8d2c2c528f313283729944fbc453b483"}
SESSION_A_B64_PREFIX = "8ed77d4a"
EXPECTED = {"overlay_manifest_sha256": "a613746c24fb2c6dd8226b59ec7dfff4a7ae3b11be5759a78645f5da0dc451fe",
            "base_manifest_sha256": "026720f406c02236aeaf5bfdc806853816323b66267f81f0e3e2dbbfe1ce7e0e",
            "source": "b115e13415be82dd5a874aecd022d408fcbfdb3b", "python": "3.12.10", "gpu": "Tesla T4"}
OVERLAY_ZIP_SHA256 = "a45eab9766e0b5cd831e98475effddf71ea66bb80adfbace0b6bf2d2c19461e7"
B2_K1 = "e7a48d8f9fa0189dbd1714771fe9f7114985bb5cfcb5c39cb125161b02736d6e"
RUN_SEALS = {"validate", "p2", "development"}
FULL = "C6_8B_full"
JOBS = [f"C6_8B_fold{f}" for f in range(1, 6)] + [FULL]
COMPONENTS = ("K", "CSCVA3", "C6", "C6_8B")
FULL_LEAKAGE = ("development_in_training_list", "development_in_caption_targets", "development_in_sampler")
REFERENCE = "R0"
TIE_ORDER = ("R1", "R2", "R3", "R4")

a43.EXPECTED = EXPECTED  # the EXP-043 archive helper checks the export identity against this module global


def verify_seals(root, audit, label):
    run = read(root / "run.json") if (root / "run.json").is_file() else None
    seals = {}
    for path in sorted(root.rglob("seal.json")):
        meta, name = read(path), path.parent.relative_to(root).as_posix()
        identity = meta["identity"]
        if path.parent.name == "bundle":
            ok = identity == {"job": FULL}
        elif name in RUN_SEALS:
            ok = identity == run | {"mode": "full"}
        else:
            spec = identity.get("job", {})
            ok = spec.get("name") == path.parent.name
            if run:
                ok &= {k: v for k, v in identity.items() if k != "job"} == {k: run[k] for k in identity if k != "job"}
        present = {p.relative_to(path.parent).as_posix() for p in path.parent.rglob("*") if p.is_file()} - {"seal.json"}
        seals[name] = bool(ok and present == set(meta["files"])
                           and all(a43.digest(path.parent / n) == d for n, d in meta["files"].items()))
        audit.require(f"{label} seal {name}", seals[name])
    return seals


def environment(root, audit):
    run = read(root / "run.json")
    for key, value in EXPECTED.items():
        audit.require(f"identity {key}", run[key] == value)
    audit.require("transformers 4.57.6", run["packages"]["transformers"] == "4.57.6")
    config = read(ROOT / "configs/exp044.json")
    audit.require("run config is the committed config", read(root / "configs_used.json")["exp044"] == config)
    validate = read(root / "validate/validate.json")
    statuses = {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v}
    audit.require("every Validate check PASS", bool(statuses) and set(statuses.values()) == {"PASS"})
    pins = config["worker_pins"]["files_sha256"] | config["worker_pins"].get("runtime_only_sha256", {})
    audit.require("worker pins equal the committed pins", validate["worker_pins"]["result"]["files_sha256"] == pins)
    for rel, value in pins.items():
        audit.require(f"worker pin {rel} equals this checkout", sha(ROOT / rel) == value)
    audit.require("two T4s", validate["gpu_list"] == [0, 1])
    return {"run": run, "validate": statuses, "worker_pins": len(pins)}, config


def jobs_audit(results, session_a, gold, dev, audit):
    status = read(results / "oof_status.json")
    audit.require("six jobs done, none failed", sorted(status["done"]) == sorted(JOBS) and not status["failed"]
                  and not status["remaining"] and not status["failed_components"])
    out = {}
    for name in JOBS:
        folder = results / "oof" / name
        train, job = read(folder / "train.json"), read(folder / "job.json")
        leak, fold = train["leakage"], int(train["leakage"]["fold"])
        prediction = pd.read_csv(folder / "heldout.csv", dtype={"painting": str, "language": str})
        if name == FULL:
            audit.require("full job leakage zero", fold == 0 and all(leak[k] == 0 for k in FULL_LEAKAGE)
                          and leak["training_paintings"] == 1571)
            audit.require("full job predicts exactly Development",
                          set(map(tuple, prediction[data.KEYS].to_numpy())) == set(map(tuple, dev[data.KEYS].to_numpy()))
                          and len(prediction) == len(dev))
        else:
            held = set(gold.loc[gold.fold.eq(fold), "painting"])
            audit.require(f"{name} leakage zero", all(leak[k] == 0 for k in a43.LEAKAGE))
            audit.require(f"{name} fold sizes", leak["held_out_paintings"] == len(held)
                          and leak["training_paintings"] == gold.painting.nunique() - len(held))
            audit.require(f"{name} held-out keys", set(prediction.painting) == held
                          and len(prediction) == int(gold.fold.eq(fold).sum()))
            mine = {p.name: sha(p) for p in folder.iterdir()}
            theirs = {p.name: sha(p) for p in (session_a / "oof" / name).iterdir()}
            audit.require(f"{name} is Session A's job byte for byte", mine == theirs)
        out[name] = {"fold": fold, "gpu": job["gpu"], "seconds": job["seconds"], "leakage": leak}
    return out


def components(results, overlay, gold, audit):
    keys = gold[data.KEYS + ["fold"]].sort_values(data.KEYS, ignore_index=True)

    def aligned(frame, column):
        return keys[data.KEYS].merge(frame[[*data.KEYS, column]], on=data.KEYS,
                                     validate="one_to_one")[column].to_numpy()

    pieces = [pd.read_csv(results / f"oof/C6_8B_fold{f}/heldout.csv") for f in range(1, 6)]
    frames = {"K": aligned(pd.read_csv(overlay / "exp043/p2/k1_k1r.csv"), "K1"),
              "CSCVA3": aligned(pd.read_csv(overlay / "exp043/p2/CSCVA3_oof.csv"), "p_positive"),
              "C6": aligned(pd.read_csv(overlay / "exp043/p2/C6_oof.csv"), "p_positive"),
              "C6_8B": a43.round6(aligned(pd.concat(pieces, ignore_index=True), "p_positive"))}
    audit.same("C6-8B OOF rebuilt from the fold jobs", float(np.abs(
        frames["C6_8B"] - aligned(pd.read_csv(results / "p2/C6_8B_oof.csv"), "p_positive")).max()), 0.)
    audit.same("K1 equals the sealed EXP-042 K1", float(np.abs(
        frames["K"] - aligned(pd.read_csv(overlay / "exp042/p2_oof.csv"), "K1")).max()), 0.)
    return keys, frames


def compose_rows(frames, config):
    out = {}
    for name, spec in config["rows"].items():
        if spec.get("nested"):
            out[name] = a43.round6(.8 * a43.round6(.75 * frames["K"] + .25 * frames["CSCVA3"]) + .2 * frames["C6"])
        else:
            out[name] = a43.round6(sum(float(spec[c]) * frames[c] for c in COMPONENTS if float(spec[c]) > 0))
    return out


def rule_decision(filtered, checks, tolerance):
    """Own implementation: best passing row, ties within the tolerance go to the earliest in the tie order."""
    passing = [n for n in TIE_ORDER if all(checks[n].values())]
    if not passing:
        return REFERENCE
    top = max(filtered[n] for n in passing)
    return next(n for n in passing if top - filtered[n] <= tolerance)


def same_comparison(label, mine, theirs, audit):
    for scope in ("full", "filtered"):
        m, t = mine[scope], theirs[scope]
        audit.same(f"{label} {scope} delta", m["delta"], t["pooled_contrast_delta"])
        audit.same(f"{label} {scope} LL delta", m["log_loss_delta"], t["log_loss_delta"])
        audit.same(f"{label} {scope} trim", m["trimmed_delta"], t["trimmed_contrast_delta"])
        for i in range(2):
            audit.same(f"{label} {scope} bootstrap {i}", m["bootstrap_95"][i], t["bootstrap_95"][i])
        for fold, value in m["fold_deltas"].items():
            audit.same(f"{label} {scope} fold {fold}", value, t["fold_deltas"][str(fold)])
        audit.require(f"{label} {scope} fold wins", m["fold_wins"] == t["fold_wins"])


def p2_audit(results, gold, keys, frames, config, audit):
    excluded, rule = config["test_like_excluded"], config["decision"]
    rows = compose_rows(frames, config)
    archived = keys[data.KEYS].merge(pd.read_csv(results / "p2/rows.csv"), on=data.KEYS, validate="one_to_one")
    for name, values in rows.items():
        audit.same(f"row {name} composition", float(np.abs(values - archived[name].to_numpy()).max()), 0.)
    joined = a43.joined_table(gold, keys, rows | {c: frames[c] for c in COMPONENTS} | {"K1": frames["K"]})
    report, p2 = read(results / "p2/report.json")["rows"], read(results / "p2/p2.json")
    systems = {}
    for scope, block in scoped(joined, excluded):
        for name in (*rows, *COMPONENTS):
            theirs = (report[scope]["systems"][name]["pooled"] if name in rows else p2["standalone"][scope][name])
            folds = (None if name not in rows else report[scope]["systems"][name]["folds"])
            mine = pooled(block, name)
            for key, value in mine.items():
                audit.same(f"P2 {scope} {name} {key}", value, theirs[key])
            per_fold = {int(f): pooled(part, name) for f, part in block.groupby("fold")}
            for fold, value in per_fold.items():
                if folds is None:
                    audit.same(f"P2 {scope} {name} fold {fold}", value["cultural_contrast"],
                               theirs["folds"][str(fold)])
                else:
                    for key in value:
                        audit.same(f"P2 {scope} {name} fold {fold} {key}", value[key], folds[str(fold)][key])
            systems.setdefault(name, {})[scope] = mine | {
                "folds": {f: v["cultural_contrast"] for f, v in per_fold.items()}}
    against, checks = {}, {}
    for name in TIE_ORDER:
        against[name] = a43.comparison(joined, name, REFERENCE, rule, excluded)
        same_comparison(f"{name}-R0", against[name],
                        {s: report[s]["comparisons"][f"{name}_minus_R0"] for s in report}, audit)
        checks[name] = a43.checks_of(against[name], rule)
        audit.require(f"{name} checks", checks[name] == p2["decision"]["checks"][name]["checks"])
    versus_k1 = {}
    for name in rows:
        versus_k1[name] = a43.comparison(joined, name, "K1", rule, excluded)
        same_comparison(f"{name}-K1", versus_k1[name],
                        {s: p2["versus_bare_k1"][s][f"{name}_minus_K1"] for s in ("full", "filtered")}, audit)
    scaling = a43.comparison(joined, "C6_8B", "C6", rule, excluded)
    same_comparison("C6_8B-C6_4B", scaling, p2["c6_8b_minus_c6_4b"], audit)
    filtered = {n: systems[n]["filtered"]["cultural_contrast"] for n in rows}
    selected = rule_decision(filtered, checks, rule["tie_tolerance"])
    audit.require("decision", selected == p2["decision"]["selected"] == read(results / "decision.json")["selected_row"]
                  == "R1" and read(results / "decision.json")["decision"] == "CHANGED")
    top = max(filtered[n] for n in TIE_ORDER if all(checks[n].values()))
    nested = []
    for held in sorted(int(f) for f in gold.fold.unique()):
        inner = joined.loc[joined.fold.ne(held)]
        inner_checks = {}
        for name in TIE_ORDER:
            record = {}
            for scope, block in scoped(inner, excluded):
                pa, pb = pooled(block, name), pooled(block, REFERENCE)
                record[scope] = {"delta": pa["cultural_contrast"] - pb["cultural_contrast"],
                                 "log_loss_delta": pa["log_loss"] - pb["log_loss"],
                                 "fold_wins": sum(pooled(p, name)["cultural_contrast"]
                                                  > pooled(p, REFERENCE)["cultural_contrast"]
                                                  for _, p in block.groupby("fold"))}
            inner_checks[name] = a43.checks_of(record, rule)
        block = inner.loc[~inner.language.isin(excluded)]
        choice = rule_decision({n: pooled(block, n)["cultural_contrast"] for n in rows}, inner_checks,
                               rule["tie_tolerance"])
        out = joined.loc[joined.fold.eq(held) & ~joined.language.isin(excluded)]
        delta = pooled(out, choice)["cultural_contrast"] - pooled(out, REFERENCE)["cultural_contrast"]
        theirs = p2["nested_crossfit"]["folds"][held - 1]
        audit.require(f"nested fold {held} choice", choice == theirs["selected_on_other_folds"])
        audit.same(f"nested fold {held} delta", delta, theirs["held_out_filtered_delta"])
        nested.append({"held_out_fold": held, "selected": choice, "delta": delta})
    mean = float(np.mean([n["delta"] for n in nested]))
    audit.same("nested mean", mean, p2["nested_crossfit"]["mean_filtered_delta"])
    from st3.exp037_diagnostics import pair_diversity
    from st3.metrics import painting_scores

    residual = {}
    for base, label, others in (("K", "vs_K", ("CSCVA3", "C6", "C6_8B")), ("C6", "vs_C6_4B", ("CSCVA3", "C6_8B"))):
        for scope, block in scoped(joined, excluded):
            scored = painting_scores(block, prediction=base)
            eligible = set(scored.loc[scored.status.eq("scored"), "painting"])
            for name in others:
                value = pair_diversity(block, [base, name], eligible)[0]["centered_residual_r"]
                audit.same(f"residual {label} {scope} {name}", value, p2["centered_residual_r"][label][scope][name])
                residual.setdefault(label, {}).setdefault(scope, {})[name] = value
    audit.require("Development unused for selection", p2["selection_uses_development"] is False
                  and read(results / "selection.json")["development_used_for_selection"] is False)
    return {"systems": systems, "against_R0": against, "checks": checks, "versus_bare_K1": versus_k1,
            "c6_8b_minus_c6_4b": scaling, "selected": selected,
            "tied_with_top": [n for n in TIE_ORDER if top - filtered[n] <= rule["tie_tolerance"]],
            "nested_crossfit": {"folds": nested, "mean_filtered_delta": mean}, "centered_residual_r": residual}


def development_audit(results, overlay, base, config, closure, audit):
    dev, gold = data.read_dev_input(base), pd.read_csv(base / "scoring/dev_gold.csv")
    scores = read(results / "development/scores.json")

    def aligned(frame, column="p_positive"):
        return dev[data.KEYS].merge(frame[[*data.KEYS, column]], on=data.KEYS, validate="one_to_one")[column].to_numpy()

    parts = {"K": aligned(pd.read_csv(overlay / "exp042/development_predictions.csv"), "K1"),
             "CSCVA3": aligned(submission.validate_archive(overlay / "exp038/CSCVA_3_submission.zip", dev)),
             "C6": aligned(submission.read_predictions(overlay / "reference/exp037_c6_standalone/predictions.csv", dev)),
             "C6_8B": aligned(pd.read_csv(results / f"oof/{FULL}/heldout.csv"))}
    columns = compose_rows(parts, config) | {"C6_8B_standalone": parts["C6_8B"]}
    frames, rebuilt = {}, {}
    scratch = closure / "tmp_zip"
    shutil.rmtree(scratch, ignore_errors=True)
    for name, column in columns.items():
        frames[name] = dev[data.KEYS].assign(p_positive=column)
        archive = results / scores["archives"][name]["zip"]
        merged = aligned(submission.validate_archive(archive, dev))
        audit.same(f"Dev {name} predictions", float(np.abs(merged - column).max()), 0.)
        audit.require(f"Dev archive hash {name}", sha(archive) == scores["archives"][name]["sha256"])
        folder = scratch / name
        folder.mkdir(parents=True)
        frames[name][submission.COLUMNS].to_csv(folder / submission.FILENAME, index=False, lineterminator="\n",
                                                float_format="%.6f")
        submission.pack(folder / submission.FILENAME, folder / "out.zip", dev)
        rebuilt[name] = {"member_identical": zip_member(folder / "out.zip") == zip_member(archive),
                         "zip_identical": sha(folder / "out.zip") == sha(archive)}
        audit.require(f"Dev {name} member rebuilt byte for byte", rebuilt[name]["member_identical"])
    shutil.rmtree(scratch, ignore_errors=True)
    references = {"K1": dev[data.KEYS].assign(p_positive=parts["K"]),
                  "C6_4B_standalone": dev[data.KEYS].assign(p_positive=parts["C6"]),
                  "B2_K1_incumbent": submission.validate_archive(overlay / "exp042/best_submission.zip", dev)}
    recomputed = science.development_scores(gold, frames | references, config["test_like_excluded"])
    for name, value in recomputed.items():
        for scope in ("full", "evaluation_like"):
            for key in ("cultural_contrast", "log_loss"):
                audit.same(f"Dev {name} {scope} {key}", value[scope][key], scores["scores"][name][scope][key])
    best = closure / "exp044_best_submission.zip"
    audit.require("best ZIP = R1 = results best", sha(best) == scores["archives"]["R1"]["sha256"]
                  == sha(results / "exp044_best_submission.zip") == read(results / "selection.json")["best_sha256"])
    audit.require("R0 member equals the B2_K1 member", sha(overlay / "exp042/best_submission.zip") == B2_K1
                  and zip_member(results / scores["archives"]["R0"]["zip"])
                  == zip_member(overlay / "exp042/best_submission.zip"))
    return {"scores": recomputed, "zips_rebuilt": rebuilt, "intervals_from_run": scores["intervals"],
            "january": scores["january"], "development_selection": scores["development_selection"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closure", type=Path, required=True)
    parser.add_argument("--overlay-zip", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="Extracted EXP-037 base dataset root")
    args = parser.parse_args()
    closure, audit = args.closure, Audit()
    for name, expected in FILES.items():
        audit.require(f"{name} hash", a43.digest(closure / name) == expected)
    import hashlib

    b64 = hashlib.sha256(base64.encodebytes((closure / "exp044_session_a.zip").read_bytes())).hexdigest()
    audit.require("Session A .b64 re-encoded from the ZIP has the reported SHA", b64.startswith(SESSION_A_B64_PREFIX))
    audit.require("overlay ZIP hash", a43.digest(args.overlay_zip) == OVERLAY_ZIP_SHA256)
    roots, exports = {}, {}
    for label in ("results", "progress", "session_a"):
        roots[label] = closure / label
        shutil.rmtree(roots[label], ignore_errors=True)
        with ZipFile(closure / f"exp044_{label}.zip") as z:
            z.extractall(roots[label])
        exports[label] = a43.verify_archive(closure / f"exp044_{label}.zip", roots[label], audit, label)
    results = roots["results"]
    seals = {label: verify_seals(root, audit, label) for label, root in roots.items()}
    audit.require("results seal coverage", set(seals["results"]) == RUN_SEALS | {"benchmark", f"oof/{FULL}/bundle"}
                  | {f"oof/{n}" for n in JOBS})
    for path in sorted(roots["progress"].rglob("*")):
        rel = path.relative_to(roots["progress"])
        if path.is_file() and rel.parts[0] in ("p2", "oof", "validate", "benchmark", "development"):
            audit.require(f"progress {rel.as_posix()} equals results", sha(path) == sha(results / rel))
    env, config = environment(results, audit)
    manifest = EXPECTED["overlay_manifest_sha256"]
    for name in ("tmp_m", "tmp_o"):
        shutil.rmtree(closure / name, ignore_errors=True)
    mounted = unpack_overlay(args.overlay_zip, closure / "tmp_m", manifest, OVERLAY_ZIP_SHA256,
                             manifest_name="exp044_manifest.json", prefix="exp044_inputs/")
    overlay = restore_overlay(mounted, manifest, EXPECTED["base_manifest_sha256"], closure / "tmp_o",
                              manifest_name="exp044_manifest.json")
    gold = pd.read_csv(overlay / "p2/pairs.csv", dtype={"painting": str, "language": str}).sort_values(
        data.KEYS, ignore_index=True)
    jobs = jobs_audit(results, roots["session_a"], gold, data.read_dev_input(args.base), audit)
    keys, frames = components(results, overlay, gold, audit)
    p2 = p2_audit(results, gold, keys, frames, config, audit)
    development = development_audit(results, overlay, args.base, config, closure, audit)
    result = {"files": {p.name: {"bytes": p.stat().st_size, "sha256": a43.digest(p)}
                        for p in sorted(closure.iterdir()) if p.is_file() and p.name != "audit.json"},
              "not_delivered": "exp044_smoke.json and exp044_session_a.b64/.json were not in the delivered files; the "
                               "smoke receipt is the one printed in notebook log (22), and the .b64 SHA was checked by "
                               "re-encoding the Session A ZIP",
              "session_a_b64_sha256": b64, "exports": exports, "seals": seals, "environment": env, "jobs": jobs,
              "p2": p2, "development": development,
              "budget": {"session_a_elapsed_seconds": read_status(closure, "exp044_progress_session_a.zip"),
                         "session_b_elapsed_seconds": read(results / "status.json")["elapsed_seconds"]},
              "decision": read(results / "decision.json")["decision"], "selected_row": p2["selected"],
              "mismatches": audit.mismatches, "largest_metric_difference": audit.largest}
    for name in ("tmp_m", "tmp_o"):
        shutil.rmtree(closure / name, ignore_errors=True)
    (closure / "audit.json").write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"mismatches": audit.mismatches[:20], "count": len(audit.mismatches), "largest": audit.largest,
                      "decision": result["decision"], "selected": p2["selected"]}, indent=1, default=float))
    return 1 if audit.mismatches else 0


def read_status(closure, name):
    with ZipFile(closure / name) as z:
        return json.loads(z.read("status.json"))["elapsed_seconds"]


if __name__ == "__main__":
    tick = time.time()
    code = main()
    print(f"audit seconds {time.time() - tick:.0f}")
    sys.exit(code)
