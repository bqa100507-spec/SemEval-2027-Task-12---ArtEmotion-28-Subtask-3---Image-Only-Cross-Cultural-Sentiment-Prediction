#!/usr/bin/env python3
"""EXP-042 worker: the V2-centred blend (K1 = FR + V2, K2 = FR + mean(E3, V2)), from reused sealed features.

Full mode: Setup -> Validate (collect-all) -> Benchmark -> V2 live Development check -> P2 evaluation ->
Full refit and Development -> Submission validation -> Export -> Release.
SMOKE_ONLY: Setup -> Validate -> Smoke (V2 load, 32 real images twice) -> exp042_smoke.json with a forecast; no
submission.

Nothing is re-extracted: E1/E2/E3 come from the sealed EXP-038 caches and V2 from the sealed EXP-041 cache, each
checked against its pinned hashes. The GPU runs only the January path: V2 split over both T4s through the unchanged
EXP-041 Backend, child process and loader, embedding the Development images live. Those embeddings must
reproduce the sealed V2 Development rows within the EXP-041 tolerance; otherwise the result is NO_GO. C2 is
recomputed on-platform and is the only decision reference.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pandas as pd

import run_exp038 as r38
import run_exp039 as r39
import run_exp041 as r41
from st3 import data, submission
from st3 import exp038 as science
from st3 import exp039 as plan39
from st3 import exp041 as plan41
from st3 import exp042 as plan
from st3.exp036_io import read, restore, sha, write
from st3.exp038_io import (BudgetStop, Clock, check_config_pins, completed, copy_verified, load_features,
                           restore_overlay, seal)

STAGES = ("Setup", "Validate", "Benchmark", "V2 live Development check", "P2 evaluation",
          "Full refit and Development", "Submission validation", "Export", "Release")
SMOKE_STAGES = ("Setup", "Validate", "Smoke")
MANIFEST = "exp042_manifest.json"
ARM = "V2"


def configs():
    return (read(ROOT / "configs/exp042.json"), read(ROOT / "configs/competition_track1.json"),
            read(ROOT / "configs/competition_neighborhood_residual.json"))


class Context(r39.Context):
    name = "exp042"
    manifest_name = MANIFEST
    config_file = "configs/exp042.json"
    script = Path(__file__)

    def __init__(self, *, interpreters=None, **kwargs):
        default = configs()
        kwargs.setdefault("config", default[0])
        kwargs.setdefault("track1", default[1])
        kwargs.setdefault("neighborhood", default[2])
        super().__init__(**kwargs)
        self.interpreters = {"main": {"python": sys.executable}} | (interpreters or {})


class ValidationFailed(r39.ValidationFailed):
    pass


def on_kaggle():
    return Path("/kaggle/working").is_dir()


# The reused caches.

def sealed_v2(ctx):
    if "v2" not in ctx.cache:
        items = r38.image_items(ctx)
        values, meta = plan.verify_cache(ctx.overlay / "exp041/features/V2", ctx.config["reuse"]["V2"]["files_sha256"],
                                         [i[0] for i in items], ctx.config["arms"][ARM]["width"])
        ctx.cache["v2"] = (values, items, meta)
    return ctx.cache["v2"]


def reference(ctx, name):
    """A reused EXP-041 file, checked against its pin."""
    path = ctx.overlay / name
    if sha(path) != ctx.config["reuse"]["V2"]["files_sha256"][name]:
        raise ValueError(f"Reused EXP-041 file differs from its pin: {name}")
    return path


def features_for(ctx):
    features = r39.features_for(ctx, plan.BASE)
    values, items, _ = sealed_v2(ctx)
    features[ARM] = r38.arm_frame(ctx, values, items)
    return features


def v2_replay(ctx, features=None):
    """The V2 head's P2 OOF and Development predictions against EXP-041's (exact required on Kaggle)."""
    from threadpoolctl import threadpool_limits

    features = features or features_for(ctx)
    pop = r38.population(ctx)
    gold, rule = pop["gold"], ctx.track1["ridge"]
    pieces = []
    tick = time.time()
    with threadpool_limits(limits=ctx.config["runtime"]["ridge_threads"]):
        for fold, held in gold.groupby("fold"):
            head, _ = science.fit_arm(ARM, gold.loc[gold.fold.ne(fold)], features, None, rule)
            keys = held[data.KEYS].reset_index(drop=True)
            pieces.append(keys.assign(V2=science.arm_probabilities(head, keys, features, None, ARM)))
        head, _ = science.fit_arm(ARM, pop["train"], features, None, rule)
        dev = pop["dev"][data.KEYS].reset_index(drop=True)
        dev = dev.assign(V2=science.arm_probabilities(head, dev, features, None, ARM))
    threshold = ctx.config["replay_tolerance"]["probability"]
    checks = plan39.replay_columns(gold, pd.concat(pieces, ignore_index=True),
                                   pd.read_csv(reference(ctx, "exp041/p2_oof.csv")), (ARM,), threshold, "V2 replay P2")
    checks += plan39.replay_columns(pop["dev"], dev, pd.read_csv(reference(ctx, "exp041/development_predictions.csv")),
                                    (ARM,), threshold, "V2 replay Development")
    exact = all(c["exact"] for c in checks)
    if on_kaggle() and not exact:
        raise ValueError(f"V2 replay is not exact on Kaggle (the same platform as EXP-041): {checks}")
    return {"checks": checks, "exact": exact, "exact_required": on_kaggle(), "seconds": time.time() - tick}


# Validate.

def stage_validate(ctx, backend, status, smoke=False):
    folder = ctx.root / "validate"
    if not smoke and completed(folder, ctx.identity, ["validate.json"]):
        ctx.log("Validate: sealed receipts verified; reusing")
        return read(folder / "validate.json")
    state = {}

    def inputs():
        pop = r38.population(ctx)
        return {"train_pairs": len(pop["train"]), "dev_pairs": len(pop["dev"]), "p2_pairs": len(pop["gold"]),
                "images": len(r38.image_items(ctx)), "overlay_files": len(pop["overlay_manifest"]["files"])}

    def sealed():
        return {arm: {"rows": len(r39.sealed_feature(ctx, arm)[0])} for arm in plan.BASE} | {
            "components": [r39.carried(ctx, n).name for n in ("p2_oof.csv", "development_predictions.csv",
                                                              "CSCVA_3_submission.zip", "incumbent_submission.zip")]}

    def reused():
        values, items, meta = sealed_v2(ctx)
        return {"rows": len(values), "width": int(values.shape[1]), "seal_sha256": sha(ctx.overlay /
                "exp041/features/V2/seal.json"), "features_sha256": meta["files"]["features.npz"]}

    def c2():
        tick = time.time()
        result = r39._c2_only(ctx)
        state["c2_seconds"] = time.time() - tick
        return result

    receipts, failures = r39.collect([
        ("pin_formats", lambda: check_config_pins(ctx.config), ()),
        ("lock_files", lambda: r41.lock_files(ctx), ()),
        ("inputs", inputs, ()),
        ("sealed_exp038", sealed, ("inputs",)),
        ("reused_v2", reused, ("inputs",)),
        ("r0_replay", lambda: {"p2": r38.r0_p2(ctx), "development": r38.r0_development(ctx),
                               "platform": r38.platform_receipt(ctx)}, ("inputs",)),
        ("c2_replay", c2, ("inputs", "sealed_exp038")),
        ("v2_replay", lambda: v2_replay(ctx), ("inputs", "sealed_exp038", "reused_v2")),
        ("gpus", backend.gpus, ()),
        ("V2_environment", lambda: r41.environment_check(ctx, backend, ARM, state.setdefault(
            "gpus", backend.gpus())), ()),
        ("V2_key_audit", lambda: r41.key_audit(ctx, ARM, backend), ("inputs",)),
        ("V2_snapshot", lambda: r41.snapshot_check(ctx, backend, ARM), ("V2_environment",)),
    ])
    receipts["c2_seconds"] = state.get("c2_seconds")
    if failures:
        write(ctx.root / "validate_failures.json", receipts)
        raise ValidationFailed(failures)
    receipts["gpu_list"] = receipts["gpus"]["result"]
    if smoke:
        write(ctx.root / "validate_smoke.json", receipts)
        return receipts
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    write(folder / "validate.json", receipts)
    seal(folder, ctx.identity)
    return receipts


# Benchmark, forecast and smoke.

def dev_items(ctx):
    """The Development images in the Evaluation-day order: sorted by image name, then fixed batches."""
    pop = r38.population(ctx)
    rows = pop["paintings"].loc[pop["paintings"].painting.isin(set(pop["dev"].painting))]
    names = dict(zip(rows.image_sha256, rows.image))
    return sorted((item for item in r38.image_items(ctx) if item[0] in names), key=lambda item: names[item[0]])


def bench(ctx, backend, gpus):
    sample = r38.benchmark_items(r38.image_items(ctx), ctx.config["smoke"]["images"], ctx.config["diagnostic_seed"])
    result = backend.bench(ARM, sample, gpus)
    r41.check_benchmark(ctx, ARM, result, gpus)
    return result | {"visible_gpus": list(gpus)}


def forecast(ctx, measured, validate):
    rate, load = measured["items_per_second"], measured["load_seconds"] + 30
    original = len(plan.original_batches(r38.image_items(ctx), {i[0] for i in dev_items(ctx)},
                                         ctx.config["chunk_items"], ctx.config["arms"][ARM]["batch"]))
    live = 2 * load + (len(dev_items(ctx)) + original) / rate
    widths = {a: ctx.config["arms"][a]["width"] for a in plan.ARMS}
    factor = sum(widths.values()) / sum(widths[a] for a in plan.BASE)
    cpu = 2.5 * validate["c2_seconds"] * factor + 600
    total = live + cpu + 600
    margin = ctx.config["budget"]["forecast_margin"]
    return {"live_check_seconds": live, "live_images": {"development": len(dev_items(ctx)), "original_batches": original},
            "cpu_seconds": cpu, "cpu_width_factor": factor, "export_seconds": 600, "total": total, "margin": margin,
            "planned_seconds": margin * total, "method": (
                "live check = two V2 loads (+30 s each) + (Development images + their original EXP-041 batches) / "
                "warm rate; CPU = 2.5 x the measured on-platform C2 replay x (total head width / C2 head width) + "
                "600 s; export 600 s; the total is multiplied by the margin")}


def evaluation_day(ctx, measured):
    images = ctx.config["evaluation_day_images"]
    seconds = measured["load_seconds"] + images / measured["items_per_second"]
    return {"images": images, "V2_seconds": seconds, "V2_load_seconds": measured["load_seconds"],
            "V2_extract_seconds": images / measured["items_per_second"],
            "excludes": "environment setup, the V2 snapshot download, and the Fixed Ridge, E3 (K2 only), CS-CVA-3 and "
                        "C6 steps (docs/exp042_evaluation.md)"}


def stage_benchmark(ctx, backend, status, validate):
    folder = ctx.root / "benchmark"
    if not completed(folder, ctx.identity, ["benchmark.json"]):
        measured = bench(ctx, backend, validate["gpu_list"])
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        write(folder / "benchmark.json", {"V2": measured, "evaluation_day": evaluation_day(ctx, measured)})
        seal(folder, ctx.identity)
    measured = read(folder / "benchmark.json")["V2"]
    budget = forecast(ctx, measured, validate)
    remaining = ctx.clock.remaining()
    budget |= {"remaining_seconds": remaining, "fits": budget["planned_seconds"] <= remaining}
    write(ctx.root / "budget_plan.json", budget)
    return budget


def stage_smoke(ctx, backend, status, validate):
    measured = bench(ctx, backend, validate["gpu_list"])
    elapsed = time.time() - ctx.clock.started
    session = ctx.clock.work_deadline() - ctx.clock.started
    budget = forecast(ctx, measured, validate)
    planned = elapsed + budget["planned_seconds"]
    result = {"mode": "SMOKE_ONLY", "submission_produced": False, "gpus": validate["gpu_list"],
              "validate": {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v},
              "replays": {k: validate[k]["result"] for k in ("v2_replay", "reused_v2")},
              "key_audit": validate["V2_key_audit"]["result"], "environment": validate["V2_environment"]["result"],
              "measured": measured, "evaluation_day": evaluation_day(ctx, measured),
              "forecast": budget | {"before_live_check_seconds": elapsed, "planned_run_seconds": planned,
                                    "session_seconds": session, "fits_session": planned <= session}}
    write(ctx.output / f"{ctx.name}_smoke.json", result)
    return result


# The January path, live.

def stage_live(ctx, backend, status, validate, budget):
    """V2 live on the Development images, against the sealed rows (owner decision, 2026-12-02).

    Decides: each Development image inside its original EXP-041 batch must reproduce its sealed row within the
    tolerance; a mismatch or a failure is NO_GO. Reported only: the same images in Evaluation-day batches (only
    themselves, by image name, batch 4); their features are kept for the Development Contrast effect.
    """
    folder = ctx.root / "live"
    if completed(folder, ctx.identity, ["live.json"]):
        return read(folder / "live.json")
    if not budget["fits"]:
        result = {"passed": False, "reason": (
            f"FORECAST_EXCEEDS_ALLOWANCE: planned {budget['planned_seconds']:.0f}s > remaining "
            f"{budget['remaining_seconds']:.0f}s; stopped before the live check (protocol not shrunk)")}
        status.piece("V2_live", "NOT_RUN", result["reason"])
        return result
    values, items, _ = sealed_v2(ctx)
    row = {item[0]: i for i, item in enumerate(items)}
    tolerance = ctx.config["live_check"]["maximum_abs_difference"]
    gpus = validate["gpu_list"]
    result = {"tolerance": tolerance}
    kept = {}
    for name, chosen in (("original_batches", plan.original_batches(items, {i[0] for i in dev_items(ctx)},
                                                                    ctx.config["chunk_items"],
                                                                    ctx.config["arms"][ARM]["batch"])),
                         ("evaluation_day_batches", dev_items(ctx))):
        target = ctx.root / "tmp_live" / name
        r41.clean_unsealed(target)
        identity = ctx.identity | {"live_check": name, "spec": ctx.config["arms"][ARM]}
        tick = time.time()
        try:
            backend.extract(ARM, chosen, target, identity, ctx.clock.work_deadline(), gpus)
            live = load_features(target, identity, [i[0] for i in chosen])
        except TimeoutError:
            raise
        except Exception as error:  # The January path failing is a reported NO_GO, never a crash.
            if name == "original_batches":
                result |= {"passed": False, "reason": f"LIVE_CHECK_FAILED: {type(error).__name__}: {error}"}
                break
            result[name] = {"failed": f"{type(error).__name__}: {error}"}
            continue
        dev = {i[0] for i in dev_items(ctx)}
        keep = [k for k, (digest, _) in enumerate(chosen) if digest in dev]
        sealed = values[[row[chosen[k][0]] for k in keep]]
        result[name] = plan.compare_features(live[keep], sealed, tolerance) | {
            "images_embedded": len(chosen), "seconds": time.time() - tick}
        kept[name] = (live[keep], [chosen[k][0] for k in keep])
        if name == "original_batches":
            result["passed"] = result[name]["passed"]
            if not result["passed"]:
                result["reason"] = (f"LIVE_FEATURE_MISMATCH: max |difference| "
                                    f"{result[name]['max_abs_difference']:.3g} > {tolerance}")
    if "evaluation_day_batches" in result and "failed" not in result["evaluation_day_batches"]:
        result["evaluation_day_batches"]["passed"] = None  # Report only; judged by its Contrast effect.
        result["evaluation_day_batches"]["within_tolerance"] = (
            result["evaluation_day_batches"]["max_abs_difference"] <= tolerance)
    result["role"] = {"original_batches": "decides (each Development image inside its original EXP-041 batch)",
                      "evaluation_day_batches": "report only (Development images only, sorted by image name, "
                                                "batch 4); judged by its Development Contrast effect"}
    status.piece("V2_live", "PASS" if result.get("passed") else "FAILED", result.get("reason"))
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    if "evaluation_day_batches" in kept:
        values_, keys_ = kept["evaluation_day_batches"]
        import numpy as np

        np.savez(folder / "evaluation_day_features.npz", keys=np.asarray(keys_, dtype=str), values=values_)
    write(folder / "live.json", result)
    seal(folder, ctx.identity)
    return result


def evaluation_day_effect(ctx, live, heads, banks, features, frame):
    """Development Contrast of K1, K2, B2(K1), B2(K2) when the Evaluation-day-batch V2 features replace the
    sealed ones (the trained heads and banks stay as they are). Report only; >= the threshold raises a flag."""
    import numpy as np

    path = ctx.root / "live/evaluation_day_features.npz"
    if not path.is_file():
        return {"available": False, "reason": live.get("reason") or "no Evaluation-day features"}
    pop = r38.population(ctx)
    dev = pop["dev"]
    with np.load(path, allow_pickle=False) as saved:
        keys, values = saved["keys"].tolist(), saved["values"]
    digest = pop["paintings"].set_index("painting").image_sha256
    position = {k: i for i, k in enumerate(keys)}
    swapped = dict(features)
    replaced = features[ARM].copy()
    for painting in sorted(dev.painting.unique()):
        replaced.loc[painting] = values[position[digest[painting]]]
    swapped[ARM] = replaced
    candidates = {name: plan.CANDIDATES[name] for name in ("C2", *plan.SELECTABLE)}
    visual = science.spaces(swapped, candidates)
    live_frame, _ = science.development_predictions(heads, banks, visual, dev[data.KEYS], swapped, None, candidates,
                                                    ctx.neighborhood)
    cscva3, c6 = r39.components(ctx)
    gold = pd.read_csv(ctx.base / "scoring/dev_gold.csv")
    out, worst = {}, 0.
    for label, source in (("sealed", frame), ("evaluation_day", live_frame)):
        bases = {name: science.system_frame(source, name) for name in plan.SELECTABLE}
        systems = {name: science.canonical(f, dev) for name, f in bases.items()} | science.blends(
            bases, {"cscva3": cscva3}, c6, dev, ctx.config)
        out[label] = science.development_scores(gold, systems, ctx.config["test_like_excluded"])
    deltas = {}
    for name in out["sealed"]:
        if name.startswith("B1_"):
            continue
        deltas[name] = {scope: out["evaluation_day"][name][scope]["cultural_contrast"]
                        - out["sealed"][name][scope]["cultural_contrast"] for scope in ("full", "evaluation_like")}
        worst = max(worst, *map(abs, deltas[name].values()))
    threshold = ctx.config["live_check"]["evaluation_day_batches"]["negligible_below"]
    aligned = live_frame[data.KEYS].merge(frame, on=data.KEYS, validate="one_to_one")
    probabilities = float(max((live_frame[n].to_numpy() - aligned[n].to_numpy()).__abs__().max()
                              for n in plan.SELECTABLE))
    return {"available": True, "contrast_delta": deltas, "max_abs_contrast_delta": worst,
            "max_abs_probability_delta": probabilities, "threshold": threshold,
            "negligible": worst < threshold, "warning": worst >= threshold,
            "note": "report only; a warning never blocks the decision. Evaluation day fixes the order (image name) "
                    "and the batch size (4)."}


# P2, Development, submissions.

def evaluate(ctx, features):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=ctx.config["runtime"]["ridge_threads"]):
        return science.evaluate_p2(r38.population(ctx)["gold"], features, None, plan.ARMS,
                                   ctx.config | {"candidates": plan.CANDIDATES}, ctx.track1, ctx.neighborhood,
                                   ctx.refs["track1_inner_oof_sha256"], log=ctx.log)


def stage_p2(ctx, status, live):
    folder = ctx.root / "p2"
    if completed(folder, ctx.identity, ["oof.csv", "metrics.json", "gates.json"]):
        return read(folder / "gates.json")
    gold = r38.population(ctx)["gold"]
    tick = time.time()
    features = features_for(ctx)
    frame, parts, r0, receipts, _ = evaluate(ctx, features)
    replay = r38.p2_replay(ctx, parts, r0)
    c2_checks = r39.c2_p2_checks(ctx, frame)
    v2_checks = plan39.replay_columns(gold, frame, pd.read_csv(reference(ctx, "exp041/p2_oof.csv")), (ARM,),
                                      ctx.config["replay_tolerance"]["probability"], "V2 replay in P2")
    systems = ["R0_fixed", "R0_corrected", *plan.ARMS, *[f"{c}_mix" for c in plan.CANDIDATES], *plan.CANDIDATES]
    # The decision reference is the C2 recomputed in this run; the archived CSV is replay-only.
    report, paintings, _ = science.p2_report(gold, frame, systems, {}, ctx.config)
    decisions = plan.decide(report, ctx.config["gate"])
    p2_selected = plan.select(decisions, ctx.config["gate"]["tie_tolerance"])
    selected = p2_selected if live.get("passed") else None
    diagnostics, languages, painting_deltas = science.p2_diagnostics(gold, frame, plan.ARMS, plan.CANDIDATES,
                                                                     ctx.config)
    diagnostics["diversity"] = plan41.diversity(gold, frame, plan.ARMS, ctx.config)
    deltas = plan41.language_deltas(gold, frame, ["K1", "K2", "M0", ARM], excluded=ctx.config["test_like_excluded"])
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name, table in (("oof.csv", frame), ("components.csv", parts)):
        table.to_csv(folder / name, index=False, lineterminator="\n", float_format="%.6f")
    for name, table in (("painting_contrast.csv", paintings), ("painting_deltas.csv", painting_deltas),
                        ("language_metrics.csv", languages), ("language_deltas.csv", deltas)):
        table.to_csv(folder / name, index=False, lineterminator="\n")
    write(folder / "metrics.json", {"report": report, "replay": replay, "c2_replay": c2_checks, "v2_replay": v2_checks,
                                    "fold_receipts": receipts, "arms": list(plan.ARMS),
                                    "candidates": {k: list(v) for k, v in plan.CANDIDATES.items()},
                                    "gate_reference": "on-platform C2 recomputed in this run from the sealed "
                                                      "EXP-038 features; the archived CSV is replay-only",
                                    "seconds": time.time() - tick})
    write(folder / "diagnostics.json", diagnostics)
    reason = None if selected or not p2_selected else live.get("reason")
    write(folder / "gates.json", {"gates": decisions, "M0": plan.diagnostic(report), "p2_selected": p2_selected,
                                  "selected": selected, "decision": "ACCEPTED" if selected else "NO_GO",
                                  "live_check": {"passed": live.get("passed"), "reason": live.get("reason")},
                                  "reason": reason})
    seal(folder, ctx.identity)
    return read(folder / "gates.json")


def stage_development(ctx, status, gates):
    folder = ctx.root / "development"
    if completed(folder, ctx.identity, ["scores.json", "predictions.csv"]):
        return read(folder / "scores.json")
    pop = r38.population(ctx)
    dev = pop["dev"]
    features = features_for(ctx)
    frame, heads, banks, info = r39.c2_development(ctx, features, plan.ARMS, plan.CANDIDATES)
    replay = r38.replay_development(ctx, frame)
    c2_checks = r39.c2_development_checks(ctx, frame)
    v2_checks = plan39.replay_columns(dev, frame, pd.read_csv(reference(ctx, "exp041/development_predictions.csv")),
                                      (ARM,), ctx.config["replay_tolerance"]["probability"], "V2 replay Development")
    live = read(ctx.root / "live/live.json") if (ctx.root / "live/live.json").is_file() else {}
    effect = evaluation_day_effect(ctx, live, heads, banks, features, frame)
    if effect.get("warning"):
        status.piece("V2_evaluation_day_batches", "WARNING",
                     f"Development Contrast moves by {effect['max_abs_contrast_delta']:.4f} >= {effect['threshold']}")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    frame.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
    cscva3, c6 = r39.components(ctx)
    standalone = {name: science.system_frame(frame, name) for name in
                  ["R0_fixed", "R0_corrected", *plan.ARMS, *[f"{c}_mix" for c in plan.CANDIDATES], *plan.CANDIDATES]}
    bases = {name: standalone[name] for name in ("C2", *plan.SELECTABLE)}
    composed = science.blends(bases, {"cscva3": cscva3}, c6, dev, ctx.config)
    archives = {}
    for name, prediction in (standalone | composed).items():
        archive = r38.write_submission(science.canonical(prediction, dev), dev, folder / "submissions",
                                       f"{ctx.name}_{name}_submission")
        used = r41.arms_in(name, plan.CANDIDATES, plan.ARMS)
        archives[name] = {"zip": archive.relative_to(ctx.root).as_posix(), "sha256": sha(archive), "arms": used,
                          "eligibility": ctx.config["eligibility"]["unconfirmed_label"],
                          "flagged_licenses": plan41.licenses(ctx.config, used),
                          "uses_cscva3_and_c6": name.startswith(("B1_", "B2_"))}
    gold = pd.read_csv(ctx.base / "scoring/dev_gold.csv")
    canonical = {name: submission.validate_archive(ctx.root / item["zip"], dev) for name, item in archives.items()}
    incumbent = submission.validate_archive(r39.carried(ctx, "incumbent_submission.zip"), dev)
    scores = science.development_scores(gold, canonical | {"incumbent": incumbent}, ctx.config["test_like_excluded"])
    intervals = science.development_intervals(gold, {k: canonical[k] for k in ("B2_K1_cscva3", "B2_K2_cscva3")},
                                              {"incumbent": incumbent}, ctx.config["test_like_excluded"],
                                              ctx.config["diagnostic_seed"])
    r38.save_bundle(folder / "bundle", heads, banks, features, sorted(pop["train"].painting.unique()),
                    plan.CANDIDATES, ctx)
    write(folder / "scores.json", {"scores": scores, "intervals": intervals, "archives": archives, "replay": replay,
                                   "c2_replay": c2_checks, "v2_replay": v2_checks, "fit": info,
                                   "evaluation_day_effect": effect,
                                   "dependencies": ctx.config["dependencies"],
                                   "development_selection": "none; Development is reporting only"})
    seal(folder, ctx.identity)
    return read(folder / "scores.json")


def stage_submissions(ctx, gates, scores):
    dev = r38.population(ctx)["dev"]
    for name, item in scores["archives"].items():
        if sha(ctx.root / item["zip"]) != item["sha256"]:
            raise ValueError(f"Submission archive changed: {name}")
        frame = submission.validate_archive(ctx.root / item["zip"], dev)
        if not frame[data.KEYS].equals(dev[data.KEYS]):
            raise ValueError(f"{name} key order differs")
    selected = gates["selected"]
    best = ctx.root / f"{ctx.name}_best_submission.zip"
    if selected:
        name = f"B2_{selected}_cscva3"
        source, used = ctx.root / scores["archives"][name]["zip"], scores["archives"][name]["arms"]
        recipe = {"decision": "ACCEPTED", "selected_candidate": selected, "submission": name,
                  "formula": f"round6(0.80 * round6(0.75 * {selected} + 0.25 * CS-CVA-3) + 0.20 * C6)"}
    else:
        source, used = r39.carried(ctx, "incumbent_submission.zip"), list(plan.BASE)
        recipe = {"decision": "NO_GO", "selected_candidate": None, "submission": "EXP038_incumbent",
                  "formula": "byte-identical EXP-038 incumbent B2_C2_cscva3",
                  "reason": gates["reason"] or "No EXP-042 candidate was accepted against on-platform C2."}
    copy_verified(source, best)
    submission.validate_archive(best, dev)
    if not selected and sha(best) != ctx.refs["exp038_carried_sha256"]["incumbent_zip"]:
        raise ValueError("NO_GO best ZIP is not byte-identical to the EXP-038 incumbent")
    selection = recipe | {"coefficients": ctx.config["blends"] | ctx.config["mix"], "best_sha256": sha(best),
                          "arms": used, "flagged_licenses": plan41.licenses(ctx.config, used),
                          "dependencies": ctx.config["dependencies"],
                          "components_sha256": {"CSCVA_3": ctx.refs["exp038_carried_sha256"]["cscva3_zip"],
                                                "C6": ctx.refs["exp037_c6_standalone_csv_sha256"]},
                          "eligibility": ctx.config["eligibility"]["unconfirmed_label"],
                          "development_used_for_selection": False}
    decision = {"decision": recipe["decision"], "selected": selected, "p2_selected": gates["p2_selected"],
                "gates": gates["gates"], "M0": gates["M0"], "live_check": gates["live_check"],
                "reason": recipe.get("reason"), "rule": ctx.config["gate"],
                "selection_rule": "highest filtered P2 Contrast among accepted; within 0.0005 K1",
                "pieces": read(ctx.root / "status.json")["pieces"]}
    write(ctx.root / "decision.json", decision)
    write(ctx.root / "selection.json", selection)
    return decision, selection


def run_pipeline(ctx, backend, smoke=False):
    ctx.root.mkdir(parents=True, exist_ok=True)
    success = ctx.output / f"{ctx.name}_SUCCESS.json"
    if success.exists():
        success.unlink()
    status = r38.Status(ctx)
    outcome = None
    stages = SMOKE_STAGES if smoke else STAGES
    try:
        status.begin(stages[0])
        r38.stage_setup(ctx, backend, status)
        ctx.identity |= {"mode": "smoke" if smoke else "full"}
        status.done(stages[0])
        status.begin(stages[1])
        validate = stage_validate(ctx, backend, status, smoke)
        status.done(stages[1])
        status.begin(stages[2])
        if smoke:
            result = stage_smoke(ctx, backend, status, validate)
            status.done(stages[2])
            status.state |= {"state": "SMOKE_COMPLETE", "submission_produced": False}
            status.save()
            outcome = "SMOKE"
            return result
        r38.progress(ctx)
        budget = stage_benchmark(ctx, backend, status, validate)
        status.done(stages[2])
        status.begin(stages[3])
        live = stage_live(ctx, backend, status, validate, budget)
        status.done(stages[3])
        r38.progress(ctx)
        status.begin(stages[4])
        gates = stage_p2(ctx, status, live)
        status.done(stages[4])
        r38.progress(ctx)
        status.begin(stages[5])
        scores = stage_development(ctx, status, gates)
        status.done(stages[5])
        status.begin(stages[6])
        decision, selection = stage_submissions(ctx, gates, scores)
        status.done(stages[6])
        status.begin(stages[7])
        status.state["state"] = "EXPORTING"
        status.save()
        digests = r38.stage_export(ctx, scores, decision)
        status.done(stages[7])
        status.begin(stages[8])
        status.state |= {"state": "COMPLETE", "decision": decision["decision"], "selected": decision["selected"]}
        status.save()
        write(success, {"decision": decision["decision"], "selected": decision["selected"],
                        "best_sha256": selection["best_sha256"], "exports": digests})
        status.done(stages[8])
        outcome = "COMPLETE"
        return decision
    except BaseException as error:
        resumable = isinstance(error, TimeoutError) and not isinstance(error, BudgetStop)
        status.state |= {"state": "RESUMABLE_STOP" if resumable else "FAILED",
                         "reason": f"{type(error).__name__}: {error}", "failures": getattr(error, "failures", None)}
        status.save()
        try:
            r38.progress(ctx)
        finally:
            r38.diagnostic(ctx, status, error)
        raise
    finally:
        if outcome != "COMPLETE" and success.exists():
            success.unlink()


# The EXP-041 Backend, unchanged (V2 runs in the main interpreter through scripts/exp041_child.py).

Backend = r41.Backend


def cpu_validate(args):
    """Every CPU integrity check (no downloads, no GPU), including the reused caches and the V2 replay."""
    args.output.mkdir(parents=True, exist_ok=True)
    overlay = restore_overlay(args.overlay, args.overlay_sha, args.base_sha, args.output / "tmp_overlay_restored",
                              manifest_name=MANIFEST)
    ctx = Context(base=args.base, overlay=overlay, root=args.output, output=args.output, base_sha=args.base_sha,
                  overlay_sha=args.overlay_sha, clock=Clock(time.time(), 10, 0))
    ctx.identity = {"cpu_validate": True}
    receipts, failures = r39.collect([
        ("pin_formats", lambda: check_config_pins(ctx.config), ()),
        ("lock_files", lambda: r41.lock_files(ctx), ()),
        ("inputs", lambda: len(r38.population(ctx)["gold"]), ()),
        ("sealed_exp038", lambda: {arm: len(r39.sealed_feature(ctx, arm)[0]) for arm in plan.BASE}, ("inputs",)),
        ("reused_v2", lambda: len(sealed_v2(ctx)[0]), ("inputs",)),
        ("V2_key_audit", lambda: r41.key_audit(ctx, ARM), ()),
        ("r0_replay", lambda: {"p2": r38.r0_p2(ctx), "development": r38.r0_development(ctx)}, ("inputs",)),
        ("c2_replay", lambda: r39._c2_only(ctx), ("inputs", "sealed_exp038")),
        ("v2_replay", lambda: v2_replay(ctx), ("inputs", "sealed_exp038", "reused_v2")),
    ])
    checks = []
    for name in ("r0_replay", "c2_replay", "v2_replay"):
        result = receipts.get(name, {}).get("result") or {}
        for part in (result.get("p2", {}), result.get("development", {}), result):
            checks += part.get("checks", []) if isinstance(part, dict) else []
    v2 = (receipts.get("v2_replay") or {}).get("result") or {}
    summary = {"status": "FAIL" if failures else "PASS", "failures": failures, "checks": len(checks),
               "key_audit": (receipts.get("V2_key_audit") or {}).get("result"),
               "reused_v2_rows": (receipts.get("reused_v2") or {}).get("result"),
               "v2_replay_exact": v2.get("exact"),
               "v2_replay_max_abs_difference": max((c["max_abs_difference"] for c in v2.get("checks", [])), default=None),
               "exact": bool(checks) and all(c["exact"] for c in checks),
               "max_ratio_to_threshold": max((c["max_abs_difference"] / c["threshold"] for c in checks), default=None),
               "platform": r38.platform_receipt(ctx)}
    write(args.output / "cpu_validate.json", {"summary": summary, "receipts": receipts})
    print(json.dumps(summary, indent=1))
    return 1 if failures else 0


def build_run(args):
    clock = Clock(args.started, args.hours, configs()[0]["budget"]["persistence_reserve_seconds"])
    ctx = Context(base=args.base, overlay=args.overlay, root=args.output / "exp042_run", output=args.output,
                  base_sha=args.base_sha, overlay_sha=args.overlay_sha, clock=clock, snapshots={},
                  interpreters=r41.load_interpreters(args.interpreters))
    if args.resume:
        ctx.root.mkdir(parents=True, exist_ok=True)
        if any(ctx.root.iterdir()):
            raise ValueError("Resume needs a fresh /kaggle/working/exp042_run")
        restore(args.resume, ctx.root, args.overlay_sha)
    return ctx, Backend(ctx)


def run(args):
    if args.entrypoint_dry_run:
        return entrypoint_dry_run(args)
    ctx, backend = build_run(args)
    run_pipeline(ctx, backend, smoke=args.smoke)


def entrypoint_dry_run(args):
    """Checklist item 11: the real ``run --smoke`` entrypoint with the real Backend, through Setup -> Validate ->
    Smoke and then the full run's Benchmark. Stubs only nvidia-smi, the snapshot fetch, the package probe and the
    child bodies (still real subprocesses). Raises on any failure; writes entrypoint_dry_run.json."""
    import entrypoint_dry_run as dry

    output = args.output
    if output.exists() and any(output.iterdir()):
        raise ValueError("--output must be empty for the entrypoint dry run")
    output.mkdir(parents=True, exist_ok=True)
    tick = time.time()
    overlay = restore_overlay(args.overlay, args.overlay_sha, args.base_sha, output / "tmp_overlay_restored",
                              manifest_name=MANIFEST)
    table = {name: {"python": sys.executable, "env": {"EXP041_DRY_RUN_ENVIRONMENT": name}}
             for name in configs()[0]["environments"]}
    write(output / "tmp_interpreters.json", table)
    args = argparse.Namespace(**(vars(args) | {"overlay": overlay, "smoke": True, "started": time.time(),
                                               "interpreters": output / "tmp_interpreters.json"}))
    ctx, backend = build_run(args)
    calls_dir, record = output / "tmp_dry_run_child_calls", []
    child = {"calls": str(calls_dir), "keys": str(overlay / "keys"), "environments": ctx.config["environments"]}
    arms = ctx.config["arms"]
    with dry.process_boundary(output, dry.audited_keys(overlay, arms), record, child=child):
        smoke = run_pipeline(ctx, backend, smoke=True)
        validate = read(ctx.root / "validate_smoke.json")
        status = read(ctx.root / "status.json")
        budget = stage_benchmark(ctx, backend, r38.Status(ctx), validate)
    calls = [read(path) for path in sorted(calls_dir.glob("*.json"))]
    problems = []
    if status["state"] != "SMOKE_COMPLETE" or status["completed_stages"] != list(SMOKE_STAGES):
        problems.append(f"smoke pipeline state {status['state']} {status.get('completed_stages')}")
    bad = {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v and v["status"] != "PASS"}
    if bad:
        problems.append(f"Validate not PASS: {bad}")
    commands = sorted((c["arm"], c["command"], c["environment"], c["visible_devices"]) for c in calls)
    gpus = ",".join(map(str, validate["gpu_list"]))
    expected = sorted([(ARM, "probe", "main", ""), (ARM, "bench", "main", gpus), (ARM, "bench", "main", gpus)])
    if commands != expected:
        problems.append(f"child calls {commands} != {expected}")
    if not (output / "exp042_smoke.json").is_file() or list(output.glob("*submission*.zip")):
        problems.append("smoke report missing or a submission was written")
    receipt = {"status": "FAIL" if problems else "PASS", "problems": problems, "seconds": time.time() - tick,
               "entrypoint": "run_exp042.py run --smoke (build_run -> run_pipeline) + stage_benchmark",
               "backend_class": f"{type(backend).__module__}.{type(backend).__qualname__}",
               "stages_completed": status["completed_stages"] + ["Benchmark"], "gpus": validate["gpu_list"],
               "validate": {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v},
               "v2_replay": validate["v2_replay"]["result"], "child_calls": calls,
               "forecast": {k: budget[k] for k in ("planned_seconds", "fits", "live_images")},
               "smoke_forecast_fits_session": smoke["forecast"]["fits_session"],
               "stubs": sorted({r["stub"] for r in record}), "stub_calls": len(record),
               "overlay_manifest_sha256": args.overlay_sha, "base_manifest_sha256": args.base_sha,
               "platform": r38.platform_receipt(ctx)}
    write(output / "entrypoint_dry_run.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("status", "problems", "backend_class", "stages_completed", "gpus")},
                     indent=1))
    if problems:
        raise RuntimeError(f"Entrypoint dry run failed: {problems}")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    v, p = sub.add_parser("cpu-validate"), sub.add_parser("run")
    for command in (v, p):
        for name in ("base", "overlay", "output"):
            command.add_argument(f"--{name}", type=Path, required=True)
        for name in ("base-sha", "overlay-sha"):
            command.add_argument(f"--{name}", required=True)
        command.add_argument("--interpreters", type=Path, help="Interpreter table written by the launcher")
    p.add_argument("--started", type=float, required=True)
    p.add_argument("--hours", type=float, default=10.5)
    p.add_argument("--resume", type=Path)
    p.add_argument("--smoke", action="store_true", help="SMOKE_ONLY: no live check, no submission")
    p.add_argument("--entrypoint-dry-run", action="store_true",
                   help="Checklist item 11: the real run --smoke entrypoint with a stubbed process boundary; "
                        "--overlay is the mounted (unrestored) overlay")
    args = parser.parse_args()
    result = {"run": run, "cpu-validate": cpu_validate}[args.command](args)
    if isinstance(result, int):
        sys.exit(result)


if __name__ == "__main__":
    main()
