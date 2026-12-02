#!/usr/bin/env python3
"""EXP-041 worker: a multi-family frozen VLM-embedding ensemble on the C2 recipe (score-first).

Full mode: Setup -> Validate (collect-all) -> Benchmark -> Feature extraction (sealed chunks, resumable) ->
P2 evaluation -> Full refit and Development -> Submission validation -> Export -> Release.
SMOKE_ONLY: Setup -> Validate -> Smoke (every arm: load, 32 real images twice) -> exp041_smoke.json with a
full-run forecast; no submission.

V1-V4 are optional. An arm whose environment, snapshot, key audit, benchmark, extraction or ridge fit fails is
FAILED_OPTIONAL, and the candidates use the arms that remain. Each arm runs in its own pinned interpreter as a
child process (scripts/exp041_child.py): single-GPU arms run as a queue with one child per GPU, then V2 uses
both GPUs alone. A session timeout is a resumable stop, never a dropped arm.

The EXP-038/039 workers are the library (population, sealed caches, R0/C2 replays, bundles, export). C2 is
recomputed on-platform from the sealed EXP-038 features and is the only decision reference.
"""

import argparse
import contextlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pandas as pd

import run_exp038 as r38
import run_exp039 as r39
import run_exp040 as r40
from make_exp041_config import text_sha
from st3 import data, submission
from st3 import exp038 as science
from st3 import exp041 as plan
from st3 import exp041_gpu as gpu
from st3 import key_audit as ka
from st3.exp036_io import read, restore, sha, write
from st3.exp038_gpu import git_blob_sha1
from st3.exp038_io import (BudgetStop, Clock, check_config_pins, completed, copy_verified, exportable, load_features,
                           publish, restore_overlay, seal)

STAGES = ("Setup", "Validate", "Benchmark", "Feature extraction", "P2 evaluation", "Full refit and Development",
          "Submission validation", "Export", "Release")
SMOKE_STAGES = ("Setup", "Validate", "Smoke")
MANIFEST = "exp041_manifest.json"
CHILD = ROOT / "scripts/exp041_child.py"
QUICK_LIMIT, BENCH_LIMIT = 900, 2700  # Seconds for a probe or audit child, and for one arm's benchmark child.
DOWNLOAD_RATE = 8e7  # Conservative bytes/s for a repeated download plus its hash check, for the forecast only.


def configs():
    return (read(ROOT / "configs/exp041.json"), read(ROOT / "configs/competition_track1.json"),
            read(ROOT / "configs/competition_neighborhood_residual.json"))


class Context(r39.Context):
    name = "exp041"
    manifest_name = MANIFEST
    config_file = "configs/exp041.json"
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


def spec(ctx, arm):
    return ctx.config["arms"][arm]


def is_split(ctx, arm):
    return spec(ctx, arm)["placement"] == "two_gpu"


def identity_for(ctx, arm):
    environment = spec(ctx, arm)["environment"]
    return ctx.identity | {"arm": arm, "spec": spec(ctx, arm), "chunk_items": ctx.config["chunk_items"],
                           "environment": ctx.config["environments"][environment]}


def feature_folder(ctx, arm):
    return ctx.root / "features" / arm


def features_for(ctx, arms):
    features = r39.features_for(ctx, plan.BASE)
    images = r38.image_items(ctx)
    for arm in arms:
        if arm in plan.NEW:
            values = load_features(feature_folder(ctx, arm), identity_for(ctx, arm), [i[0] for i in images])
            features[arm] = r38.arm_frame(ctx, values, images)
    return features


# Validate: the mandatory checks are collected and stop the run together; arm checks only disable their arm.

def lock_files(ctx):
    for name, environment in ctx.config["environments"].items():
        for file, expected in environment["lock_text_sha256"].items():
            if text_sha(ROOT / file) != expected:
                raise ValueError(f"The {name} environment lock differs from its pin: {file}")
    return sorted(ctx.config["environments"])


def audit_folder(ctx, arm):
    """The arm's pinned code and config in the overlay; every file must match its pinned git blob."""
    folder = ctx.overlay / "keys" / arm
    files = sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    if not files:
        raise ValueError(f"{arm} has no audit files")
    for path in files:
        name = path.relative_to(folder).as_posix()
        if git_blob_sha1(path) != spec(ctx, arm)["metadata_git_blobs"].get(name):
            raise ValueError(f"{arm} audit file differs from its pinned git blob: {name}")
    return folder


def recorded_keys(ctx, arm, kind):
    path = ctx.overlay / "keys" / f"{arm}_{kind}_keys.json"
    return read(path) if path.is_file() else None


def key_audit(ctx, arm, backend=None):
    """Checkpoint names against the exact class the arm loads (checklist item 8).

    Remote-code classes are compared with the names recorded in their own environment. When that environment
    is available here, they are also rebuilt live, and the result must equal the record.
    """
    arm_spec, folder = spec(ctx, arm), audit_folder(ctx, arm)
    checkpoint = recorded_keys(ctx, arm, "checkpoint")
    if arm_spec["kind"] not in gpu.REMOTE_KINDS:
        config = read(folder / "config.json")
        class_keys, tied = ka.qwen_class_keys(config)
        receipt = ka.require(ka.audit(checkpoint, class_keys, config, tied), arm) | {"live": True}
    else:
        recorded = recorded_keys(ctx, arm, "class")
        pinned = ctx.config["environments"][arm_spec["environment"]]["packages"]["transformers"]
        if recorded["transformers"] != pinned:
            raise ValueError(f"{arm} class names were recorded with transformers {recorded['transformers']}")
        receipt = plan.require_audit(plan.audit_names(checkpoint, recorded, gpu.convert_keys), arm)
        if recorded.get("adapter_keys") != recorded_keys(ctx, arm, "adapter"):
            raise ValueError(f"{arm} adapter names differ from the class's adapter names")
        receipt |= {"adapter_keys": len(recorded.get("adapter_keys") or ()), "live": False}
        if backend is not None:
            live = backend.audit(arm, folder)
            if live != recorded:
                different = sorted(k for k in recorded.keys() | live.keys() if recorded.get(k) != live.get(k))
                raise ValueError(f"{arm} live class audit differs from its record: {different}")
            receipt["live"] = True
    return receipt | {"model": arm_spec["model"], "revision": arm_spec["revision"]}


def snapshot_check(ctx, backend, arm):
    """Download (or reuse) and hash the pinned snapshot; its tensor names must be the audited ones."""
    with backend.using(arm) as directory:
        if ka.snapshot_keys(directory) != sorted(recorded_keys(ctx, arm, "checkpoint")):
            raise ValueError(f"{arm} downloaded tensor names differ from the audited list")
        adapters = recorded_keys(ctx, arm, "adapter")
        if adapters is not None and \
                gpu.safetensors_keys(Path(directory) / "adapters/adapter_model.safetensors") != adapters:
            raise ValueError(f"{arm} downloaded adapter names differ from the audited list")
    return {k: spec(ctx, arm)[k] for k in ("model", "revision", "download_bytes")}


def environment_check(ctx, backend, arm, gpus):
    environment = ctx.config["environments"][spec(ctx, arm)["environment"]]
    if is_split(ctx, arm) and len(gpus) < 2:
        raise RuntimeError(f"{arm} needs two GPUs; found {len(gpus)}")
    found = backend.probe(arm, list(environment["packages"]))
    wrong = {k: found["packages"].get(k) for k, v in environment["packages"].items() if found["packages"].get(k) != v}
    if wrong or found["python"] != ctx.config["runtime"]["python"]:
        raise RuntimeError(f"{arm} interpreter differs from its lock: python {found['python']}, {wrong}")
    return found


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

    def c2():
        tick = time.time()
        result = r39._c2_only(ctx)
        state["c2_seconds"] = time.time() - tick
        return result

    mandatory, failures = r39.collect([
        ("pin_formats", lambda: check_config_pins(ctx.config), ()),
        ("lock_files", lambda: lock_files(ctx), ()),
        ("inputs", inputs, ()),
        ("sealed_exp038", sealed, ("inputs",)),
        ("r0_replay", lambda: {"p2": r38.r0_p2(ctx), "development": r38.r0_development(ctx),
                               "platform": r38.platform_receipt(ctx)}, ("inputs",)),
        ("c2_replay", c2, ("inputs", "sealed_exp038")),
        ("gpus", backend.gpus, ()),
    ])
    gpus = mandatory["gpus"].get("result") or []
    checks = []
    for arm in plan.NEW:
        checks += [(f"{arm}_environment", lambda a=arm: environment_check(ctx, backend, a, gpus), ()),
                   (f"{arm}_key_audit", lambda a=arm: key_audit(ctx, a, backend), (f"{arm}_environment",)),
                   (f"{arm}_snapshot", lambda a=arm: snapshot_check(ctx, backend, a), (f"{arm}_environment",))]
    optional, _ = r39.collect(checks)
    arms = {}
    for arm in plan.NEW:
        errors = [f"{name}: {r['error']}" for name, r in optional.items()
                  if name.startswith(f"{arm}_") and r["status"] == "FAIL"]
        arms[arm] = {"state": "FAILED_OPTIONAL" if errors else "READY", "reason": " | ".join(errors) or None}
        if errors:
            status.piece(arm, "FAILED_OPTIONAL", arms[arm]["reason"])
            ctx.log(f"Validate {arm}: FAILED_OPTIONAL ({arms[arm]['reason']})")
    receipts = {"mandatory": mandatory, "optional": optional, "arms": arms, "gpus": gpus,
                "c2_seconds": state.get("c2_seconds")}
    if failures:  # Arm failures are reported beside the mandatory ones, in the same pass.
        write(ctx.root / "validate_failures.json", receipts)
        raise ValidationFailed(failures)
    if smoke:
        write(ctx.root / "validate_smoke.json", receipts)
        return receipts
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    write(folder / "validate.json", receipts)
    seal(folder, ctx.identity)
    return receipts


# GPU work: single-GPU arms as a queue, then each split arm alone on every GPU.

def run_arms(ctx, backend, arms, gpus, work, on_done, idle=None):
    """Run ``work(arm, gpus)`` for every arm. ``on_done(arm, result, error)`` runs in the calling thread.

    A failed arm never stops another. A session timeout stops new work and is re-raised once every child has
    stopped. An error in ``on_done`` (or an interrupt) kills the children and propagates.
    """
    phases = [([a for a in arms if not is_split(ctx, a)], [(g,) for g in gpus]),
              ([a for a in arms if is_split(ctx, a)], [tuple(gpus)])]
    for pending, slots in phases:
        if not pending:
            continue
        pending, lock, events, stop = list(pending), threading.Lock(), queue.Queue(), threading.Event()

        def worker(slot, pending=pending, lock=lock, events=events, stop=stop):
            while not stop.is_set():
                with lock:
                    if not pending:
                        return
                    arm = pending.pop(0)
                events.put(("start", arm, slot, None))
                try:
                    result = work(arm, slot)
                except BaseException as error:  # Reported to the calling thread, which decides.
                    events.put(("error", arm, slot, error))
                else:
                    events.put(("done", arm, slot, result))

        threads = [threading.Thread(target=worker, args=(slot,), daemon=True) for slot in slots]
        for thread in threads:
            thread.start()
        timeout = None
        try:
            while any(t.is_alive() for t in threads) or not events.empty():
                if idle is not None:
                    idle()
                try:
                    kind, arm, slot, value = events.get(timeout=.5)
                except queue.Empty:
                    continue
                if kind == "start":
                    ctx.log(f"{arm}: started on GPU {','.join(map(str, slot))}")
                elif kind == "done":
                    on_done(arm, value, None)
                elif isinstance(value, TimeoutError):
                    timeout = timeout or value
                    stop.set()
                elif isinstance(value, Exception):
                    on_done(arm, None, value)
                else:
                    raise value
        except BaseException:
            stop.set()
            backend.cancel()
            raise
        finally:
            for thread in threads:
                thread.join()
        if timeout is not None:
            raise timeout


def ready(validate):
    return [arm for arm in plan.NEW if validate["arms"][arm]["state"] == "READY"]


def check_benchmark(ctx, arm, result, gpus):
    problems = []
    if not result["max_abs_difference"] <= ctx.config["smoke"]["maximum_pass_difference"]:
        problems.append(f"two passes differ by {result['max_abs_difference']:.3g}")
    if result["width"] != spec(ctx, arm)["width"]:
        problems.append(f"width {result['width']}")
    memory = result["peak_memory"]
    if len(memory) != len(gpus) or any(m["allocated_bytes"] < 1e9 for m in memory.values()):
        problems.append(f"the model is not on exactly its {len(gpus)} GPU(s): {memory}")
    if problems:
        raise RuntimeError(f"{arm} benchmark check failed: {'; '.join(problems)}")


def benchmark_arms(ctx, backend, status, validate):
    """arm -> benchmark receipt, or {"failed": reason}, for every arm that passed Validate."""
    sample = r38.benchmark_items(r38.image_items(ctx), ctx.config["smoke"]["images"], ctx.config["diagnostic_seed"])
    results = {}

    def work(arm, gpus):
        result = backend.bench(arm, sample, gpus)
        check_benchmark(ctx, arm, result, gpus)
        return result | {"visible_gpus": list(gpus)}

    def done(arm, result, error):
        if error is None:
            results[arm] = result
            ctx.log(f"Benchmark {arm}: {result['items_per_second']:.2f} images/s, load {result['load_seconds']:.0f}s")
            return
        results[arm] = {"failed": f"{type(error).__name__}: {error}"}
        status.piece(arm, "FAILED_OPTIONAL", f"benchmark: {results[arm]['failed']}")
        ctx.log(f"Benchmark {arm}: FAILED_OPTIONAL ({results[arm]['failed']})")

    run_arms(ctx, backend, ready(validate), validate["gpus"], work, done)
    return results


def forecast(ctx, measured, validate):
    """Seconds still needed: the extraction schedule, then CPU work scaled by the total head width."""
    images = len(r38.image_items(ctx))
    good = {arm: m for arm, m in measured.items() if "failed" not in m}
    arms = {arm: plan.arm_seconds(images, m) + spec(ctx, arm)["download_bytes"] / DOWNLOAD_RATE
            for arm, m in good.items() if not (feature_folder(ctx, arm) / "seal.json").is_file()}
    schedule = plan.extraction_schedule(arms, {a for a in arms if is_split(ctx, a)}, validate["gpus"])
    base = sum(spec(ctx, a)["width"] for a in plan.BASE)
    factor = (base + sum(spec(ctx, a)["width"] for a in good)) / base
    cpu = 2.5 * validate["c2_seconds"] * factor + 600
    total = schedule["seconds"] + cpu + 600
    margin = ctx.config["budget"]["forecast_margin"]
    return {"arm_seconds": arms, "schedule": schedule, "cpu_seconds": cpu, "cpu_width_factor": factor,
            "export_seconds": 600, "total": total, "margin": margin, "planned_seconds": margin * total,
            "images": images, "method": (
                "arm = load + 30 s + images / warm rate + one repeated download and hash check at 80 MB/s; "
                "single-GPU arms run as a queue, then each split arm alone; CPU = 2.5 x the measured on-platform C2 "
                "replay x (total head width / C2 head width) + 600 s; export 600 s; the total is multiplied by the "
                "margin")}


def evaluation_day(ctx, measured):
    """Extraction time for the Evaluation images from these measurements (new arms only, one after another)."""
    images = ctx.config["evaluation_day_images"]
    arms = {arm: {"load_seconds": m["load_seconds"], "extract_seconds": images / m["items_per_second"],
                  "seconds": m["load_seconds"] + images / m["items_per_second"]}
            for arm, m in measured.items() if "failed" not in m}
    return {"images": images, "arms": arms, "total_seconds": sum(a["seconds"] for a in arms.values()),
            "excludes": "environment setup, snapshot downloads and the existing Fixed Ridge, E1-E3, CS-CVA-3 and C6 "
                        "steps (docs/exp038_evaluation.md)"}


def stage_benchmark(ctx, backend, status, validate):
    folder = ctx.root / "benchmark"
    if not completed(folder, ctx.identity, ["benchmark.json"]):
        measured = benchmark_arms(ctx, backend, status, validate)
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        write(folder / "benchmark.json", {"arms": measured, "evaluation_day": evaluation_day(ctx, measured)})
        seal(folder, ctx.identity)
    measured = read(folder / "benchmark.json")["arms"]
    remaining = ctx.clock.remaining()
    budget = forecast(ctx, measured, validate)
    budget |= {"remaining_seconds": remaining, "fits": budget["planned_seconds"] <= remaining}
    write(ctx.root / "budget_plan.json", budget)
    return measured, budget


def stage_smoke(ctx, backend, status, validate):
    measured = benchmark_arms(ctx, backend, status, validate)
    elapsed = time.time() - ctx.clock.started
    session = ctx.clock.work_deadline() - ctx.clock.started
    budget = forecast(ctx, measured, validate)
    planned = elapsed + budget["planned_seconds"]
    result = {"mode": "SMOKE_ONLY", "submission_produced": False, "gpus": validate["gpus"],
              "validate": {k: v["status"] for k, v in validate["mandatory"].items()},
              "arm_validate": {k: v["status"] for k, v in validate["optional"].items()},
              "arms": {arm: {"state": "FAILED_OPTIONAL", "reason": measured.get(arm, {}).get("failed")
                             or validate["arms"][arm]["reason"]}
                       if arm not in measured or "failed" in measured[arm] else {"state": "PASS"} for arm in plan.NEW},
              "key_audit": {arm: validate["optional"][f"{arm}_key_audit"] for arm in plan.NEW},
              "environments": {arm: validate["optional"][f"{arm}_environment"] for arm in plan.NEW},
              "measured": measured, "evaluation_day": evaluation_day(ctx, measured),
              "forecast": budget | {"before_extraction_seconds": elapsed, "planned_run_seconds": planned,
                                    "session_seconds": session, "fits_session": planned <= session}}
    write(ctx.output / f"{ctx.name}_smoke.json", result)
    return result


# Feature extraction.

def clean_unsealed(folder):
    """Remove what a killed child left half-written; sealed chunks and sealed features stay."""
    if not folder.is_dir() or (folder / "seal.json").is_file():
        return
    chunks = folder / "chunks"
    if not chunks.is_dir():
        shutil.rmtree(folder)
        return
    for chunk in chunks.iterdir():
        if not (chunk / "seal.json").is_file():
            shutil.rmtree(chunk)
    for path in folder.iterdir():
        if path.is_file():
            path.unlink()


def progress_snapshot(ctx):
    """Progress export while children write: under ``features``, only folders that already have a seal."""
    def stable(path):
        parts = path.relative_to(ctx.root).parts
        return parts[0] != "features" or len(parts) < 3 or (path.parent / "seal.json").is_file()

    try:
        publish(ctx.root.parent / f"{ctx.name}_progress.zip", ctx.root,
                [p for p in exportable(ctx.root) if stable(p)], ctx.overlay_sha)
    except Exception as error:  # A failed periodic transfer never stops the run; it is recorded.
        ctx.log(f"Progress export failed: {error}")


def stage_features(ctx, backend, status, validate, measured, budget):
    """Extract every arm that passed Validate and Benchmark. Returns the reason if extraction was not started."""
    good = [arm for arm in ready(validate) if arm in measured and "failed" not in measured[arm]]
    if (ctx.root / "p2/seal.json").is_file():  # Resumed after P2: its sealed arm set is final.
        return None
    if not budget["fits"]:
        reason = (f"FORECAST_EXCEEDS_ALLOWANCE: planned {budget['planned_seconds']:.0f}s > remaining "
                  f"{budget['remaining_seconds']:.0f}s; stopped before extraction (protocol not shrunk)")
        for arm in good:
            status.piece(arm, "NOT_RUN", reason)
        return reason
    items = r38.image_items(ctx)
    keys = [item[0] for item in items]
    deadline = ctx.clock.work_deadline() - budget["margin"] * (budget["cpu_seconds"] + budget["export_seconds"])
    pending = []
    for arm in good:
        folder = feature_folder(ctx, arm)
        clean_unsealed(folder)
        if (folder / "seal.json").is_file():
            load_features(folder, identity_for(ctx, arm), keys)
            status.piece(arm, "COMPLETE", "sealed cache reused")
        else:
            pending.append(arm)
    last = [time.time()]

    def idle():
        if time.time() - last[0] >= ctx.config["budget"]["progress_interval_seconds"]:
            last[0] = time.time()
            progress_snapshot(ctx)

    def work(arm, gpus):
        backend.extract(arm, items, feature_folder(ctx, arm), identity_for(ctx, arm), deadline, gpus)
        load_features(feature_folder(ctx, arm), identity_for(ctx, arm), keys)

    def done(arm, result, error):
        if error is None:
            status.piece(arm, "COMPLETE")
        else:
            status.piece(arm, "FAILED_OPTIONAL", f"extraction: {type(error).__name__}: {error}")
            ctx.log(f"{arm}: FAILED_OPTIONAL (extraction: {type(error).__name__}: {error})")
        last[0] = time.time()
        progress_snapshot(ctx)

    status.item(f"arms {pending} on GPUs {validate['gpus']}")
    run_arms(ctx, backend, pending, validate["gpus"], work, done, idle)
    return None


# P2, Development, submissions.

def evaluate(ctx, arms, candidates):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=ctx.config["runtime"]["ridge_threads"]):
        return science.evaluate_p2(r38.population(ctx)["gold"], features_for(ctx, arms), None, arms,
                                   ctx.config | {"candidates": candidates}, ctx.track1, ctx.neighborhood,
                                   ctx.refs["track1_inner_oof_sha256"], log=ctx.log)


def stage_p2(ctx, status, stopped):
    folder = ctx.root / "p2"
    if completed(folder, ctx.identity, ["oof.csv", "metrics.json", "gates.json"]):
        return read(folder / "gates.json")
    gold = r38.population(ctx)["gold"]
    pieces = read(ctx.root / "status.json")["pieces"]
    arms = plan.BASE if stopped else (*plan.BASE, *[
        a for a in plan.NEW if (pieces.get(a) or {}).get("state") == "COMPLETE"])
    tick = time.time()
    while True:
        candidates = plan.candidate_set(arms)
        try:
            frame, parts, r0, receipts, _ = evaluate(ctx, arms, candidates)
            break
        except science.ArmFitError as error:
            if error.arm not in plan.NEW:
                raise
            status.piece(error.arm, "FAILED_OPTIONAL", f"ridge fit: {error}")
            ctx.log(f"{error.arm}: FAILED_OPTIONAL (ridge fit); P2 restarts without it")
            arms = tuple(a for a in arms if a != error.arm)
    replay = r38.p2_replay(ctx, parts, r0)
    c2_checks = r39.c2_p2_checks(ctx, frame)
    names = [name for name in candidates if name != "C2"]
    systems = ["R0_fixed", "R0_corrected", *arms, *[f"{c}_mix" for c in candidates], *candidates]
    # The decision reference is the C2 recomputed in this run; the archived CSV is replay-only.
    report, paintings, _ = science.p2_report(gold, frame, systems, {}, ctx.config)
    pieces = read(ctx.root / "status.json")["pieces"]
    decisions = plan.decide(report, names, ctx.config["gate"]) | plan.unavailable(candidates, pieces)
    selected = plan.select(decisions, ctx.config["gate"]["tie_tolerance"])
    diagnostics, languages, painting_deltas = science.p2_diagnostics(gold, frame, arms, candidates, ctx.config)
    diagnostics["diversity"] = plan.diversity(gold, frame, arms, ctx.config)
    new = [a for a in arms if a in plan.NEW]
    deltas = plan.language_deltas(gold, frame, [*names, *new], excluded=ctx.config["test_like_excluded"])
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name, table in (("oof.csv", frame), ("components.csv", parts)):
        table.to_csv(folder / name, index=False, lineterminator="\n", float_format="%.6f")
    for name, table in (("painting_contrast.csv", paintings), ("painting_deltas.csv", painting_deltas),
                        ("language_metrics.csv", languages), ("language_deltas.csv", deltas)):
        table.to_csv(folder / name, index=False, lineterminator="\n")
    write(folder / "metrics.json", {"report": report, "replay": replay, "c2_replay": c2_checks,
                                    "fold_receipts": receipts, "arms": list(arms),
                                    "candidates": {k: list(v) for k, v in candidates.items()},
                                    "gate_reference": "on-platform C2 recomputed in this run from the sealed "
                                                      "EXP-038 features; the archived CSV is replay-only",
                                    "seconds": time.time() - tick})
    write(folder / "diagnostics.json", diagnostics)
    write(folder / "gates.json", {"gates": decisions, "selected": selected, "arms": list(arms),
                                  "decision": "ACCEPTED" if selected else "NO_GO", "stopped": stopped,
                                  "note": plan.WINNERS_CURSE})
    seal(folder, ctx.identity)
    return read(folder / "gates.json")


def arms_in(name, candidates, arms):
    """The frozen arms behind one archive name (a standalone arm, a candidate, its mix, B1 or B2)."""
    if name in arms:
        return [name]
    for candidate, parts in candidates.items():
        if name in {candidate, f"{candidate}_mix", f"B1_{candidate}_cscva3", f"B2_{candidate}_cscva3"}:
            return list(parts)
    return []


def stage_development(ctx, status, gates):
    folder = ctx.root / "development"
    if completed(folder, ctx.identity, ["scores.json", "predictions.csv"]):
        return read(folder / "scores.json")
    pop = r38.population(ctx)
    dev, arms, failure = pop["dev"], tuple(gates["arms"]), None
    while True:
        candidates = plan.candidate_set(arms)
        features = features_for(ctx, arms)
        try:
            frame, heads, banks, info = r39.c2_development(ctx, features, arms, candidates)
            break
        except science.ArmFitError as error:
            if error.arm not in plan.NEW:
                raise
            # Dropping one arm now would deploy a candidate that P2 never evaluated, so every candidate goes.
            failure = f"DEPLOYMENT_FIT_FAILED {error}; the P2 candidates cannot be deployed"
            status.piece(error.arm, "FAILED_OPTIONAL", failure)
            arms = plan.BASE
    replay = r38.replay_development(ctx, frame)
    c2_checks = r39.c2_development_checks(ctx, frame)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    frame.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
    cscva3, c6 = r39.components(ctx)
    standalone = {name: science.system_frame(frame, name) for name in
                  ["R0_fixed", "R0_corrected", *arms, *[f"{c}_mix" for c in candidates], *candidates]}
    composed = science.blends({name: standalone[name] for name in candidates}, {"cscva3": cscva3}, c6, dev, ctx.config)
    archives = {}
    for name, prediction in (standalone | composed).items():
        archive = r38.write_submission(science.canonical(prediction, dev), dev, folder / "submissions",
                                       f"{ctx.name}_{name}_submission")
        used = arms_in(name, candidates, arms)
        archives[name] = {"zip": archive.relative_to(ctx.root).as_posix(), "sha256": sha(archive), "arms": used,
                          "eligibility": ctx.config["eligibility"]["unconfirmed_label"],
                          "flagged_licenses": plan.licenses(ctx.config, used)}
    gold = pd.read_csv(ctx.base / "scoring/dev_gold.csv")
    canonical = {name: submission.validate_archive(ctx.root / item["zip"], dev) for name, item in archives.items()}
    scores = science.development_scores(gold, canonical, ctx.config["test_like_excluded"])
    intervals = science.development_intervals(gold, {k: v for k, v in canonical.items() if k.startswith("B2_G")},
                                              {"B2_C2_cscva3": canonical["B2_C2_cscva3"]},
                                              ctx.config["test_like_excluded"], ctx.config["diagnostic_seed"])
    r38.save_bundle(folder / "bundle", heads, banks, features, sorted(pop["train"].painting.unique()), candidates, ctx)
    write(folder / "scores.json", {"scores": scores, "intervals": intervals, "archives": archives, "replay": replay,
                                   "c2_replay": c2_checks, "fit": info, "arms": list(arms),
                                   "deployment_failure": failure,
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
    selected = None if scores["deployment_failure"] else gates["selected"]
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
                  "reason": scores["deployment_failure"] or gates["stopped"]
                  or "No EXP-041 candidate was accepted against on-platform C2."}
    copy_verified(source, best)
    submission.validate_archive(best, dev)
    if not selected and sha(best) != ctx.refs["exp038_carried_sha256"]["incumbent_zip"]:
        raise ValueError("NO_GO best ZIP is not byte-identical to the EXP-038 incumbent")
    selection = recipe | {"coefficients": ctx.config["blends"] | ctx.config["mix"], "best_sha256": sha(best),
                          "arms": used, "flagged_licenses": plan.licenses(ctx.config, used),
                          "components_sha256": {"CSCVA_3": ctx.refs["exp038_carried_sha256"]["cscva3_zip"],
                                                "C6": ctx.refs["exp037_c6_standalone_csv_sha256"]},
                          "eligibility": ctx.config["eligibility"]["unconfirmed_label"],
                          "development_used_for_selection": False}
    decision = {"decision": recipe["decision"], "selected": selected, "gates": gates["gates"],
                "arms": gates["arms"], "reason": recipe.get("reason"), "rule": ctx.config["gate"],
                "selection_rule": "highest filtered P2 Contrast among accepted; within 0.0005 the simpler "
                                  "(G1 < G3 < G2)",
                "note": plan.WINNERS_CURSE, "pieces": read(ctx.root / "status.json")["pieces"]}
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
        measured, budget = stage_benchmark(ctx, backend, status, validate)
        status.done(stages[2])
        status.begin(stages[3])
        stopped = stage_features(ctx, backend, status, validate, measured, budget)
        status.done(stages[3])
        r38.progress(ctx)
        status.begin(stages[4])
        gates = stage_p2(ctx, status, stopped)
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


# Backend: snapshots and per-arm interpreters.

class Backend(r38.SubprocessBackend):
    """Inherits only from ``r38.SubprocessBackend`` and never calls another class's methods unbound."""

    def __init__(self, ctx):
        super().__init__(ctx)
        self.children, self.lock = {}, threading.Lock()
        self.snapshot_lock, self.in_use = threading.Lock(), {}

    def runtime(self):
        result = super().runtime()
        return result | {"gpu_count": len(self.gpus())}

    def gpus(self):
        """GPU indices in PCI bus order (as nvidia-smi lists them), capped at ``parallel.max_gpus``."""
        probe = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True,
                               text=True, check=True)
        found = sorted(int(line) for line in probe.stdout.split() if line.strip())
        if not found:
            raise RuntimeError("No GPU is visible")
        return found[:self.ctx.config["parallel"]["max_gpus"]]

    def cancel(self):
        with self.lock:
            children = list(self.children.values())
        for child in children:
            r40.kill(child)

    # Snapshots. Only the launcher's own scratch cache (EXP041_SCRATCH_HF) is ever evicted.

    def scratch(self):
        value = os.environ.get("EXP041_SCRATCH_HF")
        return Path(value).resolve() if value else None

    def make_room(self, arm):
        scratch = self.scratch()
        if scratch is None or self.ctx.snapshots.get(arm):
            return
        scratch.mkdir(parents=True, exist_ok=True)
        needed = spec(self.ctx, arm)["download_bytes"] + self.ctx.config["disk"]["reserve_bytes"]
        for other in plan.NEW:
            if shutil.disk_usage(scratch).free >= needed:
                return
            path = self.ctx.models.get(other)
            if path is None or other == arm or self.in_use.get(other):
                continue
            cached = Path(path).resolve().parents[1]  # models--org--name/snapshots/<revision>
            if cached.name.startswith("models--") and scratch in cached.parents:
                self.ctx.log(f"Disk: removing the idle {other} snapshot to make room for {arm}")
                shutil.rmtree(cached)
                del self.ctx.models[other]
        free = shutil.disk_usage(scratch).free
        if free < needed:
            raise RuntimeError(f"DISK: {arm} needs {needed / 1e9:.1f} GB including the reserve; {free / 1e9:.1f} GB free")

    @contextlib.contextmanager
    def using(self, arm):
        """The verified snapshot directory, protected from eviction while in use."""
        from st3 import exp038_gpu

        with self.snapshot_lock:
            self.in_use[arm] = self.in_use.get(arm, 0) + 1
        try:
            with self.snapshot_lock:
                if arm not in self.ctx.models:
                    try:
                        self.make_room(arm)
                        path, _ = exp038_gpu.fetch_snapshot(spec(self.ctx, arm), self.ctx.snapshots.get(arm))
                    except Exception as error:  # A network timeout is this arm's failure, not a session timeout.
                        raise RuntimeError(f"{arm} snapshot: {type(error).__name__}: {error}") from error
                    self.ctx.models[arm] = path
            yield self.ctx.models[arm]
        finally:
            with self.snapshot_lock:
                self.in_use[arm] -= 1

    # Children in the arm's own interpreter.

    def environment(self, arm, gpus):
        name = spec(self.ctx, arm)["environment"]
        entry = self.ctx.interpreters.get(name)
        if not entry or entry.get("error") or not entry.get("python"):
            raise RuntimeError(f"The {name} interpreter is unavailable: {(entry or {}).get('error', 'not built')}")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | entry.get("env", {}) | {
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
            # Remote code is copied from the verified snapshot; each environment keeps its own copy.
            "HF_MODULES_CACHE": str((self.ctx.root / "tmp_modules" / name).resolve())}
        return entry["python"], env

    def child(self, command, arm, body, gpus, deadline, result=True, limit=None):
        python, env = self.environment(arm, gpus)
        folder = self.ctx.root / "tmp_requests"
        folder.mkdir(parents=True, exist_ok=True)
        out, request = folder / f"{arm}_{command}_out.json", folder / f"{arm}_{command}.json"
        out.unlink(missing_ok=True)
        request.write_text(json.dumps(body | {"arm": arm, "out": str(out)}), encoding="utf-8")
        capped = deadline if limit is None else min(deadline, time.time() + limit)
        try:
            r40.run_child([command, "--request", request], capped, self.ctx, env=env,
                          label=f"{arm} gpu{','.join(map(str, gpus)) or '-'}", registry=self,
                          executable=[python, "-u", str(CHILD)])
        except TimeoutError as error:
            if capped < deadline:  # The child's own limit, not the session allowance.
                raise RuntimeError(f"{arm} {command} exceeded its {limit}s limit") from error
            raise
        return read(out) if result else None

    def probe(self, arm, packages):
        return self.child("probe", arm, {"packages": packages}, (), self.ctx.clock.work_deadline(), limit=QUICK_LIMIT)

    def audit(self, arm, directory):
        return self.child("audit", arm, {"kind": spec(self.ctx, arm)["kind"], "directory": str(directory)}, (),
                          self.ctx.clock.work_deadline(), limit=QUICK_LIMIT)

    def bench(self, arm, items, gpus):
        with self.using(arm) as snapshot:
            return self.child("bench", arm, {"spec": spec(self.ctx, arm), "snapshot": str(snapshot), "items": items,
                                             "gpus": len(gpus)}, gpus, self.ctx.clock.work_deadline(),
                              limit=BENCH_LIMIT)

    def extract(self, arm, items, folder, identity, deadline, gpus):
        with self.using(arm) as snapshot:
            self.child("extract", arm, {"spec": spec(self.ctx, arm), "snapshot": str(snapshot), "items": items,
                                        "gpus": len(gpus), "folder": str(folder), "identity": identity,
                                        "chunk_items": self.ctx.config["chunk_items"], "deadline": deadline},
                       gpus, deadline, result=False)


# CPU preflight and entrypoints.

def load_interpreters(path):
    return read(path) if path else {}


def cpu_validate(args):
    """Every CPU integrity check (no downloads, no GPU). Here every arm's key audit is a hard failure.

    With ``--interpreters``, the remote-code classes are also rebuilt live in their own environments.
    """
    args.output.mkdir(parents=True, exist_ok=True)
    overlay = restore_overlay(args.overlay, args.overlay_sha, args.base_sha, args.output / "tmp_overlay_restored",
                              manifest_name=MANIFEST)
    ctx = Context(base=args.base, overlay=overlay, root=args.output, output=args.output, base_sha=args.base_sha,
                  overlay_sha=args.overlay_sha, clock=Clock(time.time(), 10, 0),
                  interpreters=load_interpreters(args.interpreters))
    ctx.identity = {"cpu_validate": True}
    backend = Backend(ctx)

    def audit(arm):
        live = args.interpreters is not None and spec(ctx, arm)["environment"] in ctx.interpreters
        return key_audit(ctx, arm, backend if live else None)

    receipts, failures = r39.collect([
        ("pin_formats", lambda: check_config_pins(ctx.config), ()),
        ("lock_files", lambda: lock_files(ctx), ()),
        ("inputs", lambda: len(r38.population(ctx)["gold"]), ()),
        ("sealed_exp038", lambda: {arm: len(r39.sealed_feature(ctx, arm)[0]) for arm in plan.BASE}, ("inputs",)),
        *[(f"{arm}_key_audit", lambda a=arm: audit(a), ()) for arm in plan.NEW],
        ("r0_replay", lambda: {"p2": r38.r0_p2(ctx), "development": r38.r0_development(ctx)}, ("inputs",)),
        ("c2_replay", lambda: r39._c2_only(ctx), ("inputs", "sealed_exp038")),
    ])
    checks = []
    for name in ("r0_replay", "c2_replay"):
        result = receipts.get(name, {}).get("result") or {}
        for part in (result.get("p2", {}), result.get("development", {}), result):
            checks += part.get("checks", []) if isinstance(part, dict) else []
    summary = {"status": "FAIL" if failures else "PASS", "failures": failures, "checks": len(checks),
               "key_audit": {arm: (receipts.get(f"{arm}_key_audit") or {}).get("result") for arm in plan.NEW},
               "exact": bool(checks) and all(c["exact"] for c in checks),
               "max_ratio_to_threshold": max((c["max_abs_difference"] / c["threshold"] for c in checks), default=None),
               "platform": r38.platform_receipt(ctx)}
    write(args.output / "cpu_validate.json", {"summary": summary, "receipts": receipts})
    print(json.dumps(summary, indent=1))
    return 1 if failures else 0


def build_run(args):
    """The ``run`` entrypoint's context and real Backend (shared with the entrypoint dry run)."""
    clock = Clock(args.started, args.hours, configs()[0]["budget"]["persistence_reserve_seconds"])
    ctx = Context(base=args.base, overlay=args.overlay, root=args.output / "exp041_run", output=args.output,
                  base_sha=args.base_sha, overlay_sha=args.overlay_sha, clock=clock, snapshots={},
                  interpreters=load_interpreters(args.interpreters))
    if args.resume:
        ctx.root.mkdir(parents=True, exist_ok=True)
        if any(ctx.root.iterdir()):
            raise ValueError("Resume needs a fresh /kaggle/working/exp041_run")
        restore(args.resume, ctx.root, args.overlay_sha)
    return ctx, Backend(ctx)


def run(args):
    if args.entrypoint_dry_run:
        return entrypoint_dry_run(args)
    ctx, backend = build_run(args)
    run_pipeline(ctx, backend, smoke=args.smoke)


def entrypoint_dry_run(args):
    """Checklist item 11: the real ``run --smoke`` entrypoint with the real Backend, through Setup -> Validate ->
    Smoke and then the full run's Benchmark stage. Stubs only nvidia-smi, the snapshot fetch, the package probe
    and the child bodies (still real subprocesses). Raises on any failure; writes entrypoint_dry_run.json."""
    import entrypoint_dry_run as dry

    output = args.output
    if output.exists() and any(output.iterdir()):
        raise ValueError("--output must be empty for the entrypoint dry run")
    output.mkdir(parents=True, exist_ok=True)
    tick = time.time()
    overlay = restore_overlay(args.overlay, args.overlay_sha, args.base_sha, output / "tmp_overlay_restored",
                              manifest_name=MANIFEST)
    # Stand-ins for the interpreters the launcher builds: this Python, told apart by a marker variable.
    table = {name: {"python": sys.executable, "env": {"EXP041_DRY_RUN_ENVIRONMENT": name}}
             for name in configs()[0]["environments"]}
    write(output / "tmp_interpreters.json", table)
    args = argparse.Namespace(**(vars(args) | {"overlay": overlay, "smoke": True, "started": time.time(),
                                               "interpreters": output / "tmp_interpreters.json"}))
    ctx, backend = build_run(args)
    calls_dir, record = output / "tmp_dry_run_child_calls", []
    child = {"calls": str(calls_dir), "keys": str(overlay / "keys"), "environments": ctx.config["environments"]}
    arms = ctx.config["arms"]
    with dry.process_boundary(output, dry.audited_keys(overlay, arms), record, child=child,
                              adapters=dry.audited_keys(overlay, arms, "adapter")):
        smoke = run_pipeline(ctx, backend, smoke=True)
        validate = read(ctx.root / "validate_smoke.json")
        status = read(ctx.root / "status.json")  # The smoke pipeline's final state, before Benchmark.
        _, budget = stage_benchmark(ctx, backend, r38.Status(ctx), validate)
    calls = [read(path) for path in sorted(calls_dir.glob("*.json"))]
    problems = []
    if status["state"] != "SMOKE_COMPLETE" or status["completed_stages"] != list(SMOKE_STAGES):
        problems.append(f"smoke pipeline state {status['state']} {status.get('completed_stages')}")
    bad = {k: v["status"] for k, v in (validate["mandatory"] | validate["optional"]).items() if v["status"] != "PASS"}
    if bad:
        problems.append(f"Validate not PASS: {bad}")
    if {a: s["state"] for a, s in smoke["arms"].items()} != {a: "PASS" for a in plan.NEW}:
        problems.append(f"smoke arms {smoke['arms']}")
    for arm in plan.NEW:
        mine = [c for c in calls if c["arm"] == arm]
        expected = ["probe", *(["audit"] if spec(ctx, arm)["kind"] in gpu.REMOTE_KINDS else []), "bench", "bench"]
        if sorted(c["command"] for c in mine) != sorted(expected):
            problems.append(f"{arm} child commands {sorted(c['command'] for c in mine)} != {sorted(expected)}")
        if {c["environment"] for c in mine} != {spec(ctx, arm)["environment"]}:
            problems.append(f"{arm} ran in {sorted({str(c['environment']) for c in mine})}")
        visible = {c["visible_devices"] for c in mine if c["command"] == "bench"}
        allowed = {",".join(map(str, validate["gpus"]))} if is_split(ctx, arm) else set(map(str, validate["gpus"]))
        if not visible or not visible <= allowed:
            problems.append(f"{arm} benchmark GPUs {sorted(visible)}, allowed {sorted(allowed)}")
    if not (output / "exp041_smoke.json").is_file() or list(output.glob("*submission*.zip")):
        problems.append("smoke report missing or a submission was written")
    receipt = {"status": "FAIL" if problems else "PASS", "problems": problems, "seconds": time.time() - tick,
               "entrypoint": "run_exp041.py run --smoke (build_run -> run_pipeline) + stage_benchmark",
               "backend_class": f"{type(backend).__module__}.{type(backend).__qualname__}",
               "backend_mro": [c.__qualname__ for c in type(backend).__mro__],
               "stages_completed": status["completed_stages"] + ["Benchmark"], "gpus": validate["gpus"],
               "validate": {k: v["status"] for k, v in (validate["mandatory"] | validate["optional"]).items()},
               "child_calls": calls, "forecast": {k: budget[k] for k in ("planned_seconds", "fits", "schedule")},
               "smoke_forecast_fits_session": smoke["forecast"]["fits_session"],
               "stubs": sorted({r["stub"] for r in record}), "stub_calls": len(record),
               "stubbed_only": ["nvidia-smi (subprocess.run)", "st3.exp038_gpu.fetch_snapshot",
                                "importlib.metadata.version for Kaggle-lock packages",
                                "child bodies (real subprocesses via run_child, in the routed interpreters)"],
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
        command.add_argument("--interpreters", type=Path,
                             help="JSON: environment name -> {python, env} or {error}, written by the launcher")
    p.add_argument("--started", type=float, required=True)
    p.add_argument("--hours", type=float, default=10.5)
    p.add_argument("--resume", type=Path)
    p.add_argument("--smoke", action="store_true", help="SMOKE_ONLY: no extraction, no submission")
    p.add_argument("--entrypoint-dry-run", action="store_true",
                   help="Checklist item 11: the real run --smoke entrypoint with a stubbed process boundary; "
                        "--overlay is the mounted (unrestored) overlay")
    args = parser.parse_args()
    result = {"run": run, "cpu-validate": cpu_validate}[args.command](args)
    if isinstance(result, int):
        sys.exit(result)


if __name__ == "__main__":
    main()
