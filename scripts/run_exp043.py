#!/usr/bin/env python3
"""EXP-043 worker: the B2 wrapper measured on P2 (CS-CVA-3 and C6 out-of-fold), K1r, deterministic ZIPs.

Full mode: Setup -> Validate (collect-all) -> Benchmark -> OOF training -> P2 evaluation -> Development ->
Submission validation -> Export -> Release.
SMOKE_ONLY: Setup -> Validate -> Smoke (captions, 16 real CS-CVA and C6-4B steps on fold 1 twice, the C6-8B
measurement, the forecast for one Run All and for two sessions); no submission.

Sessions (``--session``): ALL runs everything; A runs Setup -> Validate -> Benchmark -> OOF training and exports
its sealed OOF outputs as ``exp043_session_a.b64``; B imports that file (hash-verified at Validate) and runs the
remaining OOF jobs and every later stage. Any session starts a GPU job only if its forecast finishes before the
allowance; a session that cannot finish its queue stops cleanly with its sealed jobs exported.

The orchestrator is CPU-only. GPU work runs in ``scripts/exp043_child.py`` (one GPU per child, main interpreter);
the two T4s run fold queues in parallel. Nothing is selected on Development.
"""

import argparse
import base64
import contextlib
import json
import shutil
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np
import pandas as pd

import run_exp038 as r38
import run_exp039 as r39
import run_exp040 as r40
import run_exp041 as r41
import run_exp042 as r42
from st3 import data, submission
from st3 import exp038 as science
from st3 import exp039 as plan39
from st3 import exp041 as plan41
from st3 import exp043 as plan
from st3.exp036_io import read, restore, sha, write
from st3.exp038_io import (BlockedCache, BudgetStop, Clock, check_config_pins, completed, copy_verified, exportable,
                           publish, restore_overlay, seal, verify_seal, zip_member)
from st3.exp038_io import write_submission

STAGES = ("Setup", "Validate", "Benchmark", "OOF training", "P2 evaluation", "Development", "Submission validation",
          "Export", "Release")
SMOKE_STAGES = ("Setup", "Validate", "Smoke")
SESSIONS = ("ALL", "A", "B")
MANIFEST = "exp043_manifest.json"
CHILD = ROOT / "scripts/exp043_child.py"
SESSION_A = "exp043_session_a"
KEYS = data.KEYS
KEY_TYPES = {"painting": str, "language": str}


def configs():
    return (read(ROOT / "configs/exp043.json"), read(ROOT / "configs/competition_track1.json"),
            read(ROOT / "configs/competition_neighborhood_residual.json"))


class Context(r42.Context):
    name = "exp043"
    manifest_name = MANIFEST
    config_file = "configs/exp043.json"
    script = Path(__file__)

    def __init__(self, *, session="ALL", session_a=None, session_a_sha=None, **kwargs):
        default = configs()
        kwargs.setdefault("config", default[0])
        kwargs.setdefault("track1", default[1])
        kwargs.setdefault("neighborhood", default[2])
        super().__init__(**kwargs)
        if session not in SESSIONS:
            raise ValueError(f"SESSION must be one of {SESSIONS}")
        if (session == "B") != (session_a is not None):
            raise ValueError("SESSION B needs the Session A input (and only B takes it)")
        self.session, self.session_a, self.session_a_sha = session, session_a, session_a_sha


class ValidationFailed(r39.ValidationFailed):
    pass


def oof(ctx):
    return ctx.config["oof"]


def rows(ctx):
    return plan.row_weights(ctx.config)


def gold(ctx):
    return r38.population(ctx)["gold"]


def all_jobs(ctx):
    return plan.jobs(sorted(int(f) for f in gold(ctx).fold.unique()), oof(ctx)["cscva_seeds"])


def job_identity(ctx, job):
    """Seals of GPU jobs carry no session or mode, so Session B can verify Session A's outputs."""
    keep = ("overlay_manifest_sha256", "base_manifest_sha256", "source", "python", "gpu", "packages", "config_sha256")
    spec = {"name": job.name, "component": job.component, "fold": job.fold, "seed": job.seed}
    return {k: ctx.identity[k] for k in keep} | {"job": spec}


def captions_identity(ctx):
    return job_identity(ctx, plan.Job("captions", "captions", 0))


# Reused, pinned inputs.

def exp042_file(ctx, name):
    path = ctx.overlay / name
    if sha(path) != ctx.config["reuse"]["exp042"]["files_sha256"][name]:
        raise ValueError(f"Reused EXP-042 file differs from its pin: {name}")
    return path


def worker_pins(ctx):
    """The pinned EXP-036/037 worker code: this runtime's copy and the EXP-037 base dataset's runtime copy."""
    out = {}
    for rel, expected in ctx.config["worker_pins"]["files_sha256"].items():
        mine, archived = sha(ROOT / rel), sha(ctx.base / "runtime" / rel)
        if mine != expected or archived != expected:
            raise ValueError(f"Pinned worker file differs: {rel} (runtime {mine[:12]}, base {archived[:12]}, "
                             f"pin {expected[:12]})")
        out[rel] = expected
    for rel, expected in ctx.config["worker_pins"].get("runtime_only_sha256", {}).items():
        if sha(ROOT / rel) != expected:
            raise ValueError(f"Pinned runtime-only worker file differs: {rel}")
        out[rel] = expected
    return {"files": len(out), "files_sha256": out,
            "matches": "runtime == EXP-037 base runtime == pin (runtime-only files: runtime == pin)"}


def reused_exp042(ctx):
    pins = ctx.config["reuse"]["exp042"]["files_sha256"]
    for name in pins:
        exp042_file(ctx, name)
    best = exp042_file(ctx, ctx.config["reuse"]["exp042"]["best_submission"])
    if sha(best) != ctx.config["reuse"]["exp042"]["best_sha256"]:
        raise ValueError("The carried B2_K1 ZIP is not e7a48d8f")
    return {"files": len(pins), "best_sha256": sha(best)}


def k1_frame(ctx, factor=1.0):
    """K1 (V2 only) on P2 through the EXP-042 evaluation code; ``factor`` scales only the V2 head's strength."""
    key = f"k1_p2_{factor}"
    if key not in ctx.cache:
        from threadpoolctl import threadpool_limits

        features = r42.features_for(ctx)
        manager = contextlib.nullcontext() if factor == 1.0 else plan.v2_strength(factor)
        tick = time.time()
        with threadpool_limits(limits=ctx.config["runtime"]["ridge_threads"]), manager:
            frame, _, _, receipts, _ = science.evaluate_p2(gold(ctx), features, None, (plan.ARM,),
                                                           ctx.config | {"candidates": plan.K1}, ctx.track1,
                                                           ctx.neighborhood, ctx.refs["track1_inner_oof_sha256"],
                                                           log=ctx.log)
        ctx.cache[key] = (frame, receipts, time.time() - tick)
    return ctx.cache[key]


def k1_replay(ctx):
    frame, _, seconds = k1_frame(ctx)
    archived = pd.read_csv(exp042_file(ctx, "exp042/p2_oof.csv"))
    checks = plan39.replay_columns(gold(ctx), frame, archived, ("V2", "K1_mix", "K1"),
                                   ctx.config["replay_tolerance"]["probability"], "K1 replay P2")
    exact = all(c["exact"] for c in checks)
    if r42.on_kaggle() and not exact:
        raise ValueError(f"K1 replay is not exact on Kaggle (the same platform as EXP-042): {checks}")
    return {"checks": checks, "exact": exact, "exact_required": r42.on_kaggle(), "seconds": seconds}


def development_k1(ctx):
    dev = r38.population(ctx)["dev"]
    frame = pd.read_csv(exp042_file(ctx, "exp042/development_predictions.csv"))
    return science.canonical(dev[KEYS].merge(frame[[*KEYS, "K1"]], on=KEYS, validate="one_to_one").rename(
        columns={"K1": "p_positive"}), dev)


def b2_k1_replay(ctx):
    """W0 recomposed from the sealed Development components equals the e7a48d8f member byte for byte, and the
    deterministic writer rebuilds the legacy container byte for byte from its recorded member metadata."""
    dev = r38.population(ctx)["dev"]
    cscva3, c6 = r39.components(ctx)
    w0 = plan.compose(plan.REFERENCE, rows(ctx)[plan.REFERENCE], {"K": development_k1(ctx), "CSCVA3": cscva3, "C6": c6},
                      dev[KEYS], ctx.config)
    scratch = ctx.root / "tmp_b2_k1_replay"
    shutil.rmtree(scratch, ignore_errors=True)
    archive = write_submission(w0, dev, scratch, "W0")
    best = exp042_file(ctx, ctx.config["reuse"]["exp042"]["best_submission"])
    if zip_member(archive) != zip_member(best):
        raise ValueError("W0 recomposed from the sealed components differs from the B2_K1 predictions member")
    legacy = legacy_zip(ctx, w0, dev, scratch / "legacy.zip")
    if sha(legacy) != sha(best):
        raise ValueError("The legacy B2_K1 container does not rebuild byte for byte")
    result = {"member_sha256": sha_bytes(zip_member(best)), "deterministic_zip_sha256": sha(archive),
              "legacy_rebuild_sha256": sha(legacy)}
    shutil.rmtree(scratch, ignore_errors=True)
    return result


def sha_bytes(content):
    import hashlib

    return hashlib.sha256(content).hexdigest()


def legacy_zip(ctx, frame, dev, destination):
    """The B2_K1 container as EXP-042 wrote it (its recorded member time and mode, everything else fixed)."""
    legacy = ctx.config["reuse"]["exp042"]["legacy_member"]
    csv = destination.parent / "legacy" / submission.FILENAME
    csv.parent.mkdir(parents=True, exist_ok=True)
    frame[submission.COLUMNS].to_csv(csv, index=False, lineterminator="\n", float_format="%.6f")
    submission.pack(csv, destination, dev, date_time=tuple(legacy["date_time"]), mode=int(legacy["mode"], 8))
    return destination


# Session A input (Session B).

def import_session_a(ctx):
    """Decode Session A's .b64, check its SHA-256, restore it and verify every sealed job against this run."""
    source = Path(ctx.session_a)
    target = ctx.root / "tmp_session_a"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    archive = target / f"{SESSION_A}.zip"
    if source.suffix == ".b64":
        archive.write_bytes(base64.decodebytes(source.read_bytes()))
    else:
        shutil.copyfile(source, archive)
    if sha(archive) != ctx.session_a_sha:
        raise ValueError(f"Session A input SHA-256 {sha(archive)[:12]} differs from SESSION_A_SHA256 "
                         f"{str(ctx.session_a_sha)[:12]}")
    restored = target / "restored"
    restored.mkdir()
    restore(archive, restored, ctx.overlay_sha)
    meta = read(restored / "session_a.json")
    jobs = {j.name: j for j in all_jobs(ctx)}
    verified = []
    for name in meta["jobs_done"]:
        verify_seal(restored / "oof" / name, job_identity(ctx, jobs[name]), ["heldout.csv", "train.json"])
        verified.append(name)
    verify_seal(restored / "captions", captions_identity(ctx), ["raw.npz", "captions.json"])
    verify_seal(restored / "benchmark", job_identity(ctx, plan.Job("benchmark", "benchmark", 0)), ["benchmark.json"])
    return {"sha256": sha(archive), "jobs": verified, "failed_components": meta.get("failed_components", {}),
            "restored": str(restored)}


def adopt_session_a(ctx, receipt):
    """Copy Session A's verified folders into this run (never over an existing sealed folder)."""
    restored = Path(receipt["restored"])
    for rel in ["captions", "benchmark", *[f"oof/{name}" for name in receipt["jobs"]]]:
        target = ctx.root / rel
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(restored / rel, target)
    if receipt["failed_components"]:
        write(ctx.root / "oof" / "failed_components.json", receipt["failed_components"])


# Validate.

def stage_validate(ctx, backend, status, smoke=False):
    folder = ctx.root / "validate"
    if not smoke and completed(folder, ctx.identity, ["validate.json"]):
        ctx.log("Validate: sealed receipts verified; reusing")
        return read(folder / "validate.json")
    state = {}

    def inputs():
        pop = r38.population(ctx)
        folds = gold(ctx).groupby("fold").painting.nunique().to_dict()
        return {"train_pairs": len(pop["train"]), "dev_pairs": len(pop["dev"]), "p2_pairs": len(pop["gold"]),
                "p2_paintings_per_fold": {int(k): int(v) for k, v in folds.items()},
                "overlay_files": len(pop["overlay_manifest"]["files"])}

    def sealed():
        return {arm: {"rows": len(r39.sealed_feature(ctx, arm)[0])} for arm in ("E1", "E2", "E3")} | {
            "components": [r39.carried(ctx, n).name for n in ("p2_oof.csv", "development_predictions.csv",
                                                              "CSCVA_3_submission.zip", "incumbent_submission.zip")]}

    def reused_v2():
        values, _, meta = r42.sealed_v2(ctx)
        return {"rows": len(values), "features_sha256": meta["files"]["features.npz"]}

    def c2():
        tick = time.time()
        result = r39._c2_only(ctx)
        state["c2_seconds"] = time.time() - tick
        return result

    def splits():
        out = {}
        for fold in sorted(int(f) for f in gold(ctx).fold.unique()):
            train, held = plan.fold_split(gold(ctx), fold)
            out[fold] = {"training_paintings": len(train), "held_out_paintings": len(held)}
        return out

    def snapshots():
        return {name: str(backend.fetch(name)) for name in ("SIGLIP2", "QWEN4B")}

    checks = [
        ("pin_formats", lambda: check_config_pins(ctx.config), ()),
        ("lock_files", lambda: r41.lock_files(ctx), ()),
        ("inputs", inputs, ()),
        ("worker_pins", lambda: worker_pins(ctx), ("inputs",)),
        ("reused_exp042", lambda: reused_exp042(ctx), ("inputs",)),
        ("sealed_exp038", sealed, ("inputs",)),
        ("reused_v2", reused_v2, ("inputs",)),
        ("fold_splits", splits, ("inputs",)),
        ("r0_replay", lambda: {"p2": r38.r0_p2(ctx), "development": r38.r0_development(ctx),
                               "platform": r38.platform_receipt(ctx)}, ("inputs",)),
        ("c2_replay", c2, ("inputs", "sealed_exp038")),
        ("v2_replay", lambda: r42.v2_replay(ctx), ("inputs", "sealed_exp038", "reused_v2")),
        ("k1_replay", lambda: k1_replay(ctx), ("inputs", "reused_v2", "reused_exp042")),
        ("b2_k1_replay", lambda: b2_k1_replay(ctx), ("inputs", "reused_exp042", "sealed_exp038")),
        ("gpus", backend.gpus, ()),
        ("snapshots", snapshots, ()),
    ]
    if ctx.session == "B":
        checks.append(("session_a", lambda: import_session_a(ctx), ("inputs",)))
    receipts, failures = r39.collect(checks)
    receipts["c2_seconds"] = state.get("c2_seconds")
    if failures:
        write(ctx.root / "validate_failures.json", receipts)
        raise ValidationFailed(failures)
    receipts["gpu_list"] = receipts["gpus"]["result"]
    if ctx.session == "B":
        adopt_session_a(ctx, receipts["session_a"]["result"])
    if smoke:
        write(ctx.root / "validate_smoke.json", receipts)
        return receipts
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    write(folder / "validate.json", receipts)
    seal(folder, ctx.identity)
    return receipts


# GPU requests.

# One lock for every file that two GPU threads can write: the shared request files, status.json and the progress
# ZIP. Each goes through one fixed temporary name, so two unguarded writers corrupt it or lose the rename (the
# Windows entrypoint dry run showed both: WinError 32 on images.tmp and on exp043_progress.tmp, and a bad CRC).
SHARED_FILES = threading.RLock()


def images_file(ctx):
    path = ctx.root / "tmp_requests" / "images.json"
    with SHARED_FILES:
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            write(path, r38.population(ctx)["base_manifest"]["images"])
    return path


def gold_file(ctx):
    path = ctx.root / "tmp_requests" / "p2_gold.csv"
    with SHARED_FILES:
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            gold(ctx).to_csv(temp, index=False, lineterminator="\n")
            temp.replace(path)
    return path


def common(ctx):
    return {"base": str(ctx.base.resolve()), "images": str(images_file(ctx).resolve()),
            "gold": str(gold_file(ctx).resolve()), "raw": str((ctx.root / "captions/raw.npz").resolve())}


def cscva_body(ctx, backend, job, folder, deadline):
    return common(ctx) | {"snapshot": str(backend.fetch("SIGLIP2")), "folder": str(folder.resolve()),
                          "fold": job.fold, "seed": job.seed, "freeze_epoch": oof(ctx)["cscva_freeze_epoch"],
                          "deadline": deadline}


def c6_body(ctx, backend, job, folder, deadline):
    return common(ctx) | {"siglip": str(backend.fetch("SIGLIP2")), "qwen": str(backend.fetch("QWEN4B")),
                          "folder": str(folder.resolve()), "fold": job.fold, "stops": oof(ctx)["c6_stops"],
                          "deadline": deadline}


class Backend(r41.Backend):
    """The EXP-041 Backend (GPU discovery, child registry, cancel) plus EXP-043's one-GPU children."""

    def fetch(self, name):
        from st3 import exp038_gpu

        with self.snapshot_lock:
            if name not in self.ctx.models:
                spec = self.ctx.config["snapshots"][name]
                self.ctx.log(f"Fetching and hashing pinned {spec['model']}@{spec['revision'][:12]}")
                path, _ = exp038_gpu.fetch_snapshot(spec, self.ctx.snapshots.get(name))
                self.ctx.models[name] = path
        return self.ctx.models[name]

    def main_environment(self, gpu):
        import os

        entry = self.ctx.interpreters.get("main") or {}
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | entry.get("env", {}) | {
            "CUDA_VISIBLE_DEVICES": str(gpu), "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
        return entry.get("python", sys.executable), env

    def job(self, command, body, gpu, deadline, label, limit=None):
        python, env = self.main_environment(gpu)
        folder = self.ctx.root / "tmp_requests"
        folder.mkdir(parents=True, exist_ok=True)
        out, request = folder / f"{label}_out.json", folder / f"{label}.json"
        out.unlink(missing_ok=True)
        request.write_text(json.dumps(body | {"out": str(out.resolve())}), encoding="utf-8")
        capped = deadline if limit is None else min(deadline, time.time() + limit)
        try:
            r40.run_child([command, "--request", request], capped, self.ctx, env=env, label=f"{label} gpu{gpu}",
                          registry=self, executable=[python, "-u", str(CHILD)])
        except TimeoutError as error:
            if capped < deadline:
                raise RuntimeError(f"{label} exceeded its {limit}s limit") from error
            raise
        return read(out)


def parallel(tasks, backend):
    """Run ``tasks`` ({name: callable}) on threads; a TimeoutError cancels the rest and is re-raised."""
    results, errors = {}, {}

    def run(name, task):
        try:
            results[name] = task()
        except BaseException as error:  # noqa: BLE001 - re-raised below in the main thread
            errors[name] = error
            if isinstance(error, TimeoutError):
                backend.cancel()

    threads = [threading.Thread(target=run, args=item, daemon=True) for item in tasks.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for error in errors.values():
        if isinstance(error, TimeoutError):
            raise error
    return results, errors


# Captions, benchmark, smoke and the forecast.

def stage_captions(ctx, backend, gpu):
    folder = ctx.root / "captions"
    identity = captions_identity(ctx)
    if completed(folder, identity, ["raw.npz", "captions.json"]):
        return read(folder / "captions.json")
    r41.clean_unsealed(folder)
    receipt = backend.job("captions", common(ctx) | {"snapshot": str(backend.fetch("SIGLIP2")),
                                                     "folder": str(folder.resolve()),
                                                     "deadline": ctx.clock.work_deadline()},
                          gpu, ctx.clock.work_deadline(), "captions")
    reproduction = receipt["reproduction"]
    rule = ctx.config["captions"]
    if not reproduction["mask_equal"] or reproduction["min_cosine"] < rule["minimum_cosine"]:
        raise ValueError(f"EXP-036 caption targets do not reproduce: {reproduction}")
    if r42.on_kaggle() and rule["bitwise_on_kaggle"] and not reproduction["bitwise"]:
        raise ValueError(f"EXP-036 caption targets are not bitwise on Kaggle (the same platform): {reproduction}")
    for name in list(folder.iterdir()):
        if name.name not in ("raw.npz", "captions.json"):
            shutil.rmtree(name) if name.is_dir() else name.unlink()
    seal(folder, identity)
    return receipt


def smoke_body(ctx, backend, component, folder, steps, passes=2):
    fold = ctx.config["smoke"]["fold"]
    if component == "CSCVA":
        return common(ctx) | {"snapshot": str(backend.fetch("SIGLIP2")), "folder": str(folder.resolve()),
                              "fold": fold, "seed": oof(ctx)["cscva_seeds"][0], "steps": steps,
                              "deadline": ctx.clock.work_deadline()}
    return common(ctx) | {"siglip": str(backend.fetch("SIGLIP2")), "qwen": str(backend.fetch("QWEN4B")),
                          "folder": str(folder.resolve()), "fold": fold, "steps": steps, "passes": passes,
                          "stage": "C", "deadline": ctx.clock.work_deadline()}


def measure(ctx, backend, gpus, passes):
    """16 real steps of CS-CVA and of C6 stage C on fold 1, in parallel on two GPUs (``passes`` 2 = determinism)."""
    steps = ctx.config["smoke"]["steps"]
    folder = ctx.root / "tmp_smoke"
    tasks = {"CSCVA": lambda: backend.job("smoke_cscva", smoke_body(ctx, backend, "CSCVA", folder / "cscva", steps)
                                          | {"passes": passes}, gpus[0], ctx.clock.work_deadline(), "smoke_cscva",
                                          limit=ctx.config["smoke"]["limit_seconds"]),
             "C6": lambda: backend.job("smoke_c6", smoke_body(ctx, backend, "C6", folder / "c6", steps, passes),
                                       gpus[-1], ctx.clock.work_deadline(), "smoke_c6",
                                       limit=ctx.config["smoke"]["limit_seconds"])}
    results, errors = parallel(tasks, backend)
    for name, error in errors.items():
        results[name] = {"failed": f"{type(error).__name__}: {error}"}
    for name, result in results.items():
        if "failed" not in result and not result.get("paintings_per_second"):
            results[name] = result | {"failed": result.get("failure") or "no measured rate"}
    if all("failed" in r for r in results.values()):
        raise RuntimeError(f"Both measurements failed: {results}")
    return results


def estimates(ctx, measured):
    """Seconds per job from the measured step rates: CS-CVA five epochs; C6 A4 + B6 + C6, with A and B scaled
    from the measured stage-C rate by the EXP-037 preflight ratios."""
    pri = ctx.config["forecast"]
    paintings = max(len(plan.fold_split(gold(ctx), f)[0]) for f in sorted(gold(ctx).fold.unique()))
    held = max(len(plan.fold_split(gold(ctx), f)[1]) for f in sorted(gold(ctx).fold.unique()))
    cscva = c6 = None
    if "failed" not in measured["CSCVA"]:
        cs_rate = measured["CSCVA"]["paintings_per_second"]
        cscva = (pri["cscva_overhead_seconds"] + paintings * oof(ctx)["cscva_freeze_epoch"] / cs_rate
                 + held / (cs_rate * pri["prediction_speedup"]))
    if "failed" not in measured["C6"]:
        c_rate = measured["C6"]["paintings_per_second"]
        ratios = pri["c6_stage_rate_ratio_to_C"]
        c6 = (pri["c6_overhead_seconds"] + sum(paintings * oof(ctx)["c6_stops"][s] / (c_rate * ratios[s])
                                               for s in "ABC") + held / pri["c6_prediction_paintings_per_second"])
    return {"CSCVA": cscva, "C6": c6, "fold_training_paintings": paintings, "fold_held_out_paintings": held,
            "method": "CS-CVA: overhead + paintings x 5 / measured rate + held-out / (rate x speedup); C6: overhead + "
                      "sum over A4/B6/C6 of paintings x epochs / (measured C rate x EXP-037 stage ratio) + held-out "
                      "/ prediction rate"}


def fixed_seconds(ctx, validate, elapsed_setup):
    pri = ctx.config["forecast"]
    return {"setup": elapsed_setup, "validate": validate.get("validate_seconds", pri["validate_seconds"]),
            "benchmark": pri["benchmark_seconds"], "captions": pri["captions_seconds"],
            "cpu": pri["cpu_seconds"], "export": pri["export_seconds"]}


def forecast(ctx, measured, validate, elapsed):
    per_job = estimates(ctx, measured)
    gpus = len(validate["gpu_list"])
    session = ctx.config["budget"]["session_hours"] * 3600 - ctx.config["budget"]["persistence_reserve_seconds"]
    usable = [j for j in all_jobs(ctx) if per_job[j.component] is not None]
    plans = plan.session_plans(usable, per_job, gpus, fixed_seconds(ctx, validate, elapsed), session,
                               ctx.config["budget"]["forecast_margin"])
    return {"per_job_seconds": per_job, "gpus": gpus, "session_seconds": session,
            "margin": ctx.config["budget"]["forecast_margin"], "plans": plans}


def stage_smoke(ctx, backend, status, validate):
    gpus = validate["gpu_list"]
    captions = stage_captions(ctx, backend, gpus[0])
    measured = measure(ctx, backend, gpus, passes=2)
    probe = probe_8b(ctx, backend, gpus[0], measured)
    elapsed = time.time() - ctx.clock.started
    budget = forecast(ctx, measured, validate, elapsed=ctx.config["forecast"]["setup_seconds"])
    determinism = {k: {"bitwise": v.get("bitwise"), "max_loss_difference": v.get("max_loss_difference"),
                       "max_weight_difference": v.get("max_weight_difference")} for k, v in measured.items()}
    result = {"mode": "SMOKE_ONLY", "session": ctx.session, "submission_produced": False, "gpus": gpus,
              "validate": {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v},
              "replays": {k: validate[k]["result"] for k in ("k1_replay", "b2_k1_replay", "v2_replay")},
              "captions": captions, "measured": measured, "determinism": determinism, "c6_8b": probe,
              "forecast": budget | {"smoke_elapsed_seconds": elapsed}}
    write(ctx.output / f"{ctx.name}_smoke.json", result)
    return result


def probe_8b(ctx, backend, gpu, measured):
    """C6's recipe on Qwen3-VL-8B-Instruct: 16 real steps on one T4, peak VRAM, rate and the projected times."""
    spec = ctx.config["c6_8b"]
    folder = ctx.root / "tmp_smoke" / "c6_8b"
    try:
        snapshot = backend.fetch("QWEN8B")
        body = smoke_body(ctx, backend, "C6", folder, ctx.config["smoke"]["steps"], passes=1) | {
            "qwen": str(snapshot), "qwen_8b_config": str(qwen8b_config(ctx).resolve()),
            "qwen_width": spec["qwen_width"], "qwen_layers": spec["qwen_layers"]}
        result = backend.job("probe_c6_8b", body, gpu, ctx.clock.work_deadline(), "probe_c6_8b",
                             limit=ctx.config["smoke"]["limit_seconds"])
    except TimeoutError:
        raise
    except Exception as error:  # The 8B price is reported, never fatal to the smoke.
        return {"measured": False, "reason": f"{type(error).__name__}: {error}"}
    if not result.get("fits_one_gpu"):
        return result | {"measured": True, "fits_one_t4": False,
                         "two_t4_split": spec["two_t4_split"]}
    pri = ctx.config["forecast"]
    paintings = result["training_paintings"]
    rate = result["paintings_per_second"]
    epoch_c = paintings / rate
    schedule = sum(paintings * oof(ctx)["c6_stops"][s] / (rate * pri["c6_stage_rate_ratio_to_C"][s]) for s in "ABC")
    return result | {"measured": True, "fits_one_t4": True, "projected_stage_c_epoch_seconds": epoch_c,
                     "projected_fold_schedule_seconds": schedule,
                     "projected_five_folds_gpu_hours": 5 * schedule / 3600,
                     "rate_vs_4b": (rate / measured["C6"]["paintings_per_second"]
                                    if "failed" not in measured["C6"] else None),
                     "projection": "A and B scaled from the measured stage-C rate by the EXP-037 4B stage ratios"}


def qwen8b_config(ctx):
    path = ctx.root / "tmp_requests" / "qwen8b.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    base = read(ROOT / "configs/competition_semantic_vlm.json")
    spec = ctx.config["snapshots"]["QWEN8B"]
    write(path, base | {"model": spec["model"], "revision": spec["revision"], "weight_sha256": spec["weights_sha256"],
                        "git_blobs": spec["metadata_git_blobs"]})
    return path


def stage_benchmark(ctx, backend, status, validate):
    folder = ctx.root / "benchmark"
    identity = job_identity(ctx, plan.Job("benchmark", "benchmark", 0))
    gpus = validate["gpu_list"]
    if not completed(folder, identity, ["benchmark.json"]):
        captions = stage_captions(ctx, backend, gpus[0])
        measured = measure(ctx, backend, gpus, passes=1)
        r41.clean_unsealed(folder)
        folder.mkdir(parents=True, exist_ok=True)
        write(folder / "benchmark.json", {"measured": measured, "captions": captions})
        seal(folder, identity)
    elif not completed(ctx.root / "captions", captions_identity(ctx), ["raw.npz", "captions.json"]):
        stage_captions(ctx, backend, gpus[0])
    measured = read(folder / "benchmark.json")["measured"]
    for component, result in measured.items():
        if "failed" in result:
            mark_failed(ctx, component, f"benchmark: {result['failed']}", threading.Lock())
            status.piece(component, "FAILED_OPTIONAL", result["failed"])
    budget = forecast(ctx, measured, validate, elapsed=time.time() - ctx.clock.started)
    write(ctx.root / "budget_plan.json", budget)
    return budget


# OOF training: two GPU fold queues.

def job_folder(ctx, job):
    return ctx.root / "oof" / job.name


def job_done(ctx, job):
    return completed(job_folder(ctx, job), job_identity(ctx, job), ["heldout.csv", "train.json"])


def failed_components(ctx):
    path = ctx.root / "oof" / "failed_components.json"
    return read(path) if path.is_file() else {}


def mark_failed(ctx, component, reason, lock):
    with lock:
        failed = failed_components(ctx)
        failed.setdefault(component, reason)
        (ctx.root / "oof").mkdir(parents=True, exist_ok=True)
        write(ctx.root / "oof" / "failed_components.json", failed)


def check_heldout(ctx, job, folder):
    """The child's held-out predictions: exactly the fold's P2 keys, finite six-decimal probabilities, and a
    leakage receipt with zero held-out paintings anywhere on the training side."""
    _, _, keys = plan.fold_pairs(r38.population(ctx)["train"], gold(ctx), job.fold)
    frame = pd.read_csv(folder / "heldout.csv", dtype=KEY_TYPES)
    if list(frame.columns) != [*KEYS, "p_positive"] or not frame[KEYS].equals(keys[KEYS]):
        raise ValueError(f"{job.name} held-out keys differ from fold {job.fold}")
    q = frame.p_positive.to_numpy(dtype=float)
    if not np.isfinite(q).all() or ((q < 0) | (q > 1)).any() or not np.array_equal(q, np.round(q, 6)):
        raise ValueError(f"{job.name} held-out probabilities are invalid")
    leak = read(folder / "train.json")["leakage"]
    if any(leak[k] for k in ("held_out_in_training_list", "held_out_in_caption_targets", "held_out_in_sampler",
                             "held_out_in_statistics")) or leak["fold"] != job.fold:
        raise ValueError(f"{job.name} leakage receipt is not clean: {leak}")


def run_job(ctx, backend, job, gpu):
    folder = job_folder(ctx, job)
    r41.clean_unsealed(folder)  # A killed fold restarts from scratch (resume is per fold).
    deadline = ctx.clock.work_deadline()
    body = (cscva_body if job.component == "CSCVA" else c6_body)(ctx, backend, job, folder, deadline)
    command = "cscva_fold" if job.component == "CSCVA" else "c6_fold"
    tick = time.time()
    backend.job(command, body, gpu, deadline, job.name)
    check_heldout(ctx, job, folder)
    write(folder / "job.json", {"gpu": gpu, "seconds": time.time() - tick})
    seal(folder, job_identity(ctx, job))
    return time.time() - tick


def stage_oof(ctx, backend, status, validate, budget):
    """Fold queues on every GPU. A job starts only if its margin-scaled estimate ends before the allowance; a
    failing job marks its component FAILED_OPTIONAL and drops its remaining jobs."""
    gpus = validate["gpu_list"]
    estimates_ = budget["per_job_seconds"]
    margin = ctx.config["budget"]["forecast_margin"]
    pending = [job for job in all_jobs(ctx) if not job_done(ctx, job)]
    lock, record = threading.Lock(), {"ran": [], "skipped": [], "failed": []}

    def take():
        with lock:
            failed = failed_components(ctx)
            while pending:
                job = pending.pop(0)
                if job.component in failed:
                    record["failed"].append(job.name)
                    continue
                if estimates_[job.component] is not None and plan.can_start(
                        estimates_[job.component], time.time(), ctx.clock.work_deadline(), margin):
                    return job
                record["skipped"].append(job.name)
            return None

    def worker(gpu):
        while True:
            job = take()
            if job is None:
                return
            ctx.log(f"OOF training: {job.name} on GPU {gpu} (estimate {estimates_[job.component] / 60:.0f} min)")
            try:
                seconds = run_job(ctx, backend, job, gpu)
            except TimeoutError:
                raise
            except Exception as error:  # One component failing never stops the other.
                reason = f"{job.name}: {type(error).__name__}: {error}"
                mark_failed(ctx, job.component, reason, lock)
                with SHARED_FILES:
                    status.piece(job.component, "FAILED_OPTIONAL", reason)
                continue
            with lock:
                record["ran"].append({"job": job.name, "gpu": gpu, "seconds": seconds})
            with SHARED_FILES:
                r38.progress(ctx)

    results, errors = parallel({f"gpu{g}": (lambda g=g: worker(g)) for g in gpus}, backend)
    if errors:
        raise next(iter(errors.values()))
    done = [job.name for job in all_jobs(ctx) if job_folder(ctx, job).exists() and job_done(ctx, job)]
    failed = failed_components(ctx)
    remaining = [j.name for j in all_jobs(ctx) if j.name not in done and j.component not in failed]
    summary = record | {"done": done, "remaining": remaining, "failed_components": failed}
    write(ctx.root / "oof_status.json", summary)
    return summary


def export_session_a(ctx, summary):
    """Session A's sealed outputs (captions, benchmark, every finished job) as a .zip and a .b64 for Kaggle."""
    write(ctx.root / "session_a.json", {"jobs_done": summary["done"], "remaining": summary["remaining"],
                                        "failed_components": summary["failed_components"],
                                        "overlay_manifest_sha256": ctx.overlay_sha})
    folders = [ctx.root / "captions", ctx.root / "benchmark", *[ctx.root / "oof" / n for n in summary["done"]]]
    files = [ctx.root / "session_a.json", *[p for f in folders for p in sorted(f.rglob("*")) if p.is_file()]]
    if (ctx.root / "oof" / "failed_components.json").is_file():
        files.append(ctx.root / "oof" / "failed_components.json")
    archive = ctx.output / f"{SESSION_A}.zip"
    digest = publish(archive, ctx.root, files, ctx.overlay_sha)
    encoded = ctx.output / f"{SESSION_A}.b64"
    encoded.write_bytes(base64.encodebytes(archive.read_bytes()))
    receipt = {"zip_sha256": digest, "b64_sha256": sha(encoded), "jobs_done": summary["done"],
               "remaining": summary["remaining"], "next": "Attach exp043_session_a.b64 as a dataset, set "
               "SESSION = 'B' and SESSION_A_SHA256 to zip_sha256, then Run All."}
    write(ctx.output / f"{SESSION_A}.json", receipt)
    ctx.log(f"Session A output: {encoded.name} (decoded ZIP SHA-256 {digest})")
    return receipt


# P2 evaluation.

def component_frames(ctx, summary):
    """Per-component OOF frames on the P2 keys: CS-CVA-3 = round6 mean of the three seeds, fold by fold."""
    keys = gold(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    failed = dict(summary["failed_components"])
    out = {}
    folds = sorted(int(f) for f in gold(ctx).fold.unique())
    for component in ("CSCVA", "C6"):
        if component in failed:
            continue
        pieces = []
        for fold in folds:
            fold_keys = gold(ctx).loc[gold(ctx).fold.eq(fold), KEYS].sort_values(KEYS, ignore_index=True)
            if component == "CSCVA":
                seeds = [pd.read_csv(job_folder(ctx, plan.Job(f"CSCVA_fold{fold}_seed{s}", "CSCVA", fold, s)) /
                                     "heldout.csv", dtype=KEY_TYPES) for s in oof(ctx)["cscva_seeds"]]
                pieces.append(science.mean_of(seeds, fold_keys))
            else:
                pieces.append(science.canonical(pd.read_csv(job_folder(ctx, plan.Job(f"C6_fold{fold}", "C6", fold)) /
                                                            "heldout.csv", dtype=KEY_TYPES), fold_keys))
        frame = pd.concat(pieces, ignore_index=True).sort_values(KEYS, ignore_index=True)
        out["CSCVA3" if component == "CSCVA" else "C6"] = science.canonical(frame, keys)
    return out, failed


def standalone(ctx, frames):
    joined = gold(ctx)[[*KEYS, "fold", "k", "n"]].copy()
    for name, frame in frames.items():
        joined[name] = joined[KEYS].merge(frame, on=KEYS, validate="one_to_one").p_positive.to_numpy()
    out = {}
    for scope, block in science.scopes(joined, ctx.config["test_like_excluded"]):
        out[scope] = {name: science.pooled(block, name) | {
            "folds": {int(f): science.pooled(part, name)["cultural_contrast"] for f, part in block.groupby("fold")}}
            for name in frames}
    return out


def residual_correlations(ctx, frames):
    from st3.exp037_diagnostics import pair_diversity
    from st3.metrics import painting_scores

    joined = gold(ctx)[[*KEYS, "k", "n"]].copy()
    joined["p"] = joined.k / joined.n
    for name, frame in frames.items():
        joined[name] = joined[KEYS].merge(frame, on=KEYS, validate="one_to_one").p_positive.to_numpy()
    out = {}
    for scope, block in science.scopes(joined, ctx.config["test_like_excluded"]):
        scored = painting_scores(block, prediction="K")
        eligible = set(scored.loc[scored.status.eq("scored"), "painting"])
        out[scope] = {name: pair_diversity(block, ["K", name], eligible)[0]["centered_residual_r"]
                      for name in frames if name != "K"}
    return out


def k1r(ctx):
    """Inner 4-fold CV per outer fold, then K1r's OOF from the evaluation runs at the chosen factors."""
    from threadpoolctl import threadpool_limits

    cfg = ctx.config["k1r"]
    features = r42.features_for(ctx)
    choices, inner = {}, {}
    with threadpool_limits(limits=ctx.config["runtime"]["ridge_threads"]):
        for fold in sorted(int(f) for f in gold(ctx).fold.unique()):
            train = gold(ctx).loc[gold(ctx).fold.ne(fold)]
            tick = time.time()
            choice, scores, receipts = plan.inner_choice(train, features, ctx.track1, cfg["factors"], cfg["inner_folds"],
                                                         cfg["inner_seed"] + fold, ctx.config["test_like_excluded"])
            choices[fold] = choice
            inner[fold] = {"choice": choice, "scores": {str(k): v for k, v in scores.items()}, "fits": receipts,
                           "seconds": time.time() - tick}
            ctx.log(f"K1r fold {fold}: inner choice x{choice} ({time.time() - tick:.0f}s)")
    frames = {factor: k1_frame(ctx, factor)[0] for factor in sorted(set(choices.values()) | {1.0})}
    k1, k1r_frame = frames[1.0], plan.assemble_by_fold(frames, choices)
    median = plan.median_factor(list(choices.values()), cfg["factors"])
    table = k1[[*KEYS, "fold"]].assign(K1=k1.K1.to_numpy())
    table = table.merge(k1r_frame[[*KEYS, "K1"]].rename(columns={"K1": "K1r"}), on=KEYS, validate="one_to_one")
    report, _, _ = science.p2_report(gold(ctx), table, ["K1", "K1r"], {}, ctx.config | {
        "gate": ctx.config["decision"] | {"reference": "K1"}})
    gate = plan.k1r_gate(report, ctx.config["decision"])
    return {"choices": {str(k): v for k, v in choices.items()}, "deployment_factor": median, "inner": inner,
            "gate": gate, "report": report, "passed": gate["passed"]}, table


def stage_p2(ctx, status, summary):
    folder = ctx.root / "p2"
    if completed(folder, ctx.identity, ["p2.json", "rows.csv"]):
        return read(folder / "p2.json")
    tick = time.time()
    k1r_result, k_table = k1r(ctx)
    core = "K1r" if k1r_result["passed"] else "K1"
    keys = gold(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    k_frame = science.canonical(k_table[KEYS].assign(p_positive=k_table[core].to_numpy()), keys)
    components, failed = component_frames(ctx, summary)
    alone = standalone(ctx, components | {"K": k_frame})
    guard = ctx.config["plausibility"]["minimum_full_contrast"]
    for name in list(components):
        full = alone["full"][name]["cultural_contrast"]
        if not plan.plausible(full, guard):
            failed[{"CSCVA3": "CSCVA", "C6": "C6"}[name]] = f"standalone pooled full P2 Contrast {full:.4f} < {guard}"
            status.piece(name, "FAILED_OPTIONAL", failed[{"CSCVA3": "CSCVA", "C6": "C6"}[name]])
            del components[name]
    missing = {"CSCVA3" if c == "CSCVA" else c for c in failed}
    weights = rows(ctx)
    keep, reference, restricted = plan.available_rows(weights, missing)
    frames = {"K": k_frame} | components
    table = gold(ctx)[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    for name, w in keep.items():
        table[name] = table[KEYS].merge(plan.compose(name, w, frames, keys, ctx.config), on=KEYS,
                                         validate="one_to_one").p_positive.to_numpy()
    config = ctx.config | {"gate": ctx.config["decision"] | {"reference": reference}}
    report, paintings, _ = science.p2_report(gold(ctx), table, list(keep), {}, config)
    decision = plan.decide(report, keep, reference, ctx.config["decision"])
    gate_row = decision["selected"]
    if restricted is not None:  # W0 itself is unmeasured on P2: never replace it automatically.
        decision |= {"p2_only": decision["selected"], "p2_reference": reference, "selected": plan.REFERENCE,
                     "replaces_reference": False,
                     "reason": f"a component failed, so W0 is unmeasured on P2; against the restricted reference "
                               f"{reference} the rule picks {decision['selected']} ({decision['reason']}); W0 stays "
                               f"and the P2-only result needs an owner decision"}
    nested = plan.nested_crossfit(gold(ctx), table, keep, reference, ctx.config)
    twin = plan.without_c6(weights[gate_row])
    gate_table = table[[*KEYS, "fold", gate_row]].copy()
    if set(plan.needs(twin)) <= set(frames):
        twin_frame = plan.compose("no_c6", twin, frames, keys, ctx.config | {"rows": {"no_c6": twin}})
        gate_table["no_c6"] = gate_table[KEYS].merge(twin_frame, on=KEYS, validate="one_to_one").p_positive.to_numpy()
    c6_gate = plan.c6_gate(gold(ctx), gate_table, gate_row, weights, ctx.config, failed=missing)
    languages = plan41.language_deltas(gold(ctx), table, [n for n in keep if n != reference], reference=reference,
                                       excluded=ctx.config["test_like_excluded"])
    correlations = residual_correlations(ctx, {"K": k_frame} | components)
    result = {"core": core, "k1r": {k: v for k, v in k1r_result.items() if k != "report"},
              "components_failed": failed, "reference": reference, "restricted_reference_weights": restricted,
              "rows": {n: weights[n] for n in keep}, "dropped_rows": sorted(set(weights) - set(keep)),
              "decision": decision, "nested_crossfit": nested, "c6_gate": c6_gate, "standalone": alone,
              "centered_residual_r_vs_K": correlations, "seconds": time.time() - tick,
              "selection_uses_development": False}
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    table.to_csv(folder / "rows.csv", index=False, lineterminator="\n", float_format="%.6f")
    k_table.to_csv(folder / "k1_k1r.csv", index=False, lineterminator="\n", float_format="%.6f")
    for name, frame in components.items():
        frame.to_csv(folder / f"{name}_oof.csv", index=False, lineterminator="\n", float_format="%.6f")
    paintings.to_csv(folder / "painting_contrast.csv", index=False, lineterminator="\n")
    languages.to_csv(folder / "language_deltas.csv", index=False, lineterminator="\n")
    write(folder / "report.json", {"rows": report, "k1r": k1r_result["report"]})
    write(folder / "c6_scaling_gate.json", c6_gate)
    write(folder / "p2.json", result)
    seal(folder, ctx.identity)
    return result


# Development (report only) and submissions.

def development_core(ctx, p2):
    """K1 from the sealed EXP-042 Development predictions; K1r refit on all training paintings at the median."""
    if p2["core"] == "K1":
        return development_k1(ctx), None, None
    from threadpoolctl import threadpool_limits

    pop = r38.population(ctx)
    features = r42.features_for(ctx)
    factor = p2["k1r"]["deployment_factor"]
    with threadpool_limits(limits=ctx.config["runtime"]["ridge_threads"]), plan.v2_strength(factor):
        heads, banks, info, visual = science.deployment_fit(pop["train"], features, None, (plan.ARM,), ctx.track1,
                                                            ctx.neighborhood, plan.K1)
        frame, _ = science.development_predictions(heads, banks, visual, pop["dev"][KEYS], features, None, plan.K1,
                                                   ctx.neighborhood)
    bundle = (heads, banks, features, sorted(pop["train"].painting.unique()))
    return science.canonical(science.system_frame(frame, "K1"), pop["dev"]), {"factor": factor, "fit": info}, bundle


def stage_development(ctx, status, p2):
    folder = ctx.root / "development"
    if completed(folder, ctx.identity, ["scores.json"]):
        return read(folder / "scores.json")
    pop = r38.population(ctx)
    dev = pop["dev"]
    core, refit, bundle = development_core(ctx, p2)
    cscva3, c6 = r39.components(ctx)
    frames = {"K": core, "CSCVA3": cscva3, "C6": c6}
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    if bundle is not None:  # K1r's heads and banks, in the EXP-042 bundle layout, for the January path.
        heads, banks, features, train_paintings = bundle
        r38.save_bundle(folder / "bundle", heads, banks, features, train_paintings, plan.K1, ctx)
        write(folder / "bundle_k1r.json", {"strength_factor": refit["factor"], "rule": plan.v2_rule(
            ctx.track1["ridge"], refit["factor"]), "files": read(folder / "bundle/manifest.json")["files"]})
    archives, canonical = {}, {}
    weights = rows(ctx)
    for name in weights:  # Every row's Development ZIP, also rows dropped on P2 (report only).
        prediction = plan.compose(name, weights[name], frames, dev[KEYS], ctx.config)
        archive = write_submission(prediction, dev, folder / "submissions", f"{ctx.name}_{name}_submission")
        archives[name] = {"zip": archive.relative_to(ctx.root).as_posix(), "sha256": sha(archive),
                          "weights": weights[name], "core": p2["core"],
                          "eligibility": ctx.config["eligibility"]["unconfirmed_label"]}
        canonical[name] = submission.validate_archive(archive, dev)
    if p2["core"] == "K1r":
        archive = write_submission(core, dev, folder / "submissions", f"{ctx.name}_K1r_submission")
        archives["K1r"] = {"zip": archive.relative_to(ctx.root).as_posix(), "sha256": sha(archive), "weights": None,
                           "core": "K1r", "eligibility": ctx.config["eligibility"]["unconfirmed_label"]}
        canonical["K1r"] = submission.validate_archive(archive, dev)
    gold_dev = pd.read_csv(ctx.base / "scoring/dev_gold.csv")
    incumbent = submission.validate_archive(r39.carried(ctx, "incumbent_submission.zip"), dev)
    b2_k1 = submission.validate_archive(exp042_file(ctx, ctx.config["reuse"]["exp042"]["best_submission"]), dev)
    references = {"B2_K1_exp042": b2_k1, "incumbent_B2_C2": incumbent}
    scores = science.development_scores(gold_dev, canonical | references, ctx.config["test_like_excluded"])
    intervals = science.development_intervals(gold_dev, canonical, {"B2_K1_exp042": b2_k1},
                                              ctx.config["test_like_excluded"], ctx.config["diagnostic_seed"])
    w0_member = zip_member(ctx.root / archives["W0"]["zip"]) if "W0" in archives else None
    w0_equals = None if w0_member is None else (w0_member == zip_member(exp042_file(
        ctx, ctx.config["reuse"]["exp042"]["best_submission"])))
    if p2["core"] == "K1" and w0_equals is False:
        raise ValueError("W0 with K1 on Development differs from the B2_K1 predictions member")
    write(folder / "scores.json", {"scores": scores, "intervals": intervals, "archives": archives,
                                   "w0_k1_equals_b2_k1_member": w0_equals, "k1r_refit": refit,
                                   "development_selection": "none; Development is reporting only"})
    seal(folder, ctx.identity)
    return read(folder / "scores.json")


def stage_submissions(ctx, p2, scores):
    dev = r38.population(ctx)["dev"]
    for name, item in scores["archives"].items():
        if sha(ctx.root / item["zip"]) != item["sha256"]:
            raise ValueError(f"Submission archive changed: {name}")
        frame = submission.validate_archive(ctx.root / item["zip"], dev)
        if not frame[KEYS].equals(dev[KEYS]):
            raise ValueError(f"{name} key order differs")
    selected, core = p2["decision"]["selected"], p2["core"]
    best = ctx.root / f"{ctx.name}_best_submission.zip"
    if selected == plan.REFERENCE and core == "K1":
        source = exp042_file(ctx, ctx.config["reuse"]["exp042"]["best_submission"])
        recipe = {"decision": "NO_CHANGE", "submission": "B2_K1_cscva3 (EXP-042, byte-identical)",
                  "formula": "round6(0.80 * round6(0.75 * K1 + 0.25 * CS-CVA-3) + 0.20 * C6)"}
    else:
        source = ctx.root / scores["archives"][selected]["zip"]
        w = rows(ctx)[selected]
        recipe = {"decision": "CHANGED", "submission": f"{selected} with {core}",
                  "formula": (f"round6(0.80 * round6(0.75 * {core} + 0.25 * CS-CVA-3) + 0.20 * C6)"
                              if selected == plan.REFERENCE else
                              f"round6({w['K']} * {core} + {w['CSCVA3']} * CS-CVA-3 + {w['C6']} * C6)")}
    copy_verified(source, best)
    submission.validate_archive(best, dev)
    if recipe["decision"] == "NO_CHANGE" and sha(best) != ctx.config["reuse"]["exp042"]["best_sha256"]:
        raise ValueError("The NO_CHANGE best ZIP is not byte-identical to B2_K1 e7a48d8f")
    selection = recipe | {"selected_row": selected, "core": core, "weights": rows(ctx)[selected],
                          "best_sha256": sha(best), "k1r_passed": p2["k1r"]["passed"],
                          "k1r_deployment_factor": p2["k1r"]["deployment_factor"],
                          "eligibility": ctx.config["eligibility"]["unconfirmed_label"],
                          "dependencies": ctx.config["dependencies"], "development_used_for_selection": False}
    decision = {"decision": recipe["decision"], "selected_row": selected, "core": core,
                "reason": p2["decision"]["reason"], "replaces_reference": p2["decision"]["replaces_reference"],
                "k1r": p2["k1r"]["gate"], "c6_scaling_gate": p2["c6_gate"]["decision"],
                "components_failed": p2["components_failed"], "nested_crossfit": p2["nested_crossfit"],
                "rule": ctx.config["decision"], "pieces": read(ctx.root / "status.json")["pieces"]}
    write(ctx.root / "decision.json", decision)
    write(ctx.root / "selection.json", selection)
    shutil.copyfile(ctx.root / "p2/c6_scaling_gate.json", ctx.root / "c6_scaling_gate.json")
    return decision, selection


# Pipeline.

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
        tick = time.time()
        r38.stage_setup(ctx, backend, status)
        ctx.identity |= {"mode": "smoke" if smoke else "full"}
        status.done(stages[0])
        status.begin(stages[1])
        tick = time.time()
        validate = stage_validate(ctx, backend, status, smoke)
        validate["validate_seconds"] = time.time() - tick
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
        summary = stage_oof(ctx, backend, status, validate, budget)
        status.done(stages[3])
        r38.progress(ctx)
        if ctx.session == "A" or summary["remaining"]:
            receipt = export_session_a(ctx, summary)
            state = "SESSION_A_COMPLETE" if ctx.session == "A" else "NEEDS_SESSION_B"
            status.state |= {"state": state, "session_a": receipt, "submission_produced": False}
            status.save()
            outcome = state
            return receipt
        status.begin(stages[4])
        p2 = stage_p2(ctx, status, summary)
        status.done(stages[4])
        r38.progress(ctx)
        status.begin(stages[5])
        scores = stage_development(ctx, status, p2)
        status.done(stages[5])
        status.begin(stages[6])
        decision, selection = stage_submissions(ctx, p2, scores)
        status.done(stages[6])
        status.begin(stages[7])
        status.state["state"] = "EXPORTING"
        status.save()
        digests = r38.stage_export(ctx, scores, decision)
        copy_verified(ctx.root / "c6_scaling_gate.json", ctx.output / "c6_scaling_gate.json")
        status.done(stages[7])
        status.begin(stages[8])
        status.state |= {"state": "COMPLETE", "decision": decision["decision"], "selected": decision["selected_row"]}
        status.save()
        write(success, {"decision": decision["decision"], "selected_row": decision["selected_row"],
                        "core": decision["core"], "best_sha256": selection["best_sha256"],
                        "c6_scaling_gate": decision["c6_scaling_gate"], "exports": digests})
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


# Entry points.

def cpu_validate(args):
    """Every CPU integrity check (no downloads, no GPU)."""
    args.output.mkdir(parents=True, exist_ok=True)
    overlay = restore_overlay(args.overlay, args.overlay_sha, args.base_sha, args.output / "tmp_overlay_restored",
                              manifest_name=MANIFEST)
    ctx = Context(base=args.base, overlay=overlay, root=args.output, output=args.output, base_sha=args.base_sha,
                  overlay_sha=args.overlay_sha, clock=Clock(time.time(), 10, 0))
    ctx.identity = {"cpu_validate": True}
    receipts, failures = r39.collect([
        ("pin_formats", lambda: check_config_pins(ctx.config), ()),
        ("lock_files", lambda: r41.lock_files(ctx), ()),
        ("inputs", lambda: len(gold(ctx)), ()),
        ("worker_pins", lambda: worker_pins(ctx), ("inputs",)),
        ("reused_exp042", lambda: reused_exp042(ctx), ("inputs",)),
        ("sealed_exp038", lambda: {arm: len(r39.sealed_feature(ctx, arm)[0]) for arm in ("E1", "E2", "E3")},
         ("inputs",)),
        ("reused_v2", lambda: len(r42.sealed_v2(ctx)[0]), ("inputs",)),
        ("r0_replay", lambda: {"p2": r38.r0_p2(ctx), "development": r38.r0_development(ctx)}, ("inputs",)),
        ("c2_replay", lambda: r39._c2_only(ctx), ("inputs", "sealed_exp038")),
        ("v2_replay", lambda: r42.v2_replay(ctx), ("inputs", "sealed_exp038", "reused_v2")),
        ("k1_replay", lambda: k1_replay(ctx), ("inputs", "reused_v2", "reused_exp042")),
        ("b2_k1_replay", lambda: b2_k1_replay(ctx), ("inputs", "reused_exp042", "sealed_exp038")),
    ])
    checks = []
    for name in ("r0_replay", "c2_replay", "v2_replay", "k1_replay"):
        result = receipts.get(name, {}).get("result") or {}
        for part in (result.get("p2", {}), result.get("development", {}), result):
            checks += part.get("checks", []) if isinstance(part, dict) else []
    k1 = (receipts.get("k1_replay") or {}).get("result") or {}
    summary = {"status": "FAIL" if failures else "PASS", "failures": failures, "checks": len(checks),
               "worker_pins": (receipts.get("worker_pins") or {}).get("result"),
               "b2_k1_replay": (receipts.get("b2_k1_replay") or {}).get("result"),
               "k1_replay_exact": k1.get("exact"),
               "k1_replay_max_abs_difference": max((c["max_abs_difference"] for c in k1.get("checks", [])), default=None),
               "exact": bool(checks) and all(c["exact"] for c in checks),
               "max_ratio_to_threshold": max((c["max_abs_difference"] / c["threshold"] for c in checks), default=None),
               "platform": r38.platform_receipt(ctx)}
    write(args.output / "cpu_validate.json", {"summary": summary, "receipts": receipts})
    print(json.dumps(summary, indent=1))
    return 1 if failures else 0


def build_run(args):
    clock = Clock(args.started, args.hours, configs()[0]["budget"]["persistence_reserve_seconds"])
    ctx = Context(base=args.base, overlay=args.overlay, root=args.output / "exp043_run", output=args.output,
                  base_sha=args.base_sha, overlay_sha=args.overlay_sha, clock=clock, snapshots={},
                  interpreters=r41.load_interpreters(args.interpreters), session=args.session,
                  session_a=args.session_a, session_a_sha=args.session_a_sha)
    if args.resume:
        ctx.root.mkdir(parents=True, exist_ok=True)
        if any(ctx.root.iterdir()):
            raise ValueError("Resume needs a fresh /kaggle/working/exp043_run")
        restore(args.resume, ctx.root, args.overlay_sha)
    return ctx, Backend(ctx)


def run(args):
    if args.entrypoint_dry_run:
        import dry_run_exp043

        return dry_run_exp043.entrypoint_dry_run(args)
    ctx, backend = build_run(args)
    run_pipeline(ctx, backend, smoke=args.smoke)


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
    p.add_argument("--smoke", action="store_true", help="SMOKE_ONLY: measurements and forecast, no submission")
    p.add_argument("--session", choices=SESSIONS, default="ALL")
    p.add_argument("--session-a", type=Path, help="SESSION B: Session A's exp043_session_a.b64")
    p.add_argument("--session-a-sha", help="SESSION B: the decoded Session A ZIP SHA-256")
    p.add_argument("--entrypoint-dry-run", action="store_true",
                   help="Checklist item 11: the real run entrypoint with a stubbed process boundary; --overlay is the "
                        "mounted (unrestored) overlay; runs every SESSION")
    args = parser.parse_args()
    result = {"run": run, "cpu-validate": cpu_validate}[args.command](args)
    if isinstance(result, int):
        sys.exit(result)


if __name__ == "__main__":
    main()
