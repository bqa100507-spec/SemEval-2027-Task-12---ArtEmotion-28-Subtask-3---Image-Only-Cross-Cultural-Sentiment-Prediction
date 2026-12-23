#!/usr/bin/env python3
"""EXP-044 worker: C6 at 8B (five P2 folds and the full-data job), CS-CVA-3 dropped from the wrapper.

Full mode: Setup -> Validate (collect-all) -> Benchmark -> OOF training -> P2 evaluation -> Development ->
Submission validation -> Export -> Release.
SMOKE_ONLY: Setup -> Validate -> Smoke (16 real C6-8B steps on fold 1 twice, a 32-image inference timing, the
forecast for one Run All and for two sessions); no submission.

The EXP-043 harness is reused unchanged: the fold trainer (``st3.exp043_gpu``), the fold queues and the session
planner (``SESSION = ALL | A | B``), the leakage checks, the deterministic ZIP writer and the SHARED_FILES lock. The
sealed EXP-043 outputs are reused and verified at Validate: the P2 OOF of C6-4B and CS-CVA-3, the K1 OOF, the
caption raw sums and the folds; the deployed C6-4B and CS-CVA-3 Development predictions come from the pinned
overlay chain. No 4B or CS-CVA job is retrained. Nothing is selected on Development.
"""

import argparse
import base64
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
import run_exp043 as r43
from st3 import data, submission
from st3 import exp038 as science
from st3 import exp041 as plan41
from st3 import exp043 as plan43
from st3 import exp044 as plan
from st3.exp036_io import read, restore, sha, write
from st3.exp038_io import (BudgetStop, Clock, check_config_pins, completed, copy_verified, publish, restore_overlay,
                           seal, verify_seal, write_submission, zip_member)

STAGES = r43.STAGES
SMOKE_STAGES = r43.SMOKE_STAGES
SESSIONS = r43.SESSIONS
MANIFEST = "exp044_manifest.json"
CHILD = ROOT / "scripts/exp044_child.py"
SESSION_A = "exp044_session_a"
KEYS = data.KEYS
KEY_TYPES = r43.KEY_TYPES
SHARED_FILES = r43.SHARED_FILES  # the EXP-043 lock, unchanged


def configs():
    return (read(ROOT / "configs/exp044.json"), read(ROOT / "configs/competition_track1.json"),
            read(ROOT / "configs/competition_neighborhood_residual.json"))


class Context(r42.Context):
    name = "exp044"
    manifest_name = MANIFEST
    config_file = "configs/exp044.json"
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
    return r43.gold(ctx)


def folds(ctx):
    return sorted(int(f) for f in gold(ctx).fold.unique())


def all_jobs(ctx):
    if folds(ctx) != oof(ctx)["folds"]:
        raise ValueError(f"P2 folds {folds(ctx)} differ from the config {oof(ctx)['folds']}")
    return plan.jobs(folds(ctx))


def job_identity(ctx, job):
    return r43.job_identity(ctx, job)


def benchmark_job():
    return plan43.Job("benchmark", "benchmark", 0)


# Reused, pinned inputs: the EXP-043 outputs.

def exp043_file(ctx, name):
    path = ctx.overlay / name
    if sha(path) != ctx.config["reuse"]["exp043"]["files_sha256"][name]:
        raise ValueError(f"Reused EXP-043 file differs from its pin: {name}")
    return path


def exp043_identities(ctx):
    """The EXP-043 seal identities: the P2 folder is a run seal (run.json plus mode full), the captions folder a
    job seal (the run keys without mode plus its job spec)."""
    run = read(exp043_file(ctx, "exp043/run.json"))
    if run["overlay_manifest_sha256"] != ctx.config["reuse"]["exp043"]["results_identity"]:
        raise ValueError("EXP-043 run.json belongs to a different handoff than its results ZIP")
    keep = ("overlay_manifest_sha256", "base_manifest_sha256", "source", "python", "gpu", "packages", "config_sha256")
    captions = {k: run[k] for k in keep} | {"job": {"name": "captions", "component": "captions", "fold": 0,
                                                    "seed": None}}
    return run | {"mode": "full"}, captions


def sealed_p2(ctx, name):
    return pd.read_csv(exp043_file(ctx, f"exp043/p2/{name}"), dtype=KEY_TYPES)


def reused_exp043(ctx):
    pins = ctx.config["reuse"]["exp043"]["files_sha256"]
    for name in pins:
        exp043_file(ctx, name)
    p2_identity, captions_identity = exp043_identities(ctx)
    verify_seal(ctx.overlay / "exp043/p2", p2_identity, ["C6_oof.csv", "CSCVA3_oof.csv", "k1_k1r.csv", "rows.csv"])
    verify_seal(ctx.overlay / "exp043/captions", captions_identity, ["raw.npz", "captions.json"])
    reproduction = read(ctx.overlay / "exp043/captions/captions.json")["reproduction"]
    if not reproduction["mask_equal"] or reproduction["min_cosine"] < r43.read(ROOT / "configs/exp043.json")[
            "captions"]["minimum_cosine"]:
        raise ValueError(f"The sealed EXP-043 caption sums did not reproduce the EXP-036 targets: {reproduction}")
    keys = gold(ctx)[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    for name in ("C6_oof.csv", "CSCVA3_oof.csv"):
        frame = sealed_p2(ctx, name)
        if not frame[KEYS].sort_values(KEYS, ignore_index=True).equals(keys[KEYS]):
            raise ValueError(f"Sealed EXP-043 {name} keys differ from the P2 gold")
    table = sealed_p2(ctx, "rows.csv").sort_values(KEYS, ignore_index=True)
    if not table[[*KEYS, "fold"]].equals(keys):
        raise ValueError("Sealed EXP-043 folds differ from the P2 folds")
    k1 = sealed_p2(ctx, "k1_k1r.csv").sort_values(KEYS, ignore_index=True)
    archived = pd.read_csv(r43.exp042_file(ctx, "exp042/p2_oof.csv"), dtype=KEY_TYPES).sort_values(KEYS, ignore_index=True)
    if not k1[KEYS].equals(archived[KEYS]) or not np.array_equal(k1.K1.to_numpy(), archived.K1.to_numpy()):
        raise ValueError("The sealed EXP-043 K1 differs from the EXP-042 K1")
    return {"files": len(pins), "p2_seal": "PASS", "captions_seal": "PASS", "captions_reproduction": reproduction,
            "p2_pairs": len(keys), "folds": folds(ctx), "k1_equals_exp042": True,
            "exp043_overlay_manifest_sha256": p2_identity["overlay_manifest_sha256"]}


def sealed_frames(ctx):
    """K1, CS-CVA-3 and C6-4B on the P2 keys, from the sealed EXP-043 outputs (never recomputed)."""
    keys = gold(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    k1 = sealed_p2(ctx, "k1_k1r.csv")
    return {"K": science.canonical(k1[KEYS].assign(p_positive=k1.K1.to_numpy()), keys),
            "CSCVA3": science.canonical(sealed_p2(ctx, "CSCVA3_oof.csv"), keys),
            "C6": science.canonical(sealed_p2(ctx, "C6_oof.csv"), keys)}


def b2_k1_replay(ctx):
    """R0 from the sealed Development components equals the e7a48d8f member byte for byte, and the deterministic
    writer rebuilds the legacy container byte for byte (EXP-043 ``b2_k1_replay`` with the EXP-044 rows)."""
    dev = r38.population(ctx)["dev"]
    cscva3, c6 = r39.components(ctx)
    r0 = plan.compose(plan.REFERENCE, rows(ctx)[plan.REFERENCE], {"K": r43.development_k1(ctx), "CSCVA3": cscva3,
                                                                  "C6": c6}, dev[KEYS], ctx.config)
    scratch = ctx.root / "tmp_b2_k1_replay"
    shutil.rmtree(scratch, ignore_errors=True)
    archive = write_submission(r0, dev, scratch, "R0")
    best = r43.exp042_file(ctx, ctx.config["reuse"]["exp042"]["best_submission"])
    if zip_member(archive) != zip_member(best):
        raise ValueError("R0 recomposed from the sealed components differs from the B2_K1 predictions member")
    legacy = r43.legacy_zip(ctx, r0, dev, scratch / "legacy.zip")
    if sha(legacy) != sha(best):
        raise ValueError("The legacy B2_K1 container does not rebuild byte for byte")
    result = {"member_sha256": r43.sha_bytes(zip_member(best)), "deterministic_zip_sha256": sha(archive),
              "legacy_rebuild_sha256": sha(legacy)}
    shutil.rmtree(scratch, ignore_errors=True)
    return result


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
    verify_seal(restored / "benchmark", job_identity(ctx, benchmark_job()), ["benchmark.json"])
    return {"sha256": sha(archive), "jobs": verified, "failed_components": meta.get("failed_components", {}),
            "restored": str(restored)}


def adopt_session_a(ctx, receipt):
    restored = Path(receipt["restored"])
    for rel in ["benchmark", *[f"oof/{name}" for name in receipt["jobs"]]]:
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
        per_fold = gold(ctx).groupby("fold").painting.nunique().to_dict()
        return {"train_pairs": len(pop["train"]), "train_paintings": int(pop["train"].painting.nunique()),
                "dev_pairs": len(pop["dev"]), "dev_paintings": int(pop["dev"].painting.nunique()),
                "p2_pairs": len(pop["gold"]), "p2_paintings_per_fold": {int(k): int(v) for k, v in per_fold.items()},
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
        for fold in folds(ctx):
            train, held = plan43.fold_split(gold(ctx), fold)
            out[fold] = {"training_paintings": len(train), "held_out_paintings": len(held)}
        if [j.name for j in all_jobs(ctx)][-1] != plan.FULL_JOB:
            raise ValueError("The job list must end with the full-data job")
        return out

    def development_components():
        cscva3, c6 = r39.components(ctx)
        return {"CSCVA3_pairs": len(cscva3), "C6_pairs": len(c6), "K1_pairs": len(r43.development_k1(ctx))}

    def snapshots():
        return {name: str(backend.fetch(name)) for name in ("SIGLIP2", "QWEN8B")}

    checks = [
        ("pin_formats", lambda: check_config_pins(ctx.config), ()),
        ("lock_files", lambda: r41.lock_files(ctx), ()),
        ("inputs", inputs, ()),
        ("worker_pins", lambda: r43.worker_pins(ctx), ("inputs",)),
        ("reused_exp042", lambda: r43.reused_exp042(ctx), ("inputs",)),
        ("reused_exp043", lambda: reused_exp043(ctx), ("inputs", "reused_exp042")),
        ("sealed_exp038", sealed, ("inputs",)),
        ("reused_v2", reused_v2, ("inputs",)),
        ("fold_splits", splits, ("inputs",)),
        ("development_components", development_components, ("inputs", "reused_exp042", "sealed_exp038")),
        ("r0_replay", lambda: {"p2": r38.r0_p2(ctx), "development": r38.r0_development(ctx),
                               "platform": r38.platform_receipt(ctx)}, ("inputs",)),
        ("c2_replay", c2, ("inputs", "sealed_exp038")),
        ("v2_replay", lambda: r42.v2_replay(ctx), ("inputs", "sealed_exp038", "reused_v2")),
        ("k1_replay", lambda: r43.k1_replay(ctx), ("inputs", "reused_v2", "reused_exp042")),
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

def development_file(ctx):
    """Development keys in the official order; the full job's predictions must cover exactly these."""
    path = ctx.root / "tmp_requests" / "development_keys.csv"
    with SHARED_FILES:
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            r38.population(ctx)["dev"][KEYS].to_csv(temp, index=False, lineterminator="\n")
            temp.replace(path)
    return path


def qwen8b_config(ctx):
    path = ctx.root / "tmp_requests" / "qwen8b.json"
    with SHARED_FILES:
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            base = read(ROOT / "configs/competition_semantic_vlm.json")
            spec = ctx.config["snapshots"]["QWEN8B"]
            temp = path.with_suffix(".tmp")
            write(temp, base | {"model": spec["model"], "revision": spec["revision"],
                                "weight_sha256": spec["weights_sha256"], "git_blobs": spec["metadata_git_blobs"]})
            temp.replace(path)
    return path


def common(ctx, backend):
    """The EXP-043 request fields with the sealed EXP-043 caption sums and the pinned 8B backbone."""
    spec = ctx.config["c6_8b"]
    return r43.common(ctx) | {"raw": str(exp043_file(ctx, "exp043/captions/raw.npz").resolve()),
                              "development": str(development_file(ctx).resolve()),
                              "siglip": str(backend.fetch("SIGLIP2")), "qwen": str(backend.fetch("QWEN8B")),
                              "qwen_8b_config": str(qwen8b_config(ctx).resolve()),
                              "qwen_width": spec["qwen_width"], "qwen_layers": spec["qwen_layers"]}


def job_body(ctx, backend, job, folder, deadline):
    return common(ctx, backend) | {"folder": str(folder.resolve()), "fold": job.fold, "stops": oof(ctx)["c6_stops"],
                                   "deadline": deadline}


def smoke_body(ctx, backend, folder, passes, images):
    return common(ctx, backend) | {"folder": str(folder.resolve()), "fold": ctx.config["smoke"]["fold"],
                                   "steps": ctx.config["smoke"]["steps"], "passes": passes, "stage": "C",
                                   "inference_images": images, "deadline": ctx.clock.work_deadline()}


class Backend(r43.Backend):
    """The EXP-043 Backend (GPU discovery, child registry, cancel, pinned fetch) with EXP-044's children."""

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


# Smoke, benchmark and the forecast.

def measure(ctx, backend, gpu, passes, images, label):
    folder = ctx.root / "tmp_smoke" / label
    command = "smoke_c6_8b" if passes == 2 else "benchmark_c6_8b"
    try:
        result = backend.job(command, smoke_body(ctx, backend, folder, passes, images), gpu,
                             ctx.clock.work_deadline(), label, limit=ctx.config["smoke"]["limit_seconds"])
    except TimeoutError:
        raise
    except Exception as error:  # Reported, and C6-8B becomes FAILED_OPTIONAL in a full run.
        return {"failed": f"{type(error).__name__}: {error}"}
    if not result.get("fits_one_gpu") or not result.get("paintings_per_second"):
        return result | {"failed": result.get("failure") or "no measured rate"}
    return result


def estimates(ctx, measured):
    """Seconds per job from the measured stage-C rate: overhead + A4/B6/C6 over the training paintings (A and B
    scaled by the EXP-037 stage ratios) + the predicted paintings at the measured (or prior) inference rate, times
    the EXP-043 real/forecast calibration."""
    pri = ctx.config["forecast"]
    pop = r38.population(ctx)
    train = max(len(plan43.fold_split(gold(ctx), f)[0]) for f in folds(ctx))
    held = max(len(plan43.fold_split(gold(ctx), f)[1]) for f in folds(ctx))
    full_train, dev = int(pop["train"].painting.nunique()), int(pop["dev"].painting.nunique())
    base = {"fold_training_paintings": train, "fold_held_out_paintings": held, "full_training_paintings": full_train,
            "development_paintings": dev, "calibration": pri["calibration"]["real_over_forecast"]}
    if "failed" in measured:
        return base | {plan.NEW: None, plan.FULL_JOB: None}
    rate = measured["paintings_per_second"]
    predict = (measured.get("inference") or {}).get("images_per_second") or pri["prediction_paintings_per_second"]
    ratios, stops = pri["c6_stage_rate_ratio_to_C"], oof(ctx)["c6_stops"]

    def job(paintings, predicted):
        schedule = sum(paintings * stops[s] / (rate * ratios[s]) for s in "ABC")
        return base["calibration"] * (pri["c6_8b_overhead_seconds"] + schedule + predicted / predict)

    return base | {plan.NEW: job(train, held), plan.FULL_JOB: job(full_train, dev), "stage_c_rate": rate,
                   "prediction_images_per_second": predict,
                   "method": "calibration x (overhead + sum over A4/B6/C6 of paintings x epochs / (measured C rate x "
                             "EXP-037 stage ratio) + predicted paintings / inference rate)"}


def fixed_seconds(ctx, validate, elapsed_setup):
    pri = ctx.config["forecast"]
    return {"setup": elapsed_setup, "validate": validate.get("validate_seconds", pri["validate_seconds"]),
            "benchmark": pri["benchmark_seconds"], "cpu": pri["cpu_seconds"], "export": pri["export_seconds"]}


def forecast(ctx, measured, validate, elapsed):
    per_job = estimates(ctx, measured)
    gpus = len(validate["gpu_list"])
    session = ctx.config["budget"]["session_hours"] * 3600 - ctx.config["budget"]["persistence_reserve_seconds"]
    usable = [j for j in all_jobs(ctx) if per_job[j.component] is not None]
    if not usable:
        return {"per_job_seconds": per_job, "gpus": gpus, "session_seconds": session,
                "plans": {"recommended": "STOP: C6-8B was not measured"}}
    plans = plan.session_plans(usable, per_job, gpus, fixed_seconds(ctx, validate, elapsed), session,
                               ctx.config["budget"]["forecast_margin"])
    return {"per_job_seconds": per_job, "gpus": gpus, "session_seconds": session,
            "margin": ctx.config["budget"]["forecast_margin"], "plans": plans}


def stage_smoke(ctx, backend, status, validate):
    gpus = validate["gpu_list"]
    measured = measure(ctx, backend, gpus[0], 2, ctx.config["smoke"]["inference_images"], "smoke_c6_8b")
    elapsed = time.time() - ctx.clock.started
    budget = forecast(ctx, measured, validate, elapsed=ctx.config["forecast"]["setup_seconds"])
    result = {"mode": "SMOKE_ONLY", "session": ctx.session, "submission_produced": False, "gpus": gpus,
              "validate": {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v},
              "replays": {k: validate[k]["result"] for k in ("k1_replay", "b2_k1_replay", "v2_replay")},
              "reused_exp043": validate["reused_exp043"]["result"],
              "c6_8b": measured, "fits_one_t4": bool(measured.get("fits_one_gpu")) and "failed" not in measured,
              "determinism": {k: measured.get(k) for k in ("bitwise", "max_loss_difference", "max_weight_difference")},
              "inference": measured.get("inference"),
              "forecast": budget | {"smoke_elapsed_seconds": elapsed}}
    write(ctx.output / f"{ctx.name}_smoke.json", result)
    return result


def stage_benchmark(ctx, backend, status, validate):
    folder = ctx.root / "benchmark"
    identity = job_identity(ctx, benchmark_job())
    if not completed(folder, identity, ["benchmark.json"]):
        measured = measure(ctx, backend, validate["gpu_list"][0], 1, 0, "benchmark_c6_8b")
        r41.clean_unsealed(folder)
        folder.mkdir(parents=True, exist_ok=True)
        write(folder / "benchmark.json", {"measured": measured})
        seal(folder, identity)
    measured = read(folder / "benchmark.json")["measured"]
    if "failed" in measured:
        r43.mark_failed(ctx, plan.NEW, f"benchmark: {measured['failed']}", threading.Lock())
        status.piece(plan.NEW, "FAILED_OPTIONAL", measured["failed"])
    budget = forecast(ctx, measured, validate, elapsed=time.time() - ctx.clock.started)
    write(ctx.root / "budget_plan.json", budget)
    return budget


# OOF training: two GPU queues (the EXP-043 queue logic; the full job belongs to the C6-8B arm).

def job_folder(ctx, job):
    return ctx.root / "oof" / job.name


def job_done(ctx, job):
    return completed(job_folder(ctx, job), job_identity(ctx, job), ["heldout.csv", "train.json"])


def check_full(ctx, folder):
    """The full job's Development predictions (exactly the Development keys, valid probabilities), a clean
    leakage receipt and a sealed checkpoint bundle."""
    dev = r38.population(ctx)["dev"]
    frame = pd.read_csv(folder / "heldout.csv", dtype=KEY_TYPES)
    if list(frame.columns) != [*KEYS, "p_positive"] or not frame[KEYS].equals(
            dev[KEYS].sort_values(KEYS, ignore_index=True)):
        raise ValueError("C6_8B_full Development keys differ")
    q = frame.p_positive.to_numpy(dtype=float)
    if not np.isfinite(q).all() or ((q < 0) | (q > 1)).any() or not np.array_equal(q, np.round(q, 6)):
        raise ValueError("C6_8B_full Development probabilities are invalid")
    leak = read(folder / "train.json")["leakage"]
    if any(leak[k] for k in ("development_in_training_list", "development_in_caption_targets",
                             "development_in_sampler")) or leak["fold"] != 0:
        raise ValueError(f"C6_8B_full leakage receipt is not clean: {leak}")
    verify_seal(folder / "bundle", {"job": plan.FULL_JOB}, ["inference.pt", "bundle.json"])


def run_job(ctx, backend, job, gpu):
    folder = job_folder(ctx, job)
    r41.clean_unsealed(folder)  # A killed job restarts from scratch (resume is per job).
    deadline = ctx.clock.work_deadline()
    full = job.name == plan.FULL_JOB
    tick = time.time()
    backend.job("c6_8b_full" if full else "c6_8b_fold", job_body(ctx, backend, job, folder, deadline), gpu,
                deadline, job.name)
    check_full(ctx, folder) if full else r43.check_heldout(ctx, job, folder)
    write(folder / "job.json", {"gpu": gpu, "seconds": time.time() - tick})
    seal_job(folder, job_identity(ctx, job))
    return time.time() - tick


def seal_job(folder, identity):
    """``seal`` skips every file named seal.json, but ``verify_seal`` only skips the top-level one; the full job
    carries the bundle's own seal (bundle/seal.json), so it is sealed here as an ordinary file."""
    files = {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*"))
             if p.is_file() and p.relative_to(folder).as_posix() != "seal.json" and not p.name.endswith(".tmp")}
    write(folder / "seal.json", {"identity": identity, "files": files})


def stage_oof(ctx, backend, status, validate, budget):
    """GPU queues. A job starts only if its margin-scaled estimate ends before the allowance; any failing C6-8B
    job (fold or full) marks C6-8B FAILED_OPTIONAL and drops its remaining jobs."""
    gpus = validate["gpu_list"]
    estimates_ = budget["per_job_seconds"]
    margin = ctx.config["budget"]["forecast_margin"]
    pending = [job for job in all_jobs(ctx) if not job_done(ctx, job)]
    lock, record = threading.Lock(), {"ran": [], "skipped": [], "failed": []}

    def take():
        with lock:
            failed = r43.failed_components(ctx)
            while pending:
                job = pending.pop(0)
                if plan.NEW in failed:
                    record["failed"].append(job.name)
                    continue
                if estimates_[job.component] is not None and plan43.can_start(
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
            except Exception as error:
                reason = f"{job.name}: {type(error).__name__}: {error}"
                r43.mark_failed(ctx, plan.NEW, reason, lock)
                with SHARED_FILES:
                    status.piece(plan.NEW, "FAILED_OPTIONAL", reason)
                continue
            with lock:
                record["ran"].append({"job": job.name, "gpu": gpu, "seconds": seconds})
            with SHARED_FILES:
                r38.progress(ctx)

    _, errors = r43.parallel({f"gpu{g}": (lambda g=g: worker(g)) for g in gpus}, backend)
    if errors:
        raise next(iter(errors.values()))
    done = [job.name for job in all_jobs(ctx) if job_folder(ctx, job).exists() and job_done(ctx, job)]
    failed = r43.failed_components(ctx)
    remaining = [j.name for j in all_jobs(ctx) if j.name not in done and plan.NEW not in failed]
    summary = record | {"done": done, "remaining": remaining, "failed_components": failed}
    write(ctx.root / "oof_status.json", summary)
    return summary


def export_session_a(ctx, summary):
    write(ctx.root / "session_a.json", {"jobs_done": summary["done"], "remaining": summary["remaining"],
                                        "failed_components": summary["failed_components"],
                                        "overlay_manifest_sha256": ctx.overlay_sha})
    folders = [ctx.root / "benchmark", *[ctx.root / "oof" / n for n in summary["done"]]]
    files = [ctx.root / "session_a.json", *[p for f in folders for p in sorted(f.rglob("*")) if p.is_file()]]
    if (ctx.root / "oof" / "failed_components.json").is_file():
        files.append(ctx.root / "oof" / "failed_components.json")
    archive = ctx.output / f"{SESSION_A}.zip"
    digest = publish(archive, ctx.root, files, ctx.overlay_sha)
    encoded = ctx.output / f"{SESSION_A}.b64"
    encoded.write_bytes(base64.encodebytes(archive.read_bytes()))
    receipt = {"zip_sha256": digest, "b64_sha256": sha(encoded), "jobs_done": summary["done"],
               "remaining": summary["remaining"], "next": "Attach exp044_session_a.b64 as a dataset, set "
               "SESSION = 'B' and SESSION_A_SHA256 to zip_sha256, then Run All."}
    write(ctx.output / f"{SESSION_A}.json", receipt)
    ctx.log(f"Session A output: {encoded.name} (decoded ZIP SHA-256 {digest})")
    return receipt


# P2 evaluation.

def c6_8b_oof(ctx):
    keys = gold(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    pieces = []
    for fold in folds(ctx):
        fold_keys = gold(ctx).loc[gold(ctx).fold.eq(fold), KEYS].sort_values(KEYS, ignore_index=True)
        job = plan43.Job(f"C6_8B_fold{fold}", plan.NEW, fold)
        pieces.append(science.canonical(pd.read_csv(job_folder(ctx, job) / "heldout.csv", dtype=KEY_TYPES), fold_keys))
    return science.canonical(pd.concat(pieces, ignore_index=True).sort_values(KEYS, ignore_index=True), keys)


def residual_r(ctx, frames, base):
    """Centred residual correlation of every frame with ``base`` (the EXP-043 function with ``base`` as K)."""
    renamed = {"K": frames[base]} | {n: f for n, f in frames.items() if n != base}
    return r43.residual_correlations(ctx, renamed)


def stage_p2(ctx, status, summary):
    folder = ctx.root / "p2"
    if completed(folder, ctx.identity, ["p2.json", "rows.csv"]):
        return read(folder / "p2.json")
    tick = time.time()
    keys = gold(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    frames = sealed_frames(ctx)
    failed = dict(summary["failed_components"])
    guard = ctx.config["plausibility"]["minimum_full_contrast"]
    if plan.NEW not in failed:
        frames[plan.NEW] = c6_8b_oof(ctx)
    alone = r43.standalone(ctx, frames)
    if plan.NEW in frames:
        full = alone["full"][plan.NEW]["cultural_contrast"]
        if not plan43.plausible(full, guard):
            failed[plan.NEW] = f"standalone pooled full P2 Contrast {full:.4f} < {guard}"
            status.piece(plan.NEW, "FAILED_OPTIONAL", failed[plan.NEW])
    weights = rows(ctx)
    keep = plan.available_rows(weights, failed)
    usable = {n: f for n, f in frames.items() if n not in failed}
    table = gold(ctx)[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    for name, w in keep.items():
        table[name] = table[KEYS].merge(plan.compose(name, w, usable, keys, ctx.config), on=KEYS,
                                         validate="one_to_one").p_positive.to_numpy()
    rule = ctx.config["decision"]
    report, paintings, _ = science.p2_report(gold(ctx), table, list(keep), {}, ctx.config | {
        "gate": rule | {"reference": plan.REFERENCE}})
    decision = plan.decide(report, keep, plan.REFERENCE, rule)
    nested = plan.nested_crossfit(gold(ctx), table, keep, plan.REFERENCE, ctx.config)
    k_table = table.assign(K1=table[KEYS].merge(frames["K"], on=KEYS, validate="one_to_one").p_positive.to_numpy())
    versus_k1, _, _ = science.p2_report(gold(ctx), k_table, [plan.CORE, *keep], {}, ctx.config | {
        "gate": rule | {"reference": plan.CORE}})
    standalone_delta = None
    if plan.NEW in frames:  # Reported even when the guard failed it.
        pair = gold(ctx)[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
        for name in ("C6", plan.NEW):
            pair[name] = pair[KEYS].merge(frames[name], on=KEYS, validate="one_to_one").p_positive.to_numpy()
        both, _, _ = science.p2_report(gold(ctx), pair, ["C6", plan.NEW], {}, ctx.config | {
            "gate": rule | {"reference": "C6"}})
        standalone_delta = {scope: both[scope]["comparisons"][f"{plan.NEW}_minus_C6"] for scope in both}
    languages = plan41.language_deltas(gold(ctx), table, [n for n in keep if n != plan.REFERENCE],
                                       reference=plan.REFERENCE, excluded=ctx.config["test_like_excluded"])
    correlations = {"vs_K": residual_r(ctx, frames, "K"),
                    "vs_C6_4B": residual_r(ctx, {n: f for n, f in frames.items() if n != "K"}, "C6")}
    result = {"core": plan.CORE, "components_failed": failed, "reference": plan.REFERENCE,
              "rows": {n: weights[n] for n in keep}, "dropped_rows": sorted(set(weights) - set(keep)),
              "decision": decision, "nested_crossfit": nested, "standalone": alone,
              "c6_8b_minus_c6_4b": standalone_delta, "centered_residual_r": correlations,
              "versus_bare_k1": {scope: versus_k1[scope]["comparisons"] for scope in versus_k1},
              "winners_curse": rule["winners_curse"], "seconds": time.time() - tick,
              "selection_uses_development": False}
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    table.to_csv(folder / "rows.csv", index=False, lineterminator="\n", float_format="%.6f")
    if plan.NEW in frames:
        frames[plan.NEW].to_csv(folder / "C6_8B_oof.csv", index=False, lineterminator="\n", float_format="%.6f")
    paintings.to_csv(folder / "painting_contrast.csv", index=False, lineterminator="\n")
    languages.to_csv(folder / "language_deltas.csv", index=False, lineterminator="\n")
    write(folder / "report.json", {"rows": report, "versus_bare_k1": versus_k1})
    write(folder / "p2.json", result)
    seal(folder, ctx.identity)
    return result


# Development (report only), the January estimate and submissions.

def full_frame(ctx):
    job = plan43.Job(plan.FULL_JOB, plan.FULL_JOB, 0)
    if not job_folder(ctx, job).exists() or not job_done(ctx, job):
        return None
    dev = r38.population(ctx)["dev"]
    return science.canonical(pd.read_csv(job_folder(ctx, job) / "heldout.csv", dtype=KEY_TYPES), dev)


def january_estimate(ctx):
    """Eval-day time for the C6-8B component from the full job's own load and Development prediction times."""
    job = plan43.Job(plan.FULL_JOB, plan.FULL_JOB, 0)
    train = read(job_folder(ctx, job) / "train.json")
    paintings = int(r38.population(ctx)["dev"].painting.nunique())
    per_image = train["prediction_seconds"] / paintings
    images = ctx.config["evaluation_day_images"]
    return {"development_paintings": paintings, "load_seconds": train.get("load_seconds"),
            "prediction_seconds": train["prediction_seconds"], "seconds_per_image": per_image,
            "evaluation_day_images": images, "c6_8b_seconds": (train.get("load_seconds") or 0) + images * per_image,
            "gpu": (train.get("gpu") or {}).get("name"), "source": "C6_8B_full train.json (microbatch 1)"}


def stage_development(ctx, status, p2):
    folder = ctx.root / "development"
    if completed(folder, ctx.identity, ["scores.json"]):
        return read(folder / "scores.json")
    dev = r38.population(ctx)["dev"]
    cscva3, c6 = r39.components(ctx)
    frames = {"K": r43.development_k1(ctx), "CSCVA3": cscva3, "C6": c6}
    new = full_frame(ctx)
    if new is not None:
        frames[plan.NEW] = new
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    archives, canonical = {}, {}
    label = ctx.config["eligibility"]["label"]
    weights = rows(ctx)
    for name in weights:  # Every row's Development ZIP, also rows dropped on P2 (report only).
        if not set(plan.needs(weights[name])) <= set(frames):
            continue
        prediction = plan.compose(name, weights[name], frames, dev[KEYS], ctx.config)
        archive = write_submission(prediction, dev, folder / "submissions", f"{ctx.name}_{name}_submission")
        archives[name] = {"zip": archive.relative_to(ctx.root).as_posix(), "sha256": sha(archive),
                          "weights": weights[name], "eligibility": label}
        canonical[name] = submission.validate_archive(archive, dev)
    if new is not None:  # Every completed fit emits its standalone ZIP.
        archive = write_submission(new, dev, folder / "submissions", f"{ctx.name}_C6_8B_standalone_submission")
        archives["C6_8B_standalone"] = {"zip": archive.relative_to(ctx.root).as_posix(), "sha256": sha(archive),
                                        "weights": None, "eligibility": label}
        canonical["C6_8B_standalone"] = submission.validate_archive(archive, dev)
    gold_dev = pd.read_csv(ctx.base / "scoring/dev_gold.csv")
    b2_k1 = submission.validate_archive(r43.exp042_file(ctx, ctx.config["reuse"]["exp042"]["best_submission"]), dev)
    references = {"B2_K1_incumbent": b2_k1, "C6_4B_standalone": c6, "K1": frames["K"]}
    scores = science.development_scores(gold_dev, canonical | references, ctx.config["test_like_excluded"])
    intervals = science.development_intervals(gold_dev, canonical, {"B2_K1_incumbent": b2_k1},
                                              ctx.config["test_like_excluded"], ctx.config["diagnostic_seed"])
    r0_equals = zip_member(ctx.root / archives["R0"]["zip"]) == zip_member(
        r43.exp042_file(ctx, ctx.config["reuse"]["exp042"]["best_submission"]))
    if not r0_equals:
        raise ValueError("R0 on Development differs from the B2_K1 predictions member")
    write(folder / "scores.json", {"scores": scores, "intervals": intervals, "archives": archives,
                                   "r0_equals_b2_k1_member": r0_equals,
                                   "january": january_estimate(ctx) if new is not None else None,
                                   "development_selection": "none; Development is reporting only"})
    seal(folder, ctx.identity)
    return read(folder / "scores.json")


def recipes(ctx, weights):
    """Exactly which components the selected row needs and their recipes (hand-off note for EXP-045)."""
    deps = ctx.config["dependencies"]
    table = {"K": {"component": "K1", "recipe": "round6(0.5 Fixed Ridge + 0.5 V2) + neighbourhood correction "
                                                "(EXP-042, configs/exp042.json)", "dependency": deps["K1"]},
             "CSCVA3": {"component": "CS-CVA-3", "recipe": "EXP-036 SigLIP2 So400m rank-32 vision LoRA, epoch 5 of "
                                                           "6, three seeds averaged then round6 (EXP-038)",
                        "dependency": deps["CS-CVA-3"]},
             "C6": {"component": "C6-4B", "recipe": "EXP-037 progressive A4 -> B6 -> C6 on Qwen3-VL-4B-Instruct "
                                                    "(configs/exp037.json)", "dependency": deps["C6"]},
             plan.NEW: {"component": "C6-8B", "recipe": "EXP-037 progressive A4 -> B6 -> C6 on Qwen3-VL-8B-Instruct "
                                                        "(configs/exp037.json with the 8B width/depth; EXP-044 "
                                                        "C6_8B_full)", "dependency": deps["C6-8B"]}}
    return [table[c] | {"weight": weights[c]} for c in plan.needs(weights)]


def stage_submissions(ctx, p2, scores):
    dev = r38.population(ctx)["dev"]
    for name, item in scores["archives"].items():
        if sha(ctx.root / item["zip"]) != item["sha256"]:
            raise ValueError(f"Submission archive changed: {name}")
        frame = submission.validate_archive(ctx.root / item["zip"], dev)
        if not frame[KEYS].equals(dev[KEYS]):
            raise ValueError(f"{name} key order differs")
    selected = p2["decision"]["selected"]
    w = rows(ctx)[selected]
    best = ctx.root / f"{ctx.name}_best_submission.zip"
    if selected == plan.REFERENCE:
        source = r43.exp042_file(ctx, ctx.config["reuse"]["exp042"]["best_submission"])
        recipe = {"decision": "NO_CHANGE", "submission": "B2_K1_cscva3 (EXP-042, byte-identical e7a48d8f)",
                  "formula": "round6(0.80 * round6(0.75 * K1 + 0.25 * CS-CVA-3) + 0.20 * C6-4B)"}
    else:
        if selected not in scores["archives"]:
            raise ValueError(f"{selected} was selected on P2 but has no Development ZIP (C6_8B_full missing)")
        source = ctx.root / scores["archives"][selected]["zip"]
        terms = " + ".join(f"{w[c]} * {n}" for c, n in (("K", "K1"), ("CSCVA3", "CS-CVA-3"), ("C6", "C6-4B"),
                                                         (plan.NEW, "C6-8B")) if w[c] > 0)
        recipe = {"decision": "CHANGED", "submission": selected, "formula": f"round6({terms})"}
    copy_verified(source, best)
    submission.validate_archive(best, dev)
    if recipe["decision"] == "NO_CHANGE" and sha(best) != ctx.config["reuse"]["exp042"]["best_sha256"]:
        raise ValueError("The NO_CHANGE best ZIP is not byte-identical to B2_K1 e7a48d8f")
    selection = recipe | {"selected_row": selected, "core": plan.CORE, "weights": w, "best_sha256": sha(best),
                          "eligibility": ctx.config["eligibility"]["label"],
                          "components": recipes(ctx, w), "development_used_for_selection": False,
                          "exp045_note": "train+val refit of exactly these components (not implemented here)"}
    decision = {"decision": recipe["decision"], "selected_row": selected, "core": plan.CORE,
                "reason": p2["decision"]["reason"], "replaces_reference": p2["decision"]["replaces_reference"],
                "passing_rows": p2["decision"]["passing"], "components_failed": p2["components_failed"],
                "nested_crossfit": p2["nested_crossfit"], "rule": ctx.config["decision"],
                "pieces": read(ctx.root / "status.json")["pieces"]}
    write(ctx.root / "decision.json", decision)
    write(ctx.root / "selection.json", selection)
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
        status.done(stages[7])
        status.begin(stages[8])
        status.state |= {"state": "COMPLETE", "decision": decision["decision"], "selected": decision["selected_row"]}
        status.save()
        write(success, {"decision": decision["decision"], "selected_row": decision["selected_row"],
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
        ("worker_pins", lambda: r43.worker_pins(ctx), ("inputs",)),
        ("reused_exp042", lambda: r43.reused_exp042(ctx), ("inputs",)),
        ("reused_exp043", lambda: reused_exp043(ctx), ("inputs", "reused_exp042")),
        ("sealed_exp038", lambda: {arm: len(r39.sealed_feature(ctx, arm)[0]) for arm in ("E1", "E2", "E3")},
         ("inputs",)),
        ("reused_v2", lambda: len(r42.sealed_v2(ctx)[0]), ("inputs",)),
        ("rows", lambda: {n: plan.needs(w) for n, w in rows(ctx).items()}, ()),
        ("r0_replay", lambda: {"p2": r38.r0_p2(ctx), "development": r38.r0_development(ctx)}, ("inputs",)),
        ("c2_replay", lambda: r39._c2_only(ctx), ("inputs", "sealed_exp038")),
        ("v2_replay", lambda: r42.v2_replay(ctx), ("inputs", "sealed_exp038", "reused_v2")),
        ("k1_replay", lambda: r43.k1_replay(ctx), ("inputs", "reused_v2", "reused_exp042")),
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
               "reused_exp043": (receipts.get("reused_exp043") or {}).get("result"),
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
    ctx = Context(base=args.base, overlay=args.overlay, root=args.output / "exp044_run", output=args.output,
                  base_sha=args.base_sha, overlay_sha=args.overlay_sha, clock=clock, snapshots={},
                  interpreters=r41.load_interpreters(args.interpreters), session=args.session,
                  session_a=args.session_a, session_a_sha=args.session_a_sha)
    if args.resume:
        ctx.root.mkdir(parents=True, exist_ok=True)
        if any(ctx.root.iterdir()):
            raise ValueError("Resume needs a fresh /kaggle/working/exp044_run")
        restore(args.resume, ctx.root, args.overlay_sha)
    return ctx, Backend(ctx)


def run(args):
    if args.entrypoint_dry_run:
        import dry_run_exp044

        return dry_run_exp044.entrypoint_dry_run(args)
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
    p.add_argument("--session-a", type=Path, help="SESSION B: Session A's exp044_session_a.b64")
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
