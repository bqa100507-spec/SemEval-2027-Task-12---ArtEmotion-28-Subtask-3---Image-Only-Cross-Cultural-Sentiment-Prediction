#!/usr/bin/env python3
"""EXP-045 worker: the final train+val refit of R1, its train-only replays, and the January rehearsal.

Full mode: Setup -> Validate (collect-all, with the exact K1 train-only replay) -> Budget -> Refit (GPU: C6-4B
train-only replay on one card, caption targets then C6-4B train+val on the other; CPU: K1 train+val) -> Compose ->
Rehearsal (the exact ``deploy_exp045.infer`` path from raw images) -> Submission validation -> Export -> Release.
SMOKE_ONLY: Setup -> Validate -> Smoke (caption targets, 16 real C6 steps on the train+val population twice, 32-image
timings of C6 and V2, a 32-image check of the Fixed Ridge workers against the archived features, the forecast).

Nothing is selected: final = round6(0.80 K1 + 0.20 C6-4B), the EXP-044 R1 row. Development is training data for the
train+val system, so its Development scores are in-sample sanity numbers and it gets no Development ZIP.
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

import deploy_exp039 as d39
import deploy_exp045 as deploy
import run_exp038 as r38
import run_exp039 as r39
import run_exp041 as r41
import run_exp042 as r42
import run_exp043 as r43
import run_exp044 as r44
from st3 import data, submission
from st3 import exp038 as science
from st3 import exp039 as plan39
from st3 import exp043 as plan43
from st3 import exp045 as plan
from st3.competition_stack import ENCODERS
from st3.exp036_io import read, restore, sha, write
from st3.exp038_io import (BudgetStop, Clock, check_config_pins, completed, copy_verified, publish, restore_overlay,
                           seal, verify_seal, write_submission)

STAGES = ("Setup", "Validate", "Budget", "Refit", "Compose", "Rehearsal", "Submission validation", "Export",
          "Release")
SMOKE_STAGES = r43.SMOKE_STAGES
SESSIONS = r43.SESSIONS
MANIFEST = "exp045_manifest.json"
CHILD = ROOT / "scripts/exp045_child.py"
SESSION_A = "exp045_session_a"
JANUARY = "exp045_january"
KEYS = data.KEYS
KEY_TYPES = r43.KEY_TYPES
SHARED_FILES = r43.SHARED_FILES
Backend = deploy.Backend


def configs():
    return (read(ROOT / "configs/exp045.json"), read(ROOT / "configs/competition_track1.json"),
            read(ROOT / "configs/competition_neighborhood_residual.json"))


class Context(r44.Context):
    name = "exp045"
    manifest_name = MANIFEST
    config_file = "configs/exp045.json"
    script = Path(__file__)

    def __init__(self, *, cache_dir=None, **kwargs):
        default = configs()
        kwargs.setdefault("config", default[0])
        kwargs.setdefault("track1", default[1])
        kwargs.setdefault("neighborhood", default[2])
        super().__init__(**kwargs)
        self.cache_dir = Path(cache_dir) if cache_dir else self.root / "tmp_cache"


class ValidationFailed(r39.ValidationFailed):
    pass


def pinned_file(ctx, name, pins):
    path = ctx.overlay / name
    if sha(path) != pins[name]:
        raise ValueError(f"Reused file differs from its pin: {name}")
    return path


def val_file(ctx):
    reuse = ctx.config["reuse"]["val_annotations"]
    return pinned_file(ctx, reuse["file"], {reuse["file"]: reuse["val_annotations_sha256"]})


def r1_zip(ctx):
    reuse = ctx.config["reuse"]["exp044"]
    return pinned_file(ctx, reuse["best_submission"], {reuse["best_submission"]: reuse["best_sha256"]})


def archived_c6_bundle(ctx):
    """The deployed EXP-037 C6-4B bundle: every pinned file, and its own seal."""
    pins = ctx.config["reuse"]["exp037_c6"]["files_sha256"]
    for name in pins:
        pinned_file(ctx, name, pins)
    folder = ctx.overlay / "exp037/c6"
    seal_ = read(folder / "seal.json")
    if {f"exp037/c6/{n}": d for n, d in seal_["files"].items()} | {
            "exp037/c6/seal.json": sha(folder / "seal.json")} != pins:
        raise ValueError("The EXP-037 C6 bundle's seal does not list its pinned files")
    return folder


# Populations.

def base_annotations(ctx):
    return pd.read_csv(ctx.base / "training/annotations.csv", dtype=str, keep_default_na=False)


def dev_gold(ctx):
    return pd.read_csv(ctx.base / "scoring/dev_gold.csv")


def dev_pairs(ctx):
    return r38.population(ctx)["dev"]


def trainval(ctx):
    if "trainval" not in ctx.cache:
        pop = r38.population(ctx)
        content = {name: Path(path).stem for name, path in pop["base_manifest"]["images"].items()}
        val = pd.read_csv(val_file(ctx), dtype=str, keep_default_na=False)
        expected = ctx.config["population"]["trainval"]
        built = plan.population(base_annotations(ctx), pop["dev"], val, dev_gold(ctx), content, expected)
        alone = plan.population(base_annotations(ctx), pop["dev"], image_sha=content,
                                expected=ctx.config["population"]["trainonly"])
        reference = pop["train"].sort_values(KEYS, ignore_index=True)
        if not alone.pairs[[*KEYS, "k", "n"]].equals(reference[[*KEYS, "k", "n"]]):
            raise ValueError("The train-only population differs from the archived training population")
        decision = plan.caption_decision(val, built.pairs.loc[built.pairs.origin.eq("val")])
        if decision != ctx.config["captions"]["val"]:
            raise ValueError(f"The val caption decision changed: {decision}")
        ctx.cache["trainval"] = {"population": built, "trainonly": alone.summary, "captions": decision}
    return ctx.cache["trainval"]


# K1.

def k1_fit(ctx, train, folder):
    """The existing deployment fit (heads on all pairs, cross-fitted bank) saved as an EXP-039 bundle."""
    from threadpoolctl import threadpool_limits

    features = r42.features_for(ctx)
    with threadpool_limits(limits=ctx.config["runtime"]["ridge_threads"]):
        heads, banks, info, _ = science.deployment_fit(train, features, None, (plan.ARM,), ctx.track1,
                                                       ctx.neighborhood, plan.K1)
    shutil.rmtree(folder, ignore_errors=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    r38.save_bundle(folder, heads, banks, features, sorted(train.painting.unique()), plan.K1, ctx)
    return info


def k1_predict(ctx, folder, dev, alias=None):
    """K1 predictions of the saved bundle on the Development features (renamed when they are in the bank)."""
    from threadpoolctl import threadpool_limits

    features = r42.features_for(ctx)
    names = sorted(dev.painting.unique())
    alias = alias or {n: n for n in names}
    test = {n: features[n].loc[names].rename(index=alias) for n in (*ENCODERS, plan.ARM)}
    inputs = dev.assign(painting=dev.painting.map(alias))
    with threadpool_limits(limits=ctx.config["runtime"]["ridge_threads"]):
        frame, _, _ = d39.predict(folder, inputs, test, plan.KEEP)
    return inputs[KEYS].merge(frame, on=KEYS, validate="one_to_one").assign(painting=dev.painting.to_numpy())


def k1_identity(ctx, name):
    return r43.job_identity(ctx, plan43.Job(f"K1_{name}", "K1", 0))


def k1_folder(ctx, name):
    return ctx.root / "k1" / name


def k1_trainonly_replay(ctx):
    """Refit on the 1,571 paintings with this code; Development must equal the archived EXP-042 K1."""
    folder, tick = k1_folder(ctx, "trainonly"), time.time()
    if not completed(folder, k1_identity(ctx, "trainonly"), ["bundle/manifest.json"]):
        shutil.rmtree(folder, ignore_errors=True)
        info = k1_fit(ctx, r38.population(ctx)["train"], folder / "bundle")
        write(folder / "fit.json", info)
        r44.seal_job(folder, k1_identity(ctx, "trainonly"))
    dev = dev_pairs(ctx)
    frame = k1_predict(ctx, folder / "bundle", dev)
    archived = pd.read_csv(r43.exp042_file(ctx, "exp042/development_predictions.csv"), dtype=KEY_TYPES)
    checks = plan39.replay_columns(dev, frame, archived, (plan.ARM, "K1_mix", "K1"),
                                   ctx.config["replay_tolerance"]["probability"], "K1 train-only replay")
    exact = all(c["exact"] for c in checks)
    if r42.on_kaggle() and not exact:
        raise ValueError(f"The K1 train-only replay is not exact on Linux: {checks}")
    return {"checks": checks, "exact": exact, "exact_required": r42.on_kaggle(), "seconds": time.time() - tick}


def k1_trainval_fit(ctx):
    folder, identity = k1_folder(ctx, "trainval"), k1_identity(ctx, "trainval")
    if completed(folder, identity, ["bundle/manifest.json", "fit.json"]):
        return read(folder / "fit.json")
    shutil.rmtree(folder, ignore_errors=True)
    tick = time.time()
    train = trainval(ctx)["population"].pairs.drop(columns="origin")
    info = k1_fit(ctx, train, folder / "bundle")
    write(folder / "fit.json", {"fit": info, "seconds": time.time() - tick,
                                "population": trainval(ctx)["population"].summary})
    r44.seal_job(folder, identity)
    return read(folder / "fit.json")


# R1 bytes.

def r1_replay(ctx):
    """round6(0.8 K1 + 0.2 C6-4B) from the archived Development components equals the EXP-044 R1 ZIP."""
    scratch = ctx.root / "tmp_r1_replay"
    shutil.rmtree(scratch, ignore_errors=True)
    archive = write_submission(trainonly_final(ctx), dev_pairs(ctx), scratch, "R1")
    digest = sha(archive)
    shutil.rmtree(scratch, ignore_errors=True)
    if digest != sha(r1_zip(ctx)):
        raise ValueError("final_trainonly does not rebuild the EXP-044 R1 ZIP byte for byte")
    return {"sha256": digest}


def archived_c6(ctx):
    return science.canonical(r39.components(ctx)[1], dev_pairs(ctx))


def trainonly_final(ctx):
    dev = dev_pairs(ctx)
    return plan.final(r43.development_k1(ctx), archived_c6(ctx), dev[KEYS], ctx.config)


# Session A input (Session B).

def sealed_jobs(ctx):
    return [plan.job(name) for name in plan.JOBS]


def job_folder(ctx, name):
    return ctx.root / "jobs" / name


def job_files(name):
    return ["captions.json", "targets.npz"] if name == plan.CAPTIONS else ["heldout.csv", "train.json",
                                                                           "bundle/inference.pt", "bundle/bundle.json"]


def job_done(ctx, name):
    return completed(job_folder(ctx, name), r43.job_identity(ctx, plan.job(name)), job_files(name))


def import_session_a(ctx):
    """Decode Session A's .b64, check its SHA-256, restore it and verify every sealed job against this run."""
    source, target = Path(ctx.session_a), ctx.root / "tmp_session_a"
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
    for name in meta["jobs_done"]:
        verify_seal(restored / "jobs" / name, r43.job_identity(ctx, plan.job(name)), job_files(name))
    return {"sha256": sha(archive), "jobs": meta["jobs_done"], "restored": str(restored)}


def adopt_session_a(ctx, receipt):
    for name in receipt["jobs"]:
        target = job_folder(ctx, name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(Path(receipt["restored"]) / "jobs" / name, target)


# Validate.

def cpu_checks(ctx):
    def inputs():
        pop = r38.population(ctx)
        return {"train_pairs": len(pop["train"]), "dev_pairs": len(pop["dev"]), "images": len(pop["paintings"]),
                "overlay_files": len(pop["overlay_manifest"]["files"])}

    def population():
        built = trainval(ctx)
        return {"trainval": built["population"].summary, "trainonly": built["trainonly"],
                "captions": built["captions"]}

    def fixed_ridge():
        features = r38.population(ctx)["features"]
        return {name: list(features[name].shape) for name in ENCODERS}

    def reused_v2():
        values, items, meta = r42.sealed_v2(ctx)
        return {"rows": len(values), "features_sha256": meta["files"]["features.npz"]}

    def captions():
        for name in ctx.config["reuse"]["exp043"]["files_sha256"]:
            r44.exp043_file(ctx, name)
        verify_seal(ctx.overlay / "exp043/captions", r44.exp043_identities(ctx)[1], ["raw.npz", "captions.json"])
        return {"seal": "PASS"}

    return [
        ("pin_formats", lambda: check_config_pins(ctx.config), ()),
        ("lock_files", lambda: r41.lock_files(ctx), ()),
        ("inputs", inputs, ()),
        ("worker_pins", lambda: r43.worker_pins(ctx), ("inputs",)),
        ("population", population, ("inputs",)),
        ("fixed_ridge_features", fixed_ridge, ("inputs",)),
        ("reused_v2", reused_v2, ("inputs",)),
        ("reused_exp042", lambda: r43.reused_exp042(ctx), ("inputs",)),
        ("reused_exp043_captions", captions, ("inputs",)),
        ("reused_c6_bundle", lambda: {"files": len(list(archived_c6_bundle(ctx).rglob("*")))}, ("inputs",)),
        ("r1_replay", lambda: r1_replay(ctx), ("inputs", "reused_exp042")),
        ("k1_trainonly_replay", lambda: k1_trainonly_replay(ctx), ("inputs", "reused_v2", "reused_exp042")),
    ]


def stage_validate(ctx, backend, smoke=False):
    folder = ctx.root / "validate"
    if not smoke and completed(folder, ctx.identity, ["validate.json"]) and completed(
            k1_folder(ctx, "trainonly"), k1_identity(ctx, "trainonly"), ["bundle/manifest.json"]):
        ctx.log("Validate: sealed receipts verified; reusing")
        return read(folder / "validate.json")
    checks = cpu_checks(ctx) + [
        ("gpus", backend.gpus, ()),
        ("interpreters", lambda: interpreters(ctx), ()),
        ("snapshots", lambda: {name: str(backend.fetch(name)) for name in ("SIGLIP2", "QWEN4B")}, ())]
    if ctx.session == "B":
        checks.append(("session_a", lambda: import_session_a(ctx), ("inputs",)))
    receipts, failures = r39.collect(checks)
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


def interpreters(ctx):
    """The two Track 1 worker environments must exist: without them no January inference is possible."""
    found = {}
    for name in ("clip", "siglip2_base"):
        entry = ctx.interpreters.get(name) or {}
        if entry.get("error") or not entry.get("python"):
            raise RuntimeError(f"The {name} environment is unavailable: {entry.get('error', 'not built')}")
        found[name] = entry["python"]
    return found


# GPU requests.

def common(ctx, backend):
    return {"base": str(ctx.base.resolve()), "images": str(r43.images_file(ctx).resolve()),
            "raw": str(r44.exp043_file(ctx, "exp043/captions/raw.npz").resolve()),
            "val_annotations": str(val_file(ctx).resolve()), "expected": ctx.config["population"]["trainval"],
            "minimum_cosine": ctx.config["captions"]["minimum_cosine"],
            "targets": str((job_folder(ctx, plan.CAPTIONS) / "targets.npz").resolve()),
            "development": str(r44.development_file(ctx).resolve()), "gold": str(r43.gold_file(ctx).resolve()),
            "siglip": str(backend.fetch("SIGLIP2")), "qwen": str(backend.fetch("QWEN4B"))}


def check_job(ctx, name, folder):
    if name == plan.CAPTIONS:
        receipt = read(folder / "captions.json")
        if receipt["pairs"] != ctx.config["population"]["trainval"]["pairs"]:
            raise ValueError("The caption targets do not cover the training population")
        return
    keys = dev_pairs(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    frame = pd.read_csv(folder / "heldout.csv", dtype=KEY_TYPES)
    if list(frame.columns) != [*KEYS, "p_positive"] or not frame[KEYS].equals(keys):
        raise ValueError(f"{name}: Development keys differ")
    q = frame.p_positive.to_numpy(dtype=float)
    if not np.isfinite(q).all() or ((q < 0) | (q > 1)).any() or not np.array_equal(q, np.round(q, 6)):
        raise ValueError(f"{name}: invalid Development probabilities")
    leak = read(folder / "train.json")["leakage"]
    if name == plan.REPLAY and any(leak[k] for k in ("development_in_training_list", "development_in_sampler",
                                                     "development_in_caption_targets")):
        raise ValueError(f"{name}: leakage receipt is not clean: {leak}")
    if name == plan.TRAINVAL and leak["population"]["paintings"] != ctx.config["population"]["trainval"]["paintings"]:
        raise ValueError(f"{name}: trained on a different population: {leak}")
    verify_seal(folder / "bundle", {"job": name}, ["inference.pt", "bundle.json"])


def run_job(ctx, backend, name, gpu):
    folder, tick, deadline = job_folder(ctx, name), time.time(), ctx.clock.work_deadline()
    r41.clean_unsealed(folder)  # A killed job restarts from scratch (resume is per job).
    body = common(ctx, backend) | {"folder": str(folder.resolve()), "job": name, "stops": ctx.config["c6"]["stops"],
                                   "deadline": deadline}
    backend.job("captions" if name == plan.CAPTIONS else "c6_full", body, gpu, deadline, name)
    check_job(ctx, name, folder)
    write(folder / "job.json", {"gpu": gpu, "seconds": time.time() - tick})
    r44.seal_job(folder, r43.job_identity(ctx, plan.job(name)))
    return time.time() - tick


# Forecast.

def estimates(ctx, seconds_per_painting=None, captions_seconds=None):
    """Seconds per job: overhead + three-stage training of the population at the measured (or prior) rate."""
    f, counts = ctx.config["forecast"], ctx.config["population"]
    prior = f["prior_seconds_per_training_painting"]
    per = seconds_per_painting or prior  # The prior is wall time per painting of a whole job, overhead included.
    extra = f["c6_overhead_seconds"] if seconds_per_painting else 0.
    return {plan.CAPTIONS: captions_seconds or f["captions_seconds"],
            plan.REPLAY: extra + per * counts["trainonly"]["paintings"],
            plan.TRAINVAL: extra + per * counts["trainval"]["paintings"],
            "seconds_per_painting": per, "source": "smoke stage-C rate" if seconds_per_painting else "EXP-043 prior"}


def painting_seconds(ctx, rate):
    f, stops = ctx.config["forecast"], ctx.config["c6"]["stops"]
    return f["calibration"] * sum(stops[s] / (rate * f["c6_stage_rate_ratio_to_C"][s]) for s in "ABC")


def forecast(ctx, per_job, gpus, setup, validate_seconds):
    """One Run All, and the two-session split (Session A: every GPU job; Session B: the rest)."""
    f, budget = ctx.config["forecast"], ctx.config["budget"]
    chain = per_job[plan.CAPTIONS] + per_job[plan.TRAINVAL]
    refit = max(chain, per_job[plan.REPLAY], f["k1_seconds"]) if gpus > 1 else chain + per_job[plan.REPLAY]
    front = setup + validate_seconds
    tail = f["rehearsal_seconds"] + f["export_seconds"]
    session = budget["session_hours"] * 3600 - budget["persistence_reserve_seconds"]
    margin = budget["forecast_margin"]
    total = front + margin * (refit + tail)
    return {"per_job_seconds": per_job, "gpus": gpus, "margin": margin, "session_seconds": session,
            "stage_seconds": {"setup": setup, "validate": validate_seconds, "refit": refit,
                              "rehearsal": f["rehearsal_seconds"], "export": f["export_seconds"]},
            "total_seconds": front + refit + tail, "total_seconds_with_margin": total,
            "fits_one_session": total <= session,
            "recommended": "ALL" if total <= session else "A+B"}


# Smoke.

def smoke_features(ctx, backend, items):
    """Fixed Ridge workers on real images against the archived features, then the V2 timing."""
    stages = deploy.Stages(backend, ctx.config, ctx.root / "tmp_smoke/stages", ctx.cache_dir)
    values, seconds, loads = stages.base([(d, p) for d, p in items])
    archived = r38.population(ctx)["features"]
    digests = r38.population(ctx)["paintings"].set_index("image_sha256").painting
    names = [digests[d] for d, _ in items]
    base = {}
    for name in ENCODERS:
        old = archived[name].loc[names].to_numpy()
        base[name] = {"max_abs_difference": float(np.abs(values[name] - old).max()),
                      "bitwise": bool(np.array_equal(values[name].astype(old.dtype), old)),
                      "seconds": seconds[name], "load_seconds": loads[name]}
    limit = ctx.config["smoke"]["maximum_base_feature_difference"]
    fixed_ok = all(b["max_abs_difference"] <= limit for b in base.values())
    vectors, v2_seconds, _ = stages.v2([(d, p) for d, p in items])
    sealed, sealed_items, _ = r42.sealed_v2(ctx)
    row = {i[0]: n for n, i in enumerate(sealed_items)}
    old = sealed[[row[d] for d, _ in items]]
    return {"images": len(items), "fixed_ridge": base, "fixed_ridge_within_limit": fixed_ok, "limit": limit,
            "v2": {"seconds": v2_seconds, "max_abs_difference": float(np.abs(vectors - old).max())}}


def stage_smoke(ctx, backend, validate):
    spec, gpus = ctx.config["smoke"], validate["gpu_list"]
    run_job(ctx, backend, plan.CAPTIONS, gpus[0])
    receipt = read(job_folder(ctx, plan.CAPTIONS) / "captions.json")
    steps = backend.job("smoke", common(ctx, backend) | {
        "folder": str((ctx.root / "tmp_smoke/c6").resolve()), "steps": spec["steps"], "passes": spec["passes"],
        "stage": "C", "inference_images": spec["inference_images"], "deadline": ctx.clock.work_deadline()},
        gpus[0], ctx.clock.work_deadline(), "smoke_c6", limit=spec["limit_seconds"])
    if not steps.get("fits_one_gpu") or not steps.get("paintings_per_second"):
        raise RuntimeError(f"C6-4B did not run on one GPU: {steps.get('failure')}")
    paintings = r38.population(ctx)["paintings"]
    dev = set(dev_pairs(ctx).painting)
    chosen = paintings.loc[paintings.painting.isin(dev)].sort_values("image").head(spec["images"])
    items = [(r.image_sha256, str(image_path(ctx, r.image))) for r in chosen.itertuples()]
    features = smoke_features(ctx, backend, items)
    elapsed = time.time() - ctx.clock.started
    per_job = estimates(ctx, painting_seconds(ctx, steps["paintings_per_second"]), receipt["seconds"])
    budget = forecast(ctx, per_job, len(gpus), ctx.config["forecast"]["setup_seconds"],
                      validate["validate_seconds"])
    difference = steps.get("max_loss_difference")
    problems = [] if features["fixed_ridge_within_limit"] else [
        "The Fixed Ridge workers do not reproduce the archived features in this environment"]
    if not steps.get("bitwise") and (difference is None or difference > spec["maximum_pass_difference"]):
        problems.append(f"Two passes from one state differ: {difference}")
    result = {"mode": "SMOKE_ONLY", "verdict": "SMOKE_FAIL" if problems else "SMOKE_PASS", "problems": problems,
              "submission_produced": False, "gpus": gpus,
              "validate": {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v},
              "population": validate["population"]["result"],
              "k1_trainonly_replay": validate["k1_trainonly_replay"]["result"], "captions": receipt,
              "c6": steps, "determinism": {k: steps.get(k) for k in ("bitwise", "max_loss_difference",
                                                                    "max_weight_difference")},
              "features": features, "forecast": budget | {"smoke_elapsed_seconds": elapsed}}
    write(ctx.output / f"{ctx.name}_smoke.json", result)
    return result


def image_path(ctx, name):
    return ctx.base / r38.population(ctx)["base_manifest"]["images"][name]


def stage_budget(ctx, validate):
    budget = forecast(ctx, estimates(ctx), len(validate["gpu_list"]), time.time() - ctx.clock.started, 0.)
    write(ctx.root / "budget_plan.json", budget)
    return budget


# Refit.

def queues(gpus):
    """The longer chain (captions, then train+val) and the replay each get a card."""
    if len(gpus) > 1:
        return {gpus[0]: [plan.REPLAY], gpus[1]: [plan.CAPTIONS, plan.TRAINVAL]}
    return {gpus[0]: [plan.CAPTIONS, plan.TRAINVAL, plan.REPLAY]}


def stage_refit(ctx, backend, status, validate, budget):
    """GPU queues beside the CPU K1 fit. A failed C6 job is recorded (the archived C6 then stays primary); a job
    that cannot finish in this session is left for Session B. A K1 failure stops the run."""
    per_job, margin = budget["per_job_seconds"], budget["margin"]
    record = {"ran": [], "skipped": [], "failed": {}}
    trainval(ctx)  # Fill the shared caches before the threads start: a resumed run may have skipped Validate.
    r42.features_for(ctx)

    def gpu_worker(gpu, names):
        for name in names:
            if job_done(ctx, name):
                continue
            if name == plan.TRAINVAL and not job_done(ctx, plan.CAPTIONS):
                if plan.CAPTIONS in record["failed"]:
                    record["failed"][name] = f"needs {plan.CAPTIONS}: {record['failed'][plan.CAPTIONS]}"
                else:
                    record["skipped"].append(name)
                continue
            if not plan43.can_start(per_job[name], time.time(), ctx.clock.work_deadline(), margin):
                record["skipped"].append(name)
                continue
            ctx.log(f"Refit: {name} on GPU {gpu} (estimate {per_job[name] / 60:.0f} min)")
            try:
                seconds = run_job(ctx, backend, name, gpu)
            except TimeoutError:
                raise
            except Exception as error:
                record["failed"][name] = f"{type(error).__name__}: {error}"
                with SHARED_FILES:
                    status.piece(name, "FAILED", record["failed"][name])
                continue
            record["ran"].append({"job": name, "gpu": gpu, "seconds": seconds})
            with SHARED_FILES:
                r38.progress(ctx)

    tasks = {f"gpu{g}": (lambda g=g, n=n: gpu_worker(g, n)) for g, n in queues(validate["gpu_list"]).items()}
    if ctx.session != "A":
        tasks["k1"] = lambda: k1_trainval_fit(ctx)
    results, errors = r43.parallel(tasks, backend)
    if errors:
        raise next(iter(errors.values()))
    done = [n for n in plan.JOBS if job_folder(ctx, n).exists() and job_done(ctx, n)]
    summary = record | {"done": done, "k1_trainval": results.get("k1"),
                        "remaining": [n for n in plan.JOBS if n not in done and n not in record["failed"]]}
    write(ctx.root / "refit_status.json", summary)
    return summary


def export_session_a(ctx, summary):
    write(ctx.root / "session_a.json", {"jobs_done": summary["done"], "remaining": summary["remaining"],
                                        "failed": summary["failed"], "overlay_manifest_sha256": ctx.overlay_sha})
    files = [ctx.root / "session_a.json", *[p for n in summary["done"] for p in sorted(job_folder(ctx, n).rglob("*"))
                                            if p.is_file()]]
    archive = ctx.output / f"{SESSION_A}.zip"
    digest = publish(archive, ctx.root, files, ctx.overlay_sha)
    encoded = ctx.output / f"{SESSION_A}.b64"
    encoded.write_bytes(base64.encodebytes(archive.read_bytes()))
    receipt = {"zip_sha256": digest, "b64_sha256": sha(encoded), "jobs_done": summary["done"],
               "remaining": summary["remaining"], "failed": summary["failed"],
               "next": f"Attach {SESSION_A}.b64 as a dataset, set SESSION = 'B' and SESSION_A_SHA256 to zip_sha256, "
                       "then Run All."}
    write(ctx.output / f"{SESSION_A}.json", receipt)
    ctx.log(f"Session A output: {encoded.name} (decoded ZIP SHA-256 {digest})")
    return receipt


# Compose.

def job_frame(ctx, name):
    return science.canonical(pd.read_csv(job_folder(ctx, name) / "heldout.csv", dtype=KEY_TYPES), dev_pairs(ctx))


def dev_scores(ctx, frames):
    dev = dev_pairs(ctx)
    return science.development_scores(dev_gold(ctx), {k: science.canonical(f, dev) for k, f in frames.items()},
                                      ctx.config["test_like_excluded"])


def contrast(scores, name):
    return scores[name]["full"]["cultural_contrast"]


def stage_compose(ctx, status, validate, summary):
    folder = ctx.root / "compose"
    if completed(folder, ctx.identity, ["compose.json"]):
        return read(folder / "compose.json")
    dev = dev_pairs(ctx)
    archived, failed, done = archived_c6(ctx), summary["failed"], set(summary["done"])
    replay = None
    if plan.REPLAY in done:
        mine = job_frame(ctx, plan.REPLAY)
        s = dev_scores(ctx, {"replay": mine, "archived": archived})
        replay = plan.compare_replay(mine, archived, {k: contrast(s, k) for k in ("replay", "archived")},
                                     ctx.config["replay"])
    k1_exact = validate["k1_trainonly_replay"]["result"]["exact"] or not r42.on_kaggle()
    choice = plan.composition(k1_exact, replay, None if plan.TRAINVAL in done else
                              failed.get(plan.TRAINVAL, "did not finish"))
    if choice["flags"]:
        status.piece("C6_refit", "NOT_TRUSTED", choice["reason"])
    alias = {n: f"insample_{i:03d}" for i, n in enumerate(sorted(dev.painting.unique()))}
    k1_new = science.canonical(science.system_frame(k1_predict(ctx, k1_folder(ctx, "trainval") / "bundle", dev, alias),
                                                    "K1"), dev)
    c6_primary = job_frame(ctx, plan.TRAINVAL) if choice["primary_c6"] == "trainval" else archived
    frames = {plan.PRIMARY: plan.final(k1_new, c6_primary, dev[KEYS], ctx.config),
              plan.FALLBACK: trainonly_final(ctx), "K1_trainval": k1_new, "K1_trainonly": r43.development_k1(ctx),
              "C6_trainonly_archived": archived}
    frames |= {n: job_frame(ctx, n) for n in (plan.REPLAY, plan.TRAINVAL) if n in done}
    scores = dev_scores(ctx, frames)
    losses = {n: plan.training_losses(read(job_folder(ctx, n) / "train.json"))
              for n in (plan.REPLAY, plan.TRAINVAL) if n in done}
    sanity = {"note": "report only; Development is training data for the train+val models (in-sample, optimistic)",
              "development_in_sample_scores": scores,
              "primary_not_lower_than_fallback": contrast(scores, plan.PRIMARY) >= contrast(scores, plan.FALLBACK),
              "predictions": {n: plan.spread(f) for n, f in frames.items()},
              "correlation_primary_fallback": plan.correlation(frames[plan.PRIMARY].p_positive,
                                                               frames[plan.FALLBACK].p_positive),
              "c6_training_losses": losses}
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    table = dev[KEYS].copy()
    for name, frame in frames.items():
        table[name] = frame.p_positive.to_numpy()
    table.to_csv(folder / "development_predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
    archive = write_submission(frames[plan.FALLBACK], dev, folder / "submissions",
                               f"{ctx.name}_{plan.FALLBACK}_submission")
    if sha(archive) != sha(r1_zip(ctx)):
        raise ValueError("final_trainonly is not the EXP-044 R1 ZIP byte for byte")
    result = {"composition": choice, "c6_replay": replay, "k1_replay": validate["k1_trainonly_replay"]["result"],
              "failed_jobs": failed, "sanity": sanity, "archives": {plan.FALLBACK: {
                  "zip": archive.relative_to(ctx.root).as_posix(), "sha256": sha(archive),
                  "eligibility": ctx.config["eligibility"]["label"]}},
              "no_development_zip": f"{plan.PRIMARY} trained on Development; its Development predictions are in-sample "
                                    "and are saved as CSV only"}
    write(folder / "compose.json", result)
    seal(folder, ctx.identity)
    return read(folder / "compose.json")


# January package and rehearsal.

def build_january(ctx, composed):
    """The files Evaluation day needs: both K1 bundles, the C6-4B adapters, the training population, this source."""
    package = ctx.root / "tmp_january"
    shutil.rmtree(package, ignore_errors=True)
    package.mkdir(parents=True)
    for name in ("trainval", "trainonly"):
        shutil.copytree(k1_folder(ctx, name) / "bundle", package / "k1" / name)
    shutil.copytree(archived_c6_bundle(ctx), package / "c6/trainonly")
    if composed["composition"]["primary_c6"] == "trainval":
        shutil.copytree(job_folder(ctx, plan.TRAINVAL) / "bundle", package / "c6/trainval")
    pop = r38.population(ctx)
    known = pop["paintings"][["painting", "image", "image_sha256"]].sort_values("painting")
    if len(known) != ctx.config["population"]["trainval"]["paintings"]:
        raise ValueError("The January population list does not match the training population")
    known.to_csv(package / "training_population.csv", index=False, lineterminator="\n")
    shutil.copytree(ctx.overlay / "runtime", package / "runtime", ignore=shutil.ignore_patterns("__pycache__"))
    files = {p.relative_to(package).as_posix(): sha(p) for p in sorted(package.rglob("*")) if p.is_file()}
    write(package / deploy.PACKAGE, {
        "experiment": "EXP-045", "composition": composed["composition"], "source": ctx.identity["source"],
        "overlay_manifest_sha256": ctx.overlay_sha, "base_manifest_sha256": ctx.base_sha,
        "config_sha256": ctx.identity["config_sha256"], "files": files})
    deploy.verify_package(package)
    return package


def rehearsal_files(ctx):
    """The fake test CSV and images folder (real files, as on Evaluation day)."""
    spec, pop = ctx.config["rehearsal"], r38.population(ctx)
    dev = pop["dev"]
    train = pop["paintings"].loc[~pop["paintings"].painting.isin(set(dev.painting))].sort_values("painting")
    rng = np.random.default_rng(spec["seed"])
    sources = train.image.iloc[sorted(rng.choice(len(train), size=min(spec["decoy_images"], len(train)),
                                                 replace=False))].tolist()
    frame, alias, images, counts = plan.rehearsal_input(dev, sources, spec["seed"], spec["missing_language_pairs"])
    folder = ctx.root / "tmp_rehearsal"
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "images").mkdir(parents=True)
    for logical, source in images.items():
        target = folder / "images" / logical
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image_path(ctx, source), target)
    frame.to_csv(folder / "st3_test.csv", index=False, lineterminator="\n")
    return folder, frame, alias, counts


def stage_rehearsal(ctx, backend, status, package):
    folder = ctx.root / "rehearsal"
    if completed(folder, ctx.identity, ["rehearsal.json"]):
        return read(folder / "rehearsal.json")
    work, inputs, alias, counts = rehearsal_files(ctx)
    stages = deploy.Stages(backend, ctx.config, ctx.root / "tmp_rehearsal_stages", ctx.cache_dir)
    shutil.rmtree(stages.scratch, ignore_errors=True)
    receipt = deploy.infer(package, work / "st3_test.csv", work, work / "out", stages, rehearsal=True,
                           log=ctx.log)
    dev = dev_pairs(ctx)
    frames = {name: inputs[KEYS].merge(submission.validate_archive(work / "out" / name, inputs), on=KEYS)
              for name in (deploy.PRIMARY_ZIP, deploy.FALLBACK_ZIP)}
    mine = plan.rehearsal_frame(frames[deploy.FALLBACK_ZIP], alias, dev)
    archived = trainonly_final(ctx)
    s = dev_scores(ctx, {"rehearsal": mine, "archived": archived})
    verdict = plan.rehearsal_verdict(mine, archived, {k: contrast(s, k) for k in ("rehearsal", "archived")},
                                     ctx.config["rehearsal"])
    primary = {k: plan.check_final(frames[deploy.PRIMARY_ZIP][[*KEYS, "p_positive"]], inputs, k)
               for k in (deploy.PRIMARY_ZIP,)}[deploy.PRIMARY_ZIP]
    f = ctx.config["forecast"]
    budget = plan.january_budget(receipt["stage_seconds"], receipt["load_seconds"], receipt["images"],
                                 ctx.config["january"]["images"], {"setup": f["setup_seconds"],
                                                                   "snapshot_downloads": f["validate_seconds"]})
    status.piece("rehearsal", verdict["verdict"], f"max |dp| {verdict['max_abs_difference']:.6f}, dContrast "
                 f"{verdict['development_contrast_difference']:+.6f}")
    components = component_differences(ctx, work / "out", alias)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for name in ("inference_receipt.json", deploy.PRIMARY_ZIP, deploy.FALLBACK_ZIP):
        shutil.copyfile(work / "out" / name, folder / name)
    shutil.copyfile(work / "st3_test.csv", folder / "rehearsal_input.csv")
    write(folder / "rehearsal.json", verdict | {"fallback": verdict["verdict"], "components": components,
                                                "primary": {"finite_and_exact_coverage": True} | primary,
                                                "input": counts | {"pairs": len(inputs)}, "january_budget": budget,
                                                "stage_seconds": receipt["stage_seconds"],
                                                "total_seconds": receipt["total_seconds"],
                                                "note": "rehearsal ZIPs hold renamed paintings and decoys; they are "
                                                        "not submissions"})
    seal(folder, ctx.identity)
    return read(folder / "rehearsal.json")


def component_differences(ctx, out, alias):
    """Where a rehearsal difference comes from: K1 and C6 train-only against their archived predictions."""
    dev, found = dev_pairs(ctx), {}
    for name, archived in (("K1_trainonly", r43.development_k1(ctx)), ("C6_trainonly", archived_c6(ctx))):
        mine = plan.rehearsal_frame(pd.read_csv(out / f"{name}.csv", dtype=KEY_TYPES), alias, dev)
        found[name] = {"max_abs_difference": float(np.abs(mine.p_positive.to_numpy()
                                                          - archived.p_positive.to_numpy()).max())}
    return found


# Submission validation and export.

def stage_submissions(ctx, composed, rehearsal):
    dev = dev_pairs(ctx)
    best = ctx.root / f"{ctx.name}_best_submission.zip"
    item = composed["archives"][plan.FALLBACK]
    source = ctx.root / item["zip"]
    if sha(source) != item["sha256"] or sha(source) != ctx.config["reuse"]["exp044"]["best_sha256"]:
        raise ValueError("The Development ZIP is not the EXP-044 R1 ZIP")
    copy_verified(source, best)
    if not submission.validate_archive(best, dev)[KEYS].equals(dev[KEYS]):
        raise ValueError("The Development ZIP key order differs")
    decision = {"decision": "NO_SELECTION", "submission": plan.FALLBACK, "best_sha256": sha(best),
                "formula": ctx.config["final"]["formula"], "composition": composed["composition"],
                "c6_replay": (composed["c6_replay"] or {}).get("verdict", "NOT_RUN"),
                "rehearsal": rehearsal["verdict"], "eligibility": ctx.config["eligibility"]["label"],
                "note": "the Development ZIP is R1 (train-only) again; the train+val system is only submitted on "
                        "Evaluation day through the January notebook"}
    write(ctx.root / "decision.json", decision)
    return decision


def export_january(ctx, package):
    archive = ctx.output / f"{JANUARY}.zip"
    files = [p for p in sorted(package.rglob("*")) if p.is_file()]
    digest = publish(archive, package, files, ctx.overlay_sha)
    encoded = ctx.output / f"{JANUARY}.b64"
    encoded.write_bytes(base64.encodebytes(archive.read_bytes()))
    if data_sha(base64.decodebytes(encoded.read_bytes())) != digest:
        raise ValueError("The January .b64 does not decode to its ZIP")
    receipt = {"zip_sha256": digest, "b64_sha256": sha(encoded), "zip_bytes": archive.stat().st_size,
               "composition": read(package / deploy.PACKAGE)["composition"],
               "next": f"Create one private dataset from {JANUARY}.b64. In ST3_January_Kaggle.ipynb set "
                       "PACKAGE_SHA256 to zip_sha256."}
    write(ctx.output / f"{JANUARY}.json", receipt)
    archive.unlink()  # The .b64 is the upload form; Kaggle would unpack a ZIP.
    (ctx.output / f"{JANUARY}.zip.sha256").unlink(missing_ok=True)
    return receipt


data_sha = plan.digest


# Pipeline.

def run_pipeline(ctx, backend, smoke=False):
    ctx.root.mkdir(parents=True, exist_ok=True)
    success = ctx.output / f"{ctx.name}_SUCCESS.json"
    success.unlink(missing_ok=True)
    status = r38.Status(ctx)
    outcome = None
    stages = iter(SMOKE_STAGES if smoke else STAGES)

    def stage(function, *args):
        name = next(stages)
        status.begin(name)
        result = function(*args)
        status.done(name)
        if not smoke:
            r38.progress(ctx)
        return result

    def setup():
        r38.stage_setup(ctx, backend, status)
        ctx.identity |= {"mode": "smoke" if smoke else "full"}

    def validate_stage():
        tick = time.time()
        receipts = stage_validate(ctx, backend, smoke)
        return receipts | {"validate_seconds": time.time() - tick}

    try:
        stage(setup)
        validate = stage(validate_stage)
        if smoke:
            result = stage(stage_smoke, ctx, backend, validate)
            status.state |= {"state": "SMOKE_COMPLETE", "verdict": result["verdict"], "submission_produced": False}
            status.save()
            outcome = "SMOKE"
            return result
        budget = stage(stage_budget, ctx, validate)
        summary = stage(stage_refit, ctx, backend, status, validate, budget)
        if ctx.session == "A" or summary["remaining"]:
            receipt = export_session_a(ctx, summary)
            outcome = "SESSION_A_COMPLETE" if ctx.session == "A" else "NEEDS_SESSION_B"
            status.state |= {"state": outcome, "session_a": receipt, "submission_produced": False}
            status.save()
            return receipt
        composed = stage(stage_compose, ctx, status, validate, summary)
        package = build_january(ctx, composed)
        rehearsal = stage(stage_rehearsal, ctx, backend, status, package)
        decision = stage(stage_submissions, ctx, composed, rehearsal)
        status.state["state"] = "EXPORTING"

        def export():
            digests = r38.stage_export(ctx, {"archives": composed["archives"]}, decision)
            return digests | {f"{JANUARY}.b64": export_january(ctx, package)}

        digests = stage(export)

        def release():
            status.state |= {"state": "COMPLETE", "composition": composed["composition"]["case"],
                             "c6_replay": decision["c6_replay"], "rehearsal": decision["rehearsal"]}
            status.save()
            write(success, decision | {"exports": digests})

        stage(release)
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
        if outcome != "COMPLETE":
            success.unlink(missing_ok=True)


# Entry points.

def cpu_validate(args):
    """Every CPU integrity check, both K1 fits and the composition arithmetic (no downloads, no GPU)."""
    args.output.mkdir(parents=True, exist_ok=True)
    overlay = restore_overlay(args.overlay, args.overlay_sha, args.base_sha, args.output / "tmp_overlay_restored",
                              manifest_name=MANIFEST)
    ctx = Context(base=args.base, overlay=overlay, root=args.output, output=args.output, base_sha=args.base_sha,
                  overlay_sha=args.overlay_sha, clock=Clock(time.time(), 10, 0))
    ctx.identity = {k: "cpu-validate" for k in ("overlay_manifest_sha256", "base_manifest_sha256", "source", "python",
                                                "gpu", "packages", "config_sha256")}

    def insample():
        k1_trainval_fit(ctx)
        dev = dev_pairs(ctx)
        alias = {n: f"insample_{i:03d}" for i, n in enumerate(sorted(dev.painting.unique()))}
        frame = science.system_frame(k1_predict(ctx, k1_folder(ctx, "trainval") / "bundle", dev, alias), "K1")
        s = dev_scores(ctx, {"trainval": frame, "trainonly": r43.development_k1(ctx)})
        return {"development_in_sample": {k: contrast(s, k) for k in s}, "note": "K1 only; in-sample, report only"}

    receipts, failures = r39.collect(cpu_checks(ctx) + [("k1_trainval_fit", insample,
                                                         ("population", "k1_trainonly_replay"))])
    k1 = (receipts.get("k1_trainonly_replay") or {}).get("result") or {}
    summary = {"status": "FAIL" if failures else "PASS", "failures": failures,
               "statuses": {k: v["status"] for k, v in receipts.items()},
               "population": (receipts.get("population") or {}).get("result"),
               "r1_replay": (receipts.get("r1_replay") or {}).get("result"),
               "k1_trainonly_replay_exact": k1.get("exact"),
               "k1_trainonly_replay_max_abs_difference": max((c["max_abs_difference"] for c in k1.get("checks", [])),
                                                             default=None),
               "k1_trainval": (receipts.get("k1_trainval_fit") or {}).get("result"),
               "platform": r38.platform_receipt(ctx)}
    write(args.output / "cpu_validate.json", {"summary": summary, "receipts": receipts})
    print(json.dumps(summary, indent=1))
    return 1 if failures else 0


def build_run(args):
    clock = Clock(args.started, args.hours, configs()[0]["budget"]["persistence_reserve_seconds"])
    ctx = Context(base=args.base, overlay=args.overlay, root=args.output / "exp045_run", output=args.output,
                  base_sha=args.base_sha, overlay_sha=args.overlay_sha, clock=clock, snapshots={},
                  interpreters=r41.load_interpreters(args.interpreters), session=args.session,
                  session_a=args.session_a, session_a_sha=args.session_a_sha, cache_dir=args.cache_dir)
    if args.resume:
        ctx.root.mkdir(parents=True, exist_ok=True)
        if any(ctx.root.iterdir()):
            raise ValueError("Resume needs a fresh /kaggle/working/exp045_run")
        restore(args.resume, ctx.root, args.overlay_sha)
    return ctx, Backend(ctx)


def run(args):
    if args.entrypoint_dry_run:
        import dry_run_exp045

        return dry_run_exp045.entrypoint_dry_run(args)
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
    p.add_argument("--cache-dir", type=Path, help="Hugging Face cache of the Track 1 feature workers")
    p.add_argument("--resume", type=Path)
    p.add_argument("--smoke", action="store_true", help="SMOKE_ONLY: measurements and forecast, no submission")
    p.add_argument("--session", choices=SESSIONS, default="ALL")
    p.add_argument("--session-a", type=Path, help="SESSION B: Session A's exp045_session_a.b64")
    p.add_argument("--session-a-sha", help="SESSION B: the decoded Session A ZIP SHA-256")
    p.add_argument("--entrypoint-dry-run", action="store_true",
                   help="Checklist item 11: the real run entrypoint with a stubbed process boundary; --overlay is the "
                        "mounted (unrestored) overlay")
    args = parser.parse_args()
    result = {"run": run, "cpu-validate": cpu_validate}[args.command](args)
    if isinstance(result, int):
        sys.exit(result)


if __name__ == "__main__":
    main()
