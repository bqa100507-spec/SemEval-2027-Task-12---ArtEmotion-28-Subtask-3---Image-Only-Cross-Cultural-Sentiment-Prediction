#!/usr/bin/env python3
"""EXP-048 Kaggle worker, run by ``exp048_kaggle.py`` in the pinned environment.

``--arm H1``: the language-instructed V2 embeddings of the 1,656 images (one child on both GPUs).
``--arm H2 --seed S``: a short smoke, then the seven C6-4B fits of one seed, one per GPU at a time.
Finished pieces are sealed. ``--resume`` folders (the output of an earlier session) are searched for sealed pieces of
the same run, which are checked and reused. A piece starts only when its estimate fits into the session.
``EXP048_FAKE`` replaces the GPU children by the stand-ins of ``exp048_fake.py`` (local dry run only).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from st3 import exp048_gpu as gpu  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

# T4 seconds per job: the slowest measured fit of its kind (EXP-043 folds, EXP-045 full fits) plus loading.
ESTIMATES = {"fold": 7400, "trainval": 11200, "trainonly": 10200}
QUEUES = (("fold1", "trainval", "trainonly"), ("fold2", "fold3", "fold4", "fold5"))
MARGIN, EXPORT_SECONDS = 1.1, 900


def log(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def child(command, body, gpus, scratch, label):
    """One GPU child; its output is relayed line by line and its JSON result returned."""
    scratch.mkdir(parents=True, exist_ok=True)
    request, out = scratch / f"{label}.json", scratch / f"{label}_out.json"
    out.unlink(missing_ok=True)
    request.write_text(json.dumps(body | {"out": str(out)}), encoding="utf-8")
    env = os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)), "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                        "HF_HUB_OFFLINE": "1", "PYTHONPATH": str(ROOT / "src"), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    module = [str(ROOT / "scripts/exp048_fake.py")] if os.environ.get("EXP048_FAKE") else ["-m", "st3.exp048_gpu"]
    with subprocess.Popen([sys.executable, "-u", *module, command, str(request)], env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as run:
        for line in run.stdout:
            print(f"[{label}] {line}", end="", flush=True)
    if run.returncode:
        raise RuntimeError(f"{label} failed with status {run.returncode}")
    return read(out)


def snapshot(spec):
    if os.environ.get("EXP048_FAKE"):
        return "fake"
    from st3.exp038_gpu import fetch_snapshot

    log(f"Fetching and hashing {spec['model']}@{spec['revision'][:12]}")
    return str(fetch_snapshot(spec)[0])


def adopt(resume, output, accept):
    """Copy every sealed piece of an earlier session that ``accept`` knows; a damaged copy is refused later."""
    for source in resume:
        for path in sorted(Path(source).rglob("*.json")):
            accept(path, output)


# H1.

def run_language(args, config, folder, scratch):
    cfg, spec = config["exp048"]["H1"], config["exp045"]["arms"]["V2"]
    v2 = args.overlay / "exp041/features/V2/features.npz"
    if sha(v2) != config["exp048"]["inputs"]["v2_features_sha256"]:
        raise ValueError("The sealed V2 features differ from their pin")
    import numpy as np

    with np.load(v2, allow_pickle=False) as saved:
        keys = saved["keys"].tolist()
    items = [(key, str(args.base / f"artwork/{key}.jpg")) for key in keys]
    if len(items) != cfg["images"] or not all(Path(p).is_file() for _, p in items):
        raise ValueError("The artwork does not cover the V2 images")
    if {k: spec[k] for k in cfg["encoder"]} != cfg["encoder"]:
        raise ValueError("The V2 encoder settings differ from the EXP-048 config")
    identity, texts = {"experiment": "EXP-048", "arm": "H1", "overlay": args.overlay_sha}, gpu.instructions(cfg)

    def accept(path, output):
        name = path.stem
        if name in texts and path.with_suffix(".npy").is_file() and not (output / path.name).exists():
            shutil.copy2(path.with_suffix(".npy"), output)
            shutil.copy2(path, output)
            log(f"Resumed {name}")

    folder.mkdir(parents=True, exist_ok=True)
    adopt(args.resume, folder, accept)
    body = {"folder": str(folder), "items": items, "spec": spec, "snapshot": snapshot(spec), "instructions": texts,
            "identity": identity, "chunk": cfg["chunk_images"], "deadline": args.deadline, "first_estimate": 600,
            "v2_features": str(v2), "v2_instruction": cfg["v2_instruction"], "replay_images": 64,
            "replay_tolerance": 1e-3}
    result = child("language", body, (0, 1), scratch, "H1")
    write(folder / "keys.json", keys)
    return {"complete": not result["missing"], "missing": result["missing"], "result": result}


# H2.

def estimate(job):
    return ESTIMATES["fold" if job.startswith("fold") else job]


def job_body(args, config, seed, job, folder, siglip, qwen):
    inputs = args.overlay
    return {"seed": seed, "job": job, "fold": int(job[4:]) if job.startswith("fold") else 0, "folder": str(folder),
            "stops": config["exp048"]["H2"]["stops"], "base": str(args.base), "images": str(args.scratch / "images.json"),
            "gold": str(inputs / "exp048/p2_gold.csv"), "raw": str(inputs / "exp043/captions/raw.npz"),
            "targets": str(inputs / "exp048/trainval_targets.npz"),
            "val_annotations": str(inputs / "exp045/val_annotations.csv"),
            "expected": config["exp045"]["population"]["trainval"], "siglip": siglip, "qwen": qwen,
            "deadline": args.deadline}


def smoke_problems(result):
    problems = [name for name, bad in (("the batch does not fit one T4", not result.get("fits_one_gpu")),
                                       ("a loss is not finite", not result.get("finite")),
                                       ("two passes from one state differ by more than 1e-3", max(
                                           result.get("max_loss_difference", 1),
                                           result.get("max_weight_difference", 1)) > 1e-3)) if bad]
    seconds = result.get("seconds_per_step") or 0
    # The EXP-043 folds took 3.8 s per stage-C step; twice that means the forecast is wrong.
    return problems + ([f"{seconds:.1f} s per step is too slow for this session plan"] if seconds > 7.6 else [])


def run_seed(args, config, folder, scratch):
    cfg, seed = config["exp048"]["H2"], args.seed
    if seed not in cfg["seeds"]:
        raise ValueError(f"Seed {seed} is not in the pre-registered config")
    if sha(args.overlay / "exp048/trainval_targets.npz") != config["exp048"]["inputs"]["trainval_targets_sha256"]:
        raise ValueError("The train+val caption targets differ from their pin")
    jobs = [f"fold{f}" for f in cfg["folds"]] + cfg["full_jobs"]
    if sorted(j for q in QUEUES for j in q) != sorted(jobs):
        raise ValueError("The GPU queues do not cover the configured jobs")
    identity = {j: {"experiment": "EXP-048", "arm": "H2", "seed": seed, "job": j, "overlay": args.overlay_sha}
                for j in jobs}
    target = {j: folder / f"C6_seed{seed}_{j}" for j in jobs}

    def accept(path, _):
        for job, where in target.items():
            if path.name == "seal.json" and path.parent.name == where.name and not where.exists():
                shutil.copytree(path.parent, where)
                log(f"Resumed {where.name}")

    folder.mkdir(parents=True, exist_ok=True)
    adopt(args.resume, folder, accept)
    scratch.mkdir(parents=True, exist_ok=True)
    write(scratch / "images.json", read(args.base / "exp037_manifest.json")["images"])
    args.scratch = scratch
    done = {j for j in jobs if gpu.sealed(target[j], identity[j])}
    pending = [[j for j in q if j not in done] for q in QUEUES]
    siglip, qwen = (snapshot(config["exp045"]["snapshots"][n]) for n in ("SIGLIP2", "QWEN4B"))
    smoke = None
    if any(pending):
        body = job_body(args, config, seed, "fold1", scratch / "smoke", siglip, qwen) | {"steps": args.smoke_steps,
                                                                                       "passes": 2, "stage": "C"}
        smoke = child("c6_smoke", body, (0,), scratch, "smoke")
        write(folder / "smoke.json", smoke)
        if smoke_problems(smoke):
            raise RuntimeError(f"The smoke failed, nothing was trained: {smoke_problems(smoke)}")
        log(f"SMOKE_PASS: {smoke['seconds_per_step']:.2f} s per step")
    if args.smoke_only:
        return {"complete": False, "smoke_only": True, "missing": [j for j in jobs if j not in done], "smoke": smoke}
    lock, record, errors = threading.Lock(), [], []

    def take(index):
        """The next job of this GPU's queue, else the last one of the other queue, that still fits."""
        with lock:
            own, other = pending[index], pending[1 - index]
            for queue, order in ((own, range(len(own))), (other, range(len(other) - 1, -1, -1))):
                for i in order:
                    if not errors and time.time() + estimate(queue[i]) * MARGIN < args.deadline:
                        return queue.pop(i)
        return None

    def work(index):
        while (job := take(index)) is not None:
            log(f"{job} on GPU {index}, about {estimate(job) / 60:.0f} min")
            tick, work_folder = time.time(), scratch / f"work_{job}"
            shutil.rmtree(work_folder, ignore_errors=True)
            try:
                child("c6_job", job_body(args, config, seed, job, work_folder, siglip, qwen), (index,), scratch, job)
                gpu.seal(work_folder, identity[job])
                shutil.copytree(work_folder, target[job])  # published only when complete
                gpu.sealed(target[job], identity[job])
            except Exception as error:  # noqa: BLE001 - reported after the other GPU finishes its job
                with lock:
                    errors.append(f"{job}: {type(error).__name__}: {error}")
                return
            with lock:
                record.append({"job": job, "gpu": index, "seconds": time.time() - tick})
                done.add(job)

    threads = [threading.Thread(target=work, args=(i,)) for i in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    missing = [j for j in jobs if j not in done]
    return {"complete": not missing, "missing": missing, "ran": record, "errors": errors, "smoke": smoke}


def export(folder, output):
    """One stored ZIP of the sealed pieces, read back member by member."""
    archive = output / f"{folder.name}.zip"
    files = {p.relative_to(folder).as_posix(): p for p in sorted(folder.rglob("*")) if p.is_file()}
    with ZipFile(archive, "w", ZIP_STORED) as z:
        for name, path in files.items():
            z.write(path, f"{folder.name}/{name}")
    with ZipFile(archive) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files):
            raise ValueError("The exported ZIP is damaged")
    digest = sha(archive)
    (output / f"{archive.name}.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    return {"zip": archive.name, "sha256": digest, "bytes": archive.stat().st_size, "members": len(files)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "output", "scratch"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--overlay-sha", required=True)
    p.add_argument("--arm", choices=("H1", "H2"), required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--started", type=float, required=True)
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--resume", type=Path, nargs="*", default=[])
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=8)
    args = p.parse_args()
    if (args.arm == "H2") != (args.seed is not None):
        p.error("H2 needs --seed (and only H2 takes it)")
    args.deadline = args.started + args.hours * 3600 - EXPORT_SECONDS
    config = {n: read(ROOT / f"configs/{n}.json") for n in ("exp045", "exp048")}
    folder = args.output / ("exp048_H1" if args.arm == "H1" else f"exp048_H2_seed{args.seed}")
    status = args.output / "exp048_status.json"
    write(status, {"state": "RUNNING", "arm": args.arm, "seed": args.seed})
    try:
        result = (run_language if args.arm == "H1" else run_seed)(args, config, folder, args.scratch / "requests")
    except Exception as error:
        write(status, {"state": "FAILED", "arm": args.arm, "seed": args.seed, "error": f"{type(error).__name__}: {error}"})
        raise
    write(folder / "run.json", {"arm": args.arm, "seed": args.seed, "overlay": args.overlay_sha, "result": result,
                                "seconds": time.time() - args.started})
    state = "SMOKE_PASS" if result.get("smoke_only") else "COMPLETE" if result["complete"] else "RESUMABLE_STOP"
    final = {"state": state, "arm": args.arm, "seed": args.seed, "missing": result["missing"],
             "errors": result.get("errors", []), "export": export(folder, args.output),
             "seconds": time.time() - args.started}
    write(status, final)
    print(json.dumps(final, indent=1), flush=True)
    if final["errors"]:
        raise SystemExit(f"Some jobs failed; finished ones are exported: {final['errors']}")


if __name__ == "__main__":
    main()
