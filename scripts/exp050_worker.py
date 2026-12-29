#!/usr/bin/env python3
"""EXP-050 Kaggle worker: one child on both T4 embeds seven looks of the 1,656 pictures, then everything is exported.

``--resume`` folders (the output of an earlier session) are searched for finished pieces of the same run.
``EXP050_FAKE`` replaces the encoder by a stand-in (local dry run only).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from exp048_worker import EXPORT_SECONDS, export, log  # noqa: E402
from st3 import exp050_gpu as gpu  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

FOLDER = "exp050_views"


def child(body, scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    request, out = scratch / "request.json", scratch / "result.json"
    out.unlink(missing_ok=True)
    request.write_text(json.dumps(body | {"out": str(out)}), encoding="utf-8")
    env = os.environ | {"CUDA_VISIBLE_DEVICES": "0,1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "HF_HUB_OFFLINE": "1",
                        "PYTHONPATH": str(ROOT / "src"), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    module = [str(ROOT / "scripts/exp050_fake.py")] if os.environ.get("EXP050_FAKE") else ["-m", "st3.exp050_gpu"]
    if subprocess.run([sys.executable, "-u", *module, str(request)], env=env).returncode:
        raise RuntimeError("The GPU job failed; see the lines above")
    return read(out)


def adopt(resume, folder, names):
    for source in resume:
        for path in sorted(Path(source).rglob("*.json")):
            if path.stem in names and path.with_suffix(".npy").is_file() and not (folder / path.name).exists():
                shutil.copy2(path.with_suffix(".npy"), folder)
                shutil.copy2(path, folder)
    log(f"{len(list(folder.glob('*.npy')))} finished pieces found")


def run(args, folder):
    config, spec = read(ROOT / "configs/exp050.json"), read(ROOT / "configs/exp045.json")["arms"]["V2"]
    if {k: spec[k] for k in config["encoder"]} != config["encoder"]:
        raise ValueError("The V2 encoder settings differ from the EXP-050 config")
    v2 = args.overlay / "exp041/features/V2/features.npz"
    if sha(v2) != config["inputs"]["v2_features_sha256"]:
        raise ValueError("The sealed V2 features differ from their pin")
    import numpy as np

    with np.load(v2, allow_pickle=False) as saved:
        keys = saved["keys"].tolist()
    items = [(key, str(args.base / f"artwork/{key}.jpg")) for key in keys]
    if len(items) != config["images"] or not all(Path(p).is_file() for _, p in items):
        raise ValueError("The artwork does not cover the V2 images")
    folder.mkdir(parents=True, exist_ok=True)
    chunk = config["chunk_images"]
    adopt(args.resume, folder, {gpu.piece_name(*p) for p in gpu.pieces(len(items), chunk)})
    if os.environ.get("EXP050_FAKE"):
        snapshot = "fake"
    else:
        from st3.exp038_gpu import fetch_snapshot

        log(f"Fetching and hashing {spec['model']}@{spec['revision'][:12]}")
        snapshot = str(fetch_snapshot(spec)[0])
    result = child({"folder": str(folder), "items": items, "spec": spec, "snapshot": snapshot, "chunk": chunk,
                    "depths": config["T1"]["depths"], "crop_share": config["T3"]["crop_share"],
                    "gate_images": config["gate"]["images"], "gate_tolerance": config["gate"]["tolerance"],
                    "first_estimate": 60, "deadline": args.deadline, "v2_features": str(v2),
                    "identity": {"experiment": "EXP-050", "overlay": args.overlay_sha}}, args.scratch)
    write(folder / "keys.json", keys)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "output", "scratch"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--overlay-sha", required=True)
    p.add_argument("--started", type=float, required=True)
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--resume", type=Path, nargs="*", default=[])
    args = p.parse_args()
    args.deadline = args.started + args.hours * 3600 - EXPORT_SECONDS
    folder, status = args.output / FOLDER, args.output / "exp050_status.json"
    write(status, {"state": "RUNNING"})
    try:
        result = run(args, folder)
    except Exception as error:
        write(status, {"state": "FAILED", "error": f"{type(error).__name__}: {error}"})
        raise
    write(folder / "run.json", {"overlay": args.overlay_sha, "result": result, "seconds": time.time() - args.started})
    final = {"state": "RESUMABLE_STOP" if result["missing"] else "COMPLETE", "missing": result["missing"],
             "gate": result["gate"], "export": export(folder, args.output), "seconds": time.time() - args.started}
    write(status, final)
    print(json.dumps(final, indent=1), flush=True)


if __name__ == "__main__":
    main()
