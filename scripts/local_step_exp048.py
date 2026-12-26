#!/usr/bin/env python3
"""Local one-GPU check of the EXP-048 C6 path: one real stage-C step on fold 1 with a new seed (no training run)."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from st3 import exp048_gpu as gpu  # noqa: E402
from st3.exp036_io import read, write  # noqa: E402
import exp048_worker as worker  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "scratch", "siglip", "qwen"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=1)
    args = p.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    write(args.scratch / "images.json", read(args.base / "exp037_manifest.json")["images"])
    args.deadline = time.time() + 1800
    config = {n: read(ROOT / f"configs/{n}.json") for n in ("exp045", "exp048")}
    body = worker.job_body(args, config, args.seed, "fold1", args.scratch / "smoke", str(args.siglip), str(args.qwen))
    result = gpu.c6_smoke(body | {"steps": args.steps, "passes": 1, "stage": "C"})
    print(json.dumps({k: result[k] for k in ("component", "training_paintings", "microbatch", "seconds_per_step", "finite",
                                             "losses_first", "peak_allocated_bytes", "leakage")}, default=str, indent=1))
