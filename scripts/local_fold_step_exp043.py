#!/usr/bin/env python3
"""EXP-043 local receipt (prompt section 8): one real CS-CVA step and one real C6-4B step through the fold trainer.

Runs ``scripts/exp043_child.py`` (``smoke_cscva`` and ``smoke_c6`` with steps 1, passes 1) on fold 1 of P2, on the
local GPU, from the real EXP-037 base and the restored EXP-043 overlay. Both commands build their inputs with the
fold trainer's own setup (``cscva_setup``/``c6_setup``: the fold training list, the fold-only caption targets, the
sampler over training paintings, the held-out frame) and run the trainer's own step function.

The raw caption sums come from the EXP-036 text teacher on Kaggle (``captions``); locally they are replaced by
seeded random vectors aligned with the official training panel, so the receipt shows the fold-only centering and
the leakage receipt, not the caption values. Nothing is trained beyond one step; nothing is predicted or exported.
``EXP043_LOCAL_PATH`` (optional) is prepended to the children's PYTHONPATH, for a local package overlay that matches
the Kaggle pins (transformers 4.57.6, bitsandbytes 0.48.2).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402

import run_exp043 as worker  # noqa: E402
from st3.exp036_io import read, write  # noqa: E402
from st3.exp038_io import Clock  # noqa: E402


def synthetic_raw(ctx, path, width=1152, seed=4301):
    """Seeded raw caption sums and counts in the official training panel's order (EXP-036 ``panels``)."""
    from st3 import exp043_gpu
    from st3.exp036_train import panels

    cfg = read(ROOT / "configs/exp036.json")
    staged = exp043_gpu.stage_inputs(ctx.base, read(worker.images_file(ctx)), path.parent / "tmp_inputs")
    pairs, _, _ = panels(staged, cfg)
    rng = np.random.default_rng(seed)
    np.savez(path, total=rng.normal(size=(len(pairs), width)).astype(np.float32),
             counts=rng.integers(1, 6, size=len(pairs)), painting=pairs.painting.to_numpy(dtype=str),
             language=pairs.language.to_numpy(dtype=str))
    return len(pairs)


def child(command, body, out, gpu, python):
    request = out / f"{command}_request.json"
    result = out / f"{command}_result.json"
    write(request, body | {"out": str(result.resolve())})
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {
        "CUDA_VISIBLE_DEVICES": str(gpu), "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"} | (
        {"PYTHONPATH": os.environ["EXP043_LOCAL_PATH"]} if os.environ.get("EXP043_LOCAL_PATH") else {})
    tick = time.time()
    done = subprocess.run([python, "-u", str(ROOT / "scripts/exp043_child.py"), command, "--request", str(request)],
                          env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / f"{command}.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    if done.returncode:
        return {"failed": f"exit {done.returncode}", "log_tail": (done.stdout + done.stderr)[-3000:],
                "seconds": time.time() - tick}
    return read(result) | {"wall_seconds": time.time() - tick}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "output", "siglip", "qwen"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("base-sha", "overlay-sha"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--cscva-microbatch", type=int, default=4)
    parser.add_argument("--manifest-name", default=worker.MANIFEST,
                        help="Overlay manifest name (exp042_manifest.json to use the restored EXP-042 overlay, which "
                             "carries the same P2 protocol, before the EXP-043 overlay exists)")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ctx = worker.Context(base=args.base, overlay=args.overlay, root=out / "ctx", output=out, base_sha=args.base_sha,
                         overlay_sha=args.overlay_sha, clock=Clock(time.time(), 10, 0))
    ctx.manifest_name = args.manifest_name
    if args.manifest_name != worker.MANIFEST:  # The EXP-042 overlay pins its own (identical P2) references.
        own = read(args.overlay / args.manifest_name)["references"]
        extra = {k for k in ctx.config["references"] if k.startswith("exp042_overlay")}
        if {k: v for k, v in ctx.config["references"].items() if k not in extra} != own:
            raise ValueError("The EXP-042 overlay's references differ from EXP-043's inherited ones")
        ctx.config = ctx.config | {"references": own}
        ctx.refs = own
    gold = worker.gold(ctx)
    train, held = worker.plan.fold_split(gold, 1)
    raw = out / "captions" / "raw.npz"
    raw.parent.mkdir(parents=True, exist_ok=True)
    pairs = synthetic_raw(ctx, raw)
    deadline = time.time() + 3 * 3600
    common = {"base": str(args.base.resolve()), "images": str(worker.images_file(ctx).resolve()),
              "gold": str(worker.gold_file(ctx).resolve()), "raw": str(raw.resolve()), "fold": 1, "steps": 1,
              "passes": 1, "deadline": deadline}
    results = {}
    results["CSCVA"] = child("smoke_cscva", common | {"snapshot": str(args.siglip.resolve()),
                                                      "folder": str((out / "cscva").resolve()),
                                                      "seed": worker.oof(ctx)["cscva_seeds"][0],
                                                      "microbatch": args.cscva_microbatch}, out, 0, sys.executable)
    results["C6"] = child("smoke_c6", common | {"siglip": str(args.siglip.resolve()), "qwen": str(args.qwen.resolve()),
                                                "folder": str((out / "c6").resolve()), "stage": "C"},
                          out, 0, sys.executable)
    import torch

    receipt = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "overlay_manifest": args.manifest_name, "overlay_manifest_sha256": args.overlay_sha,
               "p2_gold_sha256": __import__("st3.exp036_io", fromlist=["sha"]).sha(worker.gold_file(ctx)),
               "fold": 1, "fold_training_paintings": len(train), "fold_held_out_paintings": len(held),
               "training_panel_pairs": pairs, "raw_caption_sums": "seeded random (local); the EXP-036 teacher runs on Kaggle",
               "steps": 1, "passes": 1, "cscva_microbatch": args.cscva_microbatch,
               "results": {k: {f: v.get(f) for f in ("failed", "log_tail", "microbatch", "seconds_per_step",
                                                     "paintings_per_second", "losses_first", "finite",
                                                     "training_paintings", "peak_allocated_bytes",
                                                     "peak_reserved_bytes", "leakage", "fold_targets", "gpu",
                                                     "fits_one_gpu", "failure", "wall_seconds", "load_seconds")}
                           for k, v in results.items()}}
    write(out / "local_fold_step.json", receipt)
    print(json.dumps(receipt, indent=1)[:6000])


if __name__ == "__main__":
    main()
