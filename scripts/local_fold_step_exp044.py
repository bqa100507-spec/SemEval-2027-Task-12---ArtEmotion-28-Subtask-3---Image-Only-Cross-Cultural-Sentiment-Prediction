#!/usr/bin/env python3
"""EXP-044 local receipt (prompt section 5): one real C6-8B training step through the fold trainer.

Runs ``scripts/exp044_child.py smoke_c6_8b`` on fold 1 of P2, on the local GPU, from the real EXP-037 base and the
restored EXP-044 overlay, with the sealed EXP-043 caption sums. The child builds its inputs with the EXP-043 fold
trainer's own setup (``c6_setup`` with the 8B backbone: the fold training list, the fold-only caption targets, the
sampler over training paintings, the held-out frame), checks the 8B shape against the snapshot's config.json, runs
the trainer's own step function and then times inference on a few held-out images.

Reduced settings, stated in the receipt: one step and one pass (Kaggle: 16 steps, two passes); the microbatch falls
back through the recipe's own list [4, 2, 1] if 4 does not fit the 8 GB laptop GPU (Kaggle T4: 16 GB); a few
inference images (Kaggle: 32). Nothing is trained beyond one step; nothing is exported.
``EXP044_LOCAL_PATH`` (optional) is prepended to the child's PYTHONPATH, for a local package overlay that matches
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

import run_exp044 as worker  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import Clock  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "output", "siglip", "qwen"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("base-sha", "overlay-sha"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--images", type=int, default=4)
    parser.add_argument("--receipt-only", action="store_true",
                        help="Rewrite local_fold_step.json from an existing child result; no GPU work")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ctx = worker.Context(base=args.base, overlay=args.overlay, root=out / "ctx", output=out, base_sha=args.base_sha,
                         overlay_sha=args.overlay_sha, clock=Clock(time.time(), 10, 0))
    reused = worker.reused_exp043(ctx)
    train, held = worker.plan43.fold_split(worker.gold(ctx), 1)
    spec = ctx.config["c6_8b"]
    body = worker.r43.common(ctx) | {
        "raw": str(worker.exp043_file(ctx, "exp043/captions/raw.npz").resolve()),
        "development": str(worker.development_file(ctx).resolve()), "siglip": str(args.siglip.resolve()),
        "qwen": str(args.qwen.resolve()), "qwen_8b_config": str(worker.qwen8b_config(ctx).resolve()),
        "qwen_width": spec["qwen_width"], "qwen_layers": spec["qwen_layers"], "folder": str((out / "c6_8b").resolve()),
        "fold": 1, "steps": args.steps, "passes": 1, "stage": "C", "inference_images": args.images,
        "deadline": time.time() + 3 * 3600}
    request, result = out / "smoke_c6_8b_request.json", out / "smoke_c6_8b_result.json"
    if not args.receipt_only:
        write(request, body | {"out": str(result.resolve())})
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {
        "CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"} | (
        {"PYTHONPATH": os.environ["EXP044_LOCAL_PATH"]} if os.environ.get("EXP044_LOCAL_PATH") else {})
    tick = time.time()
    if args.receipt_only:
        done = subprocess.CompletedProcess([], 0 if result.is_file() else 1, "", "no existing child result")
    else:
        done = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/exp044_child.py"), "smoke_c6_8b", "--request",
                               str(request)], env=env, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")
        (out / "smoke_c6_8b.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    measured = ({"failed": f"exit {done.returncode}", "log_tail": (done.stdout + done.stderr)[-4000:]}
                if done.returncode else read(result))
    import torch

    receipt = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available()
               else None, "overlay_manifest_sha256": args.overlay_sha, "p2_gold_sha256": sha(worker.r43.gold_file(ctx)),
               "fold": 1, "fold_training_paintings": len(train), "fold_held_out_paintings": len(held),
               "raw_caption_sums": "sealed EXP-043 captions (reused, seal verified)", "reused_exp043": reused,
               "reduced_settings": {"steps": args.steps, "passes": 1, "inference_images": args.images,
                                    "kaggle": {"steps": ctx.config["smoke"]["steps"], "passes": 2,
                                               "inference_images": ctx.config["smoke"]["inference_images"]},
                                    "microbatch": "the recipe's fallback list [4, 2, 1]; the receipt records the one "
                                                  "that fit"},
               "wall_seconds": None if args.receipt_only else time.time() - tick,
               "timing_note": "one step: seconds_per_step includes CUDA/bitsandbytes warm-up on the first step and is "
                              "not a throughput measurement; the Kaggle smoke measures 16 steps on a T4",
               "result": {f: measured.get(f) for f in ("failed", "log_tail", "fits_one_gpu", "failure", "microbatch",
                                                       "seconds_per_step", "paintings_per_second", "losses_first",
                                                       "finite", "training_paintings", "peak_allocated_bytes",
                                                       "peak_reserved_bytes", "headroom_bytes", "leakage",
                                                       "fold_targets", "gpu", "load_seconds", "hardware", "backbone",
                                                       "inference")}}
    write(out / "local_fold_step.json", receipt)
    print(json.dumps(receipt, indent=1)[:6000])


if __name__ == "__main__":
    main()
