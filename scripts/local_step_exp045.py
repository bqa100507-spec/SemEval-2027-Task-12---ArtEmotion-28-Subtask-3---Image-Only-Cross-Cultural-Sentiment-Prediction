#!/usr/bin/env python3
"""EXP-045 local receipt on one GPU, from the real base and the restored overlay.

``--part captions``: the unchanged EXP-036 target builder on the train+val population (the whole job; needs the full
pinned SigLIP2 snapshot, text files included);
``--part targets``: stand-in targets when the local snapshot has no tokenizer: the sealed EXP-043 caption sums for the
training rows through the unchanged centring code, the validation rows masked. Only the captions part or the Kaggle
smoke shows the builder on validation captions;
``--part step``: one real C6-4B stage-C step on the train+val population through the trainer's own setup, then a
short inference timing (needs the targets of one of the parts above);
``--part infer``: the January ``c6_infer`` child with the archived EXP-037 bundle on a few Development images, against
the archived C6 predictions (another GPU type: a difference is expected and only reported);
``--part features``: the three Track 1 feature workers on Development images against the archived features.

Reduced settings against Kaggle: one step, one pass; the microbatch falls back through the recipe's list [4, 2, 1].
``EXP045_LOCAL_PATH`` is prepended to the children's PYTHONPATH (a local overlay with the Kaggle package pins).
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
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_exp045 as worker  # noqa: E402
from st3 import exp045 as plan  # noqa: E402
from st3.exp036_io import read, write  # noqa: E402
from st3.exp038_io import Clock  # noqa: E402


class LocalBackend(worker.Backend):
    """The real Backend with local snapshots, the local package path and one GPU."""

    def __init__(self, ctx, snapshots):
        super().__init__(ctx)
        self.local = snapshots

    def fetch(self, name):
        return self.local[name].resolve()

    def main_environment(self, gpu):
        python, env = super().main_environment(gpu)
        extra = os.environ.get("EXP045_LOCAL_PATH")
        return python, env | ({"PYTHONPATH": extra} if extra else {})


def captions(ctx, backend, out):
    folder = out / "captions"
    shutil.rmtree(folder, ignore_errors=True)
    body = worker.common(ctx, backend) | {"folder": str(folder.resolve()), "job": plan.CAPTIONS,
                                          "deadline": time.time() + 3600}
    return backend.job("captions", body, 0, time.time() + 3600, "captions")


def targets(ctx, backend, out):
    from st3 import exp043_gpu, exp045_gpu
    from st3.exp036 import centered_targets

    body = worker.common(ctx, backend)
    pop = exp045_gpu.trainval_population(body)
    train = pop.pairs.origin.eq("train").to_numpy()
    raw, count = exp043_gpu.load_raw(body["raw"], pop.pairs.loc[train, worker.KEYS].reset_index(drop=True))
    total, counts = np.zeros((len(pop.pairs), raw.shape[1]), np.float32), np.zeros(len(pop.pairs), count.dtype)
    total[train], counts[train] = raw, count
    values, mask, summary = centered_targets(total, counts, pd.factorize(pop.pairs.painting)[0],
                                             pd.factorize(pop.pairs.language)[0],
                                             read(ROOT / "configs/exp036.json")["caption_epsilon"])
    folder = out / "captions"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "targets.npz", values=values, mask=mask, painting=pop.pairs.painting.to_numpy(dtype=str),
             language=pop.pairs.language.to_numpy(dtype=str))
    return summary | {"stand_in": True, "val_pairs_masked": int((~mask[~train]).sum()), "population": pop.summary}


def step(ctx, backend, out, images):
    body = worker.common(ctx, backend) | {
        "targets": str((out / "captions/targets.npz").resolve()), "folder": str((out / "step").resolve()),
        "steps": 1, "passes": 1, "stage": "C", "inference_images": images, "deadline": time.time() + 3600}
    return backend.job("smoke", body, 0, time.time() + 3600, "step")


def chosen_pairs(ctx, count):
    dev = worker.dev_pairs(ctx)
    return dev.loc[dev.painting.isin(sorted(dev.painting.unique())[:count])].reset_index(drop=True)


def infer(ctx, backend, out, images):
    part = chosen_pairs(ctx, images)
    root = out / "infer_input"
    for folder in (root, out / "infer"):
        shutil.rmtree(folder, ignore_errors=True)
    for name in part.image.unique():
        target = root / "images" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(worker.image_path(ctx, name), target)
    part.to_csv(root / "st3_test.csv", index=False, lineterminator="\n")
    receipt = backend.job("c6_infer", {
        "bundle": str(worker.archived_c6_bundle(ctx).resolve()), "input": str((root / "st3_test.csv").resolve()),
        "images": str(root.resolve()), "folder": str((out / "infer").resolve()),
        "siglip": str(backend.fetch("SIGLIP2")), "qwen": str(backend.fetch("QWEN4B"))}, 0, time.time() + 3600, "infer")
    mine = pd.read_csv(out / "infer/standalone/predictions.csv")
    both = mine.merge(worker.archived_c6(ctx), on=worker.KEYS, suffixes=("", "_archived"), validate="one_to_one")
    difference = (both.p_positive - both.p_positive_archived).abs()
    return receipt | {"pairs": len(both), "max_abs_difference_vs_archived_t4": float(difference.max())}


def features(ctx, out, images, interpreters):
    ctx.interpreters |= {name: {"python": str(Path(p).resolve())} for name, p in interpreters.items()}
    part = chosen_pairs(ctx, images).drop_duplicates("painting")
    lookup = worker.r38.population(ctx)["paintings"].set_index("painting").image_sha256
    items = [(lookup[r.painting], str(worker.image_path(ctx, r.image))) for r in part.itertuples()]
    folder = out / "features"
    shutil.rmtree(folder, ignore_errors=True)
    stages = worker.deploy.Stages(worker.Backend(ctx), ctx.config, folder, ctx.cache_dir)
    values, seconds, _ = stages.base(items)
    archived = worker.r38.population(ctx)["features"]
    return {name: {"images": len(items), "seconds": seconds[name], "max_abs_difference": float(np.abs(
        x - archived[name].loc[part.painting].to_numpy()).max())} for name, x in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "output", "siglip", "qwen", "cache-dir", "siglip2-python"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("base-sha", "overlay-sha"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--part", choices=("captions", "targets", "step", "infer", "features"), required=True)
    parser.add_argument("--images", type=int, default=4)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    ctx = worker.Context(base=args.base, overlay=args.overlay, root=out / f"ctx_{args.part}", output=out,
                         base_sha=args.base_sha, overlay_sha=args.overlay_sha, clock=Clock(time.time(), 10, 0),
                         cache_dir=args.cache_dir)
    backend = LocalBackend(ctx, {"SIGLIP2": args.siglip, "QWEN4B": args.qwen})
    tick = time.time()
    result = {"captions": lambda: captions(ctx, backend, out),
              "targets": lambda: targets(ctx, backend, out), "step": lambda: step(ctx, backend, out, args.images),
              "infer": lambda: infer(ctx, backend, out, args.images),
              "features": lambda: features(ctx, out, args.images, {"clip": Path(sys.executable),
                                                                  "siglip2_base": args.siglip2_python})}[args.part]()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    receipt = {"part": args.part, "gpu": gpu, "overlay_manifest_sha256": args.overlay_sha, "seconds": time.time() - tick,
               "result": result}
    write(out / f"local_{args.part}.json", receipt)
    print(json.dumps(receipt, indent=1)[:5000])


if __name__ == "__main__":
    main()
