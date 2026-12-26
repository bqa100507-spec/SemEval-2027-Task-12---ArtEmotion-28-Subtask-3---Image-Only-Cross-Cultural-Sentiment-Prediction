"""Stand-ins for the EXP-048 GPU children (local dry run and tests only): right files, meaningless numbers."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from st3 import exp048_gpu as gpu  # noqa: E402
from st3.data import KEYS, read_dev_input  # noqa: E402
from st3.exp036_io import write  # noqa: E402


class FakeEmbedder:
    """Unit vectors that depend on the image and the instruction only."""

    def __init__(self, spec, *_):
        self.spec = spec

    def __call__(self, images, instructions):
        rows = []
        for image, text in zip(images, instructions, strict=True):
            seed = [int(np.asarray(image, dtype=np.int64).sum()) % 2**31, sum(map(ord, text))]
            rows.append(np.random.default_rng(seed).normal(size=self.spec["width"]))
        rows = np.asarray(rows, dtype=np.float32)
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def language(body):
    """The real loop, naming, sealing and resume of ``exp048_gpu.language`` around a fake encoder."""
    from unittest import mock

    import torch

    from st3 import exp038_gpu

    limit = int(os.environ.get("EXP048_FAKE_IMAGES", "8"))
    body = body | {"items": body["items"][:limit], "replay_images": 4}
    replay = {"images": 4, "bitwise": True, "max_abs_difference": 0.}
    with mock.patch.object(torch.cuda, "device_count", return_value=2), \
            mock.patch.object(exp038_gpu, "QwenEmbedder", FakeEmbedder), \
            mock.patch.object(gpu, "v2_replay", return_value=replay):
        return gpu.language(body)


def c6_smoke(body):
    return {"fits_one_gpu": True, "finite": True, "max_loss_difference": 0., "max_weight_difference": 0.,
            "bitwise": True, "seconds_per_step": 3., "seed": body["seed"]}


def c6_job(body):
    if body["job"] == os.environ.get("EXP048_FAKE_FAIL"):
        raise RuntimeError("requested failure")
    folder = Path(body["folder"])
    folder.mkdir(parents=True)
    gold = pd.read_csv(body["gold"], dtype={"painting": str, "language": str})
    keys = gold.loc[gold.fold.eq(body["fold"]), KEYS] if body["fold"] else read_dev_input(Path(body["base"]))[KEYS]
    values = np.random.default_rng([body["seed"], body["fold"]]).uniform(.1, .9, len(keys)).round(6)
    keys.assign(p_positive=values).to_csv(folder / "heldout.csv", index=False, lineterminator="\n",
                                          float_format="%.6f")
    if not body["fold"]:
        (folder / "bundle").mkdir()
        write(folder / "bundle/bundle.json", {"model": {"seed": body["seed"]}})
    write(folder / "train.json", {"seed": body["seed"], "job": body["job"], "history": []})
    return {"seconds": 0, "job": body["job"]}


if __name__ == "__main__":
    name, request = sys.argv[1:]
    content = json.loads(Path(request).read_text(encoding="utf-8"))
    result = {"language": language, "c6_smoke": c6_smoke, "c6_job": c6_job}[name](content)
    Path(content["out"]).write_text(json.dumps(result), encoding="utf-8")
