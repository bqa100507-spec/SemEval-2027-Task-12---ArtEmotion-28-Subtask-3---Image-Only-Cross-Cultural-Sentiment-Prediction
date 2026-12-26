#!/usr/bin/env python3
"""Turn the downloaded ``exp048_H1.zip`` into the memory-mapped u(i, l) that ``run_exp048.py --language`` reads.

Every language file is checked against its receipt, its instruction and the config. Writes ``u.npy``
(paintings, 25, 4096) and ``receipt.json`` with report-only size statistics.
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

from st3 import exp048 as plan  # noqa: E402
from st3 import exp048_gpu as gpu  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp045 import digest  # noqa: E402

PREFIX = "exp048_H1/"


def language_files(archive, cfg):
    """{name: (images, width)} for the 25 languages and the neutral text, and the image keys."""
    out, texts = {}, gpu.instructions(cfg)
    with ZipFile(archive) as z:
        keys = json.loads(z.read(PREFIX + "keys.json"))
        identities = set()
        for name, text in texts.items():
            meta, content = json.loads(z.read(f"{PREFIX}{name}.json")), z.read(f"{PREFIX}{name}.npy")
            if meta["instruction"] != text or digest(content) != meta["sha256"]:
                raise ValueError(f"Damaged or foreign language features: {name}")
            identities.add(json.dumps(meta["identity"], sort_keys=True))
            out[name] = np.load(io.BytesIO(content), allow_pickle=False)
            if out[name].shape != (len(keys), cfg["width"]) or np.abs(np.linalg.norm(out[name], axis=1) - 1).max() > 1e-3:
                raise ValueError(f"{name}: wrong shape or norm")
        if len(identities) != 1 or len(keys) != len(set(keys)):
            raise ValueError("The language files come from different runs")
        run = json.loads(z.read(PREFIX + "run.json"))
    return out, keys, run


def build(archive, paintings, destination, cfg):
    """``paintings``: {painting: image SHA-256}. Images with the same content share their features."""
    files, keys, run = language_files(archive, cfg)
    row = {key: i for i, key in enumerate(keys)}
    order = [row[paintings[p]] for p in sorted(paintings)]
    z = np.stack([files[l][order] for l in cfg["languages"]], axis=1)
    destination.mkdir(parents=True)
    u = np.lib.format.open_memmap(destination / "u.npy", mode="w+", dtype=np.float32, shape=z.shape)
    for start in range(0, len(z), 128):
        u[start:start + 128] = plan.language_part(z[start:start + 128])
    u.flush()
    share = {l: float(np.linalg.norm(u[:, j], axis=1).mean()) for j, l in enumerate(cfg["languages"])}
    write(destination / "receipt.json", {
        "paintings": sorted(paintings), "languages": cfg["languages"], "archive_sha256": sha(archive),
        "u_sha256": sha(destination / "u.npy"), "mean_norm_of_u": share, "v2_replay": run["result"]["result"]["v2_replay"],
        "max_abs_language_sum": float(np.abs(np.asarray(u, dtype=np.float64).sum(axis=1)).max())})
    return destination


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "base", "overlay", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    import run_exp046 as r46

    pop = r46.r38.population(r46.context(args.base, args.overlay, args.output))
    frame = pop["paintings"].drop_duplicates("painting")
    tick = time.time()
    build(args.archive, dict(zip(frame.painting, frame.image_sha256)), args.output, read(ROOT / "configs/exp048.json")["H1"])
    receipt = read(args.output / "receipt.json")
    print(json.dumps({k: receipt[k] for k in ("u_sha256", "v2_replay", "max_abs_language_sum", "mean_norm_of_u")}, indent=1))
    print(f"{time.time() - tick:.0f}s")


if __name__ == "__main__":
    main()
