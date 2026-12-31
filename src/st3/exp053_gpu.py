"""EXP-053 GPU body: V2 of seven looks for the test pictures and for a few sealed train and validation pictures.

Model, prompt, processor, FP16, batches of four and the looks are those of EXP-050. The parent compares the results.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from .exp050 import LOOK_NAMES, look_at


def embed_looks(encoder, paths, share, spec, log=print):
    """(looks, pictures, width) FP32 unit rows; every look runs in batches that start at a multiple of the batch size."""
    from .exp038_gpu import load_rgb

    out, tick = [], time.time()
    for look in LOOK_NAMES:
        rows = []
        for start in range(0, len(paths), spec["batch"]):
            part = paths[start:start + spec["batch"]]
            rows.append(encoder([look_at(load_rgb(p), look, share) for p in part], [spec["instruction"]] * len(part)))
        out.append(np.concatenate(rows).astype(np.float32))
        log(f"{look}: {len(paths)} pictures, {time.time() - tick:.0f}s")
    values = np.stack(out)
    if values.shape != (len(LOOK_NAMES), len(paths), spec["width"]) or not np.isfinite(values).all() \
            or not np.allclose(np.linalg.norm(values, axis=-1), 1, atol=1e-3):
        raise FloatingPointError("Invalid V2 embeddings")
    return values


def main():
    body = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    import torch

    from .exp038_gpu import QwenEmbedder, deterministic_cuda, fetch_snapshot

    if torch.cuda.device_count() != 2:
        raise RuntimeError("The 8B encoder needs exactly two visible GPUs")
    deterministic_cuda()
    torch.manual_seed(0)
    say = lambda text: print(f"[V2 looks] {text}", flush=True)  # noqa: E731
    directory, _ = fetch_snapshot(body["spec"])
    say("weights verified")
    encoder = QwenEmbedder(body["spec"], str(directory), torch.device("cuda:0"))
    # Sealed pictures first: a wrong encoder stops the stage before the long part.
    for name in ("gate", "test"):
        target = Path(body["folder"]) / f"{name}.npy"
        np.save(target.with_suffix(".tmp.npy"), embed_looks(encoder, body[name], body["crop_share"], body["spec"], say))
        target.with_suffix(".tmp.npy").replace(target)


if __name__ == "__main__":
    main()
