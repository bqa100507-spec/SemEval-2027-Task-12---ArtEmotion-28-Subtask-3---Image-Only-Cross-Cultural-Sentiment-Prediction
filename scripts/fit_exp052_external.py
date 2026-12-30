#!/usr/bin/env python3
"""EXP-052 research fit of psi-mlp and psi-text on the kept external paintings (CPU). Marked NOT_FOR_SUBMISSION.

Checks the exclusion again, fits both models and writes psi of the competition paintings from their V2 features. No
competition annotation is an input.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "4")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import exp051_embed as embed  # noqa: E402
from fit_exp051_external import load_chunks  # noqa: E402
from st3 import exp051_external as external  # noqa: E402
from st3 import exp051_model as linear  # noqa: E402
from st3 import exp052_model as model  # noqa: E402


def load_external(args, cfg51):
    """(V2 rows, names, vote counts, exclusion check) of the kept external paintings, in painting order."""
    loaded = [load_chunks(args.chunks, [int(i) for i in f.read_text().split()], cfg51) for f in args.ids]
    order, x = sum((part[0] for part in loaded), []), np.concatenate([part[1] for part in loaded])
    table = pd.read_csv(args.table, keep_default_na=False).set_index("id").loc[order]
    if table.reason.ne("").any() or any(part[2] != loaded[0][2] for part in loaded):
        raise ValueError("An excluded painting was embedded, or the selections were embedded differently")
    identity = loaded[0][2]
    del loaded  # the sorted copy below needs the memory
    with np.load(args.clip) as z:
        clip = z["values"][pd.Index(z["ids"]).get_indexer(order)]
    with np.load(args.competition_clip) as z:
        clean = external.require_clean(table.painting.tolist(), clip, z["names"].tolist(), z["values"],
                                       cfg51["external"]["near_duplicate_clip_cosine"])
    names = pd.Index(table.painting)
    place = names.argsort()
    votes = pd.read_csv(args.votes, keep_default_na=False)
    counts = linear.count_table(votes[votes.painting.isin(set(names))], names[place], tuple(cfg51["external"]["languages"]))
    return x[place], names[place], counts, clean, identity


def probe(z, counts, held, optimizer):
    """Held-out loss per language of a linear emotion head on ``z`` (standardized, light penalty)."""
    z = (z - z[~held].mean(0)) / z[~held].std(0)
    out = []
    for i in range(counts.shape[1]):
        theta, _ = linear.fit_language(z[~held], counts[~held, i], 1e-4, optimizer)
        out.append(linear.loss_of(z[held] @ theta[:, :-1].T + theta[:, -1], counts[held, i]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chunks", "table", "votes", "clip", "competition-clip", "competition-v2", "captions", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--ids", type=Path, nargs="+", required=True)
    a, tick = p.parse_args(), time.time()
    import torch

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cfg51 = json.loads((ROOT / "configs/exp051.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "configs/exp052.json").read_text(encoding="utf-8"))
    x, names, counts, clean, identity = load_external(a, cfg51)
    say = lambda text: print(f"[{time.time() - tick:5.0f} s] {text}", flush=True)  # noqa: E731
    say(f"external data {x.shape}")
    seal = json.loads((a.captions / "embed.json").read_text())
    if any(embed.sha(a.captions / n) != d for n, d in seal["files"].items()):
        raise ValueError("The caption embeddings differ from their seal")
    rule, held = cfg["external_model"], model.held_out(len(x), cfg["external_model"])
    mlp, mlp_receipt = model.fit_mlp(x, counts, rule)
    say(f"psi-mlp {mlp_receipt['held_out_loss_of_the_mean']}")
    index = pd.read_parquet(a.captions / "index.parquet")
    means = model.caption_means(np.load(a.captions / "values.npy", mmap_mode="r"), index, names, cfg51["external"]["languages"])
    say("caption means")
    text, text_receipt = model.fit_text(x, means, rule)
    say(f"psi-text {text_receipt}")
    mine = {"mlp": mlp(x), "text": text(x)}
    quality = {k: probe(v, counts, held, cfg51["external_model"]["optimizer"]) for k, v in mine.items()}
    with np.load(a.competition_v2) as z:
        paintings, v2 = z["names"], z["values"]
    a.output.mkdir(parents=True)
    np.savez(a.output / "psi.npz", names=paintings, mlp=mlp(v2), text=text(v2))
    nets = {f"net{i}_{k}": getattr(net, k) for i, net in enumerate(mlp.nets) for k in ("w1", "b1", "w2", "b2")}
    np.savez(a.output / "model_NOT_FOR_SUBMISSION.npz", **nets, pca_mean=mlp.pca.mean, pca_axes=mlp.pca.axes,
             text_weights=text.weights, text_intercept=text.intercept)
    embed.write(a.output / "receipt.json", {
        "label": external.RESEARCH, "fitted_after_evaluation_filter": False, "exclusion_checked_again": clean, "v2": identity,
        "captions": seal, "paintings": len(x), "mlp": mlp_receipt, "text": text_receipt,
        "linear_emotion_head_on_psi_held_out_loss": quality, "seconds": time.time() - tick,
        "files": {f.name: embed.sha(f) for f in sorted(a.output.glob("*.npz"))}})
    say(f"done {quality}")


if __name__ == "__main__":
    main()
