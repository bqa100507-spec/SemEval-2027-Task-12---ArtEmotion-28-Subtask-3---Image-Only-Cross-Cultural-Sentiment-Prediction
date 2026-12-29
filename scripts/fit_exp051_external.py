#!/usr/bin/env python3
"""EXP-051 research fit of the external emotion model (CPU). Its output is marked NOT_FOR_SUBMISSION.

Reads the V2 chunks, the exclusion table and the votes of the kept paintings, checks the exclusion again, fits, and
writes phi of the competition paintings.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import exp051_embed as embed  # noqa: E402
from st3 import exp051_external as external  # noqa: E402
from st3 import exp051_model as model  # noqa: E402


def load_chunks(folder, ids, cfg, identity=None):
    """(ids, FP32 rows) of all chunks of one selection; every seal is checked."""
    parts, order, receipts = [], [], []
    for part in embed.chunks(ids, cfg["external"]["chunk_images"]):
        seal = json.loads((folder / f"{embed.chunk_name(part)}.json").read_text())
        if not embed.finished(folder, part, seal["identity"]) or (receipts and seal["identity"] != receipts[0]):
            raise ValueError(f"Bad chunk {embed.chunk_name(part)}")
        receipts.append(seal["identity"])
        parts.append(np.load(folder / f"{embed.chunk_name(part)}.npy").astype(np.float32))
        order += part
    return order, np.concatenate(parts), receipts[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("chunks", "table", "votes", "clip", "competition-clip", "competition-v2", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--ids", type=Path, nargs="+", required=True, help="The embedded selections")
    a = p.parse_args()
    cfg = json.loads((ROOT / "configs/exp051.json").read_text(encoding="utf-8"))
    loaded = [load_chunks(a.chunks, [int(i) for i in f.read_text().split()], cfg) for f in a.ids]
    order, values, identity = sum((l[0] for l in loaded), []), np.concatenate([l[1] for l in loaded]), loaded[0][2]
    if any(l[2] != identity for l in loaded):
        raise ValueError("The selections were embedded differently")
    table = pd.read_csv(a.table, keep_default_na=False).set_index("id")
    if table.loc[order].reason.ne("").any():
        raise ValueError("An excluded painting was embedded")
    names = table.loc[order].painting.tolist()
    with np.load(a.clip) as z:
        clip = z["values"][pd.Index(z["ids"]).get_indexer(order)]
    with np.load(a.competition_clip) as z:
        blocked, blocked_clip = z["names"].tolist(), z["values"]
    clean = external.require_clean(names, clip, blocked, blocked_clip, cfg["external"]["near_duplicate_clip_cosine"])
    votes = pd.read_csv(a.votes, keep_default_na=False)
    fitted, receipt = model.fit_external(pd.DataFrame(values, index=names), votes[votes.painting.isin(set(names))],
                                         cfg["external_model"], cfg["external"]["languages"])
    with np.load(a.competition_v2) as z:
        paintings, phi = z["names"].tolist(), fitted.phi(z["values"])
    a.output.mkdir(parents=True)
    np.savez(a.output / "phi.npz", names=np.array(paintings), values=phi)
    np.savez(a.output / "model_NOT_FOR_SUBMISSION.npz", weights=fitted.weights, intercepts=fitted.intercepts,
             mean=fitted.mean, sd=fitted.sd)
    embed.write(a.output / "receipt.json", {
        "label": external.RESEARCH, "fitted_after_evaluation_filter": False, "exclusion_checked_again": clean,
        "v2": identity, "fit": receipt, "files": {f.name: embed.sha(f) for f in sorted(a.output.glob("*.npz"))}})
    print((a.output / "receipt.json").read_text())


if __name__ == "__main__":
    main()
