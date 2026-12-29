#!/usr/bin/env python3
"""EXP-051: remove the competition paintings from the external data, by name and by picture, and draw the pilot sample.

Writes the exclusion table, the counts, ten borderline pairs, the names that may have their votes exported and the pilot
ids. No label is read.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from st3 import exp051_external as external  # noqa: E402


def pilot(ids, cfg):
    """The frozen sample; the rest of the shuffled order is the order of the full run."""
    order = np.random.default_rng(cfg["pilot_seed"]).permutation(np.sort(np.asarray(ids)))
    return sorted(order[:cfg["pilot_paintings"]].tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fields", "clip", "sealed", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    cfg = json.loads((ROOT / "configs/exp051.json").read_text(encoding="utf-8"))["external"]
    limit = cfg["near_duplicate_clip_cosine"]
    fields = pd.read_csv(a.fields, keep_default_na=False)
    with np.load(a.clip / "external_clip.npz") as z:
        values = z["values"][pd.Index(z["ids"]).get_indexer(fields.id)]
    if len(values) != len(fields):
        raise ValueError("A picture has no feature")
    names, blocked = [], []
    for path in (a.sealed, a.clip / "extra_clip.npz"):
        with np.load(path) as z:
            names += z["names"].tolist()
            blocked.append(z["values"])
    blocked = np.concatenate(blocked)
    if len(set(names)) != 1658:
        raise ValueError(f"{len(set(names))} competition paintings instead of 1,658")
    table = external.exclude(fields.painting, values, names, blocked, limit)
    table.insert(0, "id", fields.id)
    keep = table.reason.eq("").to_numpy()
    clean = external.require_clean(table.painting[keep], values[keep], names, blocked, limit)
    a.output.mkdir(parents=True)
    np.savez(a.output / "blocked_clip.npz", names=np.array(names), values=blocked)
    table.to_csv(a.output / "table.csv", index=False)
    (a.output / "kept.txt").write_text("\n".join(table.painting[keep]), encoding="utf-8", newline="\n")
    (a.output / "pilot_ids.txt").write_text(" ".join(map(str, pilot(table.id[keep], cfg))))
    (a.output / "kept_ids.txt").write_text(" ".join(map(str, sorted(table.id[keep]))))
    not_by_name = table[table.reason.ne("name")]
    near = not_by_name.iloc[(not_by_name.cosine - limit).abs().argsort()[:10]].sort_values("cosine", ascending=False)
    near.to_csv(a.output / "borderline.csv", index=False)
    bands = {str(t): int((not_by_name.cosine >= t).sum()) for t in (.9, .93, .95, .96, .97, .98, .99)}
    receipt = external.counts(table) | {"checked_again": clean, "without_name_match_at_or_above": bands,
                                        "name_match_below_the_limit": int((table.reason.eq("name") & (table.cosine < limit)).sum())}
    (a.output / "counts.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt, indent=1))
    print(near.to_string())


if __name__ == "__main__":
    main()
