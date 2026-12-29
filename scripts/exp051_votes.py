#!/usr/bin/env python3
"""EXP-051 (Modal, CPU): export the vote counts of the kept external paintings only.

``data/kept.txt`` holds the names that survived the exclusion. No vote of a removed painting leaves the volume.
"""

import json
import os
from pathlib import Path

import pandas as pd


def export(source, names, target):
    votes = pd.read_csv(source, keep_default_na=False)
    kept = votes[votes.painting.isin(names)]
    if kept.painting.nunique() < .95 * len(names):
        raise ValueError(f"Only {kept.painting.nunique()} of {len(names)} kept paintings have votes")
    kept.to_csv(target, index=False)
    return {"paintings": int(kept.painting.nunique()), "rows": len(kept), "removed_rows": len(votes) - len(kept)}


if __name__ == "__main__":
    listed = set((Path(__file__).resolve().parents[1] / "data/kept.txt").read_text(encoding="utf-8").split("\n"))
    print(json.dumps(export("/art/votes.csv.gz", listed, Path(os.environ["MGPUX_OUTPUT_DIR"]) / "votes.csv.gz")))
