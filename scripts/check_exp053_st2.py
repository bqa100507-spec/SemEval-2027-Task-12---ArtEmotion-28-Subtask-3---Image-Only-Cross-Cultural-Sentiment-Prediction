#!/usr/bin/env python3
"""EXP-053: ST2 must not notice ``p_FRT``. CPU, no upload.

1. ``ST2_January_002.ipynb`` runs on the Development list with the grid of the EXP-053 notebook and with the same grid
   without ``p_FRT``: the ZIPs must be equal byte for byte. 2. The guard of ``refit_st2_evaluation.py`` reads the output
   folder of an EXP-053 run (``--kaggle``) and must give the same receipt as before the FRT stage.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import refit_st2_evaluation as refit  # noqa: E402
from st2 import blend  # noqa: E402
from st2_002_dry_run import run_notebook  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=ROOT.parents[1])
    p.add_argument("--output", type=Path, required=True, help="a new folder")
    p.add_argument("--kaggle", type=Path, help="downloaded output of an EXP-053 run")
    p.add_argument("--rehearsal", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True)
    out = a.output.resolve()
    ne = pd.read_csv(a.runs / "exp051/score/development.csv")
    frt = pd.read_csv(a.runs / "exp052/score/development.csv")
    keys = ["painting", "language"]
    grid = ne[keys].assign(p_primary=ne.NE, p_fallback=ne.ABC, p_NE=ne.NE, p_ABC=ne.ABC)
    grid.to_csv(out / "without.csv", index=False)
    grid.merge(frt[[*keys, "FRT"]].rename(columns={"FRT": "p_FRT"}), on=keys, validate="one_to_one").to_csv(out / "with.csv", index=False)
    test, notebook = a.runs / "st2_001/official/phase_inputs/dev/st2_test.csv", ROOT / "notebooks/ST2_January_002.ipynb"
    with ThreadPoolExecutor(2) as pool:
        done = dict(zip(("with", "without"), pool.map(
            lambda c: run_notebook(out / c, test.resolve(), out / f"{c}.csv", True, notebook), ("with", "without"))))
    checks = {"notebook_runs": all(d["code"] == 0 and len(d["zips"]) == 3 for d in done.values()),
              "same_zip_bytes": done["with"]["receipt"]["submissions"] == done["without"]["receipt"]["submissions"],
              "primary_named": done["with"]["receipt"]["would_submit"] == f"rehearsal_{blend.NAMES['NE']}"}
    report = {"checks": checks, "zips": done["with"]["receipt"]["submissions"]}
    if a.kaggle:
        report["guard"] = refit.guard(a.kaggle, a.rehearsal)
        table = pd.read_csv(a.kaggle / "st3_fullgrid_predictions.csv", keep_default_na=False)
        got = blend.read_grid(a.kaggle / "st3_fullgrid_predictions.csv")
        checks["grid_of_the_run"] = "p_FRT" in table and table.p_primary.equals(table.p_NE) and not got["old_schema"] \
            and got["NE"].p.tolist() == table.p_NE.tolist() and got["ABC"].p.tolist() == table.p_ABC.tolist()
    report["state"] = "PASS" if all(checks.values()) else "FAIL"
    refit.write(out / "st2_check.json", report)
    print(json.dumps(report, indent=1))
    return 0 if report["state"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
