#!/usr/bin/env python3
"""EXP-053 rehearsal input and check. Never submit its output.

``pick``, ``fetch`` and ``build`` are those of ``make_exp051_rehearsal`` with 200 new external paintings. ``check``: the
downloaded Kaggle output against the limits of ``configs/exp053.json``.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402

import make_exp051_rehearsal as r51  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import INPUT_COLUMNS, KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

CONFIG = ROOT / "configs/exp053.json"
r51.settings = lambda: {"rehearsal": read(CONFIG)["rehearsal"]}
fetch, build = r51.fetch, r51.build


def pick(args):
    """``--not-from``: every earlier list of rehearsal paintings."""
    earlier = pd.concat([pd.read_csv(p, keep_default_na=False)[["painting"]] for p in args.not_from]).drop_duplicates()
    args.output.mkdir(parents=True)
    path = args.output / "earlier.csv"
    earlier.to_csv(path, index=False)
    args.not_from, folder = path, args.output
    args.output = folder / "pick"
    r51.pick(args)
    (args.output / "external.csv").replace(folder / "external.csv")
    args.output.rmdir()
    if set(pd.read_csv(folder / "external.csv", keep_default_na=False).painting) & set(earlier.painting):
        raise ValueError("A painting of an earlier rehearsal was picked again")
    print(f"{len(earlier)} earlier paintings excluded")


def check(args):
    """``--reference``: p_FRT, p_NE, p_ABC of the Development pairs; ``--receipts``: rerun, development and refit of
    ``check_exp053``."""
    cfg, folder = read(CONFIG), args.downloads
    rule = cfg["rehearsal"]["pass"]
    pairs = pd.read_csv(args.output / "pairs.csv", dtype=str)[INPUT_COLUMNS]
    names, truth = read(args.output / "rehearsal.json")["names"], pd.read_csv(args.output / "truth.csv", keep_default_na=False)
    status, receipt = read(folder / "exp053_status.json"), read(folder / "exp053_receipt.json")
    files = {"FRT": f"rehearsal_{cfg['primary']}", "NE": f"rehearsal_{cfg['fallbacks'][0]}", "ABC": cfg["fallbacks"][1]}
    rows = {k: submission.validate_archive(folder / f, pairs) for k, f in files.items()}
    reference = pd.read_csv(args.reference, dtype={k: str for k in KEYS})
    if not set(reference.painting) <= set(names.values()):  # check_exp053 writes the rehearsal names
        raise ValueError("The reference must use the painting names of the rehearsal")
    out = {}
    for name, mine in rows.items():
        count, gap = r51.largest(mine, reference[KEYS].assign(p_positive=reference[f"p_{name}"]))
        out[f"{name} against the Linux reference"] = {
            "pairs": count, "max_abs_difference": gap, "passed": count == len(reference) == 849 and gap <= rule["reference_max_abs_difference"]}
    rerun, development, refit = (read(args.receipts / f"{n}.json") for n in ("rerun", "development", "refit"))
    out["FRT again on Linux"] = rerun["checks"] | {"passed": rerun["checks"]["pairs"] == len(pairs)
                                                   and rerun["checks"]["max_abs_difference"] <= rule["replay_max_abs_difference"]}
    out["Development Contrast"] = {"value": development["checks"]["contrast"], "difference": development["checks"]["difference"],
                                   "passed": development["checks"]["pairs"] == 849
                                   and abs(development["checks"]["difference"]) <= rule["development_contrast_tolerance"]}
    found = pd.read_csv(folder / "evaluation_paintings_checked.csv", keep_default_na=False)
    removed = set(pd.read_csv(folder / "removed_external_paintings.csv", keep_default_na=False).painting)
    hit = truth.merge(found, on="painting", validate="one_to_one")
    missed = hit[~hit.by_name & ~hit.by_image].external.tolist()
    out["filter"] = {"kinds": {k: {"by_name": int(g.by_name.sum()), "by_image": int(g.by_image.sum()), "of": len(g)}
                               for k, g in hit.groupby("kind")}, "missed": missed,
                     "not_removed": sorted(set(truth.external) - removed), "removed_in_total": len(removed),
                     "lowest_cosine_of_a_copy": float(hit.cosine.min()),
                     "passed": not missed and set(truth.external) <= removed and len(truth) == 200}
    grid = pd.read_csv(folder / cfg["fullgrid"], dtype={k: str for k in KEYS}, keep_default_na=False)
    columns = ["p_FRT", "p_NE", "p_ABC"]
    out["grid"] = {"rows": len(grid), "columns": list(grid), "passed": status["fullgrid"]["state"] == "COMPLETE"
                   and len(grid) == 25 * pairs.painting.nunique() and set(columns) <= set(grid)
                   and not grid.isna().any().any() and grid.p_primary.equals(grid.p_NE)}
    out["time"] = {"hours": args.hours, "frt_seconds": receipt["seconds"], "passed": args.hours <= rule["maximum_hours"]}
    out["labels"] = {"passed": status["state"] == "COMPLETE" and status["rehearsal"] is True and receipt["rehearsal"] is True
                     and status["submit"].startswith("NOTHING") and status["first_valid_file"] == files["FRT"]
                     and all(sha(folder / a["file"]) == a["sha256"] for a in receipt["archives"].values())}
    verdict = "REHEARSAL_PASS" if all(v["passed"] for v in out.values()) else "REHEARSAL_FAIL"
    out |= {"verdict": verdict, "report_only": {"psi refitted on Linux": refit["checks"], "gates": receipt["gates"]}}
    write(args.output / "rehearsal_check.json", out)
    print(json.dumps(out, indent=1))
    return 0 if verdict == "REHEARSAL_PASS" else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("pick", "fetch", "build", "check"))
    p.add_argument("--output", type=Path, required=True, help="The rehearsal folder")
    for option in ("table", "fields", "base", "downloads", "reference", "receipts"):
        p.add_argument(f"--{option}", type=Path)
    p.add_argument("--not-from", type=Path, nargs="+")
    p.add_argument("--hours", type=float)
    a = p.parse_args()
    sys.exit(globals()[a.command](a))
