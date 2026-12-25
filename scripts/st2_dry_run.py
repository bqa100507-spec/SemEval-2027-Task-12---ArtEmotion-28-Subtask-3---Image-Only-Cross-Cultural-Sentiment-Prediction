"""Dry run of notebooks/ST2_January.ipynb on a fake test built from Development, plus replay checks. CPU, no upload.

The January model was fitted on train + val, so nothing here is a score."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from st2 import core  # noqa: E402


def run_notebook(folder, test, st3):
    """Execute the code cells in a fresh interpreter, as Run All does."""
    cells = json.loads((ROOT / "notebooks/ST2_January.ipynb").read_text(encoding="utf-8"))["cells"]
    source = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    source[0] = f"TEST_CSV = {str(test)!r}\nST3_CSV = {str(st3 or '')!r}\nOUTPUT = {str(folder)!r}"
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / "cells.py"
    script.write_text("\n\n".join(source), encoding="utf-8")
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, encoding="utf-8")
    receipt = folder / "st2_january_receipt.json"
    return done, json.loads(receipt.read_text(encoding="utf-8")) if done.returncode == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT.parents[1])
    parser.add_argument("--output", type=Path, required=True, help="a new folder")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    out, report = args.output.resolve(), {}
    test = core.read_test(args.runs / "st2_001/official/phase_inputs/dev/st2_test.csv")
    names = {p: f"fake-painting-{i:03d}" for i, p in enumerate(sorted(set(test.painting)))}
    st3 = pd.read_csv(args.runs / "exp046/run2/development/predictions.csv")
    grid = st3.rename(columns={"ABC": "p_primary", "R1": "p_fallback"})[["painting", "language", "p_primary",
                                                                      "p_fallback"]]
    fake = test.assign(painting=test.painting.map(names)).sample(frac=1, random_state=7)
    fake_grid = grid.assign(painting=grid.painting.map(lambda p: names.get(p, "fake-extra-" + p[:8]))).sample(
        frac=1, random_state=8)
    fake.to_csv(out / "st2_test.csv", index=False)
    fake.sort_values(core.KEYS).to_csv(out / "sorted.csv", index=False)
    fake_grid.to_csv(out / "st3_fullgrid_predictions.csv", index=False)
    cell = fake.iloc[0]
    fake_grid[~((fake_grid.painting == cell.painting) & (fake_grid.language == cell.target_language))].to_csv(
        out / "incomplete.csv", index=False)
    runs = {"full": ("st2_test.csv", "st3_fullgrid_predictions.csv"), "again": ("st2_test.csv",
            "st3_fullgrid_predictions.csv"), "sorted": ("sorted.csv", "st3_fullgrid_predictions.csv"),
            "no_grid": ("st2_test.csv", None), "incomplete": ("st2_test.csv", "incomplete.csv")}
    done = {n: run_notebook(out / n, out / t, out / s if s else None) for n, (t, s) in runs.items()}
    for name in ("full", "again", "sorted", "no_grid"):
        if done[name][0].returncode:
            raise SystemExit(f"{name} failed:\n{done[name][0].stderr[-2000:]}")

    def values(name, file="st2_primary_submission.zip"):
        return pd.read_csv(out / name / file).set_index(core.KEYS).p_positive

    report["full"] = done["full"][1]
    report["checks"] = {
        "every_triple_once": sorted(values("full").index) == sorted(map(tuple, fake[core.KEYS].to_numpy())),
        "within_clip": bool(values("full").between(core.LOW, core.HIGH).all()),
        "repeat_run_same_zip_bytes": done["full"][1]["submissions"] == done["again"][1]["submissions"],
        "row_order_irrelevant": values("sorted").reindex(values("full").index).equals(values("full")),
        "no_grid_gives_valid_S3": done["no_grid"][1]["submit"] == "st2_fallback_submission.zip"
        and values("no_grid", "st2_fallback_submission.zip").equals(values("full", "st2_fallback_submission.zip")),
        "incomplete_grid_stops": done["incomplete"][0].returncode != 0
        and "misses 1 of" in done["incomplete"][0].stderr and not list((out / "incomplete").glob("*.zip"))}
    # Replay the selected Development ZIPs through the January code path with the train-only parameters.
    fits = json.loads((args.runs / "st2_001/run/development.json").read_text(encoding="utf-8"))
    p2 = fits["fits"]["p2"]
    model = {"selected": "S4", "S3": {"prior": fits["fits"]["train"]["prior"], "sigma": fits["fits"]["train"]["S3"][
        "sigma"]}, "S4": {"sigma": p2["S4"]["sigma"]}, "S5": {"table": p2["S5"]["table"]}}
    st3 = st3[["painting", "language", "ABC"]].rename(columns={"ABC": "p"})
    for system in ("S3", "S4", "S5"):
        frame = core.predict(test, model, st3, system)
        digest = core.write_zip(frame, test, out / f"replay_{system}.zip")
        report["checks"][f"replay_{system}_zip_identical"] = digest == fits["results"][system]["zip_sha256"]
    report["state"] = "PASS" if all(report["checks"].values()) else "FAIL"
    (out / "dry_run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["state"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
