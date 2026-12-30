"""Rehearsal of notebooks/ST2_January_002.ipynb on a renamed, shuffled fake test made from Development. CPU, no upload.

The embedded models saw train + val, so nothing here is a score. Every case runs the notebook cells in a new process."""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from st2 import blend, core  # noqa: E402

PRIMARY, ABC, S3 = (blend.NAMES[k] for k in ("NE", "ABC", "S3"))


def run_notebook(folder, test, st3, rehearsal, notebook):
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    source[0] = f"TEST_CSV = {str(test)!r}\nST3_CSV = {str(st3 or '')!r}\nOUTPUT = {str(folder)!r}\nREHEARSAL = {rehearsal}"
    folder.mkdir(parents=True)
    (folder / "cells.py").write_text("\n\n".join(source), encoding="utf-8")
    tick = time.time()
    done = subprocess.run([sys.executable, str(folder / "cells.py")], capture_output=True, text=True, encoding="utf-8")
    receipt = folder / "st2_january_receipt.json"
    return {"code": done.returncode, "error": done.stderr[-1500:], "last": done.stdout.strip().splitlines()[-1:],
            "receipt": json.loads(receipt.read_text(encoding="utf-8")) if done.returncode == 0 else None,
            "seconds": time.time() - tick, "zips": sorted(p.name for p in folder.glob("*.zip"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT.parents[1])
    parser.add_argument("--output", type=Path, required=True, help="a new folder")
    parser.add_argument("--notebook", type=Path, default=ROOT / "notebooks/ST2_January_002.ipynb")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    out = args.output.resolve()
    test = core.read_test(args.runs / "st2_001/official/phase_inputs/dev/st2_test.csv")
    names = {p: f"fake-painting-{i:03d}" for i, p in enumerate(sorted(set(test.painting), key=lambda p: p[::-1]))}
    st3 = pd.read_csv(args.runs / "exp051/score/development.csv")
    grid = st3[["painting", "language"]].assign(p_primary=st3.NE, p_fallback=st3.ABC, p_NE=st3.NE, p_ABC=st3.ABC)
    grid = grid.assign(painting=grid.painting.map(lambda p: names.get(p, "fake-extra-" + p[:8])))
    fake = test.assign(painting=test.painting.map(names)).sample(frac=1, random_state=7)
    cell, shuffled = fake.iloc[0], grid.sample(frac=1, random_state=8)
    same = fake.iloc[[0]].assign(target_language=cell.source_language)
    old = shuffled.assign(p_primary=shuffled.p_ABC).drop(columns=["p_NE", "p_ABC"])
    files = {"test": fake, "sorted": fake.sort_values(core.KEYS), "grid": shuffled,
             "incomplete": shuffled[~((shuffled.painting == cell.painting) & (shuffled.language == cell.target_language))],
             "ne_failed": old, "no_p_ne": shuffled.drop(columns="p_NE"), "no_p_abc": shuffled.drop(columns="p_ABC"),
             "ne_equals_abc": shuffled.assign(p_NE=shuffled.p_ABC, p_primary=shuffled.p_ABC),
             "misleading_primary": shuffled.assign(p_primary=.5, p_fallback=.5),
             "unknown": pd.concat([fake, fake.iloc[[1]].assign(target_language="Klingon")]),
             "source_target": pd.concat([fake, same]), "columns": fake.rename(columns={"source_p_positive": "share"}),
             "grid_columns": shuffled.rename(columns={"p_NE": "NE", "p_ABC": "ABC", "p_primary": "x"})}
    for name, frame in files.items():
        frame.to_csv(out / f"{name}.csv", index=False)
    cases = {"full": ("test", "grid", True), "again": ("test", "grid", True), "sorted": ("sorted", "grid", True),
             "misleading_primary": ("test", "misleading_primary", True), "no_grid": ("test", None, True),
             "incomplete": ("test", "incomplete", True), "ne_failed": ("test", "ne_failed", True),
             "no_p_ne": ("test", "no_p_ne", True), "no_p_abc": ("test", "no_p_abc", True),
             "ne_equals_abc": ("test", "ne_equals_abc", True), "unknown": ("unknown", "grid", True),
             "source_target": ("source_target", "grid", True), "columns": ("columns", "grid", True),
             "grid_columns": ("test", "grid_columns", True), "real_run": ("test", "grid", False)}
    with ThreadPoolExecutor(args.workers) as pool:
        done = dict(zip(cases, pool.map(lambda c: run_notebook(
            out / c, out / f"{cases[c][0]}.csv", out / f"{cases[c][1]}.csv" if cases[c][1] else None, cases[c][2],
            args.notebook), cases)))

    def value(case, name):
        frame = pd.read_csv(out / case / f"rehearsal_{name}")
        return frame.set_index(core.KEYS).p_positive

    def names_of(case):
        r = done[case]["receipt"]
        return (r["would_submit"], sorted(r["submissions"])) if r else (None, [])

    def stops(case, text):
        return done[case]["code"] != 0 and text in done[case]["error"] and not done[case]["zips"]

    every = sorted(f"rehearsal_{n}" for n in (PRIMARY, ABC, S3))
    text = args.notebook.read_text(encoding="utf-8")
    model = "EVALUATION_DAY" if "**EVALUATION_DAY**" in text else blend.RESEARCH
    old_model = json.loads((ROOT / "configs/st2_january_model.json").read_text(encoding="utf-8"))
    abc_grid = shuffled[["painting", "language", "p_ABC"]].rename(columns={"p_ABC": "p"})
    want = core.predict(fake, old_model, abc_grid, "S4").set_index(core.KEYS).p_positive
    dependent = json.loads((ROOT / "configs/st2_002_choice.json").read_text(encoding="utf-8"))["selected"]
    checks = {
        "three_files_and_primary_named": names_of("full") == (f"rehearsal_{PRIMARY}", every),
        "every_triple_once": sorted(value("full", PRIMARY).index) == sorted(map(tuple, fake[core.KEYS].to_numpy())),
        "within_clip": bool(value("full", PRIMARY).between(core.LOW, core.HIGH).all()),
        "repeat_run_same_zip_bytes": done["full"]["receipt"]["submissions"] == done["again"]["receipt"]["submissions"],
        "row_order_irrelevant": all(value("sorted", n).reindex(value("full", n).index).equals(value("full", n)) for n in (PRIMARY, ABC, S3)),
        "p_primary_is_never_read": done["misleading_primary"]["receipt"]["submissions"] == done["full"]["receipt"]["submissions"],
        "abc_file_is_the_st2_001_model": value("full", ABC).equals(want),
        "primary_differs_from_abc": bool((value("full", PRIMARY) - value("full", ABC)).abs().max() > 0),
        "no_grid_names_s3": names_of("no_grid") == (f"rehearsal_{S3}", [f"rehearsal_{S3}"]),
        "ne_failed_names_abc": names_of("ne_failed") == (f"rehearsal_{ABC}", sorted([f"rehearsal_{ABC}", f"rehearsal_{S3}"]))
        and value("ne_failed", ABC).equals(value("full", ABC)) and bool(done["ne_failed"]["receipt"]["warnings"]),
        "missing_p_ne_names_abc": names_of("no_p_ne")[0] == f"rehearsal_{ABC}",
        "ne_equal_to_abc_names_abc": names_of("ne_equals_abc")[0] == f"rehearsal_{ABC}",
        "missing_p_abc": stops("no_p_abc", "p_ABC") if "D" in dependent else names_of("no_p_abc")[0] == f"rehearsal_{PRIMARY}",
        "incomplete_grid_stops": stops("incomplete", "misses 1 of"),
        "unknown_language_stops": stops("unknown", "unknown languages"),
        "target_that_is_a_source_stops": stops("source_target", "also a revealed source"),
        "changed_test_columns_stop": stops("columns", "missing columns"),
        "changed_grid_columns_stop": stops("grid_columns", "needs the columns"),
        "real_run_needs_a_clean_model": done["real_run"]["receipt"]["submit"] == (PRIMARY if model == "EVALUATION_DAY" else ABC),
        "rehearsal_never_names_a_file": done["full"]["last"] == ["SUBMIT: NOTHING, this is a rehearsal"]}
    report = {"state": "PASS" if all(checks.values()) else "FAIL", "model_label": model, "checks": checks,
              "seconds": {k: round(v["seconds"], 1) for k, v in done.items()}, "receipt": done["full"]["receipt"],
              "notebook_sha256": core.sha256(args.notebook), "pairs_changed": int((np.abs(value("full", PRIMARY) - value("full", ABC)) > 0).sum())}
    (out / "dry_run.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    if report["state"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
