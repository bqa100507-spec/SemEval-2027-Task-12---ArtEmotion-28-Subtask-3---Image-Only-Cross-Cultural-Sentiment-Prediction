#!/usr/bin/env python3
"""EXP-051 Evaluation-day stage: row NE from the finished EXP-046 run of the same notebook.

The unchanged EXP-046 path has already written and validated the ABC ZIP. This program reads its features, C6 values and
test input, removes the evaluation paintings from the external data, fits everything of arm E again and writes the NE
ZIP and the ST2 grid. It never writes to the ABC files. A failure leaves them as they are.
"""

import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT / "src"), str(ROOT / "scripts")) if p not in sys.path]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from st3 import exp038 as science  # noqa: E402
from st3 import exp045 as plan45  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3 import exp051_external as external  # noqa: E402
from st3 import exp051_january as january  # noqa: E402
from st3 import exp051_model as model  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.e50_inference import read_input  # noqa: E402
from st3.exp036_io import check, read, sha, write  # noqa: E402
from st3.exp038_io import write_submission  # noqa: E402

META = "exp051_january_package.json"
EXTERNAL = {"v2": "exp051_v2.npy", "clip": "exp051_clip.npy", "paintings": "exp051_paintings.csv", "votes": "exp051_votes.csv"}
STATUS, FILTER, REMOVED, FOUND = ("exp051_status.json", "evaluation_filter.json", "removed_external_paintings.csv",
                                  "evaluation_paintings_checked.csv")
FITTED = "external_model_after_filter.npz"


def log(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def verify_package(package):
    meta = read(package / META)
    check(package, meta["files"])
    fitted = [n for n in meta["files"] if "NOT_FOR_SUBMISSION" in n or Path(n).name.startswith(("phi", "model"))]
    if fitted or meta.get("contains_fitted_external_model") is not False:
        raise RuntimeError(f"STOP: the package holds an external model fitted before the filter: {fitted}")
    if sha(ROOT / "configs/exp051.json") != meta["config_sha256"]:
        raise ValueError("The package's config differs from this runtime's")
    return meta


def load_external(folder, meta):
    """The four external files, exactly as packaged. They hold features and votes, no fitted model."""
    if set(meta["external_files"]) != set(EXTERNAL.values()):
        raise RuntimeError("STOP: unexpected external files")
    check(folder, meta["external_files"])
    names = pd.read_csv(folder / EXTERNAL["paintings"], dtype=str, keep_default_na=False).painting
    votes = pd.read_csv(folder / EXTERNAL["votes"], keep_default_na=False)
    v2, clip = np.load(folder / EXTERNAL["v2"], mmap_mode="r"), np.load(folder / EXTERNAL["clip"])
    if not names.is_unique or not len(names) == len(v2) == len(clip) or not set(votes.painting) <= set(names):
        raise ValueError("The external files do not match")
    return names.to_numpy(dtype=str), v2, clip, votes


def load_population(package, name):
    votes = pd.read_csv(package / f"{name}_votes.csv", keep_default_na=False, dtype={k: str for k in KEYS})
    counts = votes[list(plan46.EMOTIONS)].to_numpy()
    votes = votes.assign(k=counts[:, plan46.IS_POSITIVE].sum(1), n=counts.sum(1))
    return votes, pd.read_csv(package / f"{name}_inner_encoders.csv", keep_default_na=False, dtype={k: str for k in KEYS})


def test_features(inference, inputs):
    """Four feature frames indexed by requested painting, from the EXP-046 run."""
    hashes = read(inference / "inference_receipt.json")["image_sha256"]
    unique = inputs[["painting", "image"]].drop_duplicates().set_index("painting").image
    with np.load(inference / "features.npz", allow_pickle=False) as saved:
        row = {d: i for i, d in enumerate(saved["image_sha256"].tolist())}
        at = [row[hashes[name]] for name in unique]
        return {n: pd.DataFrame(saved[n][at], index=unique.index) for n in (*plan46.ENCODERS, plan46.ARM)}


def fit_after_filter(package, folder, meta, cfg, inputs, clip, output, seconds, rehearsal):
    """Filter -> receipt -> external model. Returns the fresh model and its receipt."""
    tick, limit = time.time(), cfg["january"]["evaluation_clip_cosine"]
    earlier = cfg["external"]["near_duplicate_clip_cosine"]  # the limit that cleaned the external data of train and validation
    names, v2, external_clip, votes = load_external(folder, meta)
    seconds["read_external"], tick = time.time() - tick, time.time()
    keep, removed, found, counts = january.evaluation_filter(names, external_clip, inputs, clip, limit)
    counts["found_by_image_at_the_earlier_limit"] = int((found.cosine >= earlier).sum())
    with np.load(package / "competition_clip.npz") as z:  # the train and validation paintings were removed earlier
        again = external.exclude(names[keep], external_clip[keep], z["names"].tolist(), z["values"], earlier)
    if again.reason.ne("").any():
        raise RuntimeError("STOP: a competition painting is in the external data")
    seconds["evaluation_filter"] = time.time() - tick
    removed.to_csv(output / REMOVED, index=False, lineterminator="\n")
    found.to_csv(output / FOUND, index=False, lineterminator="\n")
    write(output / FILTER, counts | {"rehearsal": rehearsal, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                     "competition_paintings_left": 0,
                                     "files": {n: sha(output / n) for n in (REMOVED, FOUND)}})
    log("EVALUATION FILTER: " + ", ".join(f"{k} {counts[k]}" for k in (
        "evaluation_paintings", "found_by_name", "found_by_image", "found_by_both", "not_in_the_external_data",
        "found_by_image_at_the_earlier_limit")))
    log(f"External paintings: {counts['removed_external']}; evaluation paintings left: 0")
    if not counts["found_by_name_or_image"]:
        log("WARNING: no evaluation painting was found in the external data. About 80% of the earlier competition "
            "paintings are in it. Check the names and pictures before you submit NE.")
    tick = time.time()
    features = pd.DataFrame(np.asarray(v2[np.flatnonzero(keep)], dtype=np.float32), index=names[keep])
    fitted, fit = model.fit_external(features, votes[votes.painting.isin(set(names[keep]))], cfg["external_model"],
                                     cfg["external"]["languages"])
    seconds["external_fit"] = time.time() - tick
    np.savez(output / FITTED, weights=fitted.weights, intercepts=fitted.intercepts, mean=fitted.mean, sd=fitted.sd)
    log(f"External model fitted on {len(features)} paintings in {seconds['external_fit']:.0f}s; penalties "
        + str({l: fit[l]["penalty"] for l in cfg["external"]["languages"]}))
    return fitted, external.refuse_research({"label": "EVALUATION_DAY", "fitted_after_evaluation_filter": True, "fit": fit,
                                             "filter_sha256": sha(output / FILTER),
                                             "model_sha256": sha(output / FITTED)}), counts


def run(args, status):
    package, output, cfg = args.package, args.output, read(ROOT / "configs/exp051.json")
    spec, seconds, started = cfg["january"], {}, time.time()

    def stage(name):
        status.update(stage=name)
        write(output / STATUS, status)
        log(name)

    stage("Verify")
    meta, abc = verify_package(package), args.abc_package
    if sha(abc / "january_package.json") != meta["abc_package_json_sha256"]:
        raise ValueError("The EXP-046 package is not the one this package was built for")
    inference = args.inference
    receipt = read(inference / "inference_receipt.json")
    inputs = read_input(args.test_csv, read(ROOT / "configs/e50_inference.json")["official_languages"])
    if sha(args.test_csv) != receipt["input_sha256"]:
        raise ValueError("The test input differs from the one the ABC run used")
    abc_zip = output / spec["fallback"]
    abc_sha = sha(abc_zip)
    if abc_sha != receipt["archives"][receipt["primary"]]["sha256"]:
        raise ValueError("The ABC ZIP differs from the EXP-046 primary")
    abc_rows = submission.validate_archive(abc_zip, inputs)
    test = test_features(inference, inputs)
    stage("Evaluation filter and external model")
    fitted, fit_receipt, counts = fit_after_filter(package, args.external, meta, cfg, inputs, test["clip_large"], output,
                                                   seconds, args.rehearsal)
    status["filter"] = counts
    stage("Emotion heads")
    bundle = plan46.load_bundle(abc / "k1" / args.population)
    grid = None
    if args.grid:
        grid = pd.read_csv(args.grid, dtype={k: str for k in KEYS}, keep_default_na=False)
    query = inputs[KEYS] if grid is None else pd.concat([inputs[KEYS], grid[KEYS]]).drop_duplicates()
    k1, info = january.predict(load_population(package, args.population), bundle, test, query, fitted.phi, cfg,
                               read(ROOT / "configs/competition_track1.json"), read(ROOT / "configs/exp046.json")["kernel"],
                               args.work, spec["workers"], log)
    seconds |= info.pop("seconds")
    stage("Compose and validate")
    config45, c6_name = read(ROOT / "configs/exp045.json"), read(abc / "january_package.json")["composition"]["primary_c6"]

    def final(keys, c6):
        mine = keys[KEYS].merge(k1, on=KEYS, validate="one_to_one")[submission.COLUMNS]
        return plan45.final(science.canonical(mine, keys), c6, keys, config45)[submission.COLUMNS]

    c6 = science.canonical(pd.read_csv(inference / f"C6_{c6_name}.csv", dtype={k: str for k in KEYS}, keep_default_na=False), inputs)
    frame = final(inputs, c6)
    summary = plan45.check_final(frame, inputs, january.ROW)
    archive = write_submission(frame, inputs, args.work / "ne", Path(spec["primary"]).stem)
    difference = np.abs(frame.p_positive.to_numpy() - abc_rows.p_positive.to_numpy())
    if not difference.max():
        raise ValueError("NE equals ABC on every pair")
    target = output / (("rehearsal_" if args.rehearsal else "") + spec["primary"])
    temporary = target.with_suffix(".tmp")
    shutil.copyfile(archive, temporary)
    submission.validate_archive(temporary, inputs)
    os.replace(temporary, target)
    seconds["ne_total"] = time.time() - started
    ne = {"experiment": "EXP-051", "row": january.ROW, "rehearsal": args.rehearsal, "eligibility": config45["eligibility"]["label"],
          "package_sha256": sha(package / META), "source": meta["source"], "input_sha256": receipt["input_sha256"],
          "pairs": len(inputs), "paintings": int(inputs.painting.nunique()), "population": args.population,
          "archives": {"primary_NE": {"file": target.name, "sha256": sha(target)} | summary,
                       "fallback_ABC": {"file": spec["fallback"], "sha256": abc_sha}},
          "NE_minus_ABC": {"mean_abs": float(difference.mean()), "max_abs": float(difference.max()),
                           "correlation": plan45.correlation(frame.p_positive, abc_rows.p_positive)},
          "evaluation_filter": counts, "external_model": fit_receipt, "scale_choice": info, "seconds": seconds,
          "platform": platform.platform(), "numpy": np.__version__,
          "inputs_used": "artwork pixels and target language only; external votes of paintings outside the test list"}
    write(output / "exp051_receipt.json", ne)
    status.update(state="COMPLETE", stage="Export", primary=target.name, fallback=spec["fallback"],
                  sha256={target.name: sha(target), spec["fallback"]: abc_sha}, seconds=seconds)
    write(output / STATUS, status)
    log(f"NE COMPLETE: {target.name} {sha(target)}")
    if grid is None:
        status["fullgrid"] = {"state": "MISSING", "reason": "the EXP-046 run left no grid"}
    else:
        try:
            status["fullgrid"] = write_grid(output, spec, grid, args.grid_c6, inputs, frame, abc_rows, final)
        except Exception as error:  # the ZIPs are finished and stay valid
            status["fullgrid"] = {"state": "FAILED", "reason": f"{type(error).__name__}: {error}"}
    write(output / STATUS, status)
    log(f"Full grid for ST2: {status['fullgrid']['state']}")
    if sha(abc_zip) != abc_sha:
        raise ValueError("The ABC ZIP changed during the NE stage")


def write_grid(output, spec, grid, grid_c6, inputs, frame, abc_rows, final):
    """The EXP-046 schema with NE as p_primary and ABC as p_fallback, and both again under their own names."""
    c6 = science.canonical(submission.read_predictions(grid_c6, grid[KEYS]), grid[KEYS])
    fresh = final(grid[KEYS], c6)
    submitted = grid[KEYS].merge(frame, on=KEYS, how="left", validate="one_to_one").p_positive.to_numpy(dtype=float)
    official, values = ~np.isnan(submitted), fresh.p_positive.to_numpy(dtype=float)
    gap = float(np.abs(values[official] - submitted[official]).max()) if official.any() else 0.
    mine, abc = np.where(official, submitted, values), grid.p_primary.to_numpy(dtype=float)
    sent = grid[KEYS].merge(abc_rows, on=KEYS, how="left", validate="one_to_one").p_positive.to_numpy(dtype=float)
    if not np.array_equal(abc[official], sent[official]):
        raise ValueError("The EXP-046 grid does not carry the submitted ABC values")
    for values, name in ((mine, "NE"), (abc, "ABC")):
        plan45.check_final(grid[KEYS].assign(p_positive=values), grid, f"grid {name}")
    table, target = grid[KEYS].assign(p_primary=mine, p_fallback=abc, p_NE=mine, p_ABC=abc), output / spec["fullgrid"]
    table.to_csv(target, index=False, lineterminator="\n", float_format="%.6f")
    return {"state": "COMPLETE", "file": target.name, "sha256": sha(target), "rows": len(table),
            "official_rows": int(official.sum()), "columns": list(table), "max_abs_difference_c6_grid_pass": gap,
            "note": "for ST2; p_primary is NE and p_fallback is ABC; never a submission"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("package", "external", "abc-package", "inference", "test-csv", "output", "work"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--grid", type=Path, help="st3_fullgrid_predictions.csv of the EXP-046 run")
    p.add_argument("--grid-c6", type=Path, help="C6 predictions.csv of the EXP-046 grid pass")
    p.add_argument("--population", choices=("trainval", "trainonly"), default="trainval")
    p.add_argument("--rehearsal", action="store_true")
    args = p.parse_args()
    if (args.grid is None) != (args.grid_c6 is None):
        p.error("--grid and --grid-c6 belong together")
    args.output.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True)
    status = {"state": "IN_PROGRESS", "rehearsal": args.rehearsal}
    try:
        run(args, status)
    except BaseException as error:
        if status["state"] != "COMPLETE":  # no NE file may look finished
            for name in ("", "rehearsal_"):
                (args.output / (name + read(ROOT / "configs/exp051.json")["january"]["primary"])).unlink(missing_ok=True)
        status |= {"state": "FAILED", "reason": f"{type(error).__name__}: {error}", "submit_instead": "the ABC ZIP"}
        write(args.output / STATUS, status)
        raise


if __name__ == "__main__":
    main()
