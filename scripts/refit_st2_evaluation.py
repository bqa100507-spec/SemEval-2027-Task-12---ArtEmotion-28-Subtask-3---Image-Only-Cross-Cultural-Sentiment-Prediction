#!/usr/bin/env python3
"""ST2-002 clean refit after 10 January (CPU). Input: the output folder of the EXP-051 January notebook.

``st3`` (Linux, about 40 minutes): checks that the external model was fitted after the evaluation filter, then rebuilds
the out-of-fold NE predictions of P2 and the train-only NE predictions of Development with it, with the frozen EXP-051
settings. The ABC heads are reused and must replay exactly. ``st2``: fits the selected ST2-002 row on train + val
residuals with the frozen options and writes ``configs/st2_002_january_model.json``.

``--rehearsal`` accepts the output of a rehearsal and labels everything NOT_FOR_SUBMISSION. Without it a rehearsal, a
research model or a missing filter receipt stops the program before anything is fitted.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
FILTER, RECEIPT, MODEL = "evaluation_filter.json", "exp051_receipt.json", "external_model_after_filter.npz"
RESEARCH, CLEAN = "NOT_FOR_SUBMISSION", "EVALUATION_DAY"
CHOICE, TARGET = ROOT / "configs/st2_002_choice.json", ROOT / "configs/st2_002_january_model.json"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")


def guard(folder, rehearsal, research=()):
    """The receipts of the external model, or a stop. ``research``: SHA-256 of external models that must never be used."""
    for name in (FILTER, RECEIPT, MODEL):
        if not (folder / name).is_file():
            raise SystemExit(f"STOP: {name} is missing in {folder}. The EXP-051 notebook writes it when NE finishes.")
    found, receipt = load(folder / FILTER), load(folder / RECEIPT)
    external = receipt.get("external_model", {})
    if external.get("label") != CLEAN or external.get("fitted_after_evaluation_filter") is not True:
        raise SystemExit(f"STOP: the external model has the label {external.get('label')}, not {CLEAN}")
    if external["model_sha256"] != digest(folder / MODEL) or external["filter_sha256"] != digest(folder / FILTER):
        raise SystemExit("STOP: the external model or the filter receipt is not the one of this run")
    if digest(folder / MODEL) in research:
        raise SystemExit("STOP: this is the research external model")
    if found["checked_again"]["left"] or found["competition_paintings_left"]:
        raise SystemExit("STOP: the filter left an evaluation or competition painting in the external data")
    if not rehearsal and (found["rehearsal"] or receipt["rehearsal"]):
        raise SystemExit("STOP: this is the output of a rehearsal; its filter did not see the real test list")
    return {"label": RESEARCH if rehearsal else CLEAN, "rehearsal": rehearsal, "input_sha256": receipt["input_sha256"],
            "external_model_sha256": external["model_sha256"], "filter_sha256": external["filter_sha256"],
            "evaluation_paintings": found["evaluation_paintings"], "external_kept": found["removed_external"]["kept"]}


def run_st3(a):
    if sys.platform != "linux":
        raise SystemExit("ABC replays exactly on Linux only")
    research = [digest(p) for p in (a.research / "model_NOT_FOR_SUBMISSION.npz",) if p.is_file()]
    receipt = guard(a.exp051, a.rehearsal, research)
    print(receipt, flush=True)
    import pandas as pd
    import run_exp051_external as r51e
    from st3.data import KEYS
    from st3.exp051_model import ExternalModel
    from threadpoolctl import threadpool_limits

    r46, r49, r50, r51, science = r51e.r46, r51e.r49, r51e.r50, r51e.r51, r51e.science
    cfg, tick = r51e.config(), time.time()
    if digest(a.exp046 / "run.json") != cfg["inputs"]["exp046_run_sha256"]:
        raise SystemExit("The EXP-046 run differs from its pin")
    a.root.mkdir(parents=True, exist_ok=True)
    if not (a.root / "jobs/abc").is_dir():
        shutil.copytree(a.abc_jobs, a.root / "jobs/abc")
    with np.load(a.exp051 / MODEL) as z:
        fitted = ExternalModel(tuple(cfg["external"]["languages"]), *(z[n] for n in ("weights", "intercepts", "mean", "sd")))
    with np.load(a.competition_v2) as z:
        names, phi = z["names"], fitted.phi(z["values"])
    if (a.root / "phi.npz").is_file():
        with np.load(a.root / "phi.npz") as z:
            if not np.array_equal(z["values"], phi):
                raise SystemExit("This root belongs to another external model; use a new folder")
    else:
        np.savez(a.root / "phi.npz", names=names, values=phi)
    if not a.rehearsal:
        write(a.root / "evaluation_day.json", receipt)
    r50._CTX.update(exp043=a.overlay / "exp043", exp046=a.exp046)
    ctx = r46.context(a.base, a.overlay, a.root)
    gold = r46.r38.population(ctx)["gold"].sort_values(KEYS, ignore_index=True)
    dev_keys = r46.r45.dev_pairs(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    rows, fits = [r51.plan.REFERENCE, "NE"], r51e.fits(ctx, r50.POPULATIONS, a.workers)
    with threadpool_limits(limits=cfg["threads"]):
        core = pd.concat([r51e.cores(ctx, cfg, f, rows) for f in r50.FOLDS], ignore_index=True)
        dev_core = r51e.cores(ctx, cfg, "trainonly", rows)
    table, core = r51e.finals(core, gold[[*KEYS, "fold"]], r50.c6_of(ctx), rows)
    dev, _ = r51e.finals(dev_core, dev_keys, science.canonical(r46.r45.archived_c6(ctx), dev_keys), rows)
    replay = {"p2": r51.exact(r49.abc_replay(ctx, a.exp046, table, core.ABC, "p2", ("rows", "k1"))),
              "development": r51.exact(r49.abc_replay(ctx, a.exp046, dev, None, "development", ("predictions",)))}
    scores = a.output / "score"
    scores.mkdir(parents=True)
    for name, frame in (("rows", table), ("development", dev)):
        frame.to_csv(scores / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6f")
    subprocess.run([sys.executable, str(ROOT / "scripts/predict_st3_subfive.py"), "--base", str(a.base), "--overlay",
                    str(a.overlay), "--root", str(a.root), "--keys", str(a.keys), "--output", str(a.output / "subfive"),
                    "--exp043", str(a.overlay / "exp043"), "--exp046", str(a.exp046), "--scores", str(scores),
                    "--workers", str(a.workers)], check=True)
    write(a.output / "st3_receipt.json", receipt | {
        "abc_replay": replay, "scales": {k: v["scale"] for k, v in fits["scales"].items()}, "leak": fits["leak"],
        "seconds": time.time() - tick,
        "files": {f"{p.parent.name}/{p.name}": digest(p) for p in (*sorted(scores.glob("*.csv")), a.output / "subfive/subfive.csv")}})
    print((a.output / "st3_receipt.json").read_text())


def run_st2(a):
    receipt = load(a.output / "st3_receipt.json")
    if receipt["label"] != (RESEARCH if a.rehearsal else CLEAN):
        raise SystemExit(f"STOP: these NE predictions are labelled {receipt['label']}")
    for name, value in receipt["files"].items():
        if digest(a.output / name) != value:
            raise SystemExit(f"STOP: {name} differs from its receipt")
    import st2_002_run as study_run
    from st2 import fit

    choice = load(CHOICE)
    p2, dev, _, filled = study_run.load(a.runs, a.output / "subfive/subfive.csv", a.output / "score")
    data = fit.join(p2, dev)
    primary = study_run.CONFIG["primary"]
    shown = study_run.first.reveal(data, "official")
    model = fit.refit(data, shown, study_run.drops()[primary], study_run.CONFIG, study_run.BASE, choice)
    model |= {"id": f"ST2-002 {choice['selected']} train+val" + (" REHEARSAL" if a.rehearsal else ""),
              "label": receipt["label"], "provenance": {k: receipt[k] for k in (
                  "input_sha256", "external_model_sha256", "filter_sha256", "evaluation_paintings", "external_kept", "files")}}
    target = a.output / TARGET.name if a.rehearsal else TARGET
    write(target, model)
    print({"model": str(target), "sha256": digest(target), "kappa": model["kappa"], "paintings": model["paintings"],
           "filled_C6": filled})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("check", "st3", "st2"))
    p.add_argument("--output", type=Path, help="a new folder for the rebuilt predictions")
    p.add_argument("--rehearsal", action="store_true")
    p.add_argument("--exp051", type=Path, help="output of the EXP-051 January notebook")
    p.add_argument("--runs", type=Path, default=ROOT.parents[1])
    p.add_argument("--workers", type=int, default=3)
    for name in ("base", "overlay", "exp046", "root", "abc-jobs", "competition-v2", "keys"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--research", type=Path, default=Path("nowhere"), help="folder of the research external model, to refuse it")
    a = p.parse_args()
    if a.stage == "check":
        print(json.dumps(guard(a.exp051, a.rehearsal), indent=1))
    else:
        globals()[f"run_{a.stage}"](a)


if __name__ == "__main__":
    main()
