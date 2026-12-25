"""ST2-001 driver (CPU). Stages: propensity, cv, development, final. Outputs go to runs/st2_001/run, outside Git."""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from st2 import core, study  # noqa: E402

CONFIG = json.loads((ROOT / "configs/st2_001.json").read_text(encoding="utf-8"))
PROPENSITY = ROOT / "configs/st2_reveal_propensity.json"
MODEL = ROOT / "configs/st2_january_model.json"
SYSTEMS = ["S0", "S0m", "S1", "S2", "S3", "S4", "S5"]
SCENARIOS = list(CONFIG["scenarios"])


def paths(args):
    runs = args.runs
    return {"annotations": runs.parent / "data/upstream/annotations/artelingo28_train_val.csv",
            "test": runs / "st2_001/official/phase_inputs/dev/st2_test.csv",
            "reference": runs / "st2_001/official/benchmark/dev_reference/st2/reference.csv",
            "p2": runs / CONFIG["st3"]["p2"]["file"], "development": runs / CONFIG["st3"]["development"]["file"],
            "out": args.output}


def load(where):
    pins = CONFIG["organizer"]
    for key, pin in (("annotations", "annotations_sha256"), ("test", "test_sha256")):
        if core.sha256(where[key]) != pins[pin]:
            raise SystemExit(f"{where[key]} does not match its pinned SHA-256")
    annotations = pd.read_csv(where["annotations"], usecols=["painting", "language", "emotion", "split"])
    train = study.eligible_cells(annotations, "train")
    rows = pd.read_csv(where["p2"])
    folds = rows.drop_duplicates("painting").set_index("painting").fold.astype(int).to_dict()
    st3 = rows[["painting", "language", "ABC"]].rename(columns={"ABC": "p"})
    p2 = study.Data(train[train.painting.isin(folds)], folds, st3)
    if int(p2.seen.sum()) != len(rows):
        raise SystemExit("P2 cells differ from the ST3 out-of-fold rows")
    every = study.Data(train, {p: folds.get(p, 0) for p in set(train.painting)})
    return {"p2": p2, "train": every, "annotations": annotations}


def development(where, annotations):
    """Development cells of the official input. Its gold is only ever scored."""
    test = core.read_test(where["test"])
    cells = study.eligible_cells(annotations, "val")
    st3 = pd.read_csv(where["development"])[["painting", "language", "ABC"]].rename(columns={"ABC": "p"})
    full = study.Data(cells, {p: 6 for p in set(cells.painting)}, st3)
    data = study.Data(cells[cells.painting.isin(set(test.painting))], None, st3)
    revealed = np.zeros((1, *data.seen.shape), dtype=bool)
    row = {p: i for i, p in enumerate(data.paintings)}
    revealed[0, test.painting.map(row), test.source_language.map(core.INDEX)] = True
    rebuilt = study.triples_of(data, revealed[0], data.x)[core.KEYS]
    if set(map(tuple, rebuilt.to_numpy())) != set(map(tuple, test[core.KEYS].to_numpy())):
        raise SystemExit("The Development triples do not rebuild from the annotations")
    return test, data, revealed, full


def propensity():
    return np.array(json.loads(PROPENSITY.read_text(encoding="utf-8"))["log_weights"])


def drop_of(scenario):
    if scenario != "test_like":
        return None
    return np.isin(core.LANGUAGES, CONFIG["test_like_excluded"])


def reveal(data, scenario):
    weights = np.zeros(study.SIZE) if scenario == "uniform" else propensity()
    return study.simulate(data, weights, CONFIG["draws"], CONFIG["seed"])


def fold_job(job):
    where, scenario, fold = job
    tick, data = time.time(), load(where)["p2"]
    revealed, held = reveal(data, scenario), data.fold == fold
    q, info = study.fit_predict(data, ~held, revealed, data, revealed, CONFIG, drop_of(scenario))
    out = where["out"] / f"folds/{scenario}_{fold}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{s: v[:, held].astype(np.float64) for s, v in q.items()})
    out.with_suffix(".json").write_text(json.dumps(info), encoding="utf-8")
    return f"{scenario} fold {fold}: {time.time() - tick:.0f}s"


def assemble(data, where, scenario):
    q, size = {}, (CONFIG["draws"], *data.seen.shape)
    for s in SYSTEMS:
        q[s] = np.full(size[:2] + (study.SIZE,) * (2 if s == "S0" else 1), np.nan)
    for fold in range(1, 6):
        with np.load(where["out"] / f"folds/{scenario}_{fold}.npz") as saved:
            for s in SYSTEMS:
                q[s][:, data.fold == fold] = saved[s]
    return q


def score_job(job):
    where, scenario = job
    data = load(where)["p2"]
    revealed, drop, everything = reveal(data, scenario), drop_of(scenario), np.ones(len(data.paintings), bool)
    q = assemble(data, where, scenario)
    q["S5_nested"] = q.pop("S5")
    ridge, q["S5"], table = study.choose_ridge(data, q["S4"], revealed, everything, CONFIG["ridge_grid"], drop)
    hidden = data.seen & ~revealed
    if drop is not None:
        hidden &= ~drop
    result = {"S5_ridge": ridge, "S5_ridge_table": table, "systems": {}, "vs_S4": {}}
    gold, order = study.reference_of(data), SYSTEMS + ["S5_nested"]
    for s in order:
        runs = [study.official(study.triples_of(data, revealed[d], q[s][d], hidden=hidden[d]), gold)
                for d in range(CONFIG["draws"])]
        fast = study.score(data, revealed, q[s], everything, drop)
        value = float(np.mean([r["log_loss"] for r in runs]))
        if abs(value - fast) > 2e-6:
            raise SystemExit(f"{scenario} {s}: fast scorer {fast} differs from the official scorer {value}")
        k, n = (data.k[:, None, :], data.n[:, None, :]) if s == "S0" else (data.k, data.n)
        cell = [np.where(hidden[d][:, None, :] & revealed[d][:, :, None], study.losses(q[s][d], k, n), np.nan)
                if s == "S0" else study.losses(q[s][d], k, n) for d in range(CONFIG["draws"])]
        weighted = []
        for d in range(CONFIG["draws"]):
            flat = np.nanmean(cell[d], axis=1) if s == "S0" else cell[d]
            mask = hidden[d] & revealed[d].any(1)[:, None]
            weighted.append((flat[mask] * data.n[mask]).sum() / data.n[mask].sum())
        result["systems"][s] = {
            "log_loss": value, "jsd": float(np.mean([r["jsd"] for r in runs])),
            "pearson": float(np.mean([r["pearson"] for r in runs])),
            "draws": [r["log_loss"] for r in runs], "annotator_weighted_log_loss": float(np.mean(weighted)),
            "folds": {str(f): study.score(data, revealed, q[s], data.fold == f, drop) for f in range(1, 6)}}
    rng, count = np.random.default_rng(CONFIG["bootstrap"]["seed"]), len(data.paintings)
    names = [s for s in order if s != "S0"]
    cell = {s: study.losses(q[s], data.k, data.n) for s in names}
    replicates = []
    for _ in range(CONFIG["bootstrap"]["replicates"]):
        weight = np.bincount(rng.integers(count, size=count), minlength=count).astype(float)
        replicates.append([np.mean([study.macro(cell[s][d], revealed[d], hidden[d], weight)
                                    for d in range(CONFIG["draws"])]) for s in names])
    replicates = np.array(replicates)
    base = result["systems"]["S4"]
    for s in order:
        if s == "S4":
            continue
        folds = {f: result["systems"][s]["folds"][f] - base["folds"][f] for f in base["folds"]}
        entry = {"delta": result["systems"][s]["log_loss"] - base["log_loss"], "fold_deltas": folds,
                 "folds_better": sum(v < 0 for v in folds.values())}
        if s in names:
            difference = replicates[:, names.index(s)] - replicates[:, names.index("S4")]
            entry["bootstrap_95"] = [float(v) for v in np.percentile(difference, [2.5, 97.5])]
        result["vs_S4"][s] = entry
    return scenario, result


def decide(result):
    rule, systems, versus = CONFIG["decision"], result["systems"], result["vs_S4"]
    simpler = {s: systems[s]["log_loss"] for s in ("S0", "S0m", "S1", "S2", "S3")}
    best = min(simpler, key=simpler.get)
    if simpler[best] < systems["S4"]["log_loss"]:
        return {"selected": best, "reason": "a simpler system beats S4", "checks": {}}
    checks = {"gain": -versus["S5"]["delta"] >= rule["S5_min_gain_bits"],
              "folds": versus["S5"]["folds_better"] >= rule["S5_min_folds"],
              "nested": versus["S5_nested"]["delta"] < 0}
    return {"selected": "S5" if all(checks.values()) else "S4", "checks": checks}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def run_propensity(where, args):
    test = core.read_test(where["test"])
    theta = study.fit_propensity(study.official_patterns(test))
    write(PROPENSITY, {"source": "official Development ST2 input, revealed languages only (no target value)",
                       "test_sha256": core.sha256(where["test"]), "ridge": 1.0, "languages": core.LANGUAGES,
                       "log_weights": np.round(theta, 6).tolist()})


def run_cv(where, args):
    jobs = [(where, s, f) for s in SCENARIOS for f in range(1, 6)]
    with ProcessPoolExecutor(args.workers) as pool:
        for line in pool.map(fold_job, jobs):
            print(line, flush=True)
        results = dict(pool.map(score_job, [(where, s) for s in SCENARIOS]))
    decision = decide(results[CONFIG["decision"]["scenario"]])
    write(where["out"] / "cv.json", {"scenarios": results, "decision": decision})
    for name, result in results.items():
        print(name)
        for s, v in result["systems"].items():
            e = result["vs_S4"].get(s, {})
            print(f"  {s:10s}{v['log_loss']:.6f} jsd {v['jsd']:.4f} r {v['pearson']:.4f} weighted "
                  f"{v['annotator_weighted_log_loss']:.4f}  d {e.get('delta', 0):+.6f} {e.get('bootstrap_95')} "
                  f"{e.get('folds_better')}/5")
    print(decision)


def run_development(where, args):
    parts = load(where)
    test, data, revealed, _ = development(where, parts["annotations"])
    gold = pd.read_csv(where["reference"])
    if core.sha256(where["reference"]) != CONFIG["organizer"]["reference_sha256"]:
        raise SystemExit("The Development reference does not match its pinned SHA-256")
    q, info = {}, {}
    for name in ("train", "p2"):  # S0, S0m, S1, S3 use every train painting; S2, S4, S5 need ST3 out-of-fold values
        source = parts[name]
        found, info[name] = study.fit_predict(source, np.ones(len(source.paintings), bool), reveal(source, "official"),
                                              data, revealed, CONFIG)
        q |= {s: v[0] for s, v in found.items() if name == "train" or s in ("S2", "S4", "S5")}
    results, cells = {}, {}
    hidden = data.seen & ~revealed[0]
    for s in SYSTEMS:
        frame = study.triples_of(data, revealed[0], q[s])
        frame = test[core.KEYS].merge(frame, on=core.KEYS, validate="one_to_one")
        target = where["out"].parent / f"submissions/st2_001_{s}_development.zip"
        scored = study.official(frame, gold)
        html = scored.pop("html")
        table = re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td><td>(.*?)</td><td>(.*?)</td><td>(.*?)</td></tr>", html)
        results[s] = scored | {"zip": target.name, "zip_sha256": core.write_zip(frame, test, target),
                               "per_language": {t: {"log_loss": float(a), "jsd": float(b), "partners": int(c), "paintings": int(d)}
                                                for t, a, b, c, d in table}}
        if s != "S0":
            cells[s] = study.losses(q[s], data.k, data.n)
    rng, count, draws = np.random.default_rng(CONFIG["bootstrap"]["seed"]), len(data.paintings), []
    for _ in range(CONFIG["bootstrap"]["replicates"]):
        weight = np.bincount(rng.integers(count, size=count), minlength=count).astype(float)
        draws.append([study.macro(cells[s], revealed[0], hidden, weight) for s in cells])
    draws, names = np.array(draws), list(cells)
    for s in names:
        if s != "S4":
            low, high = np.nanpercentile(draws[:, names.index(s)] - draws[:, names.index("S4")], [2.5, 97.5])
            results[s]["minus_S4_bootstrap_95"] = [float(low), float(high)]
    write(where["out"] / "development.json", {"results": results, "fits": info})
    for s, r in results.items():
        print(f"{s:4s} {r['log_loss']:.6f} jsd {r['jsd']:.6f} r {r['pearson']:.6f} {r.get('minus_S4_bootstrap_95')} "
              f"{r['zip_sha256'][:12]}")


def run_final(where, args):
    parts = load(where)
    _, _, _, full = development(where, parts["annotations"])
    bare = study.join(full)
    bare.st3 = None
    selected = json.loads((where["out"] / "cv.json").read_text(encoding="utf-8"))["decision"]["selected"]
    model = study.final_model(study.join(parts["train"], bare), study.join(parts["p2"], full), propensity(), CONFIG,
                              selected, "ST2-001 train+val")
    write(MODEL, model)
    print({s: (model[s].get("kappa"), model[s].get("ridge"), model[s].get("paintings")) for s in ("S3", "S4", "S5")},
          core.sha256(MODEL))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["propensity", "cv", "development", "final"])
    parser.add_argument("--runs", type=Path, default=ROOT.parents[1], help="the project runs folder")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output = args.output or args.runs / "st2_001/run"
    globals()[f"run_{args.stage}"](paths(args), args)


if __name__ == "__main__":
    main()
