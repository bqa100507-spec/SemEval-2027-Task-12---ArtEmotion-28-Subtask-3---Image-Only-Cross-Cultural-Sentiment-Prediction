"""ST2-002 driver (CPU). Stages: replay (S4 of ST2-001), reference (S4N against S4), cv (15 rows, rule, nested check),
development (report only). Outputs go to runs/st2_002/run, outside Git, and carry NOT_FOR_SUBMISSION."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import st2_run as first  # noqa: E402
from st2 import blend, core, fit, study  # noqa: E402

CONFIG = json.loads((ROOT / "configs/st2_002.json").read_text(encoding="utf-8"))
BASE = first.CONFIG
SCENARIOS = list(CONFIG["scenarios"])
SYSTEMS = ["S4", "S4N", *CONFIG["rows"]]
KEYS = ["painting", "language"]


def compose(table):
    """Final NE and ABC means for every pair: the stored value where C6 exists, otherwise 0.8 K1 + 0.2 (K1 + additive
    mean of C6 - K1 over the pairs that have C6). ``table``: painting, language, K1_NE, K1_ABC, C6 and the stored NE, ABC."""
    out, report = table[KEYS].copy(), {}
    known = table.C6.notna()
    for row in ("NE", "ABC"):
        gap = (table.C6 - table[f"K1_{row}"])[known]
        language = gap.groupby(table.language[known]).mean()
        rest = gap - table.language[known].map(language)
        group = rest.groupby(table.painting[known])
        painting = group.mean()
        guess = table.language.map(language).fillna(gap.mean()) + table.painting.map(painting).fillna(0)
        estimate = (table[f"K1_{row}"] + .2 * guess).clip(0, 1)
        out[row] = np.where(known, table[row], estimate)
        # Quality on the pairs that have C6, each painting mean without the pair itself.
        size, total = group.transform("size"), group.transform("sum")
        alone = table.language[known].map(language) + ((total - rest) / (size - 1).clip(lower=1))
        error = .2 * (alone - gap)
        report[row] = {"rms_error": float(np.sqrt((error ** 2).mean())), "rms_error_with_K1_only": float(
            np.sqrt(((.2 * gap) ** 2).mean())), "filled_pairs": int((~known).sum())}
    return out, report


def means(runs, subfive, scores):
    old = pd.concat([pd.read_csv(scores / f"{n}.csv", dtype={k: str for k in KEYS})[[*KEYS, "NE", "ABC"]]
                     for n in ("rows", "development")])
    table = pd.read_csv(subfive, dtype={k: str for k in KEYS}).merge(old, on=KEYS, how="left", validate="one_to_one")
    if (table.C6.notna() != table.NE.notna()).any():
        raise SystemExit("The stored scores and the pairs with C6 differ")
    return compose(table)


def all_cells(annotations, split):
    """k positive of n for every pair with at least one binary vote."""
    frame = annotations[(annotations.split == split) & annotations.emotion.isin(study.POSITIVE | study.NEGATIVE)]
    grouped = frame.emotion.isin(study.POSITIVE).groupby([frame.painting, frame.language]).agg(["sum", "size"]).reset_index()
    grouped.columns = ["painting", "language", "k", "n"]
    return grouped


def load(runs, subfive=None, scores=None):
    """(P2 cells, all Development cells as fold 6, annotations, report of the filled C6)."""
    where = first.paths(argparse.Namespace(runs=runs, output=None))
    if core.sha256(where["annotations"]) != BASE["organizer"]["annotations_sha256"]:
        raise SystemExit("The annotations do not match their pin")
    if scores is None:
        scores = runs / "exp051/score"
        for part in ("p2", "development"):
            if core.sha256(runs / CONFIG["st3"][part]["file"]) != CONFIG["st3"][part]["sha256"]:
                raise SystemExit(f"{CONFIG['st3'][part]['file']} does not match its pin")
    subfive = subfive or runs / CONFIG["st3"]["subfive"]["file"]
    annotations = pd.read_csv(where["annotations"], usecols=["painting", "language", "emotion", "split"])
    table, report = means(runs, subfive, scores)
    folds = pd.read_csv(scores / "rows.csv").drop_duplicates("painting").set_index("painting").fold.astype(int).to_dict()
    st3 = {n: table[KEYS].assign(p=table[n]) for n in ("NE", "ABC")}
    train = all_cells(annotations, "train")
    p2 = fit.Cells(train[train.painting.isin(folds)], folds, st3)
    val = all_cells(annotations, "val")
    val = val[val.painting.isin(set(val[val.n >= core.MIN_ANNOTATORS].painting))]
    return p2, fit.Cells(val, {p: 6 for p in set(val.painting)}, st3), annotations, report


def reveals(data):
    same = first.reveal(data, "official")
    return {s: first.reveal(data, s) if s == "uniform" else same for s in SCENARIOS}


def drops():
    return {s: first.drop_of(s) for s in SCENARIOS}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8", newline="\n")


def fold_job(job):
    """Fit every row without one fold and predict that fold in the three scenarios."""
    runs, out, fold, rows = job
    tick, (data, *_) = time.time(), load(runs)
    shown, held, primary = reveals(data), data.fold == fold, CONFIG["primary"]
    models = fit.fit_rows(data, ~held, shown[primary], drops()[primary], CONFIG, BASE, rows)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"fold_{fold}.npz", **{f"{c}|{s}": fit.predict(m, data, shown[c], held)[:, held]
                                                    for s, m in models.items() for c in ("official", "uniform")})
    write(out / f"fold_{fold}.json", models)
    return f"fold {fold}: {time.time() - tick:.0f}s"


def assemble(data, out, systems):
    q = {c: {s: np.full((BASE["draws"], *data.seen.shape), np.nan) for s in systems} for c in ("official", "uniform")}
    for fold in range(1, 6):
        with np.load(out / f"fold_{fold}.npz") as saved:
            for c in q:
                for s in systems:
                    q[c][s][:, data.fold == fold] = saved[f"{c}|{s}"]
    return q | {"test_like": q["official"]}  # the same reveals; only the scored targets differ


def official_job(job):
    runs, out, scenario, system = job
    data, *_ = load(runs)
    q, revealed, drop = assemble(data, out, [system])[scenario][system], reveals(data)[scenario], drops()[scenario]
    hidden = data.seen & ~revealed
    hidden = hidden if drop is None else hidden & ~drop
    gold, everything = study.reference_of(data), np.ones(len(data.paintings), bool)
    scored = [study.official(study.triples_of(data, revealed[d], q[d], hidden=hidden[d]), gold) for d in range(len(q))]
    value, fast = float(np.mean([r["log_loss"] for r in scored])), study.score(data, revealed, q, everything, drop)
    if abs(value - fast) > 2e-6:
        raise SystemExit(f"{scenario} {system}: fast scorer {fast} differs from the official scorer {value}")
    return scenario, system, {"log_loss": value, "jsd": float(np.mean([r["jsd"] for r in scored])),
                              "pearson": float(np.mean([r["pearson"] for r in scored]))}


def nested_job(job):
    """The rule on the paintings outside ``held`` (0: on all of them)."""
    runs, out, rows, held = job
    data, *_ = load(runs)
    folds = [f for f in range(1, 6) if f != held]
    report = fit.summary(data, reveals(data), drops(), assemble(data, out, ["S4N", *rows]), data.fold != held, folds,
                         CONFIG, rows)
    return held, report, fit.decide(report, CONFIG, min(CONFIG["decision"]["minimum_fold_wins"], len(folds)))


def breakdown(data, q, shown, drop):
    """Gain over S4N by number of revealed languages, by target and by a revealed English, Arabic or Chinese cell."""
    hidden = data.seen & ~shown & ~drop & shown.any(-1)[..., None]
    count, main = shown.sum(-1), (shown & drop).any(-1)
    loss = {s: study.losses(np.where(np.isnan(v), .5, v), data.k, data.n) for s, v in q.items()}
    groups = {"revealed": {str(r): count == r for r in np.unique(count[count > 0])},
              "main_revealed": {"yes": main, "no": ~main}}
    out = {}
    for kind, parts in groups.items():
        out[kind] = {k: {"cells": int((hidden & m[..., None]).sum()) / len(shown)} | {
            s: float(v[hidden & m[..., None]].mean()) for s, v in loss.items()} for k, m in parts.items()
            if (hidden & m[..., None]).any()}
    out["target"] = {core.LANGUAGES[t]: {"cells": float(hidden[..., t].sum() / len(shown))} | {
        s: float(v[..., t][hidden[..., t]].mean()) for s, v in loss.items()} for t in range(study.SIZE) if hidden[..., t].any()}
    return out


def run_replay(args):
    """S4 on the ABC grid through the unchanged ST2-001 driver, already run into ``--output``/../replay_s4."""
    folder = args.runs / "st2_002/replay_s4"
    old, new = (json.loads((p / "cv.json").read_text(encoding="utf-8")) for p in (args.runs / "st2_001/run", folder))
    dev = [json.loads((p / "development.json").read_text(encoding="utf-8")) for p in (args.runs / "st2_001/run", folder)]
    gaps = {c: {s: abs(new["scenarios"][c]["systems"][s]["log_loss"] - v["log_loss"]) for s, v in part["systems"].items()}
            for c, part in old["scenarios"].items()}
    result = {"S4_cv": new["scenarios"]["official"]["systems"]["S4"]["log_loss"],
              "S4_development": dev[1]["results"]["S4"]["log_loss"],
              "S4_zip_identical": dev[0]["results"]["S4"]["zip_sha256"] == dev[1]["results"]["S4"]["zip_sha256"],
              "largest_cv_gap_of_any_system": max(max(v.values()) for v in gaps.values())}
    result["passed"] = bool(round(result["S4_cv"], 6) == .638404 and round(result["S4_development"], 6) == .688627
                            and result["S4_zip_identical"] and result["largest_cv_gap_of_any_system"] < 1e-9)
    write(args.output / "replay.json", result)
    print(result)
    if not result["passed"]:
        raise SystemExit("STOP: S4 does not replay")


def run_folds(args, rows):
    with ProcessPoolExecutor(args.workers) as pool:
        for line in pool.map(fold_job, [(args.runs, args.output / args.stage, f, rows) for f in range(1, 6)]):
            print(line, flush=True)


def run_reference(args):
    """S4N against S4, before any arm."""
    run_folds(args, [])
    data, _, _, filled = load(args.runs)
    q, shown, off = assemble(data, args.output / "reference", ["S4", "S4N"]), reveals(data), drops()
    everything, rule = np.ones(len(data.paintings), bool), CONFIG["decision"]["bootstrap"]
    result = {"filled_C6": filled, "scenarios": {}}
    for c in SCENARIOS:
        loss = {s: study.score(data, shown[c], q[c][s], everything, off[c]) for s in ("S4", "S4N")}
        boot = fit.bootstrap(data, shown[c], q[c], everything, off[c], rule["replicates"], rule["seed"])
        result["scenarios"][c] = loss | {
            "gain": loss["S4"] - loss["S4N"], "gain_95": np.percentile(boot[:, 0] - boot[:, 1], [2.5, 97.5]).tolist(),
            "fold_gains": {str(f): study.score(data, shown[c], q[c]["S4"], data.fold == f, off[c])
                           - study.score(data, shown[c], q[c]["S4N"], data.fold == f, off[c]) for f in range(1, 6)}}
    result["stop"] = result["scenarios"][CONFIG["primary"]]["gain"] < -CONFIG["reference_stop_bits"]
    write(args.output / "reference.json", result)
    print(json.dumps(result, indent=1))
    if result["stop"]:
        raise SystemExit("STOP: S4 is better than S4N by more than 0.0005 bits; report to the owner")


def run_cv(args):
    if json.loads((args.output / "reference.json").read_text(encoding="utf-8"))["stop"]:
        raise SystemExit("S4N was stopped")
    rows, folder = CONFIG["rows"], args.output / "cv"
    if not all((folder / f"fold_{f}.json").is_file() for f in range(1, 6)):
        run_folds(args, rows)
    with ProcessPoolExecutor(args.workers) as pool:
        checks = pool.map(nested_job, [(args.runs, folder, rows, h) for h in range(6)])
        systems = {c: {} for c in SCENARIOS}
        for c, s, value in pool.map(official_job, [(args.runs, folder, c, s) for c in SCENARIOS for s in SYSTEMS]):
            systems[c][s] = value
        checks = {held: (report, choice) for held, report, choice in checks}
    data, *_ = load(args.runs)
    q, shown, off = assemble(data, folder, SYSTEMS), reveals(data), drops()
    primary, nested = CONFIG["primary"], []
    for held in range(1, 6):
        choice = checks[held][1]
        loss = {s: study.score(data, shown[primary], q[primary][s], data.fold == held, off[primary])
                for s in ("S4N", choice["selected"])}
        nested.append({"held_out_fold": held, "selected_on_the_others": choice["selected"], "passing": choice["passing"],
                       "held_out_gain": loss["S4N"] - loss[choice["selected"]]})
    report, choice = checks[0]
    mean = float(np.mean([n["held_out_gain"] for n in nested]))
    selected = choice["selected"] if mean > 0 else CONFIG["decision"]["otherwise"]
    result = {"label": CONFIG["label"], "systems": systems, "report": report, "choice_before_nested": choice,
              "nested": {"folds": nested, "mean_held_out_gain": mean}, "selected": selected,
              "breakdown": breakdown(data, q[primary], shown[primary], off[primary])}
    write(args.output / "cv.json", result)
    for s in CONFIG["rows"]:
        r = report["rows"][s]
        print(f"{s:5s} {r['log_loss']:.6f} gain {r['gain']:+.6f} [{r['gain_95'][0]:+.6f}, {r['gain_95'][1]:+.6f}] "
              f"{r['fold_wins']}/5 " + " ".join(f"{c} {v:+.6f}" for c, v in r["sensitivity_gain"].items()),
              "PASS" if s in choice["passing"] else "")
    print({c: systems[c]["S4N"]["log_loss"] for c in systems}, choice["selected"], nested, "SELECTED", selected)


def run_development(args):
    """Fit on all of P2 and score the official Development input. Never used for a choice."""
    p2, full, annotations, _ = load(args.runs)
    where = first.paths(argparse.Namespace(runs=args.runs, output=None))
    test, old, revealed, _ = first.development(where, annotations)
    primary, everything = CONFIG["primary"], np.ones(len(p2.paintings), bool)
    row = {p: i for i, p in enumerate(full.paintings)}
    at = [row[p] for p in old.paintings]
    shown = np.zeros((1, *full.seen.shape), bool)
    shown[:, at] = revealed
    keep = np.zeros(len(full.paintings), bool)
    keep[at] = True
    models = fit.fit_rows(p2, everything, reveals(p2)[primary], drops()[primary], CONFIG, BASE, CONFIG["rows"])
    write(args.output / "development_models.json", models)
    gold, result, q = pd.read_csv(where["reference"]), {}, {}
    for s, model in models.items():
        q[s] = fit.predict(model, full, shown, keep)
        frame = test[core.KEYS].merge(study.triples_of(full, shown[0], q[s][0], keep), on=core.KEYS, validate="one_to_one")
        if len(frame) != len(test):
            raise SystemExit("The Development triples are not complete")
        target = args.runs / f"st2_002/submissions/NOT_FOR_SUBMISSION_st2_002_{s}_development.zip"
        scored = study.official(frame, gold)
        scored.pop("html")
        result[s] = scored | {"zip": target.name, "zip_sha256": core.write_zip(frame, test, target)}
    rule = CONFIG["decision"]["bootstrap"]
    boot = fit.bootstrap(full, shown, q, keep, None, rule["replicates"], rule["seed"])
    names = list(q)
    for s in names:
        result[s]["gain_over_S4N"] = result["S4N"]["log_loss"] - result[s]["log_loss"]
        result[s]["gain_95"] = np.percentile(boot[:, names.index("S4N")] - boot[:, names.index(s)], [2.5, 97.5]).tolist()
    selected = json.loads((args.output / "cv.json").read_text(encoding="utf-8"))["selected"]
    stop = result[selected]["gain_over_S4N"] < -CONFIG["development"]["stop_bits"]
    write(args.output / "development.json", {"label": CONFIG["label"], "used_for_selection": False, "results": result,
                                             "selected": selected, "stop_and_look_for_a_bug": stop})
    for s, r in result.items():
        print(f"{s:5s} {r['log_loss']:.6f} jsd {r['jsd']:.6f} gain {r['gain_over_S4N']:+.6f} "
              f"[{r['gain_95'][0]:+.6f}, {r['gain_95'][1]:+.6f}]")
    if stop:
        raise SystemExit("STOP: the selected row is more than 0.005 bits worse on Development; look for a bug")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["replay", "reference", "cv", "development"])
    parser.add_argument("--runs", type=Path, default=ROOT.parents[1], help="the project runs folder")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output = args.output or args.runs / "st2_002/run"
    globals()[f"run_{args.stage}"](args)


if __name__ == "__main__":
    main()
