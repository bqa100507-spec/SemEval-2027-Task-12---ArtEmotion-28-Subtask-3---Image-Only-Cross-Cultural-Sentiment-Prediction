#!/usr/bin/env python3
"""EXP-048 CPU worker (Linux): fits -> ABC replay -> P2 rows -> Development report.

Every fit is a job (population, split), as in EXP-046. One job refits the ABC heads and the reduced-rank head (H3);
H1 and its shuffled control are separate jobs that need the sealed language embeddings. The rank of H3 is chosen first
by a cross-validation inside each population's training paintings. ABC recomputed here must equal the sealed EXP-046
rows exactly, otherwise nothing is scored. Rows of an arm without inputs are left out; the decision is written only
when every arm named in ``--arms`` is complete.
"""

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_exp046 as r46  # noqa: E402  (sets the BLAS thread variables)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from st3 import exp038 as science  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3 import exp048 as plan  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import check, read, sha, write  # noqa: E402
from st3.exp041 import language_deltas  # noqa: E402

FOLDS, INNER, SPLITS = r46.FOLDS, (0, 1, 2), r46.SPLITS
POPULATIONS = (*FOLDS, "trainonly")


def config():
    return read(ROOT / "configs/exp048.json")


def scrambled_table(ctx, train, offset):
    """The vote table with random annotations on every painting outside ``train`` (the leak test)."""
    rng, raw = np.random.default_rng(204820 + offset), r46.r45.base_annotations(ctx)
    outside = ~raw.painting.isin(set(train.painting))
    raw.loc[outside, "emotion"] = rng.choice([*plan46.EMOTIONS, "something else"], int(outside.sum()))
    return plan46.vote_table(raw)


def population(ctx, name, scrambled=False):
    train, table, offset, query = r46.population(ctx, name)
    if scrambled:
        changed = scrambled_table(ctx, train, offset)
        if changed.equals(table):
            raise ValueError("The scrambled annotations equal the original ones")
        table = changed
    return train, table, offset, query


def language_features(folder):
    """The memory-mapped u of ``scripts/prepare_exp048_language.py``, checked against its receipt."""
    receipt = read(folder / "receipt.json")
    values = np.load(folder / "u.npy", mmap_mode="r")
    return plan.LanguageFeatures(tuple(receipt["paintings"]), tuple(receipt["languages"]), values)


# Jobs.

def v2_design(ctx, rows):
    v2 = r46.r42.features_for(ctx)[plan.ARM]
    return v2, np.ascontiguousarray(v2.loc[sorted(rows.painting.unique())].to_numpy(dtype=np.float64))


def rank_job(ctx, name, split, scrambled=False):
    """Held-out predictions of every rank on one inner fold of the population's training paintings."""
    cfg = config()["H3"]
    train, table, offset, _ = population(ctx, name, scrambled)
    fit, query = plan.rank_splits(train, cfg["inner_seed"] + offset, cfg["inner_folds"])[split]
    rows, rule = plan46.training_rows(table, fit, True), ctx.track1["ridge"]
    v2, x = v2_design(ctx, rows)
    full, _ = plan46.fit_sub5_head(rows, x, rule)
    out, receipts = query[[*KEYS, "k", "n"]].reset_index(drop=True), {}
    for rank in cfg["ranks"]:
        head, receipts[str(rank)] = plan.fit_lowrank_head(rows, x, rule, rank, full)
        out[f"r{rank}"] = plan.head_probabilities(head, query, v2)
    return out, {}, receipts


def split_of(ctx, train, offset, query, split):
    if split != "outer":
        train, query = plan46.inner_splits(train, ctx.track1, offset)[split]
    if query is not None and set(train.painting) & set(query.painting):
        raise ValueError("A query painting is in the fitting set")
    return train, query


def heads_job(ctx, name, split, scrambled=False, rank=None):
    """The ABC heads and the reduced-rank head of one split; ``rank`` defaults to the population's chosen rank."""
    train, table, offset, query = population(ctx, name, scrambled)
    train, query = split_of(ctx, train, offset, query, split)
    features, rule = r46.r42.features_for(ctx), ctx.track1["ridge"]
    heads, receipts = plan46.fit_family(train, table, features, ctx.track1, r46.config(), True, plan46.HEADS)
    rows = plan46.training_rows(table, train, True)
    rank = rank or read(ctx.root / "ranks.json")[str(name)]["rank"]
    v2, x = v2_design(ctx, rows)
    heads[plan.H3], receipts[plan.H3] = plan.fit_lowrank_head(rows, x, rule, rank, heads[plan.ARM])
    if query is None:
        return None, heads, receipts
    out = plan46.head_predictions({n: heads[n] for n in plan46.HEADS}, query, features)
    out[plan.H3] = plan.head_probabilities(heads[plan.H3], query, v2)
    return out, heads, receipts


def language_job(ctx, name, split, scrambled=False, control=True):
    """The H1 head of one split and, for the report, the same head on shuffled language embeddings."""
    train, table, offset, query = population(ctx, name, scrambled)
    train, query = split_of(ctx, train, offset, query, split)
    rows = plan46.training_rows(table, train, True)
    v2, x = v2_design(ctx, rows)
    u = language_features(Path(_CTX["language"]))
    heads, receipts = {}, {}
    out = None if query is None else query[KEYS].sort_values(KEYS, ignore_index=True)
    variants = {plan.H1: u} | ({plan.CONTROL: u.shuffled(config()["H1"]["shuffle_seed"])} if control else {})
    for label, features in variants.items():
        heads[label], receipts[label] = plan.fit_language_head(rows, x, features.rows(rows), ctx.track1["ridge"])
        if query is not None:
            out[label] = plan.language_predictions(heads[label], out, v2, features)
    return out, heads, receipts


JOBS = {"ranks": rank_job, "heads": heads_job, "language": language_job}
_CTX = {}


def _start(arguments, language):
    _CTX["ctx"], _CTX["language"] = r46.context(*arguments), language


def _run(job):
    kind, name, split, scrambled = job
    ctx = _CTX["ctx"]
    folder = ctx.root / ("leak" if scrambled else "jobs") / kind / f"{name}_{split}"
    if not (folder / "receipt.json").is_file():
        tick = time.time()
        with threadpool_limits(limits=config()["threads"]):
            out, _, receipts = JOBS[kind](ctx, name, split, scrambled)
        folder.mkdir(parents=True, exist_ok=True)
        out.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
        write(folder / "receipt.json", receipts | {"seconds": time.time() - tick, "files": {
            "predictions.csv": sha(folder / "predictions.csv")}})
    return job


def run_jobs(ctx, jobs, workers, language=None):
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_start,
                             initargs=((ctx.base, ctx.overlay, ctx.root), language)) as pool:
        for job in pool.map(_run, jobs):
            print(f"[{time.strftime('%H:%M:%S')}] {'leak/' if job[3] else ''}{'/'.join(map(str, job[:3]))}", flush=True)


def stored(ctx, kind, name, split, scrambled=False):
    folder = ctx.root / ("leak" if scrambled else "jobs") / kind / f"{name}_{split}"
    check(folder, read(folder / "receipt.json")["files"])
    return pd.read_csv(folder / "predictions.csv", dtype=r46.KEY_TYPES)


def select_ranks(ctx, names, scrambled=False):
    """{population: chosen rank and the inner filtered Contrast of every rank}."""
    cfg, out = config(), {}
    for name in names:
        frame = pd.concat([stored(ctx, "ranks", name, s, scrambled) for s in range(cfg["H3"]["inner_folds"])],
                          ignore_index=True)
        scores = {r: plan.filtered_contrast(frame[[*KEYS, "k", "n"]], frame[f"r{r}"].to_numpy(),
                                            cfg["test_like_excluded"]) for r in cfg["H3"]["ranks"]}
        out[str(name)] = {"rank": plan.choose_rank(scores),  # string keys, as read back from ranks.json
                          "inner_filtered_contrast": {str(r): v for r, v in scores.items()}}
    return out


# Composition.

def predictions(ctx, name, split, language):
    frame = stored(ctx, "heads", name, split)
    if language:
        frame = frame.merge(stored(ctx, "language", name, split), on=KEYS, validate="one_to_one")
    return frame


def compose_core(ctx, name, parts_by_label, language):
    """{label: K1' frame} on the population's query pairs."""
    train, _, _, query = population(ctx, name)
    visual = science.spaces(r46.r42.features_for(ctx), plan46.K1)
    inner = pd.concat([predictions(ctx, name, s, language) for s in INNER], ignore_index=True)
    outer, out = predictions(ctx, name, "outer", language), {}
    for label, parts in parts_by_label.items():
        banks = plan46.k1_banks(train, inner, parts, visual, ctx.neighborhood["minimum_bank_languages"])
        out[label] = plan46.corrected_k1(banks, query[KEYS], outer, parts, visual, ctx.neighborhood)
    return out


def cores_for(arms):
    """The distinct K1' variants: the V2 parts of the available rows and the shuffled control."""
    parts = {plan.REFERENCE: plan.PARTS}
    for label, needed in (("H1", {"H1"}), ("H3", {"H3"}), ("H1+H3", {"H1", "H3"})):
        if needed <= set(arms):
            parts[label] = plan.row_parts(label)
    if "H1" in arms:
        parts["control"] = (*plan.PARTS, plan.CONTROL)
    return parts


def core_of(row):
    return "+".join(a for a in row.split("+") if a != "H2") or plan.REFERENCE


def weighted(k1, c6, keys, weight):
    weights = {"K1": round(1 - weight, 6), "C6": weight}
    keys = keys[KEYS].sort_values(KEYS, ignore_index=True)
    return r46.plan45.final(science.system_frame(k1, "K1"), c6, keys, {"final": {"weights": weights}})


def add_rows(table, cores, c6, ensemble, arms):
    """ABC, the available rows, and the report-only rows (the shuffled control and H2 at weight 0.3)."""
    r46.add(table, plan.REFERENCE, r46.final_row(cores[plan.REFERENCE], c6, table))
    for row in plan.available_rows(arms):
        r46.add(table, row, r46.final_row(cores[core_of(row)], ensemble if plan.ROWS[row][1] else c6, table))
    extra = []
    if "control" in cores:
        r46.add(table, "H1_shuffled", r46.final_row(cores["control"], c6, table))
        extra.append("H1_shuffled")
    if ensemble is not None:
        weight = config()["H2"]["report_only_c6_weight"]
        r46.add(table, "H2_w03", weighted(cores[plan.REFERENCE], ensemble, table, weight))
        extra.append("H2_w03")
    return extra


def c6_oof(ctx, exp043, seeds_folder, gold):
    """{seed: canonical P2 OOF}: the sealed original seed and, when present, the two new ones."""
    cfg = config()["H2"]
    keys = gold[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    pin = r46.config()["inputs"]["exp043_c6_oof_sha256"]
    out = {cfg["original_seed"]: science.canonical(r46.sealed(exp043 / "p2/C6_oof.csv", pin), keys)}
    for seed in cfg["seeds"] if seeds_folder else ():
        parts = [plan.check_heldout(seed_job(seeds_folder, seed, f"fold{f}"), gold, f) for f in cfg["folds"]]
        out[seed] = science.canonical(pd.concat(parts, ignore_index=True), keys)
    return out


def seed_job(folder, seed, job):
    """One sealed H2 job folder: its seal, seed and predictions."""
    folder = Path(folder) / f"C6_seed{seed}_{job}"
    check(folder, read(folder / "seal.json")["files"])
    if read(folder / "train.json")["seed"] != seed:
        raise ValueError(f"{folder} was trained with another seed")
    return pd.read_csv(folder / "heldout.csv", dtype=r46.KEY_TYPES)


def metrics_of(gold, frame, excluded):
    return science.development_scores(gold, {"x": frame}, excluded)["x"]


def stage_p2(ctx, args, arms):
    gold, cfg = r46.r38.population(ctx)["gold"], config()
    seeds = c6_oof(ctx, args.exp043, args.c6 if "H2" in arms else None, gold)
    keys = gold[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    c6 = seeds[cfg["H2"]["original_seed"]]
    ensemble = plan.c6_ensemble(list(seeds.values()), keys) if "H2" in arms else None
    variants, table, core = cores_for(arms), keys.copy(), keys.copy()
    pieces = [compose_core(ctx, fold, variants, "H1" in arms) for fold in FOLDS]
    cores = {v: pd.concat([p[v] for p in pieces], ignore_index=True) for v in variants}
    for label, frame in cores.items():
        r46.add(core, label, frame, "K1")
    extra = add_rows(table, cores, c6, ensemble, arms)
    old = {n: keys[KEYS].merge(pd.read_csv(args.exp046 / f"p2/{n}.csv", dtype=r46.KEY_TYPES), on=KEYS,
                               validate="one_to_one").ABC for n in ("rows", "k1")}
    replay = {"final": r46.exactness(table.ABC, old["rows"]), "K1": r46.exactness(core.ABC, old["k1"])}
    if any(r["rows_differing"] for r in replay.values()):
        raise ValueError(f"ABC does not replay exactly; nothing is scored: {replay}")
    rows = plan.available_rows(arms)
    gate = {"gate": cfg["decision"], "test_like_excluded": cfg["test_like_excluded"]}
    report, paintings, _ = science.p2_report(gold, table, [plan.REFERENCE, *rows, *extra], {}, gate)
    decided = plan.decide_rows(report, rows, cfg["decision"])
    nested = plan.nested_crossfit(gold, table[[*KEYS, "fold", plan.REFERENCE, *rows]], rows, cfg)
    alone, _, _ = science.p2_report(gold, core, list(variants), {}, gate)
    result = {"arms": sorted(arms), "replay": replay, "rows": decided, "nested": nested, "report": report,
              "decision": plan.final_decision(decided, nested), "final_selection": set(arms) == {"H1", "H2", "H3"}
              or args.closing, "standalone_k1": alone, "standalone_heads": head_scores(ctx, gold, arms),
              "c6_seeds": {str(s): metrics_of(gold, f, cfg["test_like_excluded"]) for s, f in seeds.items()}}
    if ensemble is not None:
        result["c6_seeds"]["ensemble"] = metrics_of(gold, ensemble, cfg["test_like_excluded"])
    folder = args.output / args.label / "p2"
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in (("rows", table), ("k1", core)):
        frame.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6f")
    paintings.to_csv(folder / "painting_contrast.csv", index=False, lineterminator="\n")
    language_deltas(gold, table, [*rows, *extra], reference=plan.REFERENCE, excluded=cfg["test_like_excluded"]).to_csv(
        folder / "language_deltas.csv", index=False, lineterminator="\n")
    write(folder / "p2.json", result)
    return result


def head_scores(ctx, gold, arms):
    """Every V2-family head on its own on P2 (report only)."""
    frame = pd.concat([predictions(ctx, f, "outer", "H1" in arms) for f in FOLDS], ignore_index=True)
    names = [*plan.PARTS, plan.H3, *((plan.H1, plan.CONTROL) if "H1" in arms else ())]
    return {n: metrics_of(gold, frame[KEYS].assign(p_positive=frame[n]), config()["test_like_excluded"]) for n in names}


def stage_development(ctx, args, arms):
    """Bug check only: the train-only versions on Development. Nothing here feeds the decision."""
    cfg, gold = config(), r46.r45.dev_gold(ctx)
    table = r46.r45.dev_pairs(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    c6 = science.canonical(r46.r45.archived_c6(ctx), table)
    ensemble, seeds = None, {str(cfg["H2"]["original_seed"]): c6}
    if "H2" in arms:
        seeds |= {str(s): science.canonical(seed_job(args.c6, s, "trainonly"), table) for s in cfg["H2"]["seeds"]}
        ensemble = plan.c6_ensemble(list(seeds.values()), table)
    cores = compose_core(ctx, "trainonly", cores_for(arms), "H1" in arms)
    for label, frame in cores.items():
        r46.add(table, f"K1_{label}", frame, "K1")
    extra = add_rows(table, cores, c6, ensemble, arms)
    old = table[KEYS].merge(pd.read_csv(args.exp046 / "development/predictions.csv", dtype=r46.KEY_TYPES), on=KEYS,
                            validate="one_to_one")
    replay = r46.exactness(table.ABC, old.ABC)
    if replay["rows_differing"]:
        raise ValueError(f"ABC does not replay exactly on Development: {replay}")
    names = [plan.REFERENCE, *plan.available_rows(arms), *extra]
    systems = {n: table[KEYS].assign(p_positive=table[n]) for n in names} | {f"C6_{s}": f for s, f in seeds.items()}
    scores = science.development_scores(gold, systems, cfg["test_like_excluded"])
    result = {"replay": replay, "used_for_selection": False, "scores": scores}
    folder = args.output / args.label / "development"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
    write(folder / "development.json", result)
    return result


def leak_test(ctx, kinds):
    """Scrambled annotations outside each training fold: ranks and every prediction must stay identical."""
    result = {}
    if "heads" in kinds:
        result["ranks"] = select_ranks(ctx, FOLDS, True) == {k: v for k, v in read(ctx.root / "ranks.json").items()
                                                             if k != "trainonly"}
    for kind in kinds:
        for fold in FOLDS:
            a, b = stored(ctx, kind, fold, "outer"), stored(ctx, kind, fold, "outer", True)
            names = [c for c in a if c not in KEYS]
            result[f"{kind}/{fold}"] = {n: float(np.abs(a[n] - b[n]).max()) for n in names}
    differences = [v for r in result.values() if isinstance(r, dict) for v in r.values()]
    result["passed"] = max(differences) == 0. and result.get("ranks", True)
    write(ctx.root / f"leak_{'_'.join(kinds)}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay", "output", "exp043", "exp046"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=("H1", "H2", "H3"), default=["H3"])
    parser.add_argument("--language", type=Path, help="H1: folder of prepare_exp048_language.py")
    parser.add_argument("--c6", type=Path, help="H2: folder with the sealed C6_seed*_* jobs")
    parser.add_argument("--closing", action="store_true", help="Decide with these arms; the others were dropped")
    parser.add_argument("--label", required=True, help="Name of this evaluation's output folder")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--source", default="unknown", help="Git revision, recorded only")
    args = parser.parse_args()
    if sys.platform != "linux":
        raise SystemExit("ABC replays exactly on Linux only")
    if ("H1" in args.arms) != (args.language is not None) or ("H2" in args.arms) != (args.c6 is not None):
        parser.error("H1 needs --language and H2 needs --c6 (and only they take them)")
    if sha(args.exp046 / "run.json") != config()["inputs"]["exp046_run_sha256"]:
        raise ValueError("The EXP-046 run differs from its pin")
    check(args.exp046, read(args.exp046 / "run.json")["files"])
    args.output.mkdir(parents=True, exist_ok=True)
    ctx, tick = r46.context(args.base, args.overlay, args.output), time.time()
    folds = range(config()["H3"]["inner_folds"])
    run_jobs(ctx, [("ranks", n, s, False) for n in POPULATIONS for s in folds], args.workers)
    ranks = select_ranks(ctx, POPULATIONS)
    write(ctx.root / "ranks.json", ranks)
    run_jobs(ctx, [*(("heads", n, s, False) for s in SPLITS for n in POPULATIONS),
                   *(("heads", n, "outer", True) for n in FOLDS), *(("ranks", n, s, True) for n in FOLDS for s in folds)],
             args.workers)
    leak = {"heads": leak_test(ctx, ["heads"])["passed"]}
    if "H1" in args.arms:  # 27,000 cells x 4,096 doubles per fit: fewer workers
        run_jobs(ctx, [*(("language", n, s, False) for s in SPLITS for n in POPULATIONS),
                       *(("language", n, "outer", True) for n in FOLDS)], min(args.workers, 3), args.language)
        leak["language"] = leak_test(ctx, ["language"])["passed"]
    if not all(leak.values()):
        raise ValueError(f"The leak test failed; nothing is scored: {leak}")
    p2, development = stage_p2(ctx, args, args.arms), stage_development(ctx, args, args.arms)
    selected = p2["decision"]["selected"]
    stop = plan.development_stop(development["scores"], selected, config()["development_stop"])
    folder = args.output / args.label
    write(folder / "run.json", {
        "experiment": "EXP-048", "source": args.source, "config_sha256": sha(ROOT / "configs/exp048.json"),
        "platform": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
        "arms": sorted(args.arms), "ranks": ranks, "leak": leak, "development_stop": stop,
        "seconds": time.time() - tick, "files": {p.relative_to(folder).as_posix(): sha(p) for p in
                                                 sorted(folder.rglob("*")) if p.is_file() and p.name != "run.json"}})
    print(json.dumps({"ranks": {k: v["rank"] for k, v in ranks.items()}, "leak": leak, "replay": p2["replay"],
                      "development_replay": development["replay"], "decision": p2["decision"],
                      "final_selection": p2["final_selection"], "development_stop": stop,
                      "seconds": time.time() - tick}, indent=1))


if __name__ == "__main__":
    main()
