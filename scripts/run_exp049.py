#!/usr/bin/env python3
"""EXP-049 CPU worker (Linux). Two stages over the same resumable fits:

``standalone``: ABC heads, inner view choice, the new models' heads, leak and replay tests, standalone P2 scores.
``search``: the frozen grid of ``configs/exp049.json``, the candidate, the nested decision and the Development report.

ABC recomputed here must equal the sealed EXP-046 rows exactly, otherwise nothing is scored.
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
import run_exp048 as r48  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from st3 import exp038 as science  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3 import exp048 as plan48  # noqa: E402
from st3 import exp049 as plan  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import check, read, sha, write  # noqa: E402
from st3.exp037_diagnostics import pair_diversity  # noqa: E402
from st3.exp049_gpu import view_names  # noqa: E402
from st3.metrics import painting_scores  # noqa: E402

FOLDS, INNER = r46.FOLDS, (0, 1, 2)
POPULATIONS = (*FOLDS, "trainonly")


def config():
    return read(ROOT / "configs/exp049.json")


def views_of(model):
    cfg = config()["V"]
    return ["embedding"] if cfg["models"][model]["family"] == "wemm" else view_names(cfg["depths"])


# Features.

def sealed_job(folder, name):
    """One downloaded GPU job folder, checked against its seal."""
    folder = Path(folder) / name
    seal = read(folder / "seal.json")
    if seal["job"] != name:
        raise ValueError(f"{folder} holds another job")
    check(folder, seal["files"])
    return folder


def model_view(ctx, model, view):
    """(features by painting, replayed features of the replay images, their paintings)."""
    folder, items = Path(_CTX["features"]) / f"V_{model}", r46.r38.image_items(ctx)
    if read(folder / "keys.json") != [i[0] for i in items]:
        raise ValueError(f"{model}: the images are not the 1,656 train and val images in their order")
    values, again = np.load(folder / f"{view}.npy"), np.load(folder / f"replay_{view}.npy")
    spec = config()["V"]
    if values.shape != (spec["images"], spec["models"][model]["width"]) or values.dtype != np.float32 or \
            len(again) != spec["replay_images"] or np.abs(np.linalg.norm(values, axis=1) - 1).max() > 1e-4:
        raise ValueError(f"{model}/{view}: unexpected features")
    changed = values.copy()
    changed[:len(again)] = again
    frame, replayed = r46.r38.arm_frame(ctx, values, items), r46.r38.arm_frame(ctx, changed, items)
    first = {i[0] for i in items[:len(again)]}
    paintings = r46.r38.population(ctx)["paintings"]
    return frame, replayed, sorted(paintings.loc[paintings.image_sha256.isin(first), "painting"])


# Jobs.

def abc_job(ctx, model, name, split, scrambled):
    train, table, offset, query = r48.population(ctx, name, scrambled)
    train, query = r48.split_of(ctx, train, offset, query, split)
    features = r46.r42.features_for(ctx)
    heads, receipts = plan46.fit_family(train, table, features, ctx.track1, r46.config(), True, plan46.HEADS)
    return plan46.head_predictions(heads, query, features), receipts


def view_job(ctx, model, name, split, scrambled):
    """Held-out predictions of the linear head on every view, inside the population's training paintings."""
    cfg = config()["V"]
    train, table, offset, _ = r48.population(ctx, name, scrambled)
    fit, query = plan48.rank_splits(train, cfg["view_seed"] + offset, cfg["view_folds"])[split]
    if set(fit.painting) & set(query.painting) or not set(query.painting) <= set(train.painting):
        raise ValueError("The view choice left the training paintings")
    rows, out, receipts = plan46.training_rows(table, fit, True), query[[*KEYS, "k", "n"]].reset_index(drop=True), {}
    for view in views_of(model):
        features, _, _ = model_view(ctx, model, view)
        x = np.ascontiguousarray(features.loc[sorted(rows.painting.unique())].to_numpy(dtype=np.float64))
        head, receipts[view] = plan46.fit_sub5_head(rows, x, ctx.track1["ridge"])
        out[view] = plan.linear_predictions(head, query, features)
    return out, receipts


def model_job(ctx, model, name, split, scrambled):
    """The three heads of one model on the population's chosen view, and the replay test of the outer fits."""
    train, table, offset, query = r48.population(ctx, name, scrambled)
    train, query = r48.split_of(ctx, train, offset, query, split)
    view = read(ctx.root / "views.json")[model][str(name)]["view"]
    features, replayed, paintings = model_view(ctx, model, view)
    rows = plan46.training_rows(table, train, True)
    heads, receipts = plan.fit_model(rows, features, ctx.track1["ridge"], r46.config()["kernel"])
    if split == "outer":
        keys = pd.MultiIndex.from_product([paintings, sorted(train.language.unique())], names=KEYS).to_frame(index=False)
        a, b = (plan.model_predictions(heads, keys, f, model) for f in (features, replayed))
        receipts["replay_max_difference"] = float(np.abs(a.drop(columns=KEYS) - b.drop(columns=KEYS)).to_numpy().max())
    return plan.model_predictions(heads, query, features, model), receipts | {"view": view}


def core_job(ctx, model, name, split, scrambled):
    """Every K1' variant of the grid on one population's query pairs; ``model`` is the tuple of models."""
    train, _, _, query = r48.population(ctx, name)
    visual = science.spaces(r46.r42.features_for(ctx), plan46.K1)["K1"]
    models = model.split("+") if model != "none" else []
    outer = joined(ctx, models, name, "outer")
    inner = pd.concat([joined(ctx, models, name, s) for s in INNER], ignore_index=True)
    out = query[KEYS].sort_values(KEYS, ignore_index=True)
    for i, (members, a, f) in enumerate(plan.cores(config()["grid"], models)):
        r46.add(out, f"core{i}", plan.corrected(train, inner, outer, visual, ctx.neighborhood, members, a, f))
    return out, {}


JOBS = {"abc": abc_job, "views": view_job, "model": model_job, "cores": core_job}
_CTX = {}


def _start(arguments, features):
    _CTX["ctx"], _CTX["features"] = r46.context(*arguments), features


def folder_of(root, job):
    kind, model, name, split, scrambled = job
    return root / ("leak" if scrambled else "jobs") / kind / f"{model}_{name}_{split}"


def _run(job):
    ctx, folder = _CTX["ctx"], folder_of(_CTX["ctx"].root, job)
    if not (folder / "receipt.json").is_file():
        tick = time.time()
        with threadpool_limits(limits=config()["threads"]):
            out, receipts = JOBS[job[0]](ctx, *job[1:])
        folder.mkdir(parents=True, exist_ok=True)
        out.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
        write(folder / "receipt.json", receipts | {"seconds": time.time() - tick, "files": {
            "predictions.csv": sha(folder / "predictions.csv")}})
    return job


def run_jobs(ctx, jobs, workers):
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_start,
                             initargs=((ctx.base, ctx.overlay, ctx.root), _CTX["features"])) as pool:
        for i, job in enumerate(pool.map(_run, jobs)):
            print(f"[{time.strftime('%H:%M:%S')}] {i + 1}/{len(jobs)} {'/'.join(map(str, job[:4]))}", flush=True)


def stored(ctx, *job, scrambled=False):
    folder = folder_of(ctx.root, (*job, scrambled))
    receipt = read(folder / "receipt.json")
    check(folder, receipt["files"])
    return pd.read_csv(folder / "predictions.csv", dtype=r46.KEY_TYPES), receipt


def joined(ctx, models, name, split):
    frame = stored(ctx, "abc", "ABC", name, split)[0]
    for model in models:
        frame = frame.merge(stored(ctx, "model", model, name, split)[0], on=KEYS, validate="one_to_one")
    return frame


def select_views(ctx, model, names, scrambled=False):
    cfg, out = config(), {}
    for name in names:
        frame = pd.concat([stored(ctx, "views", model, name, s, scrambled=scrambled)[0]
                           for s in range(cfg["V"]["view_folds"])], ignore_index=True)
        scores = {v: plan48.filtered_contrast(frame[[*KEYS, "k", "n"]], frame[v].to_numpy(), cfg["test_like_excluded"])
                  for v in views_of(model)}
        out[str(name)] = {"view": plan.choose_view(scores, views_of(model)), "inner_filtered_contrast": scores}
    return out


def fit_everything(ctx, models, workers):
    """All fits, in the order views -> choice -> heads, then the same with scrambled outside annotations."""
    splits, folds = ("outer", *INNER), range(config()["V"]["view_folds"])
    run_jobs(ctx, [("abc", "ABC", n, s, False) for s in splits for n in POPULATIONS] +
             [("views", m, n, s, x) for m in models for x in (False, True) for n in (FOLDS if x else POPULATIONS)
              for s in folds], workers)
    views = {m: select_views(ctx, m, POPULATIONS) for m in models}
    write(ctx.root / "views.json", (read(ctx.root / "views.json") if (ctx.root / "views.json").is_file() else {}) | views)
    run_jobs(ctx, [("model", m, n, s, False) for m in models for s in splits for n in POPULATIONS] +
             [("model", m, n, "outer", True) for m in models for n in FOLDS], workers)
    leak, replay = {}, {}
    for m in models:
        same = select_views(ctx, m, FOLDS, True) == {str(n): views[m][str(n)] for n in FOLDS}
        gap = max(float(np.abs(stored(ctx, "model", m, n, "outer")[0].drop(columns=KEYS) - stored(
            ctx, "model", m, n, "outer", scrambled=True)[0].drop(columns=KEYS)).to_numpy().max()) for n in FOLDS)
        leak[m] = {"views_identical": same, "max_head_difference": gap, "passed": same and gap == 0}
        replay[m] = max(stored(ctx, "model", m, n, "outer")[1]["replay_max_difference"] for n in POPULATIONS)
    if not all(v["passed"] for v in leak.values()):
        raise ValueError(f"The leak test failed; nothing is scored: {leak}")
    if max(replay.values(), default=0) > config()["V"]["head_tolerance"]:
        raise ValueError(f"The feature replay moves a head prediction by more than the tolerance: {replay}")
    return views, leak, replay


# Scores.

def abc_replay(ctx, exp046, table, core, folder, names):
    old = {n: table[KEYS].merge(pd.read_csv(exp046 / f"{folder}/{n}.csv", dtype=r46.KEY_TYPES), on=KEYS,
                                validate="one_to_one") for n in names}
    replay = {"final": r46.exactness(table.ABC, old[names[0]].ABC)}
    if core is not None:
        replay["K1"] = r46.exactness(core, old[names[1]].ABC)
    if any(r["rows_differing"] for r in replay.values()):
        raise ValueError(f"ABC does not replay exactly; nothing is scored: {replay}")
    return replay


def stage_standalone(ctx, args, gold, components, checks):
    """Each new model alone on P2, its chosen views and its residual correlation with V2-8B."""
    excluded, models = config()["test_like_excluded"], args.models
    frame = pd.concat([joined(ctx, models, f, "outer") for f in FOLDS], ignore_index=True)
    frame["ABC_V"] = plan46.v2_part(frame, plan.PARTS)
    for m in models:
        frame[f"{m}_V"] = plan.model_part(frame, m)
    for name, values in components.items():
        r46.add(frame, name, gold[KEYS].assign(p_positive=values))
    names = ["ABC_V", *plan.PARTS, *(f"{m}_{h}" for m in models for h in ("V", *plan.HEADS)), *components]
    scores = {n: r48.metrics_of(gold, frame[KEYS].assign(p_positive=frame[n]), excluded) for n in names}
    block = gold[[*KEYS, "k", "n"]].merge(frame, on=KEYS, validate="one_to_one")
    block = block.loc[~block.language.isin(excluded)].assign(p=lambda x: x.k / x.n)
    scored = painting_scores(block, prediction="ABC_V")
    usable = set(scored.loc[scored.status.eq("scored"), "painting"])
    pairs = [*((a, b) for m in models for a, b in (("ABC_V", f"{m}_V"), ("V2", f"{m}_linear"))),
             *((f"{a}_V", f"{b}_V") for i, a in enumerate(models) for b in models[i + 1:]),
             *(("C6_4B", c) for c in components if c != "C6_4B")]
    diversity = {f"{a} / {b}": {k: v for k, v in pair_diversity(block, [a, b], usable)[0].items() if k not in "ab"}
                 for a, b in pairs}
    return {"scores": scores, "filtered_diversity": diversity, **checks}


def c6_components(ctx, args, gold):
    """{name: canonical P2 values}: the sealed C6 variants and, when all five folds exist, C32."""
    seeds = r48.c6_oof(ctx, args.exp043, args.c6, gold)
    keys = gold[[*KEYS, "fold"]]
    eight = r46.sealed(args.exp044 / "p2/C6_8B_oof.csv", config()["inputs"]["c6_8b_oof_sha256"])
    out = {"C6_4B": seeds[r48.config()["H2"]["original_seed"]], "C6_4B_3seed": plan48.c6_ensemble(list(seeds.values()), keys),
           "C6_8B": science.canonical(eight, keys)}
    if args.c32:
        parts = []
        for fold in FOLDS:
            folder = sealed_job(args.c32, f"C32_fold{fold}")
            train = read(folder / "train.json")
            if train["component"] != plan.C32 or train["fold"] != fold:
                raise ValueError(f"{folder} is not C32 fold {fold}")
            parts.append(plan48.check_heldout(pd.read_csv(folder / "heldout.csv", dtype=r46.KEY_TYPES), gold, fold))
        out[plan.C32] = science.canonical(pd.concat(parts, ignore_index=True), keys)
    return {n: f.p_positive.to_numpy() for n, f in out.items()}


def core_values(ctx, models, names, keys):
    frame = pd.concat([stored(ctx, "cores", "+".join(models) or "none", n, "outer")[0] for n in names], ignore_index=True)
    frame = keys[KEYS].merge(frame, on=KEYS, validate="one_to_one")
    return {(plan.label(m), a, f): frame[f"core{i}"].to_numpy()
            for i, (m, a, f) in enumerate(plan.cores(config()["grid"], models))}


def stage_search(ctx, args, gold, components):
    cfg = config()
    run_jobs(ctx, [("cores", "+".join(args.models) or "none", n, "outer", False) for n in POPULATIONS], args.workers)
    table = plan.rows(cfg["grid"], args.models, plan.C32 in components)
    reference = plan.reference_row(table, cfg["grid"])
    values = core_values(ctx, args.models, FOLDS, gold)
    frame, abc = gold[KEYS].copy(), ("none", 0, cfg["grid"]["reference"]["f"])
    frame["ABC"] = next(block[index == reference][0] for index, block in plan.grid_values(
        table, values, components) if reference in index)
    replay = abc_replay(ctx, args.exp046, frame, pd.Series(values[abc]), "p2", ("rows", "k1"))
    scores = plan.score_grid(gold, table, plan.grid_values(table, values, components), cfg["test_like_excluded"])
    official = science.development_scores(gold, {"ABC": frame[KEYS].assign(p_positive=frame.ABC)}, cfg["test_like_excluded"])
    summary = scores.summary()
    fast = (summary["full"][0][reference], summary["filtered"][0][reference], summary["full"][1][reference])
    slow = (official["ABC"]["full"]["cultural_contrast"], official["ABC"]["evaluation_like"]["cultural_contrast"],
            official["ABC"]["full"]["log_loss"])
    if not np.allclose(fast, slow, rtol=0, atol=1e-10):
        raise ValueError(f"The fast scorer differs from the official one: {fast} {slow}")
    decision = plan.decide(table, scores, reference, cfg)
    scored = plan.scored_table(table, summary, reference).assign(
        eligible=plan.eligible(summary, reference, cfg["decision"]))
    top = scored.sort_values("filtered_contrast", ascending=False, kind="stable").head(20)
    folder = args.output / "search"
    folder.mkdir(parents=True, exist_ok=True)
    scored.to_csv(folder / "grid.csv", index_label="row", lineterminator="\n", float_format="%.8f")
    plan.pair_table(table, scores, reference, cfg["decision"]).to_csv(folder / "pairs.csv", index_label="row",
                                                                    lineterminator="\n", float_format="%.6f")
    top.to_csv(folder / "top20.csv", index_label="row", lineterminator="\n", float_format="%.6f")
    pick = decision["candidate"]["row"]
    frame["candidate"] = next(b[i == pick][0] for i, b in plan.grid_values(table, values, components) if pick in i)
    frame.to_csv(folder / "p2_rows.csv", index=False, lineterminator="\n", float_format="%.6f")
    result = {"rows": len(table), "replay": replay, **decision}
    write(folder / "decision.json", result)
    return result


def stage_development(ctx, args, decision):
    """Report only. A row that needs C32 has no Development predictions unless its full fit exists."""
    cfg, gold = config(), r46.r45.dev_gold(ctx)
    keys = r46.r45.dev_pairs(ctx)[KEYS].sort_values(KEYS, ignore_index=True)
    c6 = {r48.config()["H2"]["original_seed"]: science.canonical(r46.r45.archived_c6(ctx), keys)} | {
        s: science.canonical(r48.seed_job(args.c6, s, "trainonly"), keys) for s in r48.config()["H2"]["seeds"]}
    components = {"C6_4B": next(iter(c6.values())).p_positive.to_numpy(),
                  "C6_4B_3seed": plan48.c6_ensemble(list(c6.values()), keys).p_positive.to_numpy()}
    values = core_values(ctx, args.models, ("trainonly",), keys)
    ref, table = cfg["grid"]["reference"], keys.copy()
    table["ABC"] = plan.mix(values[("none", 0, ref["f"])], components["C6_4B"], ref["w"])
    replay = abc_replay(ctx, args.exp046, table, None, "development", ("predictions",))
    names, row = ["ABC"], decision["candidate"]
    if row["b"] == 0 and (row["w"] == 0 or row["C_old"] in components):
        c = plan.c_part(row["C_old"], 0, components) if row["w"] else None
        table["candidate"] = plan.mix(values[(row["V_new"], row["a"], row["f"])], c, row["w"])
        names.append("candidate")
    singles = {f"K1_{m}": values[(m, 1, .5)] for m in args.models if (m, 1, .5) in values}
    for name, v in singles.items():
        table[name] = v
    scores = science.development_scores(gold, {n: table[KEYS].assign(p_positive=table[n]) for n in (*names, *singles)},
                                        cfg["test_like_excluded"])
    folder = args.output / "development"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
    result = {"used_for_selection": False, "replay": replay, "candidate_scored": "candidate" in names, "scores": scores}
    write(folder / "development.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "overlay", "root", "output", "exp043", "exp044", "exp046", "c6"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage", choices=("standalone", "search"), required=True)
    parser.add_argument("--features", type=Path, help="runs/exp049/gpu with the V_<model> jobs")
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--c32", type=Path, help="Folder with the five sealed C32_fold<k> jobs")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--source", default="unknown", help="Git revision, recorded only")
    args = parser.parse_args()
    cfg, tick = config(), time.time()
    if sys.platform != "linux":
        raise SystemExit("ABC replays exactly on Linux only")
    if set(args.models) - set(cfg["grid"]["order"]) or bool(args.models) != bool(args.features):
        parser.error("--models takes names of the grid and needs --features")
    args.models = [m for m in cfg["grid"]["order"] if m in args.models]
    if sha(args.exp046 / "run.json") != cfg["inputs"]["exp046_run_sha256"]:
        raise ValueError("The EXP-046 run differs from its pin")
    check(args.exp046, read(args.exp046 / "run.json")["files"])
    for model in args.models:
        sealed_job(args.features, f"V_{model}")
    args.root.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    _CTX["features"] = str(args.features) if args.features else None
    ctx = r46.context(args.base, args.overlay, args.root)
    views, leak, replay = fit_everything(ctx, args.models, args.workers)
    gold = r46.r38.population(ctx)["gold"].sort_values(KEYS, ignore_index=True)
    components = c6_components(ctx, args, gold)
    result = {"models": args.models, "c32": bool(args.c32)}
    alone = stage_standalone(ctx, args, gold, components, {"views": views, "leak": leak, "feature_replay": replay})
    write(args.output / "standalone.json", alone)
    if args.stage == "search":
        result |= stage_search(ctx, args, gold, components)
        result["development"] = stage_development(ctx, args, result)
    write(args.output / "run.json", {
        "experiment": "EXP-049", "stage": args.stage, "source": args.source, "models": args.models, "c32": bool(args.c32),
        "config_sha256": sha(ROOT / "configs/exp049.json"), "platform": platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__, "seconds": time.time() - tick,
        "files": {p.relative_to(args.output).as_posix(): sha(p) for p in sorted(args.output.rglob("*"))
                  if p.is_file() and p.name != "run.json"}})
    print(json.dumps({"scores": {k: v["evaluation_like"] for k, v in alone["scores"].items()}, "result": result}, indent=1))


if __name__ == "__main__":
    main()
