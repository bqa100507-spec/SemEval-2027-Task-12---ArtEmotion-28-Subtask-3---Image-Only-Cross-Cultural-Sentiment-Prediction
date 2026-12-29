"""EXP-051 on Evaluation day: the evaluation filter and the NE fit on what is left (CPU logic, no torch).

Order: remove every evaluation painting from the external data, check, and only then fit the external model, phi, the
scale of arm E and the E heads. Nothing fitted earlier on external data is an input of any function here.
"""

import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import exp038 as science
from . import exp046 as plan46
from . import exp048 as plan48
from . import exp049 as plan49
from . import exp051 as plan
from . import exp051_external as external
from . import exp051_model as model
from .data import KEYS, MIN_ANNOTATORS

ROW = "NE"


# The evaluation filter.

def evaluation_filter(names, clip, inputs, test_clip, limit):
    """(keep mask, table of removed external paintings, table of evaluation paintings, counts).

    ``test_clip``: CLIP-L rows indexed by evaluation painting. An evaluation painting is looked up by its painting name,
    by its image file name and by its picture. Raises when one is still in the kept data.
    """
    unique = inputs[["painting", "image"]].drop_duplicates().sort_values("painting", ignore_index=True)
    if unique.painting.duplicated().any() or set(unique.painting) != set(test_clip.index):
        raise ValueError("Every evaluation painting needs exactly one picture feature")
    values = test_clip.loc[unique.painting].to_numpy()
    # Names in other scripts can normalize to nothing; those paintings are looked up by picture only.
    alias = [(a, i) for i, r in enumerate(unique.itertuples()) for a in dict.fromkeys((r.painting, r.image))
             if external.normalize_name(a)]
    index = [i for _, i in alias] + list(range(len(unique)))
    blocked = [a for a, _ in alias] + [f"evaluation picture {i}" for i in range(len(unique))]
    table = external.exclude(names, clip, blocked, values[index], limit)
    keep = table.reason.eq("").to_numpy()
    if not keep.any():
        raise RuntimeError("STOP: the filter removed all external paintings")
    clean = external.require_clean(np.asarray(names)[keep], np.asarray(clip)[keep], blocked, values[index], limit)
    known = {}
    for n in names:
        known.setdefault(external.normalize_name(n), n)
    cosine, where = external.nearest(values, clip)
    hits = [next((known[k] for k in map(external.normalize_name, (r.painting, r.image)) if k and k in known), "")
            for r in unique.itertuples()]
    found = unique.assign(by_name=[h != "" for h in hits], external_name=hits, by_image=cosine >= limit,
                          cosine=cosine, nearest=[names[i] for i in where])
    counts = {"evaluation_paintings": len(found), "found_by_name": int(found.by_name.sum()),
              "found_by_image": int(found.by_image.sum()), "found_by_both": int((found.by_name & found.by_image).sum()),
              "found_by_name_or_image": int((found.by_name | found.by_image).sum()),
              "not_in_the_external_data": int((~found.by_name & ~found.by_image).sum()),
              "removed_external": external.counts(table), "limit": limit, "checked_again": clean,
              "not_found_with_cosine_within_0.05_of_the_limit": int((~found.by_name & ~found.by_image
                                                                   & (found.cosine >= limit - .05)).sum())}
    removed = table[~keep].assign(nearest=lambda t: t.nearest.str.replace(
        r"^evaluation picture (\d+)$", lambda m: unique.painting[int(m[1])], regex=True))
    return keep, removed.reset_index(drop=True), found, counts


# The NE fit. Workers read one pickle that this run wrote itself.

_STATE = {}


def _start(path):
    _STATE.update(pickle.loads(Path(path).read_bytes()))


def _splits(state, kind):
    if kind == "scale":
        return plan48.rank_splits(state["train"], state["cfg"]["E"]["inner_seed"], state["cfg"]["E"]["inner_folds"])
    return plan46.inner_splits(state["train"], state["track1"], 0)


def _fit(job):
    from threadpoolctl import threadpool_limits

    kind, split, scale = job
    s, tick = _STATE, time.time()
    fit, query = (s["train"], s["query"]) if split == "outer" else _splits(s, kind)[split]
    if set(fit.painting) & set(query.painting):
        raise ValueError(f"{job}: a query painting is in the fitting set")
    rows, features = plan46.training_rows(s["table"], fit, True), model.with_block(s["v2"], s["phi"], scale)
    with threadpool_limits(limits=s["cfg"]["threads"]):
        heads, _ = plan49.fit_model(rows, features, s["track1"]["ridge"], s["kernel"])
        out = plan49.model_predictions(heads, query[KEYS].reset_index(drop=True), features, "E")
    return job, out, time.time() - tick


def e_heads(state, scratch, workers, log=print):
    """(scale, inner scores, inner predictions, query predictions, seconds): the scale is chosen on training only."""
    cfg, path, seconds = state["cfg"], Path(scratch) / "ne_state.pkl", {}
    path.write_bytes(pickle.dumps(state, protocol=5))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_start, initargs=(str(path),)) as pool:
        tick, parts = time.time(), {}
        jobs = [("scale", f, s) for s in cfg["E"]["scales"] for f in range(cfg["E"]["inner_folds"])]
        for (_, fold, scale), out, spent in pool.map(_fit, jobs):
            parts[scale, fold] = out
            log(f"scale {scale}, inner fold {fold + 1}: {spent:.0f}s")
        folds, scores = _splits(state, "scale"), {}
        gold = pd.concat([q[[*KEYS, "k", "n"]] for _, q in folds], ignore_index=True)
        for scale in cfg["E"]["scales"]:
            got = pd.concat([parts[scale, f] for f in range(len(folds))], ignore_index=True)
            if not got[KEYS].equals(gold[KEYS]):
                raise ValueError("The scale scores are not aligned")
            scores[scale] = plan48.filtered_contrast(gold, got[list(plan.E_COLUMNS)].mean(axis=1).round(6).to_numpy(),
                                                     cfg["test_like_excluded"])
        scale, seconds["scale_choice"], tick = model.choose_scale(scores), time.time() - tick, time.time()
        log(f"scale of the emotion block: {scale}")
        inner_count, results = len(_splits(state, "bank")), {}
        for (_, split, _), out, spent in pool.map(_fit, [("bank", s, scale) for s in ("outer", *range(inner_count))]):
            results[split] = out
            log(f"E heads {split}: {spent:.0f}s")
        seconds["e_heads"] = time.time() - tick
    path.unlink()
    return scale, scores, pd.concat([results[s] for s in range(inner_count)], ignore_index=True), results["outer"], seconds


def predict(population, bundle, test, query, phi_of, cfg, track1, kernel, scratch, workers, log=print):
    """K1' of row NE on ``query`` (painting, language). ``bundle``: the loaded EXP-046 ABC bundle of the population;
    ``test``: its four feature frames for the query paintings; ``phi_of``: the freshly fitted external model."""
    meta, heads, _, train = bundle
    votes, inner_encoders = population
    if set(train[plan46.ARM].index) & set(query.painting):
        raise ValueError("A requested painting ID is also a training painting")
    pairs = votes.loc[votes.n.ge(MIN_ANNOTATORS), [*KEYS, "k", "n"]].sort_values(KEYS, ignore_index=True)
    if set(pairs.painting) != set(train[plan46.ARM].index):
        raise ValueError("The votes and the ABC bundle hold different training paintings")
    data.require_same_pairs(pairs[KEYS], inner_encoders[KEYS])
    features = {n: pd.concat([train[n], test[n].astype(train[n].dtypes.iloc[0])]) for n in train}
    v2 = features[plan46.ARM]
    keys = query[KEYS].sort_values(KEYS, ignore_index=True)
    state = {"train": pairs, "table": votes, "query": keys, "v2": v2, "phi": pd.DataFrame(phi_of(v2.to_numpy()), index=v2.index),
             "cfg": cfg, "track1": track1, "kernel": kernel}
    scale, scores, inner, outer, seconds = e_heads(state, scratch, workers, log)
    outer = plan46.head_predictions(heads, keys, features).merge(outer, on=KEYS, validate="one_to_one")
    inner = inner_encoders.merge(inner, on=KEYS, validate="one_to_one")
    k1 = plan.corrected(pairs, inner, outer, science.spaces(features, plan46.K1)["K1"], meta["neighborhood"], cfg, ROW)
    return k1, {"scale": scale, "inner_filtered_contrast": {str(k): v for k, v in scores.items()}, "seconds": seconds}
