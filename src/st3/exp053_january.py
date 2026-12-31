"""EXP-053: row FRT of EXP-052 on Evaluation day (CPU logic). The recipe is that of ``run_exp052.py``.

The evaluation filter and phi come from the finished NE stage. psi-mlp, psi-text, both PCAs, the ridge, every inner
choice and every head are fitted here, from zero, on the filtered external data and on train + val.
"""

import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from . import exp038 as science
from . import exp046 as plan46
from . import exp048 as plan48
from . import exp049 as plan49
from . import exp051 as plan51
from . import exp051_model as linear
from . import exp052 as plan
from . import exp052_model as model
from .competition_stack import ENCODERS
from .data import KEYS, MIN_ANNOTATORS

ROW = "FRT"
BLOCKS = (plan.LOOKS, *ENCODERS)  # the slow block first


# psi, fitted on the filtered external paintings only.

def kept_captions(table, values, keep, languages):
    """{language: (rows of the kept paintings with captions, their mean caption embedding)}, in the order of ``keep``.

    ``table``: painting and the number of captions per language. ``keep``: kept painting names. Rows of other paintings
    are never read into the result.
    """
    row = pd.Index(table.painting).get_indexer(keep)
    if (row < 0).any() or len(values) != len(languages):
        raise ValueError("A kept external painting has no caption row")
    out = {}
    for i, language in enumerate(languages):
        seen = np.flatnonzero(table[language].to_numpy()[row] > 0)
        out[language] = seen, np.asarray(values[i][row[seen]], dtype=np.float64)
    return out


def fit_psi(x, counts, means, cfg, threads, log=print):
    """(psi-mlp, psi-text, receipt) on FP32 V2 rows in painting order."""
    import torch

    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    tick = time.time()
    mlp, mlp_receipt = model.fit_mlp(x, counts, cfg)
    log(f"psi-mlp: held-out losses {np.round(mlp_receipt['held_out_loss_of_the_mean'], 4).tolist()}, {time.time() - tick:.0f}s")
    middle = time.time()
    text, text_receipt = model.fit_text(x, means, cfg)
    log(f"psi-text: penalties { {k: v['penalty'] for k, v in text_receipt.items()} }, {time.time() - middle:.0f}s")
    return mlp, text, {"paintings": len(x), "mlp": mlp_receipt, "text": text_receipt,
                       "seconds": {"mlp": middle - tick, "text": time.time() - middle}}


def save_psi(path, mlp, text):
    nets = {f"net{i}_{k}": getattr(net, k) for i, net in enumerate(mlp.nets) for k in ("w1", "b1", "w2", "b2")}
    np.savez(path, **nets, pca_mean=mlp.pca.mean, pca_axes=mlp.pca.axes, text_weights=text.weights,
             text_intercept=text.intercept)


def load_psi(path):
    with np.load(path, allow_pickle=False) as z:
        count = sum(n.endswith("_w1") for n in z.files)
        nets = tuple(model.Net(*(z[f"net{i}_{k}"] for k in ("w1", "b1", "w2", "b2"))) for i in range(count))
        return (model.MlpFeatures(nets, model.Projection(z["pca_mean"], z["pca_axes"])),
                model.TextFeatures(z["text_weights"], z["text_intercept"]))


def tables(v2, phi_of, mlp, text):
    """(phi, {"mlp", "text"}) frames from the V2 rows of the original pictures."""
    x = v2.to_numpy()
    return (pd.DataFrame(phi_of(x), index=v2.index),
            {"mlp": pd.DataFrame(mlp(x), index=v2.index), "text": pd.DataFrame(text(x), index=v2.index)})


# Heads. Workers read one pickle that this run wrote itself.

_STATE = {}


def _start(path):
    _STATE.update(pickle.loads(Path(path).read_bytes()))


def splits(state, kind):
    """[(fitting pairs, query pairs)]: the folds of the inner choices, or those of the bank."""
    if kind == "heads":
        return plan46.inner_splits(state["train"], state["track1"], 0)
    rule = state["cfg"]["inner_choice"]
    return plan48.rank_splits(state["train"], rule["seed"], rule["folds"])


def feature(state, block, scale, option):
    """One block with phi at ``scale`` and the psi ``option`` behind it."""
    out = linear.with_block(state["features"][block], state["phi"], scale)
    source, size = plan.split_option(option)
    return out if size == 0 else linear.with_block(out, model.psi_block(state["psi"], source), size)


def fit_predict(state, block, rows, query, features, names):
    rule = state["track1"]["ridge"]
    if block == plan.LOOKS:
        heads, _ = plan49.fit_model(rows, features, rule, state["kernel"])
        got = plan49.model_predictions(heads, query, features, "x")
        return {n: got[f"x_{h}"].to_numpy() for n, h in zip(names, plan49.HEADS)}
    x = np.ascontiguousarray(features.loc[sorted(rows.painting.unique())].to_numpy(dtype=np.float64))
    head, _ = plan46.fit_sub5_head(rows, x, rule)
    got = plan46.component_predictions({block: head}, query[KEYS].reset_index(drop=True), {block: features})
    return {names[0]: got[block].to_numpy()}


def _fit(job):
    from threadpoolctl import threadpool_limits

    kind, block, split, scale, option = job
    s, tick = _STATE, time.time()
    fit, query = (s["train"], s["query"]) if split == "outer" else splits(s, kind)[split]
    if set(fit.painting) & set(query.painting):
        raise ValueError(f"{job}: a query painting is in the fitting set")
    query = query[KEYS].reset_index(drop=True)
    with threadpool_limits(limits=s["cfg"]["threads"]):
        got = fit_predict(s, block, plan46.training_rows(s["table"], fit, True), query, feature(s, block, scale, option),
                          plan.columns(block, "psi"))
    out = np.mean(list(got.values()), axis=0).round(6) if kind != "heads" else query.assign(**got)
    return job, out, time.time() - tick


def frt_heads(state, scratch, workers, log=print):
    """({block: choices}, inner predictions, query predictions, seconds). Every choice sees training paintings only."""
    cfg, path, seconds = state["cfg"], Path(scratch) / "frt_state.pkl", {}
    scales, options = [f"{s:g}" for s in cfg["phi"]["scales"]], plan.psi_options(cfg["psi"])
    path.write_bytes(pickle.dumps(state, protocol=5))
    folds = splits(state, "choice")
    gold = pd.concat([q[[*KEYS, "k", "n"]] for _, q in folds], ignore_index=True)
    chosen = {}

    def score(parts):
        return plan48.filtered_contrast(gold, np.concatenate(parts), cfg["test_like_excluded"])

    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_start, initargs=(str(path),)) as pool:
        tick, kept = time.time(), {}
        jobs = [("choice", b, f, float(s), "0") for b in BLOCKS for s in scales for f in range(len(folds))]
        for (_, block, fold, scale, _), out, _ in pool.map(_fit, jobs):
            kept[block, f"{scale:g}", fold] = out
        for block in BLOCKS:
            scores = {s: score([kept[block, s, f] for f in range(len(folds))]) for s in scales}
            chosen[block] = {"phi": float(plan.choose_option(scores, scales)), "phi_scores": scores}
        seconds["phi_choice"], tick = time.time() - tick, time.time()
        log(f"phi scales { {b: c['phi'] for b, c in chosen.items()} } in {seconds['phi_choice']:.0f}s")
        # Option "0" is the phi fit that was just chosen.
        got = {(b, "0", f): kept[b, f"{chosen[b]['phi']:g}", f] for b in BLOCKS for f in range(len(folds))}
        jobs = [("choice", b, f, chosen[b]["phi"], o) for b in BLOCKS for o in options[1:] for f in range(len(folds))]
        for (_, block, fold, _, option), out, _ in pool.map(_fit, jobs):
            got[block, option, fold] = out
        for block in BLOCKS:
            scores = {o: score([got[block, o, f] for f in range(len(folds))]) for o in options}
            chosen[block] |= {"psi": plan.choose_option(scores, options), "psi_scores": scores}
        seconds["psi_choice"], tick = time.time() - tick, time.time()
        log(f"psi options { {b: c['psi'] for b, c in chosen.items()} } in {seconds['psi_choice']:.0f}s")
        inner_count, results = len(splits(state, "heads")), {}
        jobs = [("heads", b, s, chosen[b]["phi"], chosen[b]["psi"]) for b in BLOCKS for s in ("outer", *range(inner_count))]
        for (_, _, split, _, _), out, _ in pool.map(_fit, jobs):
            results[split] = out if split not in results else results[split].merge(out, on=KEYS, validate="one_to_one")
        seconds["heads"] = time.time() - tick
        log(f"FRT heads in {seconds['heads']:.0f}s")
    path.unlink()
    return chosen, pd.concat([results[s] for s in range(inner_count)], ignore_index=True), results["outer"], seconds


def predict(votes, bundle, test, looks, query, phi, psi, cfg, cfg51, track1, kernel, scratch, workers, log=print):
    """K1' of row FRT on ``query`` (painting, language). ``bundle``: the EXP-046 bundle, read for its train features and
    correction recipe only. ``test``: the four feature frames of the query paintings. ``looks``: the seven-look V2 of
    all paintings. ``phi`` and ``psi``: frames of all paintings."""
    meta, _, _, train = bundle
    if set(train[plan46.ARM].index) & set(query.painting):
        raise ValueError("A requested painting ID is also a training painting")
    pairs = votes.loc[votes.n.ge(MIN_ANNOTATORS), [*KEYS, "k", "n"]].sort_values(KEYS, ignore_index=True)
    if set(pairs.painting) != set(train[plan46.ARM].index):
        raise ValueError("The votes and the ABC bundle hold different training paintings")
    features = {n: pd.concat([train[n], test[n].astype(train[n].dtypes.iloc[0])]) for n in train}
    everyone = features[plan46.ARM].index
    keys = query[KEYS].sort_values(KEYS, ignore_index=True)
    state = {"train": pairs, "table": votes, "query": keys, "cfg": cfg, "track1": track1, "kernel": kernel,
             "features": {plan.LOOKS: looks.loc[everyone], **{e: features[e] for e in ENCODERS}},
             "phi": phi.loc[everyone], "psi": {k: v.loc[everyone] for k, v in psi.items()}}
    chosen, inner, outer, seconds = frt_heads(state, scratch, workers, log)
    k1 = plan.corrected(pairs, inner, outer, science.spaces(features, plan46.K1)["K1"],
                        plan51.correction_rule(meta["neighborhood"], cfg51, "NE"), ROW)
    return k1, {"choices": chosen, "seconds": seconds}
