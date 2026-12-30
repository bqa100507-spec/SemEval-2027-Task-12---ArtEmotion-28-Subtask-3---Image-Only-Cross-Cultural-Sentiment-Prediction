"""ST2-001 study code: data, reveal simulation, scoring, systems S0-S5, cross-validation and the final fit."""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import core
from .core import INDEX, LANGUAGES
from .official import scoring

POSITIVE = {"amusement", "awe", "contentment", "excitement"}
NEGATIVE = {"anger", "disgust", "fear", "sadness"}
SIZE = len(LANGUAGES)


# ---------------------------------------------------------------- data

def eligible_cells(annotations, split):
    """k positive of n binary annotators per painting and language, n >= 5."""
    frame = annotations[(annotations.split == split) & annotations.emotion.isin(POSITIVE | NEGATIVE)]
    grouped = frame.emotion.isin(POSITIVE).groupby([frame.painting, frame.language]).agg(["sum", "size"]).reset_index()
    grouped.columns = ["painting", "language", "k", "n"]
    return grouped[grouped.n >= core.MIN_ANNOTATORS].reset_index(drop=True)


class Data:
    """Paintings x languages arrays. ``x`` is the share as the official file prints it (six decimals) and ``shown_n``
    the count inferred from it, which is all a test-time system knows; ``k`` and ``n`` are the true counts."""

    def __init__(self, cells, folds=None, st3=None):
        self.paintings = sorted(set(cells.painting))
        row = {p: i for i, p in enumerate(self.paintings)}
        shape = (len(self.paintings), SIZE)
        self.k, self.n = np.zeros(shape), np.zeros(shape)
        at = cells.painting.map(row).to_numpy(), cells.language.map(INDEX).to_numpy()
        self.k[at], self.n[at] = cells.k, cells.n
        self.seen = self.n > 0
        self.x = np.where(self.seen, np.round(self.k / np.maximum(self.n, 1), 6), 0.)
        self.shown_n = np.where(self.seen, core.infer_counts(self.x), 0)
        self.fold = np.array([folds[p] for p in self.paintings]) if folds is not None else np.zeros(shape[0], int)
        self.st3 = None
        if st3 is not None:
            self.st3 = np.full(shape, np.nan)
            use = st3[st3.painting.isin(row)]
            self.st3[use.painting.map(row).to_numpy(), use.language.map(INDEX).to_numpy()] = core.clip(use.p)
            if np.isnan(self.st3[self.seen]).any():
                raise ValueError("ST3 predictions do not cover every eligible cell")


def join(*parts):
    """Stack several Data objects (used for train + val)."""
    out = object.__new__(Data)
    out.paintings = sum((p.paintings for p in parts), [])
    if len(set(out.paintings)) != len(out.paintings):
        raise ValueError("A painting is in two parts")
    for name in ("k", "n", "seen", "x", "shown_n", "fold", "st3"):
        values = [getattr(p, name) for p in parts]
        setattr(out, name, None if any(v is None for v in values) else np.concatenate(values))
    return out


# ---------------------------------------------------------------- reveal simulation

def symmetric(weights, size):
    """Table t[i, j]: elementary symmetric polynomial of degree j over weights[i:]."""
    table = np.zeros((len(weights) + 1, size + 1))
    table[len(weights), 0] = 1
    for i in range(len(weights) - 1, -1, -1):
        table[i] = table[i + 1]
        table[i, 1:] += weights[i] * table[i + 1, :-1]
    return table


def draw_subset(weights, size, rng):
    """A subset of ``size`` items with probability proportional to the product of its weights."""
    table, chosen, left = symmetric(weights, size), np.zeros(len(weights), dtype=bool), size
    for i, w in enumerate(weights):
        if left and rng.random() < w * table[i + 1, left - 1] / table[i, left]:
            chosen[i], left = True, left - 1
    return chosen


def fit_propensity(patterns, ridge=1.):
    """Log-weights per language from (languages, revealed flags) of the official input, by penalised likelihood.
    Reads only which languages are revealed, never a target value."""
    from scipy.optimize import minimize

    count, groups = np.zeros(SIZE), {}
    for languages, revealed in patterns:
        count[languages[revealed]] += 1
        key = tuple(languages), int(revealed.sum())
        groups[key] = groups.get(key, 0) + 1

    def objective(theta):
        value = ridge / 2 * theta @ theta - count @ theta
        for (languages, size), times in groups.items():
            value += times * np.log(symmetric(np.exp(theta[list(languages)]), size)[0, -1])
        return value
    return minimize(objective, np.zeros(SIZE), method="L-BFGS-B").x


def official_patterns(test):
    out = []
    for _, rows in test.groupby("painting"):
        source, target = set(rows.source_language), set(rows.target_language)
        languages = np.array(sorted(INDEX[l] for l in source | target))
        out.append((languages, np.array([LANGUAGES[i] in source for i in languages])))
    return out


def simulate(data, propensity, draws, seed):
    """draws x paintings x languages. As in the official input, floor(L/2) of the L eligible languages are revealed."""
    out = np.zeros((draws, *data.seen.shape), dtype=bool)
    for i, painting in enumerate(data.paintings):
        languages = np.flatnonzero(data.seen[i])
        # The stream depends on the painting alone, so no fold or row order changes a draw.
        rng = np.random.default_rng([seed, *painting.encode("utf-8")])
        for d in range(draws):
            out[d, i, languages] = draw_subset(np.exp(propensity[languages]), len(languages) // 2, rng)
    return out


# ---------------------------------------------------------------- scoring

def losses(q, k, n):
    """Bits per annotator, clipped like the scorer. ``q`` may carry extra leading or source axes."""
    q = core.clip(q)
    return -(k * np.log2(q) + (n - k) * np.log2(1 - q)) / np.maximum(n, 1)


def macro(loss, revealed, hidden, weight=None):
    """The official hierarchical mean for one draw. ``loss`` is paintings x targets, or paintings x sources x targets.
    ``weight`` holds painting multiplicities for the bootstrap."""
    r = revealed.astype(float) if weight is None else revealed * weight[:, None]
    h = hidden.astype(float)
    count = r.T @ h
    total = r.T @ (np.where(hidden, loss, 0.)) if loss.ndim == 2 else np.einsum(
        "ps,pst->st", r, np.where(hidden[:, None, :], loss, 0.))
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    partners = (count > 0).sum(0)
    active = revealed.any(1) if weight is None else revealed.any(1) & (weight > 0)
    ranked = (partners >= scoring.MIN_ELIGIBLE_PAIRS) & (hidden[active].sum(0) >= scoring.MIN_TARGET_PAINTINGS)
    return float((mean.sum(0)[ranked] / partners[ranked]).mean()) if ranked.any() else float("nan")


def official(triples, gold):
    """Run the unmodified organizer scorer. ``triples`` has the submission columns, ``gold`` the reference columns."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for part in ("res", "ref"):
            (folder / part).mkdir()
        triples.to_csv(folder / "res/predictions.csv", index=False)
        triples[core.KEYS].to_csv(folder / "ref/triples.csv", index=False)
        gold.to_csv(folder / "ref/reference.csv", index=False)
        import sys
        saved, sys.argv = sys.argv, ["scoring.py", str(folder), str(folder / "out")]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                scoring.main()
        finally:
            sys.argv = saved
        html = (folder / "out/detailed_results.html").read_text(encoding="utf-8")
        return json.loads((folder / "out/scores.json").read_text(encoding="utf-8")) | {"html": html}


def triples_of(data, revealed, q, rows=None, hidden=None):
    """Submission-format rows of one draw. ``q``: paintings x targets or paintings x sources x targets."""
    hidden = data.seen & ~revealed if hidden is None else hidden
    keep = np.ones(len(data.paintings), dtype=bool) if rows is None else rows
    p, s, t = np.nonzero(revealed[:, :, None] & hidden[:, None, :] & keep[:, None, None])
    names = np.array(LANGUAGES)
    value = q[p, t] if q.ndim == 2 else q[p, s, t]
    return pd.DataFrame({"painting": np.array(data.paintings, dtype=object)[p], "source_language": names[s],
                         "target_language": names[t], "p_positive": np.round(core.clip(value), 6)})


def reference_of(data):
    p, l = np.nonzero(data.seen)
    return pd.DataFrame({"painting": np.array(data.paintings, dtype=object)[p], "language": np.array(LANGUAGES)[l],
                         "p_positive": data.x[p, l], "n_annotators": data.n[p, l].astype(int),
                         "n_positive": data.k[p, l].astype(int)})


# ---------------------------------------------------------------- systems

def language_prior(data, train):
    k, n = data.k[train].sum(0), data.n[train].sum(0)
    overall = k.sum() / n.sum()
    return np.divide(k, n, out=np.full(SIZE, overall), where=n > 0)


def fit_blend(data, train):
    """S0, the official baseline: one weight, chosen on every ordered training pair by plain mean loss."""
    prior, best = language_prior(data, train), None
    for w in np.linspace(0, 1, 21):
        q = w * (data.k / np.maximum(data.n, 1))[train][:, :, None] + (1 - w) * prior
        loss = losses(q, data.k[train][:, None, :], data.n[train][:, None, :])
        pairs = data.seen[train][:, :, None] & data.seen[train][:, None, :] & ~np.eye(SIZE, dtype=bool)
        value = loss[pairs].mean()
        if best is None or value < best[0]:
            best = value, w
    return {"w": float(best[1]), "prior": prior}


def predict_blend(fit, data, revealed):
    return fit["w"] * data.x[:, :, None] + (1 - fit["w"]) * fit["prior"][None, None, :]


def mean_revealed(data, revealed):
    count = revealed.sum(-1)
    return np.divide((data.x * revealed).sum(-1), count, out=np.zeros(count.shape), where=count > 0), count


def predict_copy(tau, prior, data, revealed):
    """S1: mean revealed share, weight R/(R + tau), toward the target prior."""
    mean, count = mean_revealed(data, revealed)
    w = (count / np.maximum(count + tau, 1e-9))[..., None]
    return w * mean[..., None] + (1 - w) * prior


def score(data, revealed, q, rows, drop=None):
    """Mean over draws of the official metric on the paintings ``rows``. ``drop`` lists targets that are not scored."""
    hidden = data.seen & ~revealed
    if drop is not None:
        hidden = hidden & ~drop
    out = []
    for d in range(len(revealed)):
        q_d = q[d][rows]
        k, n = (data.k[rows], data.n[rows]) if q_d.ndim == 2 else (data.k[rows][:, None, :], data.n[rows][:, None, :])
        out.append(macro(losses(q_d, k, n), revealed[d][rows], hidden[d][rows]))
    return float(np.mean(out))


def kriging_mean(data, train, system):
    return np.tile(language_prior(data, train), (len(data.paintings), 1)) if system == "S3" else data.st3


def fit_sigma(data, train, system, kappa):
    mean = kriging_mean(data, train, system)
    seen = data.seen[train]
    m = np.where(seen, mean[train], .5)
    share = data.k[train] / np.maximum(data.n[train], 1)
    return core.covariance(np.where(seen, share - m, 0.), m, data.n[train], kappa)


def predict_kriging(data, train, revealed, system, kappa, rows):
    """draws x paintings x languages; only ``rows`` are filled."""
    sigma, mean = fit_sigma(data, train, system, kappa), kriging_mean(data, train, system)
    out = np.full(revealed.shape, np.nan)
    for d in range(len(revealed)):
        out[d][rows] = core.krige(sigma, np.where(np.isnan(mean[rows]), .5, mean[rows]), data.x[rows],
                                  data.shown_n[rows], revealed[d][rows])
    return out


def cross_predict(data, train, revealed, system, kappa):
    """Predictions for the training paintings, each from a covariance (and prior) fitted without its own fold.
    Paintings with fold 0 always train and are never predicted."""
    out = np.full(revealed.shape, np.nan)
    for fold in np.unique(data.fold[train & (data.fold > 0)]):
        held = train & (data.fold == fold)
        out[:, held] = predict_kriging(data, train & ~held, revealed, system, kappa, held)[:, held]
    return out


def choose_kappa(data, train, revealed, system, grid, drop=None):
    """Smallest cross-validated loss inside ``train``. Also returns the out-of-fold predictions of the winner."""
    rows, best, table = train & (data.fold > 0), None, {}
    for kappa in grid:
        q = cross_predict(data, train, revealed, system, kappa)
        table[str(kappa)] = value = score(data, revealed, q, rows, drop)
        if best is None or value < best[0]:
            best = value, kappa, q
    return best[1], best[2], table


def fit_table(data, q, revealed, rows, ridge, drop=None):
    """S5 table, languages x (offset, temperature). Draws share the weight of one painting."""
    table = np.tile([0., 1.], (SIZE, 1))
    hidden = (data.seen & ~revealed)[:, rows]
    for l in range(SIZE):
        if drop is not None and drop[l]:
            continue
        d, p = np.nonzero(hidden[:, :, l])
        table[l] = core.calibrate(core.logit(q[:, rows][d, p, l]), data.k[rows][p, l], data.n[rows][p, l],
                                  np.full(len(d), 1 / len(revealed)), ridge)
    return table


def choose_ridge(data, q, revealed, rows, grid, drop=None):
    """Cross-fit the table over the folds of ``rows`` for each ridge. Returns ridge, cross-fitted predictions, table."""
    best, table = None, {}
    for ridge in grid:
        out = np.full(q.shape, np.nan)
        for fold in np.unique(data.fold[rows]):
            held = rows & (data.fold == fold)
            fitted = fit_table(data, q, revealed, rows & ~held, ridge, drop)
            out[:, held] = core.apply_calibration(q[:, held], fitted)
        table[str(ridge)] = value = score(data, revealed, out, rows, drop)
        if best is None or value < best[0]:
            best = value, ridge, out
    return best[1], best[2], table


def fit_multi_source(data, train, seed=0):
    """Port of the organizer's no-image "multi-source" logistic regression (S0m): their features, random splits and
    settings, in their random order."""
    from sklearn.linear_model import LogisticRegression
    prior = language_prior(data, train)
    used = np.flatnonzero(data.seen[train].any(0))
    rng, rows = np.random.default_rng(seed), []
    share = data.k / np.maximum(data.n, 1)
    for i in np.flatnonzero(train):
        languages = [LANGUAGES[l] for l in np.flatnonzero(data.seen[i])]
        if len(languages) < 2:
            continue
        for _ in range(5):
            order = rng.permutation(languages)
            cut = len(order) // 2
            revealed = np.zeros(SIZE, dtype=bool)
            revealed[[INDEX[l] for l in order[:cut]]] = True
            rows += [(share[i], revealed, INDEX[t], data.k[i, INDEX[t]], data.n[i, INDEX[t]]) for t in order[cut:]]
    x = multi_features(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]),
                       np.array([r[2] for r in rows]), prior, used)
    k, n = np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
    model = LogisticRegression(C=1., max_iter=5000).fit(
        np.vstack([x, x]), np.r_[np.ones(len(x)), np.zeros(len(x))], sample_weight=np.r_[k, n - k])
    return {"model": model, "prior": prior, "used": used}


def multi_features(share, revealed, target, prior, used):
    onehot = np.eye(SIZE)[target]
    centred = np.where(revealed, share - prior, 0.)
    mean = centred.sum(1) / np.maximum(revealed.sum(1), 1)
    return np.hstack([part[:, used] for part in (onehot, revealed.astype(float), centred, onehot * mean[:, None])])


def predict_multi(fit, data, revealed, rows):
    out = np.full(revealed.shape, np.nan)
    for d in range(len(revealed)):
        p, t = np.nonzero(data.seen & ~revealed[d] & rows[:, None])
        out[d, p, t] = fit["model"].predict_proba(
            multi_features(data.x[p], revealed[d][p], t, fit["prior"], fit["used"]))[:, 1]
    return out


# ---------------------------------------------------------------- protocol

def choose_tau(data, train, revealed, grid, drop=None):
    prior = language_prior(data, train)
    return min(grid, key=lambda tau: score(data, revealed, predict_copy(tau, prior, data, revealed), train, drop))


def fit_predict(data, train, revealed, target, target_revealed, config, drop=None):
    """Fit every system on the paintings ``train`` of ``data`` and predict every painting of ``target``.
    Everything learned, hyperparameters included, comes from ``train`` only. Without ST3 predictions: S0, S0m, S1, S3."""
    everything, info = np.ones(len(target.paintings), dtype=bool), {}
    blend = fit_blend(data, train)
    q = {"S0": np.stack([predict_blend(blend, target, r) for r in target_revealed])}
    multi = fit_multi_source(data, train)
    q["S0m"] = predict_multi(multi, target, target_revealed, everything)
    prior = language_prior(data, train)
    tau = choose_tau(data, train, revealed, config["tau_grid"], drop)
    q["S1"] = predict_copy(tau, prior, target, target_revealed)
    info |= {"S0_w": blend["w"], "S1_tau": tau, "prior": prior.tolist()}
    if data.st3 is not None:
        q["S2"] = np.tile(target.st3, (len(target_revealed), 1, 1))
    for system in ("S3",) if data.st3 is None else ("S3", "S4"):
        kappa, inner, table = choose_kappa(data, train, revealed, system, config["kappa_grid"], drop)
        sigma = fit_sigma(data, train, system, kappa)
        mean = np.tile(prior, (len(everything), 1)) if system == "S3" else np.where(
            np.isnan(target.st3), .5, target.st3)
        q[system] = np.stack([core.krige(sigma, mean, target.x, target.shown_n, r) for r in target_revealed])
        info[system] = {"kappa": kappa, "inner": table, "sigma": sigma.tolist()}
    if data.st3 is None:
        return q, info
    rows = train & (data.fold > 0)
    ridge, _, table = choose_ridge(data, inner, revealed, rows, config["ridge_grid"], drop)
    calibration = fit_table(data, inner, revealed, rows, ridge, drop)
    q["S5"] = core.apply_calibration(q["S4"], calibration)
    info["S5"] = {"ridge": ridge, "inner": table, "table": calibration.tolist()}
    return q, info


def final_model(data_s3, data_s4, propensity, config, selected, identity):
    """The January parameters. S3 may use paintings without ST3 predictions; S4 and S5 may not."""
    model = {"id": identity, "selected": selected, "languages": LANGUAGES}
    for system, data in (("S3", data_s3), ("S4", data_s4)):
        revealed, train = simulate(data, propensity, config["draws"], config["seed"]), np.ones(len(data.paintings), bool)
        kappa, inner, table = choose_kappa(data, train, revealed, system, config["kappa_grid"])
        model[system] = {"kappa": kappa, "cv": table, "paintings": len(data.paintings),
                         "sigma": np.round(fit_sigma(data, train, system, kappa), 10).tolist()}
    model["S3"]["prior"] = np.round(language_prior(data_s3, np.ones(len(data_s3.paintings), bool)), 10).tolist()
    ridge, _, table = choose_ridge(data, inner, revealed, train, config["ridge_grid"])
    model["S5"] = {"ridge": ridge, "cv": table,
                   "table": np.round(fit_table(data, inner, revealed, train, ridge), 10).tolist()}
    return model
