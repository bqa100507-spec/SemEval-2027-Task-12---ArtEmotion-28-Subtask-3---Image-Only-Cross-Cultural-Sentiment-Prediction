"""ST2-002 fitting: covariance with precision weights, joint option choice, ensemble, bootstrap and the frozen rule."""
import itertools

import numpy as np
from scipy.optimize import minimize

from . import blend, core, study
from .core import LANGUAGES

SIZE = len(LANGUAGES)


class Cells(study.Data):
    """The n >= 5 arrays of ST2-001 plus every pair with n >= 1 (``k1``, ``n1``) and ST3 means under two names."""

    def __init__(self, cells, folds, means):
        kept = cells[cells.n >= core.MIN_ANNOTATORS]
        super().__init__(kept, folds, means["NE"])
        row, shape = {p: i for i, p in enumerate(self.paintings)}, self.k.shape
        cells = cells[cells.painting.isin(row)]
        at = cells.painting.map(row).to_numpy(), cells.language.map(core.INDEX).to_numpy()
        self.k1, self.n1, self.mean = np.zeros(shape), np.zeros(shape), {}
        self.k1[at], self.n1[at] = cells.k, cells.n
        for name, frame in means.items():
            value, use = np.full(shape, np.nan), frame[frame.painting.isin(row)]
            value[use.painting.map(row).to_numpy(), use.language.map(core.INDEX).to_numpy()] = core.clip(use.p)
            if np.isnan(value[self.n1 > 0]).any():
                raise ValueError(f"{name} does not cover every annotated pair")
            self.mean[name] = value


def join(a, b):
    out = study.join(a, b)
    out.__class__ = Cells
    for name in ("k1", "n1"):
        setattr(out, name, np.concatenate([getattr(a, name), getattr(b, name)]))
    out.mean = {k: np.concatenate([a.mean[k], b.mean[k]]) for k in a.mean}
    return out


# ---------------------------------------------------------------- covariance

def moments(k, n, mean, eligible, gamma, weighted):
    """Everything about the residuals that does not depend on kappa."""
    seen = n > 0 if weighted else eligible
    n = np.where(seen, n, 0)
    m, share = np.where(seen, mean, .5), k / np.maximum(n, 1)
    s = blend.spread(m, gamma)
    e, inverse = np.where(seen, (share - m) / s, 0.), np.where(seen, 1 / np.maximum(n, 1), 0.)
    vote = np.where(seen, m * (1 - m) / s ** 2, 0.)
    w, h = seen.astype(float), 1.
    excess, information = e ** 2 - vote * inverse, seen - inverse
    if weighted:
        old = eligible & seen
        v0 = max((excess * old).sum() / (information * old).sum(), 1e-4)
        w = np.where(seen, (v0 + vote / 5) / (v0 + vote * inverse), 0.)
        h = information / .8
    each = w ** 2 * h if weighted else w
    top, bottom = (each * excess).sum(0) if weighted else excess.sum(0), (each * information).sum(0)
    count = (each * h).sum(0) if weighted else seen.sum(0).astype(float)
    we = w * e
    return top, bottom, count, w.T @ w, we.T @ we


def covariance(parts, kappa):
    """The shrinkage and projection of ``core.covariance``."""
    top, bottom, count, both, cross = parts
    common = max(top.sum() / bottom.sum(), 1e-4)
    raw = np.divide(top, bottom, out=np.full(len(top), common), where=bottom > 0)
    variance = np.maximum((count * raw + kappa * common) / (count + kappa), .1 * common)
    scale = np.sqrt(np.outer(variance, variance))
    off = ~np.eye(len(top), dtype=bool)
    rho = float(np.clip(cross[off].sum() / (both * scale)[off].sum(), 0., .99))
    sigma = (cross + kappa * rho * scale) / (both + kappa)
    sigma[~off] = variance
    values, vectors = np.linalg.eigh((sigma + sigma.T) / 2)
    return (vectors * np.maximum(values, 1e-6)) @ vectors.T


def mean_of(data, train, name):
    if name == "S3":
        return np.tile(study.language_prior(data, train), (len(data.paintings), 1))
    return data.mean[name]


def parts_of(data, train, name, options):
    weighted = options["A"] == "weighted"
    k, n = (data.k1, data.n1) if weighted else (data.k, data.n)
    return moments(k[train], n[train], mean_of(data, train, name)[train], data.seen[train], options["gamma"], weighted)


def predict_kriging(data, train, revealed, name, options, kappa, rows, variance=False):
    """draws x paintings x languages, filled on ``rows`` (and the posterior variance on request)."""
    sigma, mean = covariance(parts_of(data, train, name, options), kappa), mean_of(data, train, name)
    out, var = np.full(revealed.shape, np.nan), np.full(revealed.shape, np.nan)
    use = np.where(np.isnan(mean[rows]), .5, mean[rows])
    for d in range(len(revealed)):
        got = blend.krige(sigma, use, data.x[rows], data.shown_n[rows], revealed[d][rows], options, variance)
        out[d][rows], var[d][rows] = got if variance else (got, np.nan)
    return (out, var) if variance else out


# ---------------------------------------------------------------- option choice

def grid(config, letters):
    """Options in tie order: the current value of every arm first."""
    arms = config["arms"]
    a = arms["A"]["options"] if "A" in letters else ["current"]
    b = arms["B"]["options"] if "B" in letters else [0]
    c = [1]
    if "C" in letters:
        c = sorted(arms["C"]["options"], key=lambda v: (abs(np.log(v)), v))
    pairs = sorted(itertools.product(c, c), key=lambda p: abs(np.log(p[0])) + abs(np.log(p[1])))
    return [{"A": x, "gamma": g, "c_main": m, "c_other": o} for x in a for g in b for m, o in pairs]


def cell_weights(data, revealed, rows, drop=None):
    """W with score(q) = sum W * losses(q): the official macro average is linear in the cell losses of a fixed set."""
    hidden, out = data.seen & ~revealed & rows[:, None], np.zeros(revealed.shape)
    if drop is not None:
        hidden = hidden & ~drop
    for d in range(len(revealed)):
        r, h = (revealed[d] & rows[:, None]).astype(float), hidden[d].astype(float)
        count, active = r.T @ h, r.any(1)
        partners = (count > 0).sum(0)
        ranked = (partners >= study.scoring.MIN_ELIGIBLE_PAIRS) & (
            hidden[d][active].sum(0) >= study.scoring.MIN_TARGET_PAINTINGS)
        each = np.divide(1., count * partners, out=np.zeros_like(count), where=(count > 0) & ranked)
        out[d] = (r @ each) * h / max(ranked.sum(), 1) / len(revealed)
    return out


def tables(data, train, revealed, drop, options, kappas, names=("NE",)):
    """{(mean, options, kappa): cross-fitted loss on ``train``}. Each painting is predicted without its own fold."""
    weight, out = cell_weights(data, revealed, train, drop), {}
    for fold in np.unique(data.fold[train]):
        held = train & (data.fold == fold)
        w = weight[:, held]
        shown = revealed[:, held].reshape(-1, SIZE)
        x, n = np.tile(data.x[held], (len(revealed), 1)), np.tile(data.shown_n[held], (len(revealed), 1))
        k, m = data.k[held], data.n[held]
        for name in names:
            mean = mean_of(data, train & ~held, name)
            mean = np.tile(np.where(np.isnan(mean[held]), .5, mean[held]), (len(revealed), 1))
            stored = {}
            for i, o in enumerate(options):
                at = o["A"], o["gamma"]
                if at not in stored:
                    parts = parts_of(data, train & ~held, name, o)
                    stored[at] = [covariance(parts, kappa) for kappa in kappas]
                for kappa, sigma in zip(kappas, stored[at]):
                    q = blend.krige(sigma, mean, x, n, shown, o).reshape(w.shape)
                    out[name, i, kappa] = out.get((name, i, kappa), 0.) + float((w * study.losses(q, k, m)).sum())
    return out


def best(table, name, count, kappas, allowed=None):
    """(loss, option index, kappa); ties go to the earlier option, then to the smaller kappa."""
    return min(((table[name, i, kappa], i, kappa) for i in range(count) if allowed is None or i in allowed
                for kappa in kappas), key=lambda v: v[0])


# ---------------------------------------------------------------- arm D

def scored_cells(data, revealed, rows, drop):
    hidden = data.seen & ~revealed & rows[:, None]
    hidden &= revealed.any(-1)[..., None]
    if drop is not None:
        hidden &= ~drop
    return np.nonzero(hidden)


def fit_learner(offset, x, language, k, n, weight, ridge):
    """Ridge logistic on standardized features and language intercepts, with the kriging logit as offset."""
    mean, sd = x.mean(0), np.maximum(x.std(0), 1e-9)
    design = np.hstack([(x - mean) / sd, np.eye(SIZE)[language]])
    beta = np.zeros(design.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-(offset + design @ beta)))
        gradient = design.T @ (weight * (n * p - k)) + ridge * beta
        hessian = (design * (weight * n * p * (1 - p))[:, None]).T @ design + ridge * np.eye(len(beta))
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.abs(step).max() < 1e-10:
            break
    return {"mean": mean.tolist(), "sd": sd.tolist(), "coef": beta[:x.shape[1]].tolist(), "languages": beta[x.shape[1]:].tolist()}


def fit_weights(z, k, n, weight, strength):
    """Simplex weights; ``z`` cells x members in logits, kriging first."""
    start = np.eye(z.shape[1])[0]
    if strength == "only":
        return start
    total = (weight * n).sum()

    def loss(w):
        eta = z @ w
        p = 1 / (1 + np.exp(-eta))
        value = (weight * (n * np.logaddexp(0, eta) - k * eta)).sum() + strength / 2 * ((w - start) ** 2).sum()
        return value / total, (z.T @ (weight * (n * p - k)) + strength * (w - start)) / total

    found = minimize(loss, .8 * start + .2 / len(start), jac=True, method="SLSQP", bounds=[(0, 1)] * len(start),
                     constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(len(w))},
                     options={"ftol": 1e-13, "maxiter": 500})
    w = np.maximum(found.x, 0)
    w = np.where(w < 1e-9, 0, w) / np.where(w < 1e-9, 0, w).sum()
    if not found.success or loss(w)[0] > loss(start)[0] + 1e-9:
        raise RuntimeError(f"The ensemble weights did not converge: {found.message}")
    return w


def fit_multi(data, train):
    fit = study.fit_multi_source(data, train)
    return {"used": fit["used"].tolist(), "prior": fit["prior"].tolist(), "coef": fit["model"].coef_[0].tolist(),
            "intercept": float(fit["model"].intercept_[0])}


def cross_multi(data, train, revealed, multi):
    out = np.full(revealed.shape, np.nan)
    for fold in np.unique(data.fold[train]):
        held = train & (data.fold == fold)
        member = multi(train & ~held)
        for d in range(len(revealed)):
            out[d][held] = blend.multi_source(member, data.x[held], revealed[d][held])
    return out


def cross_fit(data, rows, fit, apply, shape):
    """Out-of-fold predictions over the folds of ``rows``: fit(train mask) -> parameters, apply(parameters, held mask)."""
    out = np.full(shape, np.nan)
    for fold in np.unique(data.fold[rows]):
        held = rows & (data.fold == fold)
        out[:, held] = apply(fit(rows & ~held), held)
    return out


def fit_ensemble(data, train, revealed, drop, options, kappas, config, multi):
    """Arm D for one row. ``kappas``: the kappa of each mean. Everything is learned on cross-fitted predictions."""
    inner = {}
    for name in ("NE", "S3", "ABC"):
        q = np.full(revealed.shape, np.nan)
        v = q.copy()
        for fold in np.unique(data.fold[train]):
            held = train & (data.fold == fold)
            got = predict_kriging(data, train & ~held, revealed, name, options, kappas[name], held, True)
            q[:, held], v[:, held] = got[0][:, held], got[1][:, held]
        inner[name], inner[name + "_variance"] = q, v
    mean = np.where(np.isnan(data.mean["NE"]), .5, data.mean["NE"])
    features = np.stack([blend.learner_features(mean, data.x, revealed[d], inner["NE_variance"][d])
                         for d in range(len(revealed))])
    share = 1 / len(revealed)

    def learn(ridge):
        def fit(rows):
            d, p, t = scored_cells(data, revealed, rows, drop)
            return fit_learner(core.logit(inner["NE"][d, p, t]), features[d, p, t], t, data.k[p, t], data.n[p, t],
                               np.full(len(d), share), ridge)
        return fit

    def use(member, held):
        return blend.learner(member, inner["NE"][:, held], features[:, held])

    weight, table = cell_weights(data, revealed, train, drop)[:, train], {}
    k, n = data.k[train], data.n[train]

    def value(q):
        return float((weight * study.losses(np.where(np.isnan(q[:, train]), .5, q[:, train]), k, n)).sum())

    found = None
    for ridge in config["ridge_grid"]:
        q = cross_fit(data, train, learn(ridge), use, revealed.shape)
        table[str(ridge)] = value(q)
        if found is None or table[str(ridge)] < found[0]:
            found = table[str(ridge)], ridge, q
    ridge, members = found[1], [inner["NE"], inner["S3"], inner["ABC"], cross_multi(data, train, revealed, multi), found[2]]
    z = np.stack([core.logit(np.where(np.isnan(q), .5, q)) for q in members], axis=-1)

    def weigh(strength):
        def fit(rows):
            d, p, t = scored_cells(data, revealed, rows, drop)
            return fit_weights(z[d, p, t], data.k[p, t], data.n[p, t], np.full(len(d), share), strength)
        return fit

    strengths, found = {}, None
    for strength in config["strengths"]:
        q = cross_fit(data, train, weigh(strength), lambda w, held: 1 / (1 + np.exp(-(z[:, held] @ w))), revealed.shape)
        strengths[str(strength)] = value(q)
        if found is None or strengths[str(strength)] < found[0]:
            found = strengths[str(strength)], strength
    return {"weights": weigh(found[1])(train).tolist(), "strength": found[1], "strength_cv": strengths, "ridge": ridge,
            "ridge_cv": table, "learner": learn(ridge)(train), "S0m": multi(train)}


# ---------------------------------------------------------------- one fitted row

def fit_rows(data, train, revealed, drop, config, base, rows):
    """{row: model} for S4N, S4 and every wanted row, fitted on the paintings ``train`` only."""
    options, kappas, cache = grid(config, "ABC"), base["kappa_grid"], {}
    table = tables(data, train, revealed, drop, options, kappas)

    def multi(mask):
        key = mask.tobytes()
        if key not in cache:
            cache[key] = fit_multi(data, mask)
        return cache[key]

    def allowed(letters):
        return {options.index(o) for o in grid(config, letters)}

    def model(name, mean, index, kappa, cv):
        o = options[index]
        return {"id": f"ST2-002 {name}", "selected": name, "label": blend.RESEARCH, "languages": LANGUAGES, "options": o,
                "mean": mean, "kappa": kappa, "cv": cv, "paintings": int(train.sum()),
                "sigma": covariance(parts_of(data, train, mean, o), kappa).tolist(), "D": None}

    loss, index, kappa = best(table, "NE", 1, kappas)
    out = {"S4N": model("S4N", "NE", index, kappa, loss)}
    other = tables(data, train, revealed, drop, options[:1], kappas, ("ABC", "S3"))
    loss, _, kappa = best(other, "ABC", 1, kappas)
    out["S4"] = model("S4", "ABC", 0, kappa, loss)
    for name in rows:
        loss, index, kappa = best(table, "NE", len(options), kappas, allowed(name))
        out[name] = model(name, "NE", index, kappa, loss)
        if "D" in name:
            o, chosen = options[index], {"NE": kappa}
            mine = tables(data, train, revealed, drop, [o], kappas, ("ABC", "S3"))
            for mean in ("S3", "ABC"):
                chosen[mean] = best(mine, mean, 1, kappas)[2]
            part = fit_ensemble(data, train, revealed, drop, o, chosen, config["arms"]["D"], multi)
            part |= {m: {"kappa": chosen[m], "sigma": covariance(parts_of(data, train, m, o), chosen[m]).tolist()}
                     for m in ("S3", "ABC")}
            part["S3"]["prior"] = study.language_prior(data, train).tolist()
            out[name]["D"] = part
    return out


def predict(model, data, revealed, rows):
    """draws x paintings x languages for the paintings ``rows`` of any Cells object."""
    out = np.full(revealed.shape, np.nan)
    mean = data.mean[model["mean"]][rows]
    for d in range(len(revealed)):
        out[d][rows] = blend.predict_arrays(model, data.x[rows], data.shown_n[rows], revealed[d][rows], mean,
                                            data.mean["ABC"][rows])
    return out


# ---------------------------------------------------------------- bootstrap and rule

def bootstrap(data, revealed, q, rows, drop, replicates, seed, chunk=500):
    """replicates x systems: the official metric on resampled paintings, averaged over draws. Same draws for all."""
    keep, names = np.flatnonzero(rows), list(q)
    k, n = data.k[keep], data.n[keep]
    losses = {s: np.where(np.isnan(q[s][:, keep]), 0., study.losses(np.where(np.isnan(q[s][:, keep]), .5, q[s][:, keep]), k, n))
              for s in names}
    out, rng = np.zeros((replicates, len(names))), np.random.default_rng(seed)
    draws = []
    for d in range(len(revealed)):
        r = revealed[d][keep]
        h = data.seen[keep] & ~r & r.any(1)[:, None]
        if drop is not None:
            h = h & ~drop
        pair = (r[:, :, None] & h[:, None, :]).reshape(len(keep), -1)
        used = np.flatnonzero(pair.any(0))
        source, target = np.divmod(used, SIZE)
        pair = pair[:, used].astype(float)
        draws.append((h.astype(float), pair, target, [pair * losses[s][d][:, target] for s in names]))
    for start in range(0, replicates, chunk):
        size = min(chunk, replicates - start)
        weight = np.stack([np.bincount(rng.integers(len(keep), size=len(keep)), minlength=len(keep))
                           for _ in range(size)]).astype(float)
        for h, pair, target, lost in draws:
            count, on = weight @ pair, np.zeros((len(target), SIZE))
            on[np.arange(len(target)), target] = 1
            partners = (count > 0) @ on
            ranked = (partners >= study.scoring.MIN_ELIGIBLE_PAIRS) & ((weight > 0) @ h >= study.scoring.MIN_TARGET_PAINTINGS)
            for j, table in enumerate(lost):
                mean = np.divide(weight @ table, count, out=np.zeros_like(count), where=count > 0) @ on
                per = np.where(ranked, mean / np.maximum(partners, 1), 0.).sum(1) / np.maximum(ranked.sum(1), 1)
                out[start:start + size, j] += per / len(draws)
    return out


def summary(data, reveals, drops, q, rows, folds, config, names):
    """What the rule needs for each row against S4N, on the paintings ``rows``."""
    primary, rule, reference = config["primary"], config["decision"], config["reference"]
    systems = [reference, *names]
    boot = bootstrap(data, reveals[primary], {s: q[primary][s] for s in systems}, rows, drops[primary],
                     rule["bootstrap"]["replicates"], rule["bootstrap"]["seed"])
    loss = {c: {s: study.score(data, reveals[c], q[c][s], rows, drops[c]) for s in systems} for c in reveals}
    per = {s: {str(f): study.score(data, reveals[primary], q[primary][s], rows & (data.fold == f), drops[primary])
               for f in folds} for s in systems}
    out = {}
    for j, s in enumerate(names, 1):
        gain = boot[:, 0] - boot[:, j]
        out[s] = {"log_loss": loss[primary][s], "gain": loss[primary][reference] - loss[primary][s],
                  "gain_95": [float(v) for v in np.percentile(gain, [2.5, 97.5])],
                  "fold_gains": {f: per[reference][f] - per[s][f] for f in per[s]},
                  "sensitivity_gain": {c: loss[c][reference] - loss[c][s] for c in rule["not_worse_in"]}}
        out[s]["fold_wins"] = sum(v > 0 for v in out[s]["fold_gains"].values())
    return {"reference": {c: loss[c][reference] for c in loss}, "rows": out}


def decide(report, config, wins):
    """The passing row with the lowest loss; near ties go to fewer arms, then no D, then the alphabet."""
    rule, passing, checks = config["decision"], {}, {}
    for s, r in report["rows"].items():
        checks[s] = {"gain": r["gain"] >= rule["minimum_gain_bits"],
                     "lower_bound": r["gain_95"][0] > rule["bootstrap"]["lower_bound_above"], "folds": r["fold_wins"] >= wins,
                     "sensitivity": all(v >= 0 for v in r["sensitivity_gain"].values())}
        if all(checks[s].values()):
            passing[s] = r["log_loss"]
    if not passing:
        return {"selected": config["decision"]["otherwise"], "checks": checks, "passing": []}
    low = min(passing.values())
    near = [s for s in passing if passing[s] <= low + rule["tie_bits"]]
    return {"selected": min(near, key=lambda s: (len(s), "D" in s, s)), "checks": checks, "passing": sorted(passing)}


# ---------------------------------------------------------------- January refit

def refit(data, revealed, drop, config, base, choice):
    """The selected row on all of ``data``. A, gamma, the reliabilities, the ridge and the strength stay as chosen on P2;
    kappa, the covariances, the learner and the weights are fitted again."""
    everything, o, row = np.ones(len(data.paintings), bool), choice["options"], choice["selected"]
    if row == "S4N" and o != blend.CURRENT:
        raise ValueError("S4N has the current options")
    names = ("NE", "S3", "ABC") if "D" in row else ("NE",)
    table = tables(data, everything, revealed, drop, [o], base["kappa_grid"], names)
    chosen = {m: best(table, m, 1, base["kappa_grid"]) for m in names}
    sigma = {m: covariance(parts_of(data, everything, m, o), chosen[m][2]).round(10).tolist() for m in names}
    out = {"selected": row, "languages": LANGUAGES, "options": o, "mean": "NE", "kappa": chosen["NE"][2],
           "cv": chosen["NE"][0], "paintings": len(data.paintings), "sigma": sigma["NE"], "D": None}
    if "D" in row:
        rule = config["arms"]["D"] | {"ridge_grid": [choice["ridge"]], "strengths": [choice["strength"]]}
        part = fit_ensemble(data, everything, revealed, drop, o, {m: chosen[m][2] for m in names}, rule,
                            lambda mask: fit_multi(data, mask))
        part |= {m: {"kappa": chosen[m][2], "sigma": sigma[m]} for m in ("S3", "ABC")}
        part["S3"]["prior"] = study.language_prior(data, everything).tolist()
        out["D"] = part
    return out
