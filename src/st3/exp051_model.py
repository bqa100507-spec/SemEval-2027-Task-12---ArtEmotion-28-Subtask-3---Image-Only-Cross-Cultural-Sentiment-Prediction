"""EXP-051 external emotion model: V2 features of external paintings -> 24 emotion logits (phi). CPU, no torch.

Only external ArtELingo votes enter the fit. Competition annotations are not an argument of any function here.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax

from .exp046 import EMOTIONS

BLOCK = 8192


@dataclass(frozen=True)
class ExternalModel:
    """weights (languages, 8, width), intercepts (languages, 8); mean and sd of the 24 external logits."""

    languages: tuple
    weights: np.ndarray
    intercepts: np.ndarray
    mean: np.ndarray
    sd: np.ndarray

    def phi(self, features):
        return (logits(self.weights, self.intercepts, features) - self.mean) / self.sd


def logits(weights, intercepts, features):
    """(rows, languages * 8); double precision, so a row does not depend on the other rows of its block."""
    parts = [np.asarray(features[s:s + BLOCK], dtype=np.float64) for s in range(0, len(features), BLOCK)]
    return np.concatenate([np.stack([x @ w.T + b for w, b in zip(weights, intercepts)], 1).reshape(len(x), -1)
                           for x in parts])


def count_table(votes, paintings, languages):
    """(paintings, languages, 8) vote counts; ``votes`` has painting, language, emotion, votes."""
    unknown = set(votes.emotion) - set(EMOTIONS)
    if unknown or votes.duplicated(["painting", "language", "emotion"]).any() or not votes.painting.isin(paintings).all():
        raise ValueError(f"The votes need one row per painting, language and binary emotion of a kept painting {unknown}")
    votes = votes[votes.language.isin(languages)]
    out = np.zeros((len(paintings), len(languages), len(EMOTIONS)))
    at = [pd.Index(i).get_indexer(votes[c]) for i, c in ((paintings, "painting"), (languages, "language"), (EMOTIONS, "emotion"))]
    out[tuple(at)] = votes.votes
    return out


def loss_of(z, counts):
    return float(-(counts * log_softmax(z, axis=1)).sum() / counts.sum())


def fit_language(x, counts, penalty, rule, start=None):
    """Symmetric softmax with an L2 penalty on the weights. Rows without votes are left out."""
    seen = counts.sum(1) > 0
    x, counts = (x, counts) if seen.all() else (x[seen], counts[seen])
    n, votes, shape = counts.sum(1), counts.sum(), (counts.shape[1], x.shape[1] + 1)

    def loss_grad(theta):
        theta = theta.reshape(shape)
        w, b = theta[:, :-1], theta[:, -1]
        logp = log_softmax((x @ w.T.astype(x.dtype)).astype(np.float64) + b, axis=1)
        residual = (n[:, None] * np.exp(logp) - counts) / votes
        grad = np.empty(shape)
        grad[:, :-1] = (residual.T.astype(x.dtype) @ x) + penalty * w
        grad[:, -1] = residual.sum(0)
        return -(counts * logp).sum() / votes + .5 * penalty * np.sum(w * w), grad.ravel()

    if start is None:
        start = np.zeros(shape)
        share = np.log((counts.sum(0) + .5) / (votes + 4))
        start[:, -1] = share - share.mean()
    fitted = minimize(loss_grad, np.ravel(start), jac=True, method="L-BFGS-B", options={
        "ftol": rule["ftol"], "gtol": rule["gtol"], "maxiter": rule["maxiter"], "maxcor": 20})
    norm = float(np.abs(fitted.jac).max())
    if not np.isfinite(fitted.fun) or norm > rule["max_final_gradient"]:
        raise RuntimeError(f"The external head did not converge: {fitted.message}, gradient {norm:.3g}")
    return fitted.x.reshape(shape), {"iterations": int(fitted.nit), "max_abs_gradient": norm}


def fit_external(features, votes, cfg, languages):
    """``features``: painting-indexed V2 rows of the kept external paintings. Returns (model, receipt)."""
    if not features.index.is_unique:
        raise ValueError("One row per external painting")
    features, languages = features.sort_index(), tuple(languages)
    counts, x = count_table(votes, features.index, languages), features.to_numpy(dtype=np.float32)
    held = np.zeros(len(x), dtype=bool)
    held[np.random.default_rng(cfg["split_seed"]).permutation(len(x))[:round(cfg["held_out_share"] * len(x))]] = True
    fit_x, held_x, heads, receipt = x[~held], x[held], [], {"paintings": len(x), "held_out": int(held.sum())}
    for i, language in enumerate(languages):
        fit_n, held_n, scores, start = counts[~held, i], counts[held, i], {}, None
        base = np.log((fit_n.sum(0) + .5) / (fit_n.sum() + 4))
        for penalty in sorted(cfg["penalties"], reverse=True):  # warm start, from strong to weak
            start, _ = fit_language(fit_x, fit_n, penalty, cfg["optimizer"], start)
            z = held_x @ start[:, :-1].T + start[:, -1]
            scores[penalty] = loss_of(z, held_n)
        best = min(sorted(scores, reverse=True), key=scores.get)
        theta, last = fit_language(x, counts[:, i], best, cfg["optimizer"], start)
        heads.append(theta)
        receipt[language] = {"votes": int(counts[:, i].sum()), "penalty": best,
                             "held_out_loss": {f"{p:g}": s for p, s in scores.items()},
                             "held_out_loss_of_the_vote_shares": loss_of(np.tile(base, (len(held_n), 1)), held_n), **last}
    weights = np.stack([h[:, :-1] for h in heads])
    intercepts = np.stack([h[:, -1] for h in heads])
    z = logits(weights, intercepts, x)
    return ExternalModel(languages, weights, intercepts, z.mean(0), z.std(0)), receipt


# Arms.

def with_block(v2, phi, scale):
    """Arm E: V2 with the unit phi block times ``scale`` behind it. Scale 0 is V2 itself."""
    if scale == 0:
        return v2
    block = phi.loc[v2.index].to_numpy(dtype=np.float64)
    block = scale * block / np.linalg.norm(block, axis=1, keepdims=True)
    return pd.DataFrame(np.hstack([v2.to_numpy(dtype=np.float64), block]), index=v2.index)


def five_block_space(space, phi):
    """Arm M: the dot product becomes the mean of the four block cosines and the cosine of phi."""
    block = phi.loc[space.index].to_numpy(dtype=np.float64)
    block /= np.linalg.norm(block, axis=1, keepdims=True)
    return pd.DataFrame(np.hstack([np.sqrt(.8) * space.to_numpy(), np.sqrt(.2) * block]), index=space.index)


def choose_scale(scores):
    """Highest inner filtered Contrast; the smaller scale on an exact tie."""
    return max(sorted(scores), key=lambda s: scores[s])
