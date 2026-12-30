"""EXP-052 external features psi: V2 of external paintings -> the hidden layer of an emotion MLP, and predicted captions.

Like ``exp051_model``, no function here takes a competition annotation. Everything is fitted on external paintings only;
at prediction the V2 feature of the picture is enough.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import log_softmax, logsumexp

from . import exp051_model as linear

SOURCES = ("mlp", "text")


# Shared pieces.

def held_out(count, cfg):
    """The external held-out paintings of EXP-051 (rows in painting order)."""
    held = np.zeros(count, dtype=bool)
    held[np.random.default_rng(cfg["split_seed"]).permutation(count)[:round(cfg["held_out_share"] * count)]] = True
    return held


@dataclass(frozen=True)
class Projection:
    """PCA scores without whitening: (x - mean) @ axes."""

    mean: np.ndarray
    axes: np.ndarray

    def __call__(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean) @ self.axes


def fit_pca(x, count):
    """The ``count`` leading axes; the largest entry of every axis is positive. Returns (projection, kept share)."""
    mean, width = x.mean(0, dtype=np.float64), x.shape[1]
    scatter = np.zeros((width, width))
    for s in range(0, len(x), linear.BLOCK):
        part = np.asarray(x[s:s + linear.BLOCK], dtype=np.float64) - mean
        scatter += part.T @ part
    values, vectors = np.linalg.eigh(scatter)
    axes = vectors[:, ::-1][:, :count]
    axes = axes * np.sign(axes[np.abs(axes).argmax(0), np.arange(count)])
    return Projection(mean, axes), float(values[::-1][:count].sum() / values.sum())


# psi-mlp.

@dataclass(frozen=True)
class Net:
    """V2 * input scale -> hidden units (GELU) -> languages * 8 logits."""

    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def hidden(self, x):
        from scipy.special import ndtr

        z = np.asarray(x, dtype=np.float64) * np.sqrt(self.w1.shape[1]) @ self.w1.T.astype(np.float64) + self.b1
        return z * ndtr(z)

    def logits(self, x):
        return self.hidden(x) @ self.w2.T.astype(np.float64) + self.b2


def blocks(function, x):
    return np.concatenate([function(x[s:s + linear.BLOCK]) for s in range(0, len(x), linear.BLOCK)])


def language_losses(logp, counts):
    """Vote-weighted mean log loss of every language; ``logp`` and ``counts`` are (rows, languages, 8)."""
    return -(counts * logp).sum((0, 2)) / counts.sum((0, 2))


def train_net(x, counts, held, rule, seed):
    """One seed: AdamW on the sum of the three vote-weighted losses; the epoch with the lowest held-out sum is kept."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    languages, order = counts.shape[1], np.random.default_rng(seed)
    x_fit, n_fit = torch.from_numpy(x[~held] * np.float32(np.sqrt(x.shape[1]))), torch.from_numpy(counts[~held]).float()
    x_held, n_held = torch.from_numpy(x[held] * np.float32(np.sqrt(x.shape[1]))), counts[held]
    share = n_fit.sum((0, 2)) / len(n_fit)  # mean votes per painting and language
    net = nn.Sequential(nn.Linear(x.shape[1], rule["hidden"]), nn.GELU(), nn.Dropout(rule["dropout"]),
                        nn.Linear(rule["hidden"], languages * 8))
    step = torch.optim.AdamW(net.parameters(), lr=rule["learning_rate"], weight_decay=rule["weight_decay"])
    best, wait, history = None, 0, []
    for _ in range(rule["maximum_epochs"]):
        net.train()
        for rows in np.array_split(order.permutation(len(x_fit)), len(x_fit) // rule["batch"]):
            rows = torch.from_numpy(rows)
            logp = net(x_fit[rows]).view(-1, languages, 8).log_softmax(-1)
            loss = -((n_fit[rows] * logp).sum((0, 2)) / share).sum() / len(rows)
            step.zero_grad()
            loss.backward()
            step.step()
        net.eval()
        with torch.no_grad():
            logp = net(x_held).view(-1, languages, 8).double().log_softmax(-1).numpy()
        history.append(float(language_losses(logp, n_held).sum()))
        if not np.isfinite(history[-1]):
            raise RuntimeError("The MLP diverged")
        if best is None or history[-1] < best[0]:
            best, wait = (history[-1], {k: v.detach().numpy().copy() for k, v in net.state_dict().items()}), 0
        else:
            wait += 1
            if wait >= rule["patience"]:
                break
    w = best[1]
    return Net(w["0.weight"], w["0.bias"], w["3.weight"], w["3.bias"]), {
        "seed": seed, "epochs": len(history), "best_epoch": int(np.argmin(history)) + 1, "history": history}


@dataclass(frozen=True)
class MlpFeatures:
    nets: tuple
    pca: Projection

    def hidden(self, x):
        return np.hstack([net.hidden(x) for net in self.nets])

    def __call__(self, x):
        return blocks(lambda part: self.pca(self.hidden(part)), x)


def fit_mlp(x, counts, cfg):
    """(psi-mlp model, receipt). ``x``: FP32 V2 rows in painting order; ``counts``: (rows, languages, 8)."""
    held = held_out(len(x), cfg)
    fits = [train_net(x, counts, held, cfg["mlp"], seed) for seed in cfg["mlp"]["seeds"]]
    nets = tuple(net for net, _ in fits)
    logp = [log_softmax(blocks(net.logits, x[held]).reshape(-1, counts.shape[1], 8), axis=2) for net in nets]
    mean = logsumexp(logp, axis=0) - np.log(len(nets))
    hidden = blocks(lambda part: np.hstack([net.hidden(part) for net in nets]).astype(np.float32), x)
    pca, share = fit_pca(hidden, cfg["mlp"]["components"])
    return MlpFeatures(nets, pca), {
        "held_out": int(held.sum()), "seeds": [r for _, r in fits], "pca_variance_share": share,
        "held_out_loss_per_seed": [language_losses(p, counts[held]).tolist() for p in logp],
        "held_out_loss_of_the_mean": language_losses(mean, counts[held]).tolist()}


# psi-text.

@dataclass(frozen=True)
class TextFeatures:
    """Ridge predictions of the caption components, minus their mean over the external paintings."""

    weights: np.ndarray
    intercept: np.ndarray

    def __call__(self, x):
        return linear.logits(self.weights[None], self.intercept[None], x)


def caption_means(values, index, paintings, languages):
    """{language: (rows of ``paintings`` with captions, mean caption embedding)}; ``index`` names every caption row."""
    row = pd.Index(paintings).get_indexer(index.painting)
    if (row < 0).any():
        raise ValueError("A caption belongs to a painting outside the kept external set")
    out = {}
    for language in languages:
        at = np.flatnonzero(index.language.eq(language).to_numpy())
        total, count = np.zeros((len(paintings), values.shape[1])), np.bincount(row[at], minlength=len(paintings))
        for s in range(0, len(at), 65536):
            part = at[s:s + 65536]
            np.add.at(total, row[part], np.asarray(values[part], dtype=np.float64))
        seen = np.flatnonzero(count)
        out[language] = seen, total[seen] / count[seen, None]
    return out


def ridge_path(x, y, penalties):
    """{penalty: (weights (outputs, width), intercept)} of the mean squared error plus penalty * squared weights."""
    mx, my = x.mean(0, dtype=np.float64), y.mean(0)
    gram, cross = np.zeros((x.shape[1],) * 2), np.zeros((x.shape[1], y.shape[1]))
    for s in range(0, len(x), linear.BLOCK):
        part = np.asarray(x[s:s + linear.BLOCK], dtype=np.float64) - mx
        gram += part.T @ part
        cross += part.T @ (y[s:s + linear.BLOCK] - my)
    out = {}
    for penalty in penalties:
        w = cho_solve(cho_factor(gram / len(x) + penalty * np.eye(len(gram))), cross / len(x)).T
        out[penalty] = w, my - w @ mx
    return out


def fit_text(x, means, cfg):
    """(psi-text model, receipt). The penalty of a language comes from the held-out paintings, with a PCA that has not
    seen them; then the PCA and the ridge are fitted on every painting with captions in that language."""
    rule, held, weights, intercepts, receipt = cfg["text"], held_out(len(x), cfg), [], [], {}
    for language, (seen, target) in means.items():
        out = held[seen]
        pca, _ = fit_pca(target[~out], rule["components"])
        fit_y, held_y, scores = pca(target[~out]), pca(target[out]), {}
        for penalty, (w, b) in ridge_path(x[seen[~out]], fit_y, rule["penalties"]).items():
            scores[penalty] = float(((held_y - blocks(lambda part: part @ w.T + b, x[seen[out]])) ** 2).sum())
        best = min(sorted(scores, reverse=True), key=scores.get)
        pca, share = fit_pca(target, rule["components"])
        w, b = ridge_path(x[seen], pca(target), [best])[best]
        weights.append(w)
        intercepts.append(b)
        total = float(((held_y - fit_y.mean(0)) ** 2).sum())
        receipt[language] = {"paintings": len(seen), "penalty": best, "pca_variance_share": share,
                             "held_out_r2": {f"{p:g}": 1 - s / total for p, s in scores.items()}}
    w, b = np.concatenate(weights), np.concatenate(intercepts)
    centre = linear.logits(w[None], b[None], x).mean(0)
    return TextFeatures(w, b - centre), receipt


# The feature blocks of arm R.

def psi_block(psi, source):
    """One frame of ``psi`` ({"mlp", "text"}: frames by painting). ``both``: the two unit blocks side by side."""
    if source != "both":
        return psi[source]
    parts = []
    for name in SOURCES:
        values = psi[name].to_numpy(dtype=np.float64)
        parts.append(values / np.linalg.norm(values, axis=1, keepdims=True))
    return pd.DataFrame(np.hstack(parts), index=psi["mlp"].index)
