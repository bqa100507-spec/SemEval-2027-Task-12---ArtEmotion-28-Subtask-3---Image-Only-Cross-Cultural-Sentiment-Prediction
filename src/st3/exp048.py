"""EXP-048: three larger changes on top of the frozen EXP-046 ABC system (CPU logic).

- H1: a head on [V2(i), u(i, l)], u = language-instructed V2 embedding minus its mean over the 25 grid languages;
- H2: C6 becomes round6 of the mean of three training seeds;
- H3: the per-language deviations of the V2 head are a rank-r product.

H1 and H3 join the V2 part of K1' as extra members of its equal-weight mean. The EXP-046 heads, the neighborhood
correction, its bank (pairs with at least five votes) and the 0.8 / 0.2 composition are the EXP-046 code, unchanged.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.special import expit, logit

from . import data
from . import exp038 as science
from . import exp043 as plan43
from . import exp044 as plan44
from . import exp046 as plan46
from .competition_ridge import Head, make_panel, painting_splits
from .data import KEYS

ARM = plan46.ARM
PARTS = plan46.RECIPES["ABC"][1]
H1, H3 = "V2_language", "V2_lowrank"
CONTROL = "V2_shuffled_language"
REFERENCE = "ABC"
ROWS = {"H1": ((H1,), False), "H2": ((), True), "H3": ((H3,), False), "H1+H2": ((H1,), True),
        "H1+H3": ((H1, H3), False), "H2+H3": ((H3,), True), "H1+H2+H3": ((H1, H3), True)}


def row_parts(row):
    """The members of the V2 part of K1' in one row (the reference has the three EXP-046 heads)."""
    return PARTS if row == REFERENCE else (*PARTS, *ROWS[row][0])


def available_rows(arms):
    return tuple(r for r in ROWS if set(r.split("+")) <= set(arms))


# H1: the language part of the instructed embeddings.

def instruction(template, language):
    return template.replace("{LANGUAGE_NAME}", language)


def language_part(z):
    """u(i, l) = z(i, l) - mean over l; ``z`` is (images, languages, width). The rows of one image sum to zero."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 3 or not np.isfinite(z).all():
        raise ValueError("Language embeddings must be a finite (images, languages, width) array")
    return z - z.mean(axis=1, keepdims=True)


@dataclass(frozen=True)
class LanguageFeatures:
    """u by painting and language. A language outside the grid has no instructed embedding and gets u = 0."""

    paintings: tuple
    languages: tuple
    values: np.ndarray

    def __post_init__(self):
        if self.values.shape[:2] != (len(self.paintings), len(self.languages)):
            raise ValueError("Language features are not aligned with their keys")

    def rows(self, keys):
        row = pd.Index(self.paintings).get_indexer(keys.painting)
        col = pd.Index(self.languages).get_indexer(keys.language)
        if (row < 0).any():
            raise ValueError("A requested painting has no language features")
        out = np.zeros((len(keys), self.values.shape[2]))
        known = col >= 0
        out[known] = self.values[row[known], col[known]]
        return out

    def shuffled(self, seed):
        """Every language takes another language's u (one fixed derangement): the language text carries no name."""
        rng = np.random.default_rng(seed)
        while True:
            order = rng.permutation(len(self.languages))
            if (order != np.arange(len(order))).all():
                return LanguageFeatures(self.paintings, self.languages, self.values[:, order])


def _setup(rows, x, rule):
    panel = make_panel(rows)
    low = (panel.n > 0) & (panel.n < data.MIN_ANNOTATORS)
    votes = panel.n.sum()
    ridge = 1 / (rule["reference_c"] * votes)
    basis = helmert(len(panel.languages), full=False).T
    start = logit((panel.k.sum() + 0.5) / (panel.n.sum() + 1))
    x, back = plan46.reduce_rows(x)
    return panel, low, votes, ridge, basis, start, x, back


def fit_language_head(rows, x, u, rule):
    """``exp046.fit_sub5_head`` plus u @ gamma on the observed cells. gamma is shared by all languages and has the
    ridge of the shared slope. ``u`` is aligned with ``rows``."""
    panel, low, votes, ridge, basis, start, x, back = _setup(rows, x, rule)
    deviation_ridge = ridge * rule["deviation_ratio"]
    width, count, extra = x.shape[1], len(panel.languages), u.shape[1]
    row = pd.Index(panel.paintings).get_indexer(rows.painting)
    col = pd.Index(panel.languages).get_indexer(rows.language)
    cut = np.cumsum([1, count - 1, width, (count - 1) * width, count])

    def unpack(theta):
        a, b, shared, d, sub5, gamma = np.split(theta, cut)
        return a[0], basis @ b, shared, basis @ d.reshape(-1, width), sub5, gamma

    def loss_grad(theta):
        a, b, shared, d, sub5, gamma = unpack(theta)
        z = (a + x @ shared)[:, None] + b + x @ d.T + low * sub5
        z[row, col] += u @ gamma
        value = (panel.n * np.logaddexp(0, z) - panel.k * z).sum() / votes
        value += .5 * ridge * (shared @ shared + b @ b + sub5 @ sub5 + gamma @ gamma)
        value += .5 * deviation_ridge * np.sum(d * d)
        residual = (panel.n * expit(z) - panel.k) / votes
        return value, np.concatenate([
            [residual.sum()], basis.T @ (residual.sum(0) + ridge * b), x.T @ residual.sum(1) + ridge * shared,
            (basis.T @ (residual.T @ x + deviation_ridge * d)).ravel(), (residual * low).sum(0) + ridge * sub5,
            residual[row, col] @ u + ridge * gamma])

    theta = np.zeros(cut[-1] + extra)
    theta[0] = start
    best, receipt = plan46._optimize(loss_grad, theta, rule)
    a, b, shared, d, sub5, gamma = unpack(best)
    if back is not None:
        shared, d = back @ shared, d @ back.T
    head = Head(float(a), b, shared, d, panel.languages)
    return science.PairHead(head, gamma), receipt | {
        "gamma_l2": float(np.linalg.norm(gamma)), "language_term_sd": float((u @ gamma).std()),
        "low_count_pairs": int(low.sum())}


# H3: rank-r deviations.

def fit_lowrank_head(rows, x, rule, rank, start_head):
    """``exp046.fit_sub5_head`` with deviations W = A B' of rank ``rank``. The penalty is still the squared norm of W,
    so the full-rank problem is the original one. The search starts at the rank-r truncation of ``start_head``."""
    panel, low, votes, ridge, basis, start, x, back = _setup(rows, x, rule)
    deviation_ridge = ridge * rule["deviation_ratio"]
    width, count = x.shape[1], len(panel.languages)
    if not 1 <= rank <= count - 1 or start_head.languages != panel.languages:
        raise ValueError("Invalid rank or starting head")
    cut = np.cumsum([1, count - 1, width, count, (count - 1) * rank])

    def unpack(theta):
        a, b, shared, sub5, left, right = np.split(theta, cut)
        return a[0], basis @ b, shared, sub5, left.reshape(-1, rank), right.reshape(width, rank)

    def loss_grad(theta):
        a, b, shared, sub5, left, right = unpack(theta)
        projected, by_language = x @ right, basis @ left
        z = (a + x @ shared)[:, None] + b + projected @ by_language.T + low * sub5
        gram_left, gram_right = left.T @ left, right.T @ right
        value = (panel.n * np.logaddexp(0, z) - panel.k * z).sum() / votes
        value += .5 * ridge * (shared @ shared + b @ b + sub5 @ sub5)
        value += .5 * deviation_ridge * np.sum(gram_left * gram_right)
        residual = (panel.n * expit(z) - panel.k) / votes
        return value, np.concatenate([
            [residual.sum()], basis.T @ (residual.sum(0) + ridge * b), x.T @ residual.sum(1) + ridge * shared,
            (residual * low).sum(0) + ridge * sub5,
            (basis.T @ (residual.T @ projected) + deviation_ridge * left @ gram_right).ravel(),
            (x.T @ (residual @ by_language) + deviation_ridge * right @ gram_left).ravel()])

    deviations = start_head.deviations if back is None else start_head.deviations @ back
    shared = start_head.shared if back is None else back.T @ start_head.shared
    u, s, vt = np.linalg.svd(basis.T @ deviations, full_matrices=False)
    root = np.sqrt(s[:rank])
    theta = np.concatenate([[start_head.intercept], basis.T @ start_head.language_intercepts, shared, np.zeros(count),
                            (u[:, :rank] * root).ravel(), (vt[:rank].T * root).ravel()])
    best, receipt = plan46._optimize(loss_grad, theta, rule)
    a, b, shared, sub5, left, right = unpack(best)
    deviations = (basis @ left) @ right.T
    if back is not None:
        shared, deviations = back @ shared, deviations @ back.T
    return Head(float(a), b, shared, deviations, panel.languages), receipt | {
        "rank": rank, "starting_singular_values": s.tolist(), "low_count_pairs": int(low.sum())}


def filtered_contrast(pairs, values, excluded):
    block = pairs.assign(value=values)
    return science.pooled(block.loc[~block.language.isin(excluded)], "value")["cultural_contrast"]


def rank_splits(reference, seed, folds):
    """Painting-grouped folds of one training set: [(fit pairs, query pairs)], all with at least five votes."""
    names = sorted(reference.painting.unique())
    index = reference.painting.map(dict(zip(names, painting_splits(names, seed, folds))))
    return [(reference.loc[index.ne(s)], reference.loc[index.eq(s)]) for s in range(folds)]


def choose_rank(scores):
    """Highest filtered Contrast; the smaller rank on an exact tie. ``scores``: {rank: Contrast}."""
    return max(sorted(scores), key=lambda r: scores[r])


# Prediction.

def language_predictions(head, keys, v2, features):
    """Six-decimal probabilities of an H1 head."""
    keys = keys[KEYS].reset_index(drop=True)
    paintings, languages = sorted(keys.painting.unique()), sorted(keys.language.unique())
    at = (pd.Index(paintings).get_indexer(keys.painting), pd.Index(languages).get_indexer(keys.language))
    z = head.head.logits(v2.loc[paintings].to_numpy(dtype=np.float64), languages)[at]
    return expit(z + features.rows(keys) @ head.gamma).round(6)


def head_probabilities(head, keys, v2):
    return science.arm_probabilities(head, keys[KEYS].reset_index(drop=True), {ARM: v2}, None, ARM)


# C6 seeds.

def c6_ensemble(frames, keys):
    """round6 of the plain mean of the canonical six-decimal seed predictions."""
    if len(frames) != 3:
        raise ValueError("C6-ens is the mean of exactly three seeds")
    return science.mean_of(frames, keys)


def check_heldout(frame, gold, fold):
    """A C6 OOF part may hold exactly the pairs of its own held-out fold."""
    held = gold.loc[gold.fold.eq(fold), KEYS]
    data.require_same_pairs(held, frame[KEYS])
    if set(frame.painting) & set(gold.loc[gold.fold.ne(fold), "painting"]):
        raise ValueError(f"C6 fold {fold} predicts a painting it was trained on")
    return frame


# The rule.

def row_checks(report, name, rule):
    """The EXP-043 checks plus the bootstrap bound of the safe rule."""
    out = plan43.row_checks(report, name, REFERENCE, rule)
    checks = out["checks"] | {"bootstrap_lower_positive": out["report_only"]["filtered_bootstrap_95"][0] > 0}
    return out | {"checks": checks, "passed": all(checks.values())}


def decide_rows(report, rows, rule):
    checks = {n: row_checks(report, n, rule) for n in rows}
    contrasts = {n: report["filtered"]["systems"][n]["pooled"]["cultural_contrast"] for n in (REFERENCE, *rows)}
    selected, reason = plan44.choose_row(contrasts, checks, REFERENCE, rule)
    return {"selected": selected, "reason": reason, "checks": checks, "filtered_contrast": contrasts,
            "passing": [n for n in rows if checks[n]["passed"]]}


def nested_crossfit(gold, frame, rows, config):
    """The whole selection on four folds (4 of 4 fold wins), scored minus the reference on the fifth."""
    joined = gold[[*KEYS, "fold", "k", "n"]].merge(frame.drop(columns="fold"), on=KEYS, validate="one_to_one")
    outer, folds = [], sorted(int(f) for f in gold.fold.unique())
    for held in folds:
        report = plan43.fold_report(gold, frame, [REFERENCE, *rows], REFERENCE, config, [f for f in folds if f != held])
        choice = decide_rows(report, rows, config["decision"])
        block = joined.loc[joined.fold.eq(held) & ~joined.language.isin(config["test_like_excluded"])]
        delta = (science.pooled(block, choice["selected"])["cultural_contrast"]
                 - science.pooled(block, REFERENCE)["cultural_contrast"])
        outer.append({"held_out_fold": held, "selected_on_other_folds": choice["selected"],
                      "reason": choice["reason"], "held_out_filtered_delta": delta})
    return {"folds": outer, "mean_filtered_delta": float(np.mean([o["held_out_filtered_delta"] for o in outer])),
            "selections": sorted({o["selected_on_other_folds"] for o in outer})}


def final_decision(rows_decision, nested):
    """NO_CHANGE unless a row passes its checks and the nested cross-fit mean is positive."""
    positive = nested["mean_filtered_delta"] > 0
    selected = rows_decision["selected"] if positive else REFERENCE
    reason = rows_decision["reason"] if positive or rows_decision["selected"] == REFERENCE else (
        f"{rows_decision['selected']} passes its own checks, but the nested cross-fit mean "
        f"{nested['mean_filtered_delta']:+.6f} is not positive")
    return {"selected": selected, "decision": "NO_CHANGE" if selected == REFERENCE else "CHANGED",
            "nested_positive": positive, "reason": reason}


def development_stop(scores, selected, limit):
    """True when the selected row is more than ``limit`` below ABC on Development: stop and look for a bug."""
    if selected == REFERENCE:
        return False
    return scores[selected]["full"]["cultural_contrast"] < scores[REFERENCE]["full"]["cultural_contrast"] - limit
