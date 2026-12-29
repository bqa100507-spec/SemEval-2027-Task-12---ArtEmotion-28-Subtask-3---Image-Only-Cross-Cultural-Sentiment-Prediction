"""EXP-050: three changes of the V2 branch only, on top of the frozen EXP-046 ABC system (CPU logic).

- T1: a second block of the three ABC heads on another view (depth and pooling) of the same V2-8B model;
- T2: the linear head may weight paintings equally and may add the EXP-004 painting-balanced Pearson term;
- T3: the V2 feature becomes the renormalized mean over seven looks at the picture.

Fixed Ridge, the correction with its neighbour space and bank, C6-4B and the 0.5/0.5 and 0.8/0.2 weights are those of
ABC. Every inner choice sees the training paintings of its outer fold only.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import expit, logit

from . import data
from . import exp038 as science
from . import exp046 as plan46
from . import exp048 as plan48
from . import exp049 as plan49
from .competition_neighborhood import make_bank, predict_correction
from .competition_ridge import Head, make_panel
from .contrast import PaintingPearson
from .data import KEYS, MIN_ANNOTATORS

REFERENCE = plan48.REFERENCE
ROWS = ("T1", "T2", "T3", "T12", "T13", "T23", "T123")
ORIGINAL, VIEW, LOOKS = "original", "view", "looks"  # the three feature blocks
LOOK_NAMES = ("original", "flip", "top_left", "top_right", "bottom_left", "bottom_right", "centre")


# T3: the seven looks and their feature.

def crop_box(size, look, share):
    """(left, top, right, bottom) of one 80% crop."""
    width, height = size
    w, h = max(1, int(width * share + .5)), max(1, int(height * share + .5))
    left = {"left": 0, "right": width - w}.get(look.split("_")[-1], (width - w) // 2)
    top = {"top": 0, "bottom": height - h}.get(look.split("_")[0], (height - h) // 2)
    return left, top, left + w, top + h


def look_at(image, look, share):
    from PIL import Image

    if look == "original":
        return image
    if look == "flip":
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if look not in LOOK_NAMES:
        raise ValueError(f"Unknown look {look}")
    return image.crop(crop_box(image.size, look, share))


def mean_look(values):
    """(looks, images, width) unit rows -> FP32 unit rows of their mean."""
    mean = np.asarray(values, dtype=np.float64).mean(axis=0)
    return (mean / np.linalg.norm(mean, axis=1, keepdims=True)).astype(np.float32)


# T1: the joint choice of view and ridge factor.

def scaled_rule(rule, factor):
    """The ridge recipe with every penalty multiplied by ``factor``."""
    return rule | {"reference_c": rule["reference_c"] / factor}


def choose_view(scores, views, factors):
    """Highest inner Contrast over {(view, factor)}; ties: the factor closest to 1, the listed view, the listed factor."""
    if set(scores) != {(v, f) for v in views for f in factors}:
        raise ValueError("Every view and factor needs a score")
    return min(scores, key=lambda s: (-scores[s], abs(np.log2(s[1])), views.index(s[0]), factors.index(s[1])))


# T2: the linear head closer to the metric.

def options_of(config):
    """[(painting weights, lambda)], from the current head outwards."""
    return [(w, l) for l in config["lambdas"] for w in config["painting_weights"]]


def choose_option(scores, options):
    """Highest inner Contrast; the option listed first (closest to the current head) on an exact tie."""
    if set(scores) != set(options):
        raise ValueError("Every option needs a score")
    return max(options, key=lambda o: scores[o])


def painting_weighted(panel):
    """(k, n) with the same total weight for every painting and the original total number of votes."""
    by_painting = panel.n.sum(axis=1, keepdims=True)
    scale = panel.n.sum() / len(panel.paintings) / by_painting
    return panel.k * scale, panel.n * scale


@dataclass
class MetricFit:
    """The T2 heads of one training set. ``fit(option)`` starts every lambda > 0 at the lambda = 0 solution."""

    rows: object
    x: np.ndarray
    rule: dict
    epsilon: float

    def __post_init__(self):
        self.panel = make_panel(self.rows)
        self.low = (self.panel.n > 0) & (self.panel.n < MIN_ANNOTATORS)
        self.reduced, self.back = plan46.reduce_rows(self.x)
        kept = self.panel.n >= MIN_ANNOTATORS
        self.pearson = PaintingPearson(self.panel.k * kept, self.panel.n * kept, self.epsilon)
        self.starts = {}

    def problem(self, weighted, lam):
        """(loss and gradient, unpack, first point) in the coordinates of ``exp046.fit_sub5_head``."""
        panel, x, low = self.panel, self.reduced, self.low
        k, n = painting_weighted(panel) if weighted else (panel.k, panel.n)
        width, count, votes = x.shape[1], len(panel.languages), panel.n.sum()
        ridge = 1 / (self.rule["reference_c"] * votes)
        deviation_ridge = ridge * self.rule["deviation_ratio"]
        basis = helmert(count, full=False).T
        cut = np.cumsum([1, count - 1, width, (count - 1) * width])

        def unpack(theta):
            a, b, shared, d, sub5 = np.split(theta, cut)
            return a[0], basis @ b, shared, basis @ d.reshape(-1, width), sub5

        def loss_grad(theta):
            a, b, shared, d, sub5 = unpack(theta)
            z = (a + x @ shared)[:, None] + b + x @ d.T + low * sub5
            value = (n * np.logaddexp(0, z) - k * z).sum() / votes
            value += .5 * ridge * (shared @ shared + b @ b + sub5 @ sub5) + .5 * deviation_ridge * np.sum(d * d)
            residual = (n * expit(z) - k) / votes
            if lam:
                q = expit(z)
                extra, slope = self.pearson(q)
                value += lam * extra
                residual = residual + lam * slope * q * expit(-z)
            return value, np.concatenate([
                [residual.sum()], basis.T @ (residual.sum(0) + ridge * b), x.T @ residual.sum(1) + ridge * shared,
                (basis.T @ (residual.T @ x + deviation_ridge * d)).ravel(), (residual * low).sum(0) + ridge * sub5])

        first = np.zeros(cut[-1] + count)
        first[0] = logit((k.sum() + 0.5) / (n.sum() + 1))
        return loss_grad, unpack, first

    def fit(self, option):
        weighted, lam = option
        if weighted not in self.starts:
            loss_grad, _, first = self.problem(weighted, 0)
            self.starts[weighted] = plan46._optimize(loss_grad, first, self.rule)
        theta, receipt = self.starts[weighted]
        receipt = receipt | {"converged": True}
        loss_grad, unpack, _ = self.problem(weighted, lam)
        if lam:
            before = self.pearson(expit(self.logits(unpack, theta)))[0]
            theta, receipt = descend(loss_grad, theta, self.rule)
            receipt |= {"pearson_loss_at_start": before, "pearson_loss": self.pearson(
                expit(self.logits(unpack, theta)))[0]}
        a, b, shared, d, sub5 = unpack(theta)
        if self.back is not None:
            shared, d = self.back @ shared, d @ self.back.T
        return Head(float(a), b, shared, d, self.panel.languages), receipt | {
            "painting_weights": bool(weighted), "lambda": lam, "low_count_pairs": int(self.low.sum())}

    def logits(self, unpack, theta):
        a, b, shared, d, sub5 = unpack(theta)
        return (a + self.reduced @ shared)[:, None] + b + self.reduced @ d.T + self.low * sub5


def descend(loss_grad, theta, rule):
    """The two L-BFGS stages of ``exp046._optimize``. The Pearson term is not convex, so a search that ends above the
    gradient limit is kept and recorded as not converged; only a nonfinite or a worse end point stops the run."""
    start, iterations = loss_grad(theta)[0], 0
    for ftol in (rule["ftol"], 0.):
        fitted = minimize(loss_grad, theta, jac=True, method="L-BFGS-B", options={
            "gtol": rule["gtol"], "ftol": ftol, "maxiter": rule["maxiter"], "maxls": 40})
        theta, norm, iterations = fitted.x, float(np.abs(fitted.jac).max()), iterations + int(fitted.nit)
        if not np.isfinite(fitted.fun) or norm <= rule["max_final_gradient"]:
            break
    if not np.isfinite(theta).all() or not np.isfinite(fitted.fun) or fitted.fun > start + 1e-12:
        raise RuntimeError(f"The metric head failed: {fitted.message}")
    return theta, {"iterations": iterations, "reason": str(fitted.message), "start_objective": float(start),
                   "objective": float(fitted.fun), "max_abs_gradient": norm,
                   "converged": norm <= rule["max_final_gradient"]}


# Rows.

def arms(row):
    if row != REFERENCE and row not in ROWS:
        raise ValueError(f"Unknown row {row}")
    return {i for i in "123" if row != REFERENCE and i in row[1:]}


def block_columns(block, metric):
    """The three head columns of one block: linear (or its T2 replacement), kernel, eight emotions."""
    linear, kernel, emotion = plan49.PARTS if block == ORIGINAL else (f"{block}_{h}" for h in plan49.HEADS)
    return [f"{block}_metric" if metric else linear, kernel, emotion]


def v_part(frame, row):
    on = arms(row)

    def block(name):
        return frame[block_columns(name, "2" in on)].to_numpy(dtype=np.float64).mean(axis=1).round(6)

    values = block(LOOKS if "3" in on else ORIGINAL)
    return (.5 * values + .5 * block(VIEW)).round(6) if "1" in on else values


def k1_mix(frame, row):
    fixed = science.mix_columns(frame[[*KEYS, *plan46.ENCODERS]], {}).fixed.to_numpy()
    return (.5 * fixed + .5 * v_part(frame, row)).round(6)


def corrected(train, inner, outer, visual, neighborhood, row):
    """K1' of one row on ``outer``'s pairs; the bank holds ``train`` pairs (n >= 5) with their inner predictions."""
    if train.n.lt(MIN_ANNOTATORS).any():
        raise ValueError("The neighborhood bank takes pairs with at least five votes only")
    inner = inner.sort_values(KEYS, ignore_index=True)
    data.require_same_pairs(train[KEYS], inner[KEYS])
    bank = make_bank(train, inner[KEYS].assign(p_positive=k1_mix(inner, row)), visual,
                     neighborhood["minimum_bank_languages"])
    base = outer[KEYS].assign(p_positive=k1_mix(outer, row))
    out = predict_correction(bank, outer[KEYS].reset_index(drop=True), visual, base, neighborhood)
    return out[KEYS].assign(p_positive=out.corrected.to_numpy())
