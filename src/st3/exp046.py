"""EXP-046: three K1-head variants (CPU only), fitted next to the unchanged R1 heads.

- C: every head also sees the pairs with 1-4 binary votes, with one training-only intercept per language on them;
- A: a V2 head on Nystroem features of the cubic polynomial kernel;
- B: a V2 multinomial head over the eight emotions, summed over the positive ones;
- ABC: all of it.

The likelihood, penalties and optimizer settings are those of ``competition_ridge``. The neighborhood bank is always
built from pairs with at least five votes. Mixes, corrections and statistics are the EXP-038/044 code.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logit

from . import data
from . import exp038 as science
from . import exp043 as plan43
from . import exp044 as plan44
from .competition_challenger import component_predictions, fit_heads
from .competition_ridge import Head, make_panel, painting_splits
from .competition_stack import ENCODERS
from .data import KEYS

ARM, KERNEL, EMOTION8 = "V2", "V2_kernel", "V2_emotion8"
HEADS = (*ENCODERS, ARM, KERNEL, EMOTION8)
K1 = {"K1": (ARM,)}
REFERENCE, ROWS = "R1", ("C", "A", "B", "ABC")
# row: (fit on all pairs, the heads averaged into the V2 part of K1)
RECIPES = {"R1": (False, (ARM,)), "C": (True, (ARM,)), "A": (False, (ARM, KERNEL)), "B": (False, (ARM, EMOTION8)),
           "ABC": (True, (ARM, KERNEL, EMOTION8))}
EMOTIONS = tuple(sorted(data.POSITIVE | data.NEGATIVE))
IS_POSITIVE = np.array([e in data.POSITIVE for e in EMOTIONS])


def vote_table(annotations, paintings=None):
    """One row per pair with at least one binary vote: k, n and the count of each of the eight emotions."""
    votes = annotations.loc[annotations.emotion.isin(EMOTIONS), [*KEYS, "emotion"]]
    if paintings is not None:
        votes = votes.loc[votes.painting.isin(set(paintings))]
    counts = pd.crosstab([votes.painting, votes.language], votes.emotion).reindex(columns=list(EMOTIONS), fill_value=0)
    out = counts.reset_index().rename_axis(columns=None).sort_values(KEYS, ignore_index=True)
    table = out[list(EMOTIONS)].to_numpy()
    return out.assign(k=table[:, IS_POSITIVE].sum(1), n=table.sum(1))


def training_rows(table, reference, all_pairs):
    """The rows of ``table`` for exactly the paintings of ``reference`` (its n >= 5 pairs), with or without n < 5."""
    rows = table.loc[table.painting.isin(set(reference.painting))]
    kept = rows.loc[rows.n.ge(data.MIN_ANNOTATORS)]
    both = kept[[*KEYS, "k", "n"]].merge(reference[[*KEYS, "k", "n"]], on=KEYS, how="outer", suffixes=("", "_ref"))
    if len(both) != len(reference) or not (both.k.eq(both.k_ref) & both.n.eq(both.n_ref)).all():
        raise ValueError("The annotator records do not reproduce the n >= 5 training pairs")
    return (rows if all_pairs else kept).sort_values(KEYS, ignore_index=True)


# Heads.

@dataclass(frozen=True)
class KernelHead:
    """A binary head in dual form: logits are linear in k(x, landmark)."""

    head: Head
    landmarks: tuple

    @property
    def languages(self):
        return self.head.languages


@dataclass(frozen=True)
class EmotionHead:
    """Softmax head over ``EMOTIONS``: (8,), (languages, 8), (8, width), (languages, 8, width)."""

    intercept: np.ndarray
    language_intercepts: np.ndarray
    shared: np.ndarray
    deviations: np.ndarray
    languages: tuple

    def positive(self, x, languages):
        out = np.empty((len(x), len(languages)))
        for j, language in enumerate(languages):
            weights, bias = self.shared, self.intercept
            if language in self.languages:
                i = self.languages.index(language)
                weights, bias = weights + self.deviations[i], bias + self.language_intercepts[i]
            out[:, j] = np.exp(log_softmax(x @ weights.T + bias, axis=1))[:, IS_POSITIVE].sum(1)
        return out


def _optimize(loss_grad, theta, rule):
    """The recipe's L-BFGS settings. If its relative-reduction test stops just above the gradient limit, the search
    goes on from that point without that test (stricter, same objective) until the same gradient limit holds."""
    started, iterations, evaluations, size = perf_counter(), 0, 0, len(theta)
    for stage, ftol in enumerate((rule["ftol"], 0.)):
        fitted = minimize(loss_grad, theta, jac=True, method="L-BFGS-B", options={
            "gtol": rule["gtol"], "ftol": ftol, "maxiter": rule["maxiter"], "maxls": 40})
        theta, norm = fitted.x, float(np.linalg.norm(fitted.jac, ord=np.inf))
        iterations, evaluations = iterations + int(fitted.nit), evaluations + int(fitted.nfev)
        if not np.isfinite(fitted.fun) or norm <= rule["max_final_gradient"]:
            break
    if not np.isfinite(fitted.fun) or not norm <= rule["max_final_gradient"]:
        raise RuntimeError(f"Head did not converge: {fitted.message}, gradient infinity norm {norm:.3g}")
    return theta, {"parameters": size, "iterations": iterations, "evaluations": evaluations, "continued": stage > 0,
                   "reason": str(fitted.message), "objective": float(fitted.fun), "max_abs_gradient": norm,
                   "seconds": perf_counter() - started}


def reduce_rows(x):
    """Coordinates of the rows in their own span. An isotropic L2 optimum lies there, so nothing is lost."""
    if x.shape[1] <= x.shape[0]:
        return x, None
    basis, r = np.linalg.qr(x.T)
    return np.ascontiguousarray(r.T), basis


def fit_sub5_head(rows, x, rule):
    """``competition_ridge.fit_head`` plus one intercept per language on cells with n < 5, with the same ridge as the
    language intercepts. The returned Head has no such term: at prediction it is zero."""
    panel = make_panel(rows)
    low = (panel.n > 0) & (panel.n < data.MIN_ANNOTATORS)
    x, back = reduce_rows(x)
    width, count, votes = x.shape[1], len(panel.languages), panel.n.sum()
    ridge = 1 / (rule["reference_c"] * votes)
    deviation_ridge = ridge * rule["deviation_ratio"]
    basis = helmert(count, full=False).T
    cut = np.cumsum([1, count - 1, width, (count - 1) * width])

    def unpack(theta):
        a, b, shared, d, sub5 = np.split(theta, cut)
        return a[0], basis @ b, shared, basis @ d.reshape(-1, width), sub5

    def loss_grad(theta):
        a, b, shared, d, sub5 = unpack(theta)
        z = (a + x @ shared)[:, None] + b + x @ d.T + low * sub5
        value = (panel.n * np.logaddexp(0, z) - panel.k * z).sum() / votes
        value += .5 * ridge * (shared @ shared + b @ b + sub5 @ sub5) + .5 * deviation_ridge * np.sum(d * d)
        residual = (panel.n * expit(z) - panel.k) / votes
        return value, np.concatenate([
            [residual.sum()], basis.T @ (residual.sum(0) + ridge * b), x.T @ residual.sum(1) + ridge * shared,
            (basis.T @ (residual.T @ x + deviation_ridge * d)).ravel(), (residual * low).sum(0) + ridge * sub5])

    theta = np.zeros(cut[-1] + count)
    theta[0] = logit((panel.k.sum() + 0.5) / (panel.n.sum() + 1))
    best, receipt = _optimize(loss_grad, theta, rule)
    a, b, shared, d, sub5 = unpack(best)
    if back is not None:
        shared, d = back @ shared, d @ back.T
    return Head(float(a), b, shared, d, panel.languages), receipt | {
        "sub5_intercepts": dict(zip(panel.languages, sub5.tolist())), "low_count_pairs": int(low.sum())}


def fit_emotion_head(rows, x, rule, sub5=False):
    """The same recipe as a multinomial: symmetric softmax over eight emotions, every class with the same ridge."""
    paintings, languages = tuple(sorted(rows.painting.unique())), tuple(sorted(rows.language.unique()))
    row = rows.painting.map({p: i for i, p in enumerate(paintings)}).to_numpy()
    col = rows.language.map({p: i for i, p in enumerate(languages)}).to_numpy()
    counts = rows[list(EMOTIONS)].to_numpy(dtype=np.float64)
    if (counts.sum(1) != rows.n).any() or (counts[:, IS_POSITIVE].sum(1) != rows.k).any():
        raise ValueError("Emotion counts do not add up to the binary votes")
    n, low = counts.sum(1), rows.n.lt(data.MIN_ANNOTATORS).to_numpy() & sub5
    x, back = reduce_rows(x)
    width, count, classes, votes = x.shape[1], len(languages), len(EMOTIONS), n.sum()
    ridge = 1 / (rule["reference_c"] * votes)
    deviation_ridge = ridge * rule["deviation_ratio"]
    basis = helmert(count, full=False).T
    cut = np.cumsum([classes, (count - 1) * classes, classes * width, (count - 1) * classes * width])

    def unpack(theta):
        a, b, shared, d, extra = np.split(theta, cut)
        d = (basis @ d.reshape(count - 1, -1)).reshape(count, classes, width)
        return a, basis @ b.reshape(-1, classes), shared.reshape(classes, width), d, extra.reshape(-1, classes)

    def loss_grad(theta):
        a, b, shared, d, extra = unpack(theta)
        # (painting, language, class) logits, read at the observed cells
        dense = (x @ d.reshape(-1, width).T).reshape(len(x), count, classes)
        z = dense[row, col] + (x @ shared.T)[row] + b[col] + a
        if sub5:
            z = z + low[:, None] * extra[col]
        logp = log_softmax(z, axis=1)
        value = -(counts * logp).sum() / votes + .5 * ridge * (np.sum(shared * shared) + np.sum(b * b)
                                                              + np.sum(extra * extra))
        value += .5 * deviation_ridge * np.sum(d * d)
        residual = (n[:, None] * np.exp(logp) - counts) / votes
        full = np.zeros((len(x), count, classes))
        full[row, col] = residual
        by_language = full.sum(0)
        gradient = [residual.sum(0), (basis.T @ (by_language + ridge * b)).ravel(),
                    (full.sum(1).T @ x + ridge * shared).ravel()]
        d_grad = (full.reshape(len(x), -1).T @ x).reshape(count, -1) + deviation_ridge * d.reshape(count, -1)
        gradient.append((basis.T @ d_grad).ravel())
        if sub5:
            full[row[~low], col[~low]] = 0
            gradient.append((full.sum(0) + ridge * extra).ravel())
        return value, np.concatenate(gradient)

    theta = np.zeros(cut[-1] + (count * classes if sub5 else 0))
    start = np.log((counts.sum(0) + .5) / (votes + .5 * classes))
    theta[:classes] = start - start.mean()
    best, receipt = _optimize(loss_grad, theta, rule)
    a, b, shared, d, extra = unpack(best)
    if back is not None:
        shared, d = shared @ back.T, d @ back.T
    if sub5:
        receipt |= {"sub5_intercepts": {l: dict(zip(EMOTIONS, extra[i].tolist())) for i, l in enumerate(languages)},
                    "low_count_pairs": int(low.sum())}
    return EmotionHead(a, b, shared, d, languages), receipt


# Kernel features.

def normalized(frame):
    x = frame.to_numpy(dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def cubic(a, b):
    return (1 + a @ b.T) ** 3


def choose_landmarks(paintings, count, seed):
    """At most ``count`` of the given fitting paintings; all of them when there are fewer."""
    names = sorted(set(paintings))
    if len(names) <= count:
        return tuple(names)
    return tuple(names[i] for i in np.sort(np.random.default_rng(seed).choice(len(names), count, replace=False)))


def fit_kernel_head(rows, v2, rule, config):
    """With n >= 5 rows only, the low-count intercepts of ``fit_sub5_head`` have no cells and stay exactly zero."""
    paintings = sorted(rows.painting.unique())
    landmarks = choose_landmarks(paintings, config["landmarks"], config["seed"])
    anchors = normalized(v2.loc[list(landmarks)])
    values, vectors = np.linalg.eigh(cubic(anchors, anchors))
    keep = values > config["relative_eigenvalue_floor"] * values[-1]
    whiten = vectors[:, keep] / np.sqrt(values[keep])
    x = np.ascontiguousarray(cubic(normalized(v2.loc[paintings]), anchors) @ whiten)
    head, receipt = fit_sub5_head(rows, x, rule)
    dual = Head(head.intercept, head.language_intercepts, whiten @ head.shared, head.deviations @ whiten.T,
                head.languages)
    return KernelHead(dual, landmarks), receipt | {"landmarks": len(landmarks), "rank": int(keep.sum())}


# One fitting population: both head families.

def fit_family(reference, table, features, track1, config, all_pairs, names=HEADS):
    """The requested heads on one training set. ``reference`` holds its n >= 5 pairs, ``table`` all vote counts."""
    rule, heads, receipts = track1["ridge"], {}, {}
    rows = training_rows(table, reference, all_pairs)
    order = sorted(rows.painting.unique())
    if all_pairs:
        for name in (n for n in (*ENCODERS, ARM) if n in names):
            x = np.ascontiguousarray(features[name].loc[order].to_numpy(dtype=np.float64))
            heads[name], receipts[name] = fit_sub5_head(rows, x, rule)
    else:  # the unchanged R1 code path
        heads, receipts = fit_heads(reference, features, track1)
        heads[ARM], receipts[ARM] = science.fit_arm(ARM, reference, features, None, rule)
    if KERNEL in names:
        heads[KERNEL], receipts[KERNEL] = fit_kernel_head(rows, features[ARM], rule, config["kernel"])
    if EMOTION8 in names:
        x = np.ascontiguousarray(features[ARM].loc[order].to_numpy(dtype=np.float64))
        heads[EMOTION8], receipts[EMOTION8] = fit_emotion_head(rows, x, rule, all_pairs)
    return heads, receipts


def head_predictions(heads, keys, features):
    """Six-decimal probabilities of every head on ``keys``."""
    keys = keys[KEYS].reset_index(drop=True)
    frame = component_predictions({n: heads[n] for n in ENCODERS}, keys, features)
    frame[ARM] = science.arm_probabilities(heads[ARM], keys, features, None, ARM)
    paintings, languages = sorted(keys.painting.unique()), sorted(keys.language.unique())
    at = (pd.Index(paintings).get_indexer(keys.painting), pd.Index(languages).get_indexer(keys.language))
    if KERNEL in heads:
        head = heads[KERNEL]
        x = cubic(normalized(features[ARM].loc[paintings]), normalized(features[ARM].loc[list(head.landmarks)]))
        frame[KERNEL] = expit(head.head.logits(x, languages)[at]).round(6)
    if EMOTION8 in heads:
        x = features[ARM].loc[paintings].to_numpy(dtype=np.float64)
        frame[EMOTION8] = heads[EMOTION8].positive(x, languages)[at].round(6)
    return frame


def inner_splits(train, track1, fold):
    """The R1 bank's inner painting split: [(fit pairs, query pairs)]."""
    names = sorted(train.painting.unique())
    index = train.painting.map(dict(zip(names, painting_splits(names, track1["inner_seed"] + fold,
                                                               track1["inner_folds"]))))
    return [(train.loc[index.ne(s)], train.loc[index.eq(s)]) for s in range(track1["inner_folds"])]


# Composition of K1.

def v2_part(frame, parts):
    values = frame[list(parts)].to_numpy(dtype=np.float64)
    return values[:, 0] if len(parts) == 1 else values.mean(axis=1).round(6)


def core_frame(predictions, parts):
    """Component frame with ``fixed`` and the K1 mix; the V2 column holds the averaged V2 part."""
    frame = predictions[[*KEYS, *ENCODERS]].assign(**{ARM: v2_part(predictions, parts)})
    return science.mix_columns(frame, K1)


def k1_banks(train, inner, parts, visual, minimum_languages):
    if train.n.lt(data.MIN_ANNOTATORS).any():
        raise ValueError("The neighborhood bank takes pairs with at least five votes only")
    inner = core_frame(inner.sort_values(KEYS, ignore_index=True), parts)
    return science.banks(train, inner, visual, K1, minimum_languages)


def corrected_k1(bank_set, keys, outer, parts, visual, neighborhood):
    outer = core_frame(outer, parts)
    corrected, _ = science.corrections(bank_set, keys, visual, outer, K1, neighborhood)
    return science.systems_frame(outer, corrected, (ARM,), K1)[[*KEYS, ARM, "K1_mix", "K1"]]


# The rule.

def decide_rows(report, rule):
    return plan44.decide(report, [REFERENCE, *ROWS], REFERENCE, rule)


def nested_crossfit(gold, frame, config):
    out = plan44.nested_crossfit(gold, frame, [REFERENCE, *ROWS], REFERENCE, config)
    return out | {"procedure": "the EXP-046 row checks on four folds (4 of 4 fold wins), scored minus R1 on the fifth"}


def final_decision(rows_decision, nested):
    """A row also needs a positive held-out mean of the nested cross-fit; that check is shared by all rows."""
    positive = nested["mean_filtered_delta"] > 0
    selected = rows_decision["selected"] if positive else REFERENCE
    changed = selected != REFERENCE
    reason = rows_decision["reason"] if positive or rows_decision["selected"] == REFERENCE else (
        f"{rows_decision['selected']} passes its own checks, but the nested cross-fit mean "
        f"{nested['mean_filtered_delta']:+.6f} is not positive")
    return {"selected": selected, "decision": "CHANGED" if changed else "NO_CHANGE", "nested_positive": positive,
            "reason": reason}


fold_report = plan43.fold_report


# The saved K1 bundle of a selected row, and its January prediction.

def save_bundle(folder, row, heads, bank_set, features, paintings, neighborhood, provenance):
    from .exp036_io import sha, write

    folder.mkdir(parents=True)
    arrays = {}
    for name, head in heads.items():
        source = head.head if isinstance(head, KernelHead) else head
        for field in ("intercept", "language_intercepts", "shared", "deviations", "languages"):
            arrays[f"{name}:{field}"] = np.asarray(getattr(source, field))
        if isinstance(head, KernelHead):
            arrays[f"{name}:landmarks"] = np.asarray(head.landmarks, dtype=str)
    np.savez_compressed(folder / "heads.npz", **arrays)
    banks = {}
    for system, bank in bank_set.items():
        banks |= {f"{system}:paintings": bank.numerator.index.to_numpy(dtype=str),
                  f"{system}:languages": bank.numerator.columns.to_numpy(dtype=str),
                  f"{system}:numerator": bank.numerator.to_numpy(), f"{system}:votes": bank.votes.to_numpy()}
    np.savez_compressed(folder / "banks.npz", **banks)
    np.savez_compressed(folder / "train_features.npz", paintings=np.asarray(paintings, dtype=str),
                        **{name: features[name].loc[list(paintings)].to_numpy() for name in (*ENCODERS, ARM)})
    write(folder / "manifest.json", {"experiment": "EXP-046", "row": row, "v2_parts": list(RECIPES[row][1]),
                                     "all_pairs": RECIPES[row][0], "sub5_at_prediction": 0,
                                     "neighborhood": neighborhood, "provenance": provenance,
                                     "files": {p.name: sha(p) for p in sorted(folder.iterdir())}})


def load_bundle(folder):
    from .competition_neighborhood import ResidualBank
    from .exp036_io import check, read

    meta = read(folder / "manifest.json")
    check(folder, meta["files"])
    if meta["row"] not in ROWS or tuple(meta["v2_parts"]) != RECIPES[meta["row"]][1]:
        raise ValueError(f"Unknown EXP-046 recipe in {folder}")
    heads = {}
    with np.load(folder / "heads.npz", allow_pickle=False) as state:
        for name in (*ENCODERS, *meta["v2_parts"]):
            fields = [state[f"{name}:{f}"] for f in ("intercept", "language_intercepts", "shared", "deviations")]
            languages = tuple(state[f"{name}:languages"].tolist())
            if name == EMOTION8:
                heads[name] = EmotionHead(*fields, languages)
                continue
            head = Head(float(fields[0]), *fields[1:], languages)
            heads[name] = KernelHead(head, tuple(state[f"{name}:landmarks"].tolist())) if name == KERNEL else head
    with np.load(folder / "train_features.npz", allow_pickle=False) as saved:
        paintings = saved["paintings"].tolist()
        train = {n: pd.DataFrame(saved[n], index=paintings) for n in (*ENCODERS, ARM)}
    visual, banks = science.spaces(train, K1), {}
    with np.load(folder / "banks.npz", allow_pickle=False) as state:
        for system in ("R0", *K1):
            names, columns = state[f"{system}:paintings"].tolist(), state[f"{system}:languages"].tolist()
            banks[system] = ResidualBank(visual[system].loc[names],
                                         pd.DataFrame(state[f"{system}:numerator"], index=names, columns=columns),
                                         pd.DataFrame(state[f"{system}:votes"], index=names, columns=columns))
    return meta, heads, banks, train


def predict_bundle(folder, inputs, test):
    """K1' on the requested pairs from the saved bundle and the test features (frames by painting)."""
    meta, heads, banks, train = load_bundle(folder)
    if set(train[ARM].index) & set(inputs.painting):
        raise ValueError("A requested painting ID is also a training bank painting")
    features = {n: pd.concat([train[n], test[n].astype(train[n].dtypes.iloc[0])]) for n in train}
    keys = inputs[KEYS].reset_index(drop=True)
    return corrected_k1(banks, keys, head_predictions(heads, keys, features), meta["v2_parts"],
                        science.spaces(features, K1), meta["neighborhood"])
