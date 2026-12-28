"""EXP-049: views of the large models, the frozen grid over pairs and weights, and the nested decision (CPU logic).

The heads, the neighbourhood correction, its bank and the rounding are the EXP-046 code. A grid row is
``(V_new, a, f, C_old, b, w)``:

    V  = (1-a) V_ABC + a V_new,  K1' = correction(f Fixed + (1-f) V),  C = (1-b) C_old + b C32,
    final = (1-w) K1' + w C,  every step rounded to six decimals.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from . import exp038 as science
from . import exp046 as plan46
from .competition_neighborhood import make_bank, predict_correction
from .competition_stack import compare
from .data import KEYS, MIN_ANNOTATORS
from .metrics import MIN_CONTRAST_LANGUAGES, MIN_LOSS_PAIRS

REFERENCE = "ABC"
PARTS = plan46.RECIPES["ABC"][1]
HEADS = ("linear", "kernel", "emotion8")
C32 = "C32"
FIELDS = ("V_new", "a", "f", "C_old", "b", "w")


# Views.

def choose_view(scores, order):
    """Highest inner filtered Contrast; the first view in the listed order on an exact tie."""
    if set(scores) != set(order):
        raise ValueError("Every view needs a score")
    return max(order, key=lambda v: scores[v])


def model_part(frame, model):
    """One model's V part: round6 of the mean of its three heads."""
    return frame[[f"{model}_{h}" for h in HEADS]].to_numpy(dtype=np.float64).mean(axis=1).round(6)


# The grid.

def v_members(grid, models):
    """The V_new choices of the available models: singles, pairs, all."""
    names = [m for m in grid["order"] if m in models]
    out = [(m,) for m in names] + list(combinations(names, 2))
    if len(names) > 2:
        out.append(tuple(names))
    return out


def label(members):
    return "+".join(members) if members else "none"


def cores(grid, models):
    """The distinct K1' variants [(V_new members, a, f)]; a = 0 is one variant."""
    out = [((), 0, f) for f in grid["f"] if 0 in grid["a"]]
    return out + [(m, a, f) for m in v_members(grid, models) for a in grid["a"] if a for f in grid["f"]]


def c_parts(grid, with_c32):
    """The distinct C parts [(C_old, b)]; b = 1 is one part, written with an empty C_old."""
    out = [(c, 0) for c in grid["C_old"]]
    if with_c32:
        out += [(c, b) for c in grid["C_old"] for b in grid["b"] if 0 < b < 1] + [("", 1)]
    return out


def rows(grid, models, with_c32):
    """The whole grid once, in a fixed order, with the number of new models of every row."""
    out = []
    for members, a, f in cores(grid, models):
        for w in grid["w"]:
            for c_old, b in (c_parts(grid, with_c32) if w else [("", 0)]):
                out.append((label(members), a, f, c_old, b, w, len(members) + (1 if b else 0)))
    table = pd.DataFrame(out, columns=[*FIELDS, "new_models"])
    if table.duplicated(list(FIELDS)).any():
        raise ValueError("The grid has a duplicate row")
    return table


def reference_row(table, grid):
    """The index of ABC, which must be exactly one grid row."""
    ref = grid["reference"]
    hit = table.V_new.eq("none") & table.f.eq(ref["f"]) & table.C_old.eq(ref["C_old"]) & table.b.eq(ref["b"]) & \
        table.w.eq(ref["w"])
    if hit.sum() != 1:
        raise ValueError("ABC is not a point of the grid")
    return int(np.flatnonzero(hit)[0])


# Composition.

def mix(first, second, weight):
    """round6((1 - weight) first + weight second)."""
    return ((1 - weight) * first + weight * second).round(6) if weight else np.asarray(first, dtype=np.float64)


def k1_mix(frame, members, a, f):
    """The uncorrected K1' mix of one component frame (ABC heads and the new models' heads)."""
    v = plan46.v2_part(frame, PARTS)
    if a:
        parts = [model_part(frame, m) for m in members]
        v = mix(v, parts[0] if len(parts) == 1 else np.mean(parts, axis=0).round(6), a)
    fixed = science.mix_columns(frame[[*KEYS, *plan46.ENCODERS]], {}).fixed.to_numpy()
    return (f * fixed + (1 - f) * v).round(6)


def corrected(train, inner, outer, visual, neighborhood, members, a, f):
    """K1' on ``outer``'s pairs. The bank holds only ``train`` pairs with their own inner predictions."""
    if train.n.lt(MIN_ANNOTATORS).any():
        raise ValueError("The neighborhood bank takes pairs with at least five votes only")
    inner = inner.sort_values(KEYS, ignore_index=True)
    bank = make_bank(train, inner[KEYS].assign(p_positive=k1_mix(inner, members, a, f)), visual,
                     neighborhood["minimum_bank_languages"])
    base = outer[KEYS].assign(p_positive=k1_mix(outer, members, a, f))
    out = predict_correction(bank, outer[KEYS].reset_index(drop=True), visual, base, neighborhood)
    return out[KEYS].assign(p_positive=out.corrected.to_numpy())


def c_part(c_old, b, components):
    return components[C32] if b == 1 else mix(components[c_old], components.get(C32), b)


def grid_values(table, core_values, components):
    """Yield (row indices, rows x pairs predictions) for one K1' variant at a time."""
    blocks = {(c, b): c_part(c, b, components) for c, b in {(r.C_old, r.b) for r in table.itertuples() if r.w}}
    for (v, a, f), part in table.groupby(["V_new", "a", "f"], sort=False):
        k1 = core_values[(v, a, f)]
        yield part.index.to_numpy(), np.stack([mix(k1, blocks.get((r.C_old, r.b)), r.w) for r in part.itertuples()])


# Fast scoring, the same rules as ``metrics.score``.

@dataclass
class Scope:
    """One scope of the P2 pairs (sorted by painting): per-painting Contrast and per-language losses of many rows."""

    keep: np.ndarray
    paintings: np.ndarray
    folds: np.ndarray
    start: np.ndarray
    size: np.ndarray
    p: np.ndarray
    centered: np.ndarray
    norm: np.ndarray
    scored: np.ndarray
    cell: np.ndarray
    counts: np.ndarray

    @classmethod
    def build(cls, gold, excluded):
        keep = np.flatnonzero(~gold.language.isin(excluded).to_numpy())
        block = gold.iloc[keep]
        names, start, size = np.unique(block.painting.to_numpy(), return_index=True, return_counts=True)
        if (np.repeat(names, size) != block.painting.to_numpy()).any():
            raise ValueError("The pairs are not sorted by painting")
        p = (block.k / block.n).to_numpy()
        centered = p - np.repeat(np.add.reduceat(p, start) / size, size)
        varies = np.maximum.reduceat(p, start) > np.minimum.reduceat(p, start)
        folds = block.fold.to_numpy()
        languages = pd.factorize(block.language, sort=True)[0]
        levels = np.unique(folds)
        counts = np.zeros((languages.max() + 1, len(levels)))
        cell = languages * len(levels) + np.searchsorted(levels, folds)
        np.add.at(counts.reshape(-1), cell, 1)
        return cls(keep, names, folds[start], start, size, p, centered,
                   np.sqrt(np.add.reduceat(centered ** 2, start)), varies & (size >= MIN_CONTRAST_LANGUAGES), cell, counts)

    def contrasts(self, values):
        """(rows, scored paintings) Pearson; a constant prediction scores zero."""
        q = values[:, self.keep]
        top, low = np.maximum.reduceat(q, self.start, axis=1), np.minimum.reduceat(q, self.start, axis=1)
        q = q - np.repeat(np.add.reduceat(q, self.start, axis=1) / self.size, self.size, axis=1)
        norm = np.sqrt(np.add.reduceat(q ** 2, self.start, axis=1))
        cross = np.add.reduceat(q * self.centered, self.start, axis=1)
        flat = top == low
        r = np.where(flat, 0., cross / np.where(flat | ~self.scored, 1., norm * self.norm))
        return r[:, self.scored]

    def losses(self, values):
        """(rows, languages, folds) sums of the binary Log Loss."""
        q = values[:, self.keep].clip(.01, .99)
        loss = -(self.p * np.log2(q) + (1 - self.p) * np.log2(1 - q))
        return np.stack([np.bincount(self.cell, row, self.counts.size) for row in loss]).reshape(-1, *self.counts.shape)


@dataclass
class Scores:
    """Everything the choice needs: ``contrast`` (rows x scored paintings) and ``loss`` sums, per scope."""

    contrast: dict
    folds: dict
    paintings: dict
    loss: dict
    counts: dict

    def summary(self, folds=None):
        """{scope: (Contrast, Log Loss) of every row} on the given folds (default: all)."""
        out = {}
        for scope in self.contrast:
            levels = np.unique(self.folds[scope])
            use = levels if folds is None else np.asarray(folds)
            at = np.isin(levels, use)
            pairs = self.counts[scope][:, at].sum(1)
            language = self.loss[scope][:, :, at].sum(2)[:, pairs >= MIN_LOSS_PAIRS] / pairs[pairs >= MIN_LOSS_PAIRS]
            out[scope] = (self.contrast[scope][:, np.isin(self.folds[scope], use)].mean(1), language.mean(1))
        return out


def score_grid(gold, table, values, excluded):
    """``values``: iterator of (indices, predictions) in ``gold`` order (sorted by painting and language)."""
    scopes = {"full": Scope.build(gold, []), "filtered": Scope.build(gold, excluded)}
    contrast = {s: np.full((len(table), int(v.scored.sum())), np.nan) for s, v in scopes.items()}
    loss = {s: np.full((len(table), *v.counts.shape), np.nan) for s, v in scopes.items()}
    for index, block in values:
        for name, scope in scopes.items():
            contrast[name][index] = scope.contrasts(block)
            loss[name][index] = scope.losses(block)
    if any(np.isnan(v).any() for v in (*contrast.values(), *loss.values())):
        raise ValueError("A grid row was not scored")
    return Scores(contrast, {s: v.folds[v.scored] for s, v in scopes.items()},
                  {s: v.paintings[v.scored] for s, v in scopes.items()}, loss, {s: v.counts for s, v in scopes.items()})


# The rule.

def eligible(summary, reference, rule):
    ok = summary["full"][0] >= summary["full"][0][reference]
    for scope in summary:
        ok &= summary[scope][1] - summary[scope][1][reference] <= rule["maximum_log_loss_delta"]
    ok[reference] = True
    return ok


def choose(table, summary, reference, rule, tolerance):
    """Best filtered Contrast among eligible rows; within the tolerance fewer new models, then the higher Contrast,
    then grid order."""
    contrast = np.where(eligible(summary, reference, rule), summary["filtered"][0], -np.inf)
    tied = np.flatnonzero(contrast >= contrast.max() - tolerance)
    fewest = table.new_models.to_numpy()[tied]
    tied = tied[fewest == fewest.min()]
    return int(tied[np.argmax(contrast[tied])])


def nested(table, scores, reference, config):
    """The choice on four folds, scored on the fifth; the held-out paintings of all folds are joined."""
    rule, tolerance = config["decision"], config["grid"]["tie_tolerance"]
    levels = [int(f) for f in np.unique(scores.folds["filtered"])]
    chosen, joined = [], {s: np.full(v.shape[1], np.nan) for s, v in scores.contrast.items()}
    for held in levels:
        pick = choose(table, scores.summary([f for f in levels if f != held]), reference, rule, tolerance)
        for scope, values in scores.contrast.items():
            at = scores.folds[scope] == held
            joined[scope][at] = values[pick, at] - values[reference, at]
        chosen.append({"held_out_fold": held, "row": pick, **row_dict(table, pick),
                       "held_out_filtered_delta": float(joined["filtered"][scores.folds["filtered"] == held].mean())})
    result = compare(joined["filtered"], rule)
    wins = sum(c["held_out_filtered_delta"] > 0 for c in chosen)
    return {"folds": chosen, "filtered": result, "fold_wins": wins, "full_delta": float(joined["full"].mean()),
            "accepted": bool(result["bootstrap_95"][0] > 0 and wins >= rule["minimum_fold_wins"])}


def row_dict(table, index):
    row = table.loc[index]
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}


def in_sample(scores, index, reference, rule):
    """The candidate against ABC on all five folds (optimistic: it was chosen here)."""
    out = {}
    summary = scores.summary()
    for scope, values in scores.contrast.items():
        delta, folds = values[index] - values[reference], scores.folds[scope]
        by_fold = {int(f): float(delta[folds == f].mean()) for f in np.unique(folds)}
        out[scope] = compare(delta, rule) | {
            "contrast": float(summary[scope][0][index]), "log_loss": float(summary[scope][1][index]),
            "log_loss_delta": float(summary[scope][1][index] - summary[scope][1][reference]),
            "fold_deltas": by_fold, "fold_wins": sum(v > 0 for v in by_fold.values())}
    return out


def decide(table, scores, reference, config):
    rule = config["decision"]
    candidate = choose(table, scores.summary(), reference, rule, config["grid"]["tie_tolerance"])
    check = nested(table, scores, reference, config)
    accepted = candidate != reference and check["accepted"]
    return {"candidate": {"row": candidate, **row_dict(table, candidate)},
            "in_sample": in_sample(scores, candidate, reference, rule), "nested": check,
            "decision": "CHANGED" if accepted else "NO_CHANGE", "selected": candidate if accepted else reference}


def c_choice(row):
    if not row.w:
        return "none"
    return C32 if row.b == 1 else row.C_old + (f"+{C32}" if row.b else "")


def pair_table(table, scores, reference, rule):
    """The best eligible weights of every (V_new, C choice)."""
    summary = scores.summary()
    ok = eligible(summary, reference, rule)
    frame = scored_table(table, summary, reference).assign(eligible=ok, C_choice=[c_choice(r) for r in table.itertuples()])
    frame = frame.sort_values("filtered_contrast", ascending=False, kind="stable")
    best = frame.sort_values("eligible", ascending=False, kind="stable").groupby(["V_new", "C_choice"], sort=False).head(1)
    return best.sort_values("filtered_contrast", ascending=False, kind="stable")


def scored_table(table, summary, reference):
    out = table.copy()
    for scope, (contrast, loss) in summary.items():
        out[f"{scope}_contrast"], out[f"{scope}_contrast_delta"] = contrast, contrast - contrast[reference]
        out[f"{scope}_log_loss"], out[f"{scope}_log_loss_delta"] = loss, loss - loss[reference]
    return out


# One model's heads (the ABC recipe of the V part on another feature frame).

def fit_model(rows, features, rule, kernel):
    """Linear, kernel and eight-emotion heads on the n >= 1 rows, each with the sub5 term."""
    x = np.ascontiguousarray(features.loc[sorted(rows.painting.unique())].to_numpy(dtype=np.float64))
    heads, receipts = {}, {}
    heads["linear"], receipts["linear"] = plan46.fit_sub5_head(rows, x, rule)
    heads["kernel"], receipts["kernel"] = plan46.fit_kernel_head(rows, features, rule, kernel)
    heads["emotion8"], receipts["emotion8"] = plan46.fit_emotion_head(rows, x, rule, True)
    return heads, receipts


def linear_predictions(head, keys, features):
    return science.arm_probabilities(head, keys[KEYS].reset_index(drop=True), {plan46.ARM: features}, None, plan46.ARM)


def model_predictions(heads, keys, features, model):
    """Six-decimal probabilities of the three heads; the landmarks come from ``features`` too."""
    from scipy.special import expit

    keys = keys[KEYS].reset_index(drop=True)
    paintings, languages = sorted(keys.painting.unique()), sorted(keys.language.unique())
    at = (pd.Index(paintings).get_indexer(keys.painting), pd.Index(languages).get_indexer(keys.language))
    kernel = heads["kernel"]
    x = plan46.cubic(plan46.normalized(features.loc[paintings]), plan46.normalized(features.loc[list(kernel.landmarks)]))
    return keys.assign(**{
        f"{model}_linear": linear_predictions(heads["linear"], keys, features),
        f"{model}_kernel": expit(kernel.head.logits(x, languages)[at]).round(6),
        f"{model}_emotion8": heads["emotion8"].positive(features.loc[paintings].to_numpy(dtype=np.float64),
                                                        languages)[at].round(6)})
