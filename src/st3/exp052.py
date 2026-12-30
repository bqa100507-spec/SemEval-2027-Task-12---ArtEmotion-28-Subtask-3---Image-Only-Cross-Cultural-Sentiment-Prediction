"""EXP-052 rows on top of the frozen EXP-051 NE system (CPU logic).

F: the three encoder heads of Fixed Ridge read their feature plus phi. R: the heads that read phi also read psi (a
hidden layer of an external emotion MLP, predicted captions, or both). T: the three V2 heads read the mean of seven
looks. The NE correction with its neighbour space and bank, C6 and all weights stay.
"""

from . import data
from . import exp038 as science
from . import exp043 as plan43
from . import exp044 as plan44
from .competition_neighborhood import make_bank, predict_correction
from .competition_stack import ENCODERS
from .data import KEYS, MIN_ANNOTATORS
from .exp049 import HEADS

import numpy as np

REFERENCE = "NE"
ROWS = ("F", "R", "T", "FR", "FT", "RT", "FRT")
V, LOOKS = "V", "VL"  # the V2 heads on the original picture and on the seven looks
BLOCKS = (V, LOOKS, *ENCODERS)


def arms(row):
    if row != REFERENCE and row not in ROWS:
        raise ValueError(f"Unknown row {row}")
    return set() if row == REFERENCE else set(row)


def columns(block, kind):
    """The head columns of one block; ``kind`` is phi (V2 or encoder + phi) or psi (+ phi + psi)."""
    return [f"{block}_{kind}_{h}" for h in HEADS] if block in (V, LOOKS) else [f"{block}_{kind}"]


def parts(row):
    """({encoder: column}, the three V2 columns) of a row."""
    on = arms(row)
    kind = "psi" if "R" in on else "phi"
    encoders = {e: columns(e, kind)[0] if "F" in on else e for e in ENCODERS}
    return encoders, columns(LOOKS if "T" in on else V, kind)


def needed(rows):
    """[(kind, block)] of the head jobs behind ``rows``, in a fixed order."""
    out = set()
    for row in rows:
        on = arms(row)
        kinds = ("phi", "psi") if "R" in on else ("phi",)
        out |= {(k, LOOKS if "T" in on else V) for k in kinds}
        out |= {(k, e) for k in kinds for e in ENCODERS if "F" in on}
    return [(k, b) for b in BLOCKS for k in ("phi", "psi") if (k, b) in out]


# The inner choice of psi.

def psi_options(cfg):
    """[label]: scale 0 first, then the sources in their listed order, the smaller scale first."""
    return ["0"] + [f"{source}@{scale:g}" for source in cfg["sources"] for scale in cfg["scales"] if scale]


def split_option(label):
    source, _, scale = label.partition("@")
    return (None, 0) if label == "0" else (source, float(scale))


def choose_option(scores, options):
    """Highest inner filtered Contrast; the option listed first on an exact tie."""
    if set(scores) != set(options):
        raise ValueError("Every option needs a score")
    return max(options, key=lambda o: scores[o])


# Composition.

def fixed_part(frame, row):
    encoders, _ = parts(row)
    values = frame[KEYS].assign(**{e: frame[c].to_numpy() for e, c in encoders.items()})
    return science.mix_columns(values, {}).fixed.to_numpy()


def v_part(frame, row):
    return frame[parts(row)[1]].to_numpy(dtype=np.float64).mean(axis=1).round(6)


def k1_mix(frame, row):
    return (.5 * fixed_part(frame, row) + .5 * v_part(frame, row)).round(6)


def corrected(train, inner, outer, visual, rule, row):
    """K1' of one row on ``outer``'s pairs with the NE correction ``rule``."""
    if train.n.lt(MIN_ANNOTATORS).any():
        raise ValueError("The neighborhood bank takes pairs with at least five votes only")
    inner = inner.sort_values(KEYS, ignore_index=True)
    data.require_same_pairs(train[KEYS], inner[KEYS])
    bank = make_bank(train, inner[KEYS].assign(p_positive=k1_mix(inner, row)), visual, rule["minimum_bank_languages"])
    base = outer[KEYS].assign(p_positive=k1_mix(outer, row))
    out = predict_correction(bank, outer[KEYS].reset_index(drop=True), visual, base, rule)
    return out[KEYS].assign(p_positive=out.corrected.to_numpy())


# The rule.

def decide_rows(report, rows, rule):
    checks = {}
    for name in rows:
        got = plan43.row_checks(report, name, REFERENCE, rule)
        extra = {"filtered_gain_minimum": got["numbers"]["filtered_contrast_delta"] >= rule["minimum_filtered_gain"],
                 "bootstrap_lower_positive": got["report_only"]["filtered_bootstrap_95"][0] > 0}
        found = got["checks"] | extra
        checks[name] = got | {"checks": found, "passed": all(found.values())}
    contrasts = {n: report["filtered"]["systems"][n]["pooled"]["cultural_contrast"] for n in (REFERENCE, *rows)}
    selected, reason = plan44.choose_row(contrasts, checks, REFERENCE, rule)
    return {"selected": selected, "reason": reason, "checks": checks, "filtered_contrast": contrasts,
            "passing": [n for n in rows if checks[n]["passed"]]}


def nested_crossfit(gold, frame, rows, config):
    """The whole rule on four folds (4 of 4 fold wins), scored minus NE on the fifth."""
    joined = gold[[*KEYS, "fold", "k", "n"]].merge(frame.drop(columns="fold"), on=KEYS, validate="one_to_one")
    outer, folds = [], sorted(int(f) for f in gold.fold.unique())
    for held in folds:
        report = plan43.fold_report(gold, frame, [REFERENCE, *rows], REFERENCE, config, [f for f in folds if f != held])
        choice = decide_rows(report, rows, config["decision"])
        block = joined.loc[joined.fold.eq(held) & ~joined.language.isin(config["test_like_excluded"])]
        delta = (science.pooled(block, choice["selected"])["cultural_contrast"]
                 - science.pooled(block, REFERENCE)["cultural_contrast"])
        outer.append({"held_out_fold": held, "selected_on_other_folds": choice["selected"], "reason": choice["reason"],
                      "held_out_filtered_delta": delta})
    return {"folds": outer, "mean_filtered_delta": float(np.mean([o["held_out_filtered_delta"] for o in outer]))}


def final_decision(choice, nested):
    """NO_CHANGE unless a row passes its checks and the nested mean is positive."""
    positive = nested["mean_filtered_delta"] > 0
    selected = choice["selected"] if positive else REFERENCE
    reason = choice["reason"] if positive or choice["selected"] == REFERENCE else (
        f"{choice['selected']} passes its own checks, but the nested mean {nested['mean_filtered_delta']:+.6f} is not positive")
    return {"selected": selected, "decision": "NO_CHANGE" if selected == REFERENCE else "CHANGED",
            "nested_positive": positive, "reason": reason}


def development_stop(scores, selected, limit):
    """True when the selected row is more than ``limit`` below NE on Development: stop and look for a bug."""
    return selected != REFERENCE and (scores[selected]["full"]["cultural_contrast"]
                                      < scores[REFERENCE]["full"]["cultural_contrast"] - limit)
