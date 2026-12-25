"""EXP-047: the neighborhood bank from every voted pair, and the C6 weight, around the unchanged EXP-046 ABC heads."""

import pandas as pd

from . import exp038 as science
from . import exp044 as plan44
from . import exp045 as plan45
from . import exp046 as plan46
from .data import KEYS

ROW46 = "ABC"
PARTS = plan46.RECIPES[ROW46][1]
REFERENCE, ROWS = "Q0", ("Q1", "Q2", "Q3", "Q4", "Q5")
BANKS = ("n5", "n1")


def bank_rows(train, table, bank):
    """The voted pairs of the bank: exactly the paintings of ``train`` (n >= 5 pairs), with or without n < 5."""
    return plan46.training_rows(table, train, bank == "n1")[[*KEYS, "k", "n"]]


def make_banks(rows, inner, visual, minimum_languages):
    """The unchanged bank construction on ``rows``; ``inner`` holds the cross-fitted head predictions of those pairs."""
    keys = pd.MultiIndex.from_frame(rows[KEYS])
    inner = inner.loc[pd.MultiIndex.from_frame(inner[KEYS]).isin(keys)].sort_values(KEYS, ignore_index=True)
    if not inner[KEYS].equals(rows[KEYS].sort_values(KEYS, ignore_index=True)):
        raise ValueError("The cross-fitted predictions do not cover the bank pairs")
    return science.banks(rows, plan46.core_frame(inner, PARTS), visual, plan46.K1, minimum_languages)


def final_row(k1, c6, keys, c6_weight):
    """round6((1 - w) K1' + w C6), through the EXP-044/045 composition code."""
    weights = {"K1": round(1 - c6_weight, 6), "C6": c6_weight}
    keys = keys[KEYS].sort_values(KEYS, ignore_index=True)
    return plan45.final(science.system_frame(k1, "K1"), c6, keys, {"final": {"weights": weights}})


def decide(report, nested, rule):
    """(row checks, final decision): the EXP-046 rule with Q0 as the reference."""
    rows = plan44.decide(report, [REFERENCE, *ROWS], REFERENCE, rule)
    positive = nested["mean_filtered_delta"] > 0
    selected = rows["selected"] if positive else REFERENCE
    reason = rows["reason"] if positive or rows["selected"] == REFERENCE else (
        f"{rows['selected']} passes its own checks, but the nested cross-fit mean "
        f"{nested['mean_filtered_delta']:+.6f} is not positive")
    return rows, {"selected": selected, "decision": "NO_CHANGE" if selected == REFERENCE else "CHANGED",
                  "nested_positive": positive, "reason": reason}


def nested_crossfit(gold, frame, config):
    out = plan44.nested_crossfit(gold, frame, [REFERENCE, *ROWS], REFERENCE, config)
    return out | {"procedure": "the EXP-047 row checks on four folds (4 of 4 fold wins), scored minus Q0 on the fifth"}
