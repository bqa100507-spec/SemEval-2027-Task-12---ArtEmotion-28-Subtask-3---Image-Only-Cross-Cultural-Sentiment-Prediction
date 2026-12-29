"""EXP-051 rows on top of the frozen EXP-046 ABC system.

N: a sharper setting of the neighborhood correction. E: the three V2 heads read V2 plus the external emotion block.
M: the neighbor similarity is the mean of five cosines (the four ABC blocks and phi). The mix, the n >= 5 bank of
competition paintings and C6 are those of ABC.
"""

from . import data
from . import exp038 as science
from . import exp046 as plan46
from . import exp049 as plan49
from . import exp050 as plan50
from .competition_neighborhood import make_bank, predict_correction
from .data import KEYS, MIN_ANNOTATORS

REFERENCE = plan50.REFERENCE
SETTING = ("neighbors", "kernel_temperature", "zero_residual_pseudovotes")
E_COLUMNS = tuple(f"E_{h}" for h in plan49.HEADS)


def arms(row, cfg):
    """The letters of a row; ABC has none."""
    if row != REFERENCE and row not in cfg["rows"]:
        raise ValueError(f"Unknown row {row}")
    return set() if row == REFERENCE else set(row)


def correction_rule(neighborhood, cfg, row):
    """The frozen correction recipe, with the setting of arm N in the rows that contain it."""
    on = arms(row, cfg)
    if any(neighborhood[k] != cfg["ABC_correction"][k] for k in SETTING):
        raise ValueError("The ABC correction differs from the config")
    return {**neighborhood, **cfg["N"]} if "N" in on else dict(neighborhood)


def k1_mix(frame, row, cfg):
    if "E" not in arms(row, cfg):
        return plan50.k1_mix(frame, REFERENCE)
    if not set(E_COLUMNS) <= set(frame):
        raise ValueError(f"Row {row} needs the external model")
    fixed = science.mix_columns(frame[[*KEYS, *plan46.ENCODERS]], {}).fixed.to_numpy()
    return (.5 * fixed + .5 * frame[list(E_COLUMNS)].to_numpy(dtype=float).mean(axis=1).round(6)).round(6)


def corrected(train, inner, outer, visual, neighborhood, cfg, row, visual_m=None):
    """K1' of one row on ``outer``'s pairs. ``visual_m`` is the five-block space of the rows with M."""
    if train.n.lt(MIN_ANNOTATORS).any():
        raise ValueError("The neighborhood bank takes pairs with at least five votes only")
    if "M" in arms(row, cfg):
        if visual_m is None:
            raise ValueError(f"Row {row} needs the external model")
        visual = visual_m
    rule, inner = correction_rule(neighborhood, cfg, row), inner.sort_values(KEYS, ignore_index=True)
    data.require_same_pairs(train[KEYS], inner[KEYS])
    bank = make_bank(train, inner[KEYS].assign(p_positive=k1_mix(inner, row, cfg)), visual, rule["minimum_bank_languages"])
    base = outer[KEYS].assign(p_positive=k1_mix(outer, row, cfg))
    out = predict_correction(bank, outer[KEYS].reset_index(drop=True), visual, base, rule)
    return out[KEYS].assign(p_positive=out.corrected.to_numpy())


def pilot_gate(report, cfg):
    """The research gate after the pilot: E or M with a positive filtered gain and enough fold wins."""
    rule, out = cfg["pilot_gate"], {}
    for row in rule["rows"]:
        delta, wins = report[row]
        out[row] = {"filtered_delta": delta, "fold_wins": wins,
                    "passes": bool(delta > rule["filtered_delta_above"] and wins >= rule["minimum_fold_wins"])}
    return {"rows": out, "open": any(r["passes"] for r in out.values()), "looked_at_p2": True}
