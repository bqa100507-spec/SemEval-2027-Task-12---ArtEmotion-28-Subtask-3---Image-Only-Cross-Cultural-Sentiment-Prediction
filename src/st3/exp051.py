"""EXP-051: a sharper setting of the neighborhood correction (arm N) on top of the frozen EXP-046 ABC system.

Only the number of neighbors, the kernel temperature and the pseudo-votes change. The mix, the n >= 5 bank and the
neighbor space are those of ABC.
"""

from . import exp050 as plan50

REFERENCE = plan50.REFERENCE
SETTING = ("neighbors", "kernel_temperature", "zero_residual_pseudovotes")


def correction_rule(neighborhood, cfg, row):
    """The frozen correction recipe, with the setting of arm N in the rows that contain it."""
    if row != REFERENCE and row not in cfg["rows"]:
        raise ValueError(f"Unknown row {row}")
    if any(neighborhood[k] != cfg["ABC_correction"][k] for k in SETTING):
        raise ValueError("The ABC correction differs from the config")
    return {**neighborhood, **cfg["N"]} if row != REFERENCE and "N" in row else dict(neighborhood)


def corrected(train, inner, outer, visual, neighborhood, cfg, row):
    """K1' of one row that uses the ABC heads."""
    if row not in (REFERENCE, "N"):
        raise ValueError(f"Row {row} needs the external model")
    return plan50.corrected(train, inner, outer, visual, correction_rule(neighborhood, cfg, row), REFERENCE)
