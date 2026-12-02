"""EXP-041: a multi-family frozen VLM-embedding ensemble on the C2 recipe (pure CPU logic).

Everything statistical reuses ``st3.exp038`` unchanged: the Track 1 heads, the mixes, the neighborhood bank and
correction, the P2 report and the B1/B2 compositions. New here: the candidates over the available arms, the
score-first decision rule the owner approved on 2026-12-01, and its report-only diagnostics.
"""

import numpy as np
import pandas as pd

from . import exp038 as science
from .data import KEYS

BASE = ("E1", "E2", "E3")
NEW = ("V1", "V2", "V3", "V4")
SIMPLICITY = ("G1", "G3", "G2")  # Simplest first.
WINNERS_CURSE = ("The rule accepts any positive gain that passes lenient checks and takes the best of three "
                 "correlated candidates on the same P2 paintings, so the selected candidate's P2 gain is "
                 "optimistic (winner's curse). Read it with its bootstrap interval, which does not decide.")


def candidate_set(arms):
    """C2, plus G1-G3 over the available new arms. Without any new arm only C2 remains."""
    if not set(BASE) <= set(arms):
        raise ValueError("The sealed E1/E2/E3 arms are mandatory")
    new = tuple(a for a in NEW if a in arms)
    out = {"C2": BASE}
    if new:
        out |= {"G1": (*BASE, *new), "G2": science.VlmThird(("E1", "E2"), ("E3", *new)), "G3": ("E3", *new)}
    return out


def unavailable(candidates, pieces):
    states = {arm: (pieces.get(arm) or {}).get("state", "NOT_RUN") for arm in NEW}
    return {name: {"status": "NOT_AVAILABLE", "passed": False, "reason": f"no new arm is available ({states})",
                   "arm_states": states} for name in SIMPLICITY if name not in candidates}


def decide(report, names, rule):
    """The score-first rule against on-platform C2. The bootstrap and the trim are reported, not used."""
    out = {}
    for name in names:
        full, filtered = (report[scope]["comparisons"][f"{name}_minus_{rule['reference']}"]
                          for scope in ("full", "filtered"))
        checks = {"filtered_gain_positive": filtered["pooled_contrast_delta"] > 0,
                  "filtered_fold_wins": filtered["fold_wins"] >= rule["minimum_fold_wins"],
                  "full_no_regression": full["pooled_contrast_delta"] >= 0,
                  "log_loss_full": full["log_loss_delta"] <= rule["maximum_log_loss_delta"],
                  "log_loss_filtered": filtered["log_loss_delta"] <= rule["maximum_log_loss_delta"]}
        passed = all(checks.values())
        out[name] = {"status": "ACCEPTED" if passed else "REJECTED", "passed": passed, "checks": checks, "numbers": {
            "filtered_contrast": report["filtered"]["systems"][name]["pooled"]["cultural_contrast"],
            "filtered_contrast_delta": filtered["pooled_contrast_delta"],
            "filtered_fold_wins": filtered["fold_wins"], "filtered_fold_deltas": filtered["fold_deltas"],
            "full_contrast_delta": full["pooled_contrast_delta"], "full_log_loss_delta": full["log_loss_delta"],
            "filtered_log_loss_delta": filtered["log_loss_delta"]}, "report_only": {
            "filtered_bootstrap_95": filtered["bootstrap_95"], "full_bootstrap_95": full["bootstrap_95"],
            "filtered_trimmed_delta": filtered["trimmed_contrast_delta"],
            "full_trimmed_delta": full["trimmed_contrast_delta"]}}
    return out


def select(decisions, tolerance):
    """Highest filtered Contrast among accepted candidates; within ``tolerance`` the simplest (G1 < G3 < G2)."""
    return science.select(decisions, list(SIMPLICITY), tolerance)


def diversity(gold, frame, arms, config):
    """Per scope and arm: centered residual correlation with E3 and with Fixed Ridge, and Contrast minus E3."""
    from .exp037_diagnostics import pair_diversity, paired_bootstrap
    from .metrics import painting_scores

    joined = gold[KEYS + ["fold", "k", "n"]].merge(frame.drop(columns="fold"), on=KEYS, validate="one_to_one")
    joined["p"] = joined.k / joined.n
    out = {}
    for scope, block in science.scopes(joined, config["test_like_excluded"]):
        scored = painting_scores(block, prediction="E3")
        eligible = set(scored.loc[scored.status.eq("scored"), "painting"])
        rows = {}
        for arm in arms:
            row = {f"centered_residual_r_vs_{label}": pair_diversity(block, [other, arm], eligible)[0][
                "centered_residual_r"] for label, other in (("E3", "E3"), ("fixed", "R0_fixed")) if other != arm}
            if arm != "E3":
                table = science.painting_contrasts(block, [arm, "E3"])
                row["minus_E3"] = paired_bootstrap(table[arm], table["E3"], seed=config["diagnostic_seed"])
            rows[arm] = row
        out[scope] = rows
    return out


def language_deltas(gold, frame, names, reference="C2", excluded=()):
    """Per language: painting-centered deviation r and log loss (bits) of each system minus the reference.

    Contrast is a within-painting correlation over languages, so it does not exist for one language.
    """
    joined = gold[KEYS + ["k", "n"]].merge(frame.drop(columns="fold", errors="ignore"), on=KEYS,
                                           validate="one_to_one")
    joined["p"] = joined.k / joined.n
    systems = [reference, *[n for n in names if n != reference]]
    centered = joined.copy()
    for column in ("p", *systems):
        centered[column] = joined[column] - joined.groupby("painting")[column].transform("mean")
    rows = []
    for language, part in centered.groupby("language"):
        raw = joined.loc[part.index]
        values = {}
        for name in systems:
            varies = len(part) > 2 and part[name].std() > 0 and part.p.std() > 0
            q = raw[name].clip(.01, .99)
            values[name] = (float(np.corrcoef(part[name], part.p)[0, 1]) if varies else np.nan,
                            float((-(raw.p * np.log2(q) + (1 - raw.p) * np.log2(1 - q))).mean()))
        for name in systems[1:]:
            rows.append({"language": language, "test_like": language not in excluded, "pairs": len(part),
                         "system": name, "deviation_r": values[name][0], "log_loss": values[name][1],
                         "deviation_r_delta": values[name][0] - values[reference][0],
                         "log_loss_delta": values[name][1] - values[reference][1]})
    return pd.DataFrame(rows)


# Key audit against the names recorded by code in each arm's own environment.

def audit_names(checkpoint_keys, recorded, convert):
    """Checkpoint names (after the class's documented renaming) against the class's names.

    Only a *tied* name may be missing from the checkpoint: transformers fills it from its source weight.
    """
    mine, expected = set(convert(checkpoint_keys, recorded["conversion_mapping"])), set(recorded["class_keys"])
    missing = expected - mine
    tied = sorted(missing & set(recorded["tied_keys"]))
    return {"class": recorded["class"], "checkpoint_keys": len(mine), "class_keys": len(expected),
            "tied_missing": tied, "missing": sorted(missing - set(tied)), "unexpected": sorted(mine - expected)}


def require_audit(receipt, label):
    if receipt["missing"] or receipt["unexpected"]:
        raise ValueError(f"{label} checkpoint/class key mismatch: missing {receipt['missing'][:5]}, unexpected "
                         f"{receipt['unexpected'][:5]}")
    return receipt | {"status": "PASS"}


# Scheduling: single-GPU arms share the GPUs; the split arm then takes both.

def arm_seconds(count, measured):
    return measured["load_seconds"] + 30 + count / measured["items_per_second"]


def extraction_schedule(seconds, split, gpus):
    """Greedy queue over single-GPU arms (in order, to the first free GPU), then each split arm alone."""
    free = {g: 0. for g in gpus}
    queues = {g: [] for g in gpus}
    for arm, value in seconds.items():
        if arm in split:
            continue
        gpu = min(gpus, key=lambda g: (free[g], g))
        free[gpu] += value
        queues[gpu].append(arm)
    exclusive = {arm: value for arm, value in seconds.items() if arm in split}
    return {"queues": {str(g): {"arms": queues[g], "seconds": free[g]} for g in gpus}, "exclusive": exclusive,
            "seconds": max(free.values(), default=0.) + sum(exclusive.values())}


def licenses(config, arms):
    """The non-permissive licenses among ``arms``, as recorded in the config."""
    return {arm: config["arms"][arm]["license"] for arm in arms
            if config["arms"][arm].get("license_flag", "permissive") != "permissive"}
