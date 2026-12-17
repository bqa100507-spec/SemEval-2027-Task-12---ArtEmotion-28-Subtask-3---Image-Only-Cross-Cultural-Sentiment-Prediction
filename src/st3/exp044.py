"""EXP-044: C6 at 8B, and CS-CVA-3 dropped from the wrapper (pure CPU logic).

Nothing here trains. Statistics reuse ``st3.exp038`` and the EXP-043 fold, leakage and queue code unchanged. New:
- the pre-registered rows R0..R4 over K1, CS-CVA-3, C6-4B and C6-8B (R0 = the incumbent B2_K1, exact nested round6);
- the fixed EXP-043 decision rule: the best **passing** row, not the argmax (the EXP-043 regression), with the
  R1 < R2 < R3 < R4 tie order;
- the full-data job's leakage rule (no Development painting on the training side);
- the C6-8B job list for the EXP-043 session planner.
"""

import math

import numpy as np

from . import exp038 as science
from . import exp043 as plan43
from .data import KEYS

COMPONENTS = ("K", "CSCVA3", "C6", "C6_8B")
NEW = "C6_8B"
REFERENCE = "R0"
CORE = "K1"
FULL_JOB = "C6_8B_full"


# Rows.

def row_weights(config):
    rows = {name: {c: float(spec[c]) for c in COMPONENTS} for name, spec in config["rows"].items()}
    for name, weights in rows.items():
        if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12) or min(weights.values()) < 0:
            raise ValueError(f"Row {name} weights must be non-negative and sum to 1")
    if REFERENCE not in rows or not config["rows"][REFERENCE].get("nested") or rows[REFERENCE][NEW] != 0:
        raise ValueError("R0 must be the nested B2_K1 reference without C6-8B")
    if sorted(config["decision"]["tie_order"]) != sorted(n for n in rows if n != REFERENCE):
        raise ValueError("The tie order must list every row except R0 exactly once")
    return rows


def needs(weights):
    return tuple(c for c in COMPONENTS if weights[c] > 0)


def compose(name, weights, frames, keys, config):
    """R0 is the exact nested B2_K1 round6 (EXP-043 W0); every other row is flat weights then round6."""
    if config["rows"][name].get("nested"):
        b1 = science.mix_pair(frames["K"], frames["CSCVA3"], config["blends"]["B1_cscva_weight"], keys)
        out = science.mix_pair(b1, frames["C6"], config["blends"]["B2_c6_weight"], keys)
        flat = 1 - config["blends"]["B2_c6_weight"]
        expected = {"K": flat * (1 - config["blends"]["B1_cscva_weight"]),
                    "CSCVA3": flat * config["blends"]["B1_cscva_weight"], "C6": config["blends"]["B2_c6_weight"],
                    NEW: 0.}
        if not all(math.isclose(weights[c], v, abs_tol=1e-12) for c, v in expected.items()):
            raise ValueError("R0's flat weights do not equal the nested B2 recipe")
        return out
    parts = {c: science.canonical(frames[c], keys) for c in needs(weights)}
    values = sum(weights[c] * parts[c].p_positive.to_numpy(dtype=np.float64) for c in parts)
    return science.canonical(keys[KEYS].assign(p_positive=np.round(values, 6)), keys)


def available_rows(rows, failed):
    """Rows that need no failed component. Only C6-8B can fail (every other component is sealed EXP-043 output),
    and R0 never needs it, so the reference is always R0."""
    failed = set(failed)
    if failed - {NEW}:
        raise ValueError(f"Only {NEW} is trained here; unexpected failed components {sorted(failed)}")
    return {name: w for name, w in rows.items() if not set(needs(w)) & failed}


# The decision (fixed from EXP-043: the best passing row).

def row_checks(report, name, reference, rule):
    return plan43.row_checks(report, name, reference, rule)


def choose_row(contrasts, checks, reference, rule):
    """1. A row passes if every check holds (filtered delta > 0, >= 3/5 filtered fold wins, full delta >= 0,
    Macro Log Loss delta <= the cap in both scopes).
    2. Among passing rows take the highest filtered Contrast; rows within ``tie_tolerance`` of it are tied and the
    earliest in ``tie_order`` (fewer and smaller components) wins.
    3. No passing row: NO_CHANGE, the reference stays."""
    passing = [n for n in rule["tie_order"] if n in checks and checks[n]["passed"]]
    if not passing:
        failed = {n: [k for k, v in c["checks"].items() if not v] for n, c in checks.items()}
        return reference, f"no row passes every check: {failed}"
    top = max(contrasts[n] for n in passing)
    tied = [n for n in passing if top - contrasts[n] <= rule["tie_tolerance"]]
    pick = tied[0]  # passing is already in tie order
    others = [n for n in passing if n != pick]
    return pick, (f"{pick} passes every check and has the best filtered Contrast among passing rows"
                  + (f" (tied within {rule['tie_tolerance']}: {tied})" if len(tied) > 1 else "")
                  + (f"; other passing rows: {others}" if others else ""))


def decide(report, rows, reference, rule):
    names = [n for n in rows if n != reference]
    checks = {n: row_checks(report, n, reference, rule) for n in names}
    contrasts = {n: report["filtered"]["systems"][n]["pooled"]["cultural_contrast"] for n in rows}
    selected, reason = choose_row(contrasts, checks, reference, rule)
    argmax = max(names, key=lambda n: contrasts[n]) if names else None
    return {"selected": selected, "replaces_reference": selected != reference, "reason": reason,
            "reference": reference, "checks": checks, "filtered_contrast": contrasts,
            "passing": [n for n in names if checks[n]["passed"]], "argmax_row": argmax,
            "argmax_passed": bool(argmax and checks[argmax]["passed"])}


def nested_crossfit(gold, frame, rows, reference, config):
    """This exact rule chosen on four folds and scored minus R0 on the fifth (report only)."""
    folds = sorted(int(f) for f in gold.fold.unique())
    joined = gold[[*KEYS, "fold", "k", "n"]].merge(frame.drop(columns="fold"), on=KEYS, validate="one_to_one")
    joined["p"] = joined.k / joined.n
    outer = []
    for held in folds:
        inner = [f for f in folds if f != held]
        report = plan43.fold_report(gold, frame, list(rows), reference, config, inner)
        choice = decide(report, rows, reference, config["decision"])
        block = joined.loc[joined.fold.eq(held) & ~joined.language.isin(config["test_like_excluded"])]
        delta = (science.pooled(block, choice["selected"])["cultural_contrast"]
                 - science.pooled(block, reference)["cultural_contrast"])
        outer.append({"held_out_fold": held, "selected_on_other_folds": choice["selected"],
                      "reason": choice["reason"], "held_out_filtered_delta": delta})
    deltas = [o["held_out_filtered_delta"] for o in outer]
    return {"folds": outer, "mean_filtered_delta": float(np.mean(deltas)),
            "selections": sorted({o["selected_on_other_folds"] for o in outer}),
            "procedure": "the EXP-044 rule (best passing row) on four folds, scored minus R0 on the fifth"}


# Leakage of the full-data job.

def assert_full_clean(train_pairs, development_keys, target_rows, sampler_paintings):
    """Raises unless no Development painting reaches the training list, the caption targets or the sampler."""
    dev = set(development_keys.painting)
    checks = {"training list": set(train_pairs.painting), "caption targets": set(target_rows.painting),
              "sampler": set(sampler_paintings)}
    leaks = {name: sorted(found & dev)[:3] for name, found in checks.items() if found & dev}
    if leaks:
        raise ValueError(f"Full job leakage: Development paintings in {leaks}")
    if len(target_rows) != len(train_pairs) or not target_rows[KEYS].reset_index(drop=True).equals(
            train_pairs[KEYS].reset_index(drop=True)):
        raise ValueError("Full job caption targets are not aligned with its training pairs")
    return {"fold": 0, "training_paintings": int(train_pairs.painting.nunique()), "training_pairs": len(train_pairs),
            "development_paintings": len(dev), "development_in_training_list": 0,
            "development_in_caption_targets": 0, "development_in_sampler": 0}


# Jobs for the EXP-043 session planner.

def jobs(folds):
    """The five C6-8B fold jobs, then the full-data job (it produces Development and the checkpoint)."""
    return [plan43.Job(f"C6_8B_fold{f}", NEW, int(f)) for f in folds] + [plan43.Job(FULL_JOB, FULL_JOB, 0)]


def session_plans(all_jobs, estimates, gpus, fixed, session_seconds, margin):
    return plan43.session_plans(all_jobs, estimates, gpus, fixed | {"captions": 0.}, session_seconds, margin)
