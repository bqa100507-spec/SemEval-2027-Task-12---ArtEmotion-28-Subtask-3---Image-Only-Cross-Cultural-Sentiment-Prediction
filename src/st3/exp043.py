"""EXP-043: the B2 wrapper measured on P2 (pure CPU logic).

Nothing here trains. Statistics reuse ``st3.exp038`` unchanged. New here:
- the fold split, the fold-only caption targets and the leakage assertions used before every GPU fit;
- the pre-registered composition rows W0..W6, the decision and tie rules, the nested cross-fit estimate of the
  selection procedure and the C6-8B gate;
- K1r: the V2 head's regularization strength chosen by inner cross-validation (the rest of K1 unchanged);
- session planning for the GPU fold queues.
"""

import contextlib
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import exp038 as science
from .competition_ridge import painting_splits
from .data import KEYS
from .exp036 import centered_targets

COMPONENTS = ("K", "CSCVA3", "C6")
REFERENCE = "W0"
ARM = "V2"
K1 = {"K1": ("V2",)}


# Folds and leakage.

def fold_split(gold, fold):
    """Sorted training and held-out painting lists of one outer P2 fold."""
    folds = sorted(int(f) for f in gold.fold.unique())
    if int(fold) not in folds:
        raise ValueError(f"Unknown P2 fold {fold}")
    train = sorted(gold.loc[gold.fold.ne(fold), "painting"].unique())
    held = sorted(gold.loc[gold.fold.eq(fold), "painting"].unique())
    if not train or not held or set(train) & set(held) or set(train) | set(held) != set(gold.painting):
        raise ValueError(f"P2 fold {fold} is not a clean painting split")
    return train, held


def fold_pairs(pairs, gold, fold):
    """Training pairs (rows of the official training panel) and held-out keys of one fold.

    The training rows must equal the P2 gold rows of the training paintings (keys, k and n), so the fold's
    supervision is exactly what the K1 OOF heads see.
    """
    train, held = fold_split(gold, fold)
    index = np.flatnonzero(pairs.painting.isin(set(train)).to_numpy())
    chosen = pairs.iloc[index].reset_index(drop=True)
    expected = gold.loc[gold.painting.isin(set(train)), [*KEYS, "k", "n"]].sort_values(KEYS, ignore_index=True)
    mine = chosen[[*KEYS, "k", "n"]].sort_values(KEYS, ignore_index=True)
    if not mine[KEYS].equals(expected[KEYS]) or not np.array_equal(mine.k.to_numpy(float), expected.k.to_numpy(float)) \
            or not np.array_equal(mine.n.to_numpy(float), expected.n.to_numpy(float)):
        raise ValueError(f"Fold {fold} training pairs differ from the P2 gold rows of its training paintings")
    keys = gold.loc[gold.fold.eq(fold), KEYS].sort_values(KEYS, ignore_index=True)
    return index, chosen, keys


def fold_targets(raw, counts, pairs, index, epsilon):
    """EXP-036's centered caption targets recomputed on the fold's training pairs only.

    ``raw`` and ``counts`` are the per-pair caption-embedding sums and caption counts of the whole official
    training panel (``pairs``). Language means, painting means and the norm filter see only ``index`` rows, so a
    held-out painting reaches neither a target nor a normalization statistic.
    """
    rows = pairs.iloc[index]
    values, mask, summary = centered_targets(raw[index], counts[index], pd.factorize(rows.painting)[0],
                                             pd.factorize(rows.language)[0], epsilon)
    return values, mask, summary


def assert_fold_clean(fold, gold, train_pairs, target_rows, sampler_paintings, statistics_paintings=None):
    """Raises unless held-out paintings are absent from every training-side input of one fit."""
    _, held = fold_split(gold, fold)
    held = set(held)
    checks = {"training list": set(train_pairs.painting), "caption targets": set(target_rows.painting),
              "sampler": set(sampler_paintings)}
    if statistics_paintings is not None:
        checks["normalization statistics"] = set(statistics_paintings)
    leaks = {name: sorted(found & held)[:3] for name, found in checks.items() if found & held}
    if leaks:
        raise ValueError(f"Fold {fold} leakage: held-out paintings in {leaks}")
    if len(target_rows) != len(train_pairs) or not target_rows[KEYS].reset_index(drop=True).equals(
            train_pairs[KEYS].reset_index(drop=True)):
        raise ValueError(f"Fold {fold} caption targets are not aligned with its training pairs")
    return {"fold": int(fold), "held_out_paintings": len(held), "training_paintings": int(train_pairs.painting.nunique()),
            "training_pairs": len(train_pairs), "held_out_in_training_list": 0, "held_out_in_caption_targets": 0,
            "held_out_in_sampler": 0, "held_out_in_statistics": 0 if statistics_paintings is not None else None}


def plausible(full_contrast, threshold):
    return bool(np.isfinite(full_contrast) and full_contrast >= threshold)


# Composition rows.

def row_weights(config):
    rows = {name: {c: float(spec[c]) for c in COMPONENTS} for name, spec in config["rows"].items()}
    for name, weights in rows.items():
        if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-12) or min(weights.values()) < 0:
            raise ValueError(f"Row {name} weights must be non-negative and sum to 1")
    if REFERENCE not in rows or not config["rows"][REFERENCE].get("nested"):
        raise ValueError("W0 must be the nested B2 reference")
    return rows


def needs(weights):
    return tuple(c for c in COMPONENTS if weights[c] > 0)


def component_count(weights):
    return len(needs(weights))


def distance(weights, reference):
    return sum(abs(weights[c] - reference[c]) for c in COMPONENTS)


def compose(name, weights, frames, keys, config):
    """One row's probabilities on ``keys``: W0 is the exact nested B2 round6, every other row flat then round6."""
    if config["rows"][name].get("nested"):
        b1 = science.mix_pair(frames["K"], frames["CSCVA3"], config["blends"]["B1_cscva_weight"], keys)
        out = science.mix_pair(b1, frames["C6"], config["blends"]["B2_c6_weight"], keys)
        flat = 1 - config["blends"]["B2_c6_weight"]
        if not all(math.isclose(weights[c], v, abs_tol=1e-12) for c, v in (
                ("K", flat * (1 - config["blends"]["B1_cscva_weight"])),
                ("CSCVA3", flat * config["blends"]["B1_cscva_weight"]), ("C6", config["blends"]["B2_c6_weight"]))):
            raise ValueError("W0's flat weights do not equal the nested B2 recipe")
        return out
    parts = {c: science.canonical(frames[c], keys) for c in needs(weights)}
    values = sum(weights[c] * parts[c].p_positive.to_numpy(dtype=np.float64) for c in parts)
    return science.canonical(keys[KEYS].assign(p_positive=np.round(values, 6)), keys)


def available_rows(rows, failed):
    """Rows that need no failed component, and the reference to compare them with.

    With every component present the reference is W0. Without one, W0 cannot be measured; the reference is W0
    restricted to the remaining components, with K absorbing the failed weight.
    """
    failed = set(failed)
    keep = {name: w for name, w in rows.items() if not set(needs(w)) & failed}
    if not failed:
        return keep, REFERENCE, None
    restricted = {c: (0. if c in failed else rows[REFERENCE][c]) for c in COMPONENTS}
    restricted["K"] += sum(rows[REFERENCE][c] for c in failed)
    match = [name for name, w in keep.items() if all(math.isclose(w[c], restricted[c], abs_tol=1e-12)
                                                     for c in COMPONENTS)]
    if len(match) != 1:
        raise ValueError(f"No unique row equals W0 restricted to the remaining components: {restricted}")
    return keep, match[0], restricted


def row_checks(report, name, reference, rule):
    key = f"{name}_minus_{reference}"
    full, filtered = report["full"]["comparisons"][key], report["filtered"]["comparisons"][key]
    checks = {"filtered_gain_positive": filtered["pooled_contrast_delta"] > 0,
              "filtered_fold_wins": filtered["fold_wins"] >= rule["minimum_fold_wins"],
              "full_no_regression": full["pooled_contrast_delta"] >= 0,
              "log_loss_full": full["log_loss_delta"] <= rule["maximum_log_loss_delta"],
              "log_loss_filtered": filtered["log_loss_delta"] <= rule["maximum_log_loss_delta"]}
    return {"passed": all(checks.values()), "checks": checks,
            "numbers": {"filtered_contrast": report["filtered"]["systems"][name]["pooled"]["cultural_contrast"],
                        "filtered_contrast_delta": filtered["pooled_contrast_delta"],
                        "filtered_fold_wins": filtered["fold_wins"], "filtered_fold_deltas": filtered["fold_deltas"],
                        "full_contrast_delta": full["pooled_contrast_delta"],
                        "full_log_loss_delta": full["log_loss_delta"],
                        "filtered_log_loss_delta": filtered["log_loss_delta"]},
            "report_only": {"filtered_bootstrap_95": filtered["bootstrap_95"],
                            "filtered_trimmed_delta": filtered["trimmed_contrast_delta"],
                            "full_bootstrap_95": full["bootstrap_95"],
                            "full_trimmed_delta": full["trimmed_contrast_delta"]}}


def choose_row(contrasts, checks, rows, reference, tolerance):
    """The pre-registered decision.

    1. Take the row with the highest filtered Contrast (all rows, the reference included).
    2. Among rows within ``tolerance`` of it, prefer fewer components, then the one closer to W0 (L1 over the
       flat weights; the restricted reference if W0 was dropped), then higher filtered Contrast, then row order.
    3. Keep the reference if that row is the reference, is within ``tolerance`` of it, or fails any check.
    """
    order = list(rows)
    anchor = rows.get(REFERENCE, rows[reference])  # W0; the restricted reference when W0 itself was dropped
    top = max(contrasts[name] for name in order)
    group = [name for name in order if top - contrasts[name] <= tolerance]
    pick = min(group, key=lambda n: (component_count(rows[n]), round(distance(rows[n], anchor), 12),
                                     -contrasts[n], order.index(n)))
    if pick == reference:
        return reference, "the reference has the preferred filtered Contrast"
    if contrasts[pick] - contrasts[reference] <= tolerance:
        return reference, f"{pick} is within {tolerance} of {reference}"
    if not checks[pick]["passed"]:
        failed = [k for k, v in checks[pick]["checks"].items() if not v]
        return reference, f"{pick} fails {failed}"
    return pick, f"{pick} passes every check"


def decide(report, rows, reference, rule):
    names = [n for n in rows if n != reference]
    checks = {n: row_checks(report, n, reference, rule) for n in names}
    contrasts = {n: report["filtered"]["systems"][n]["pooled"]["cultural_contrast"] for n in rows}
    selected, reason = choose_row(contrasts, checks, rows, reference, rule["tie_tolerance"])
    return {"selected": selected, "replaces_reference": selected != reference, "reason": reason,
            "reference": reference, "checks": checks, "filtered_contrast": contrasts}


# The nested cross-fit estimate of the selection procedure.

def fold_report(gold, frame, systems, reference, config, folds):
    keep = gold.fold.isin(folds)
    sub_gold, sub_frame = gold.loc[keep], frame.loc[frame.fold.isin(folds)]
    report, _, _ = science.p2_report(sub_gold, sub_frame, systems, {}, config | {"gate": config["decision"] | {
        "reference": reference}})
    return report


def nested_crossfit(gold, frame, rows, reference, config):
    """Choose a row with the full rule on four folds, score it minus the reference on the fifth; repeat.

    The mean of the five held-out filtered deltas estimates what choosing on P2 is worth. The fold-win threshold
    stays the pre-registered count (it is applied to four folds).
    """
    folds = sorted(int(f) for f in gold.fold.unique())
    joined = gold[[*KEYS, "fold", "k", "n"]].merge(frame.drop(columns="fold"), on=KEYS, validate="one_to_one")
    joined["p"] = joined.k / joined.n
    outer = []
    for held in folds:
        inner = [f for f in folds if f != held]
        report = fold_report(gold, frame, list(rows), reference, config, inner)
        choice = decide(report, rows, reference, config["decision"])
        block = joined.loc[joined.fold.eq(held) & ~joined.language.isin(config["test_like_excluded"])]
        chosen = science.pooled(block, choice["selected"])["cultural_contrast"]
        base = science.pooled(block, reference)["cultural_contrast"]
        outer.append({"held_out_fold": held, "selected_on_other_folds": choice["selected"], "reason": choice["reason"],
                      "held_out_filtered_delta": chosen - base})
    deltas = [o["held_out_filtered_delta"] for o in outer]
    return {"folds": outer, "mean_filtered_delta": float(np.mean(deltas)),
            "selections": sorted({o["selected_on_other_folds"] for o in outer}),
            "procedure": "the full decision rule on four folds, scored minus the reference on the fifth"}


# The C6-8B gate.

def without_c6(weights):
    out = dict(weights)
    out["K"] += out["C6"]
    out["C6"] = 0.
    return out


def c6_gate(gold, frame, selected, rows, config, failed=()):
    """GO only if the selected row gives C6 >= 0.10 and removing C6 (K absorbs it) costs >= 0.001 filtered with
    >= 3/5 fold wins. ``frame`` holds the selected row and its no-C6 twin under ``{selected}`` and ``no_c6``."""
    rule = config["c6_gate"]
    weights = rows[selected]
    base = {"selected_row": selected, "selected_weights": weights, "rule": rule["rule"]}
    if "C6" in failed:
        return base | {"decision": "NO_GO", "reason": "C6 failed on P2 (FAILED_OPTIONAL)"}
    if weights["C6"] < rule["minimum_weight"]:
        return base | {"decision": "NO_GO", "reason": f"the selected row gives C6 {weights['C6']:.2f} < "
                                                     f"{rule['minimum_weight']}"}
    joined = gold[[*KEYS, "fold", "k", "n"]].merge(frame.drop(columns="fold"), on=KEYS, validate="one_to_one")
    block = joined.loc[~joined.language.isin(config["test_like_excluded"])]
    cost = science.pooled(block, selected)["cultural_contrast"] - science.pooled(block, "no_c6")["cultural_contrast"]
    folds = {int(f): science.pooled(part, selected)["cultural_contrast"] - science.pooled(part, "no_c6")["cultural_contrast"]
             for f, part in block.groupby("fold")}
    wins = sum(v > 0 for v in folds.values())
    go = cost >= rule["minimum_cost"] and wins >= rule["minimum_fold_wins"]
    return base | {"decision": "GO" if go else "NO_GO", "no_c6_weights": without_c6(weights),
                   "filtered_cost_of_removing_c6": cost, "fold_costs": folds, "fold_wins": wins,
                   "reason": "C6 earns its weight on P2" if go else
                   f"removing C6 costs {cost:+.6f} filtered with {wins}/5 fold wins (needs >= {rule['minimum_cost']} "
                   f"and >= {rule['minimum_fold_wins']})"}


# K1r: the V2 head's regularization strength by inner cross-validation.

def v2_rule(rule, factor):
    """Strength x ``factor``: the Track 1 ridge is 1 / (reference_c x votes), so reference_c is divided."""
    if factor <= 0:
        raise ValueError("Strength factor must be positive")
    return rule | {"reference_c": rule["reference_c"] / factor}


@contextlib.contextmanager
def v2_strength(factor):
    """Every ``science.fit_all`` call fits V2 with strength x ``factor``; Fixed Ridge and all else unchanged.

    The EXP-038/042 evaluation, cross-fit and deployment code look ``fit_all`` up at call time, so K1r runs the
    exact K1 code path with one changed rule.
    """
    original = science.fit_all

    def patched(gold, features, delta, arms, track1):
        rest = [a for a in arms if a != ARM]
        heads, receipts = original(gold, features, delta, rest, track1)
        if ARM in arms:
            try:
                heads[ARM], receipts[ARM] = science.fit_arm(ARM, gold, features, delta, v2_rule(track1["ridge"], factor))
            except RuntimeError as error:
                raise science.ArmFitError(ARM, error) from error
            receipts[ARM] = receipts[ARM] | {"strength_factor": factor}
        return heads, receipts

    science.fit_all = patched
    try:
        yield
    finally:
        science.fit_all = original


def choose_factor(scores):
    """Highest inner criterion; exact ties go to the factor closest to 1, then to the stronger one."""
    best = max(scores.values())
    tied = [f for f, v in scores.items() if v == best]
    return min(tied, key=lambda f: (abs(math.log(f)), -f))


def median_factor(choices, grid):
    value = float(np.median(sorted(choices)))
    if value not in grid:
        raise ValueError(f"The median strength {value} is off the pre-registered grid")
    return value


def inner_choice(train, features, track1, factors, folds, seed, excluded):
    """Inner painting-grouped CV inside one outer training set. Criterion: pooled filtered Contrast of the K1
    mix round6(0.5 FR + 0.5 V2) over all inner query pairs (before the neighborhood correction, whose bank
    would need its own nested cross-fit)."""
    names = sorted(train.painting.unique())
    assignment = dict(zip(names, painting_splits(names, seed, folds)))
    split = train.painting.map(assignment)
    pieces = {f: [] for f in factors}
    receipts = []
    for part in range(folds):
        fit, query = train.loc[split.ne(part)], train.loc[split.eq(part)]
        if fit.empty or query.empty or set(fit.painting) & set(query.painting):
            raise ValueError("Inner K1r fold has invalid painting separation")
        fixed, _ = science.fit_all(fit, features, None, [], track1)  # Fixed Ridge does not depend on the factor
        for factor in factors:
            head, fit_receipt = science.fit_arm(ARM, fit, features, None, v2_rule(track1["ridge"], factor))
            heads = {**fixed, ARM: head}
            pieces[factor].append(science.predict_frame(heads, query[KEYS], features, None, K1))
            receipts.append({"inner_fold": part, "factor": factor, "iterations": fit_receipt["iterations"],
                             "fit_paintings": int(fit.painting.nunique())})
    scores = {}
    for factor in factors:
        frame = pd.concat(pieces[factor], ignore_index=True)
        block = train[[*KEYS, "k", "n"]].merge(frame[[*KEYS, "K1"]], on=KEYS, validate="one_to_one")
        block = block.loc[~block.language.isin(excluded)]
        scores[factor] = science.pooled(block, "K1")["cultural_contrast"]
    return choose_factor(scores), scores, receipts


def k1r_gate(report, rule):
    key = "K1r_minus_K1"
    full, filtered = report["full"]["comparisons"][key], report["filtered"]["comparisons"][key]
    checks = {"filtered_gain_positive": filtered["pooled_contrast_delta"] > 0,
              "filtered_fold_wins": filtered["fold_wins"] >= rule["minimum_fold_wins"],
              "full_no_regression": full["pooled_contrast_delta"] >= 0,
              "log_loss_full": full["log_loss_delta"] <= rule["maximum_log_loss_delta"],
              "log_loss_filtered": filtered["log_loss_delta"] <= rule["maximum_log_loss_delta"]}
    return {"passed": all(checks.values()), "checks": checks,
            "numbers": {"filtered_contrast_delta": filtered["pooled_contrast_delta"],
                        "filtered_fold_wins": filtered["fold_wins"], "filtered_fold_deltas": filtered["fold_deltas"],
                        "full_contrast_delta": full["pooled_contrast_delta"],
                        "full_log_loss_delta": full["log_loss_delta"],
                        "filtered_log_loss_delta": filtered["log_loss_delta"],
                        "filtered_bootstrap_95": filtered["bootstrap_95"],
                        "filtered_trimmed_delta": filtered["trimmed_contrast_delta"]}}


def assemble_by_fold(frames, choices):
    """K1r's OOF: fold f's rows from the evaluation run at fold f's chosen factor."""
    pieces = [frames[choices[fold]].loc[frames[choices[fold]].fold.eq(fold)] for fold in sorted(choices)]
    return pd.concat(pieces, ignore_index=True).sort_values(KEYS, ignore_index=True)


# GPU fold-queue planning.

@dataclass(frozen=True)
class Job:
    name: str
    component: str
    fold: int
    seed: int | None = None


def jobs(folds, seeds):
    """C6 folds first (longest), then the CS-CVA seeds fold by fold."""
    out = [Job(f"C6_fold{f}", "C6", f) for f in folds]
    out += [Job(f"CSCVA_fold{f}_seed{s}", "CSCVA", f, s) for f in folds for s in seeds]
    return out


def simulate(durations, gpus, start=0.):
    """Greedy list schedule in the given order: each job goes to the GPU that frees first. Returns finish times."""
    free = [start] * gpus
    finish = []
    for seconds in durations:
        g = int(np.argmin(free))
        free[g] += seconds
        finish.append(free[g])
    return finish, free


def can_start(estimate, now, deadline, margin):
    return now + margin * estimate <= deadline


def plan_queue(pending, estimates, gpus, now, deadline, margin):
    """Which pending jobs a session can run: greedy over the queue order, skipping any job whose margin-scaled
    estimate would not finish before the deadline on the GPU that frees first (never start an unfinishable job)."""
    free = [now] * gpus
    run, skip = [], []
    for job in pending:
        g = int(np.argmin(free))
        if can_start(estimates[job.component], free[g], deadline, margin):
            free[g] += margin * estimates[job.component]
            run.append(job)
        else:
            skip.append(job)
    return run, skip, max(free)


def session_plans(all_jobs, estimates, gpus, fixed, session_seconds, margin):
    """Forecasts for one Run All and for two sessions (A: C6 folds and any CS-CVA that fits; B: the rest plus the
    CPU stages). ``fixed`` holds the non-queue seconds: setup, validate, benchmark, captions, cpu, export."""
    def run(job_list, overhead):
        _, free = simulate([margin * estimates[j.component] for j in job_list], gpus)
        total = overhead + max(free)
        return {"jobs": [j.name for j in job_list], "queue_seconds": max(free), "overhead_seconds": overhead,
                "total_seconds": total, "fits_session": total <= session_seconds}

    plans = {"ALL": run(all_jobs, fixed["setup"] + fixed["validate"] + fixed["benchmark"] + fixed["captions"]
                        + fixed["cpu"] + fixed["export"])}
    a_overhead = fixed["setup"] + fixed["validate"] + fixed["benchmark"] + fixed["captions"] + fixed["export"]
    a_jobs, rest, _ = plan_queue(all_jobs, estimates, gpus, a_overhead, session_seconds, margin)
    plans["A"] = run(a_jobs, a_overhead) | {"left_for_B": [j.name for j in rest]}
    plans["B"] = run(rest, fixed["setup"] + fixed["validate"] + fixed["benchmark"] + fixed["cpu"] + fixed["export"])
    plans["recommended"] = "ALL" if plans["ALL"]["fits_session"] else (
        "A+B" if plans["A"]["fits_session"] and plans["B"]["fits_session"] else "A+B (B does not fit either: stop)")
    return plans
