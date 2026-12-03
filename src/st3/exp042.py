"""EXP-042: the V2-centred blend (pure CPU logic).

Everything statistical reuses ``st3.exp038`` unchanged. New here: the fixed candidates, the score-first rule with
the post-hoc bootstrap guard, the reused-cache check, and the live-versus-sealed feature comparison.
"""

import hashlib
import json

import numpy as np

from . import exp038 as science

BASE = ("E1", "E2", "E3")
ARMS = (*BASE, "V2")
CANDIDATES = {"C2": BASE, "K1": ("V2",), "K2": ("E3", "V2"), "M0": ("E3",)}
SELECTABLE = ("K1", "K2")  # Simplest first: K1 needs only V2.
DIAGNOSTIC = ("M0",)


def decide(report, rule):
    """The owner's rule against on-platform C2: score-first, plus a bootstrap lower bound above zero.

    Only K1 and K2 are decided. M0 is reported elsewhere and can never be accepted.
    """
    out = {}
    for name in SELECTABLE:
        full, filtered = (report[scope]["comparisons"][f"{name}_minus_{rule['reference']}"]
                          for scope in ("full", "filtered"))
        checks = {"filtered_gain_positive": filtered["pooled_contrast_delta"] > 0,
                  "filtered_fold_wins": filtered["fold_wins"] >= rule["minimum_fold_wins"],
                  "full_no_regression": full["pooled_contrast_delta"] >= 0,
                  "log_loss_full": full["log_loss_delta"] <= rule["maximum_log_loss_delta"],
                  "log_loss_filtered": filtered["log_loss_delta"] <= rule["maximum_log_loss_delta"],
                  "bootstrap_lower_bound_positive": filtered["bootstrap_95"][0] > rule["bootstrap_lower_bound_above"]}
        passed = all(checks.values())
        out[name] = {"status": "ACCEPTED" if passed else "REJECTED", "passed": passed, "checks": checks, "numbers": {
            "filtered_contrast": report["filtered"]["systems"][name]["pooled"]["cultural_contrast"],
            "filtered_contrast_delta": filtered["pooled_contrast_delta"],
            "filtered_bootstrap_95": filtered["bootstrap_95"], "filtered_fold_wins": filtered["fold_wins"],
            "filtered_fold_deltas": filtered["fold_deltas"], "full_contrast_delta": full["pooled_contrast_delta"],
            "full_log_loss_delta": full["log_loss_delta"], "filtered_log_loss_delta": filtered["log_loss_delta"]},
            "report_only": {"filtered_trimmed_delta": filtered["trimmed_contrast_delta"],
                            "full_bootstrap_95": full["bootstrap_95"],
                            "full_trimmed_delta": full["trimmed_contrast_delta"]}}
    return out


def diagnostic(report, name="M0"):
    """M0's numbers against C2, for the report only."""
    full, filtered = (report[scope]["comparisons"][f"{name}_minus_C2"] for scope in ("full", "filtered"))
    return {"status": "DIAGNOSTIC_ONLY", "passed": False, "selectable": False,
            "filtered_contrast": report["filtered"]["systems"][name]["pooled"]["cultural_contrast"],
            "filtered_contrast_delta": filtered["pooled_contrast_delta"], "filtered_bootstrap_95": filtered["bootstrap_95"],
            "filtered_fold_wins": filtered["fold_wins"], "full_contrast_delta": full["pooled_contrast_delta"],
            "filtered_log_loss_delta": filtered["log_loss_delta"]}


def select(decisions, tolerance):
    """The accepted candidate with the highest filtered Contrast; within ``tolerance`` K1. M0 never."""
    return science.select({k: v for k, v in decisions.items() if k in SELECTABLE}, list(SELECTABLE), tolerance)


# The reused EXP-041 V2 cache.

def verify_cache(folder, pins, keys, width):
    """The sealed V2 cache exactly as EXP-041 wrote it. Returns its values in ``keys`` order."""
    seal = folder / "seal.json"
    if hashlib.sha256(seal.read_bytes()).hexdigest() != pins["exp041/features/V2/seal.json"]:
        raise ValueError("The reused V2 seal differs from its pinned hash")
    features = folder / "features.npz"
    if hashlib.sha256(features.read_bytes()).hexdigest() != pins["exp041/features/V2/features.npz"]:
        raise ValueError("The reused V2 features differ from their pinned hash")
    meta = json.loads(seal.read_text(encoding="utf-8"))
    if meta["files"] != {"features.npz": pins["exp041/features/V2/features.npz"]}:
        raise ValueError("The reused V2 seal lists other files")
    with np.load(features, allow_pickle=False) as cache:
        found, values = cache["keys"].tolist(), cache["values"]
    if found != list(keys) or values.shape != (len(keys), width) or not np.isfinite(values).all():
        raise ValueError("The reused V2 features do not cover this population")
    if not np.allclose(np.linalg.norm(values.astype(np.float64), axis=1), 1, atol=1e-3):
        raise ValueError("The reused V2 features are not unit norm")
    if meta["rows"] != len(keys) or meta["width"] != width:
        raise ValueError("The reused V2 seal metadata differs")
    return values, meta


# The January path, checked live.

def original_batches(items, subset, chunk_items, batch):
    """The EXP-041 extraction batches (sorted items, chunks of ``chunk_items``, then ``batch``) holding any subset
    item, flattened in order. Embedding exactly these reproduces EXP-041's inputs for every subset image."""
    wanted, groups = set(subset), []
    for start in range(0, len(items), chunk_items):
        for first in range(start, min(start + chunk_items, len(items)), batch):
            group = items[first:min(first + batch, start + chunk_items, len(items))]
            if wanted & {item[0] for item in group}:
                groups.append(group)
    return [item for group in groups for item in group]


def compare_features(live, sealed, tolerance):
    live, sealed = np.asarray(live, dtype=np.float64), np.asarray(sealed, dtype=np.float64)
    if live.shape != sealed.shape:
        raise ValueError(f"Live features shape {live.shape} differs from the sealed {sealed.shape}")
    difference = np.abs(live - sealed)
    worst = float(difference.max()) if difference.size else 0.
    return {"rows": int(live.shape[0]), "max_abs_difference": worst,
            "min_cosine": float((live * sealed).sum(1).min()) if len(live) else 1.,
            "rows_bitwise_equal": int((live == sealed).all(1).sum()), "tolerance": tolerance,
            "passed": bool(np.isfinite(difference).all() and worst <= tolerance)}
