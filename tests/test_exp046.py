"""EXP-046 heads and rule on small synthetic data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

from st3 import data
from st3 import exp046 as plan
from st3.competition_ridge import fit_head, make_panel
from st3.data import KEYS

ROOT = Path(__file__).resolve().parents[1]
RULE = json.loads((ROOT / "configs/competition_track1.json").read_text())["ridge"]
CONFIG = json.loads((ROOT / "configs/exp046.json").read_text())
LANGUAGES = ("Hausa", "Korean", "Tamil", "Urdu")


def annotations(paintings=24, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for i in range(paintings):
        for j, language in enumerate(LANGUAGES):
            low = (i + j) % 3 == 0 or language == "Urdu"  # Urdu has low-count pairs only
            for _ in range(rng.integers(1, 5) if low else rng.integers(5, 9)):
                rows.append((f"p{i:02d}", language, rng.choice([*plan.EMOTIONS, "other"], p=[.115] * 8 + [.08])))
    return pd.DataFrame(rows, columns=[*KEYS, "emotion"])


@pytest.fixture(scope="module")
def world():
    table = plan.vote_table(annotations())
    reference = table.loc[table.n.ge(5), [*KEYS, "k", "n"]]
    rng = np.random.default_rng(1)
    names = sorted(table.painting.unique())
    features = {n: pd.DataFrame(rng.normal(size=(len(names), w)), index=names).pipe(
        lambda x: x.div(np.linalg.norm(x, axis=1), axis=0)) for n, w in
        (("clip", 5), ("siglip2", 6), ("clip_large", 7), ("V2", 40))}
    return table, reference, features


def x_of(features, rows, name="V2"):
    return features[name].loc[sorted(rows.painting.unique())].to_numpy()


def test_positive_set_is_the_official_definition():
    positive = {e for e, p in zip(plan.EMOTIONS, plan.IS_POSITIVE) if p}
    assert positive == data.POSITIVE == {"amusement", "awe", "contentment", "excitement"}
    assert len(plan.EMOTIONS) == 8 and set(plan.EMOTIONS) - positive == data.NEGATIVE


def test_vote_table_matches_the_official_aggregation():
    rows = annotations()
    table, official = plan.vote_table(rows), data.aggregate(rows)
    kept = table.loc[table.n.ge(5)].reset_index(drop=True)
    assert np.array_equal(kept[["k", "n"]].to_numpy(), official[["k", "n"]].to_numpy())
    assert table.n.min() == 1 and (table[list(plan.EMOTIONS)].sum(axis=1) == table.n).all()


def test_low_count_pairs_enter_only_the_all_pairs_family(world):
    table, reference, features = world
    assert plan.training_rows(table, reference, False).n.min() >= 5
    assert plan.training_rows(table, reference, True).n.min() == 1
    changed = table.copy()
    low = changed.n.lt(5)
    changed.loc[low, "k"] = changed.n[low] - changed.k[low]
    keys = reference[KEYS]
    base = plan.head_predictions(plan.fit_family(reference, table, features, {"ridge": RULE}, CONFIG, False)[0], keys,
                                 features)
    again = plan.head_predictions(plan.fit_family(reference, changed, features, {"ridge": RULE}, CONFIG, False)[0],
                                  keys, features)
    assert base.equals(again)
    names = tuple(n for n in plan.HEADS if n != plan.EMOTION8)
    a, b = (plan.head_predictions(plan.fit_family(reference, t, features, {"ridge": RULE}, CONFIG, True, names)[0],
                                  keys, features) for t in (table, changed))
    assert not a.equals(b)
    assert {row for row, (all_pairs, _) in plan.RECIPES.items() if all_pairs} == {"C", "ABC"}


def test_a_changed_high_count_pair_is_refused(world):
    table, reference, _ = world
    with pytest.raises(ValueError, match="do not reproduce"):
        plan.training_rows(table, reference.assign(k=0), True)


def test_without_low_pairs_the_new_binary_head_is_the_old_one(world):
    _, reference, features = world
    x = x_of(features, reference)
    old, _ = fit_head(make_panel(reference), x, RULE)
    new, receipt = plan.fit_sub5_head(reference, x, RULE)
    assert receipt["low_count_pairs"] == 0 and max(map(abs, receipt["sub5_intercepts"].values())) == 0
    assert np.abs(old.logits(x, old.languages) - new.logits(x, old.languages)).max() < 1e-5


def test_sub5_term_is_fitted_and_then_absent(world):
    table, reference, features = world
    rows = plan.training_rows(table, reference, True)
    x = x_of(features, rows)
    head, receipt = plan.fit_sub5_head(rows, x, RULE)
    assert any(abs(v) > 1e-4 for v in receipt["sub5_intercepts"].values())
    assert not any("sub5" in field for field in vars(head))
    manual = head.intercept + x @ head.shared + head.language_intercepts[1] + x @ head.deviations[1]
    assert np.allclose(head.logits(x, [head.languages[1]])[:, 0], manual)


@pytest.mark.parametrize("sub5", [False, True])
def test_emotion_gradient_and_probability(world, sub5, monkeypatch):
    table, reference, features = world
    rows = plan.training_rows(table, reference, sub5)
    x = x_of(features, rows, "clip")
    seen = {}

    def capture(loss_grad, theta, rule):
        point = np.random.default_rng(3).normal(scale=.3, size=theta.shape)
        seen["error"] = np.abs(approx_fprime(point, lambda t: loss_grad(t)[0], 1e-6) - loss_grad(point)[1]).max()
        return point, {}

    monkeypatch.setattr(plan, "_optimize", capture)
    head, _ = plan.fit_emotion_head(rows, x, RULE, sub5)
    assert seen["error"] < 1e-6
    p = head.positive(x, ["Hausa", "Unknown"])
    logits = x @ (head.shared + head.deviations[0]).T + head.intercept + head.language_intercepts[0]
    q = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    assert np.allclose(p[:, 0], q[:, plan.IS_POSITIVE].sum(1)) and ((p > 0) & (p < 1)).all()


def test_binary_sub5_gradient(world, monkeypatch):
    table, reference, features = world
    rows, seen = plan.training_rows(table, reference, True), {}

    def capture(loss_grad, theta, rule):
        point = np.random.default_rng(3).normal(scale=.3, size=theta.shape)
        seen["error"] = np.abs(approx_fprime(point, lambda t: loss_grad(t)[0], 1e-6) - loss_grad(point)[1]).max()
        return point, {}

    monkeypatch.setattr(plan, "_optimize", capture)
    plan.fit_sub5_head(rows, x_of(features, rows, "clip"), RULE)
    assert seen["error"] < 1e-6


def test_landmarks_come_only_from_the_fitting_paintings(world):
    table, reference, features = world
    names = sorted(reference.painting.unique())
    fit = reference.loc[reference.painting.isin(names[:16])]
    for count in (2048, 7):
        kernel = CONFIG["kernel"] | {"landmarks": count}
        heads, receipts = plan.fit_family(fit, table, features, {"ridge": RULE}, CONFIG | {"kernel": kernel}, False)
        marks = heads[plan.KERNEL].landmarks
        assert set(marks) <= set(names[:16]) and len(marks) == min(count, 16) == receipts[plan.KERNEL]["landmarks"]
    assert plan.choose_landmarks(names, 7, 1) == plan.choose_landmarks(names[::-1], 7, 1)
    assert plan.choose_landmarks(names, 7, 1) != plan.choose_landmarks(names, 7, 2)


def test_bank_refuses_low_count_pairs(world):
    table, _, features = world
    with pytest.raises(ValueError, match="at least five"):
        plan.k1_banks(table, table, ("V2",), None, 2)


def report(filtered, wins=5, full=.001, loss=0.):
    systems = {n: {"pooled": {"cultural_contrast": .47 + d}} for n, d in filtered.items()}
    compared = {f"{n}_minus_R1": {"pooled_contrast_delta": d, "fold_wins": wins, "fold_deltas": {},
                                  "log_loss_delta": loss, "bootstrap_95": [0, 0], "trimmed_contrast_delta": 0.}
                for n, d in filtered.items() if n != "R1"}
    return {"filtered": {"systems": systems, "comparisons": compared},
            "full": {"systems": systems, "comparisons": {k: v | {"pooled_contrast_delta": full}
                                                         for k, v in compared.items()}}}


def pick(filtered, nested=.001, **kwargs):
    rows = plan.decide_rows(report({"R1": 0.} | filtered, **kwargs), CONFIG["decision"])
    return plan.final_decision(rows, {"mean_filtered_delta": nested})


def test_rule_and_ties():
    gains = {"C": .0010, "A": .0014, "B": .0040, "ABC": .0044}
    assert pick(gains)["selected"] == "B"  # ABC is best, B is within 0.0005 and simpler
    assert pick(gains | {"ABC": .0046})["selected"] == "ABC"
    assert pick({"C": .001, "A": .0014, "B": .0012, "ABC": .0013})["selected"] == "C"
    for bad in ({"wins": 3}, {"full": -1e-6}, {"loss": .0031}, {"nested": 0.}, {"nested": -.001}):
        out = pick(gains, **bad)
        assert (out["selected"], out["decision"]) == ("R1", "NO_CHANGE")
    assert pick(gains, wins=4, loss=.003, full=0.)["decision"] == "CHANGED"
    assert pick({n: -.001 for n in gains})["decision"] == "NO_CHANGE"


def test_nested_crossfit_needs_every_one_of_four_folds():
    rng, rows = np.random.default_rng(0), []
    for i in range(100):
        for language in ("Hausa", "Korean", "Tamil", "Thai", "Urdu"):
            rows.append((f"p{i:03d}", language, i % 5 + 1, int(rng.integers(0, 6)), 5))
    gold = pd.DataFrame(rows, columns=[*KEYS, "fold", "k", "n"]).sort_values(KEYS, ignore_index=True)
    noise, p = rng.uniform(.2, .8, len(gold)), gold.k / gold.n
    frame = gold[[*KEYS, "fold"]].assign(R1=noise.round(6))
    better = (.6 * noise + .4 * (.2 + .6 * p)).round(6)
    for name in plan.ROWS:
        frame[name] = better
    good = plan.nested_crossfit(gold, frame, CONFIG)
    assert good["selections"] == ["C"] and good["mean_filtered_delta"] > 0
    broken = frame.copy()
    for name in plan.ROWS:
        broken[name] = np.where(broken.fold.eq(1), broken.R1, broken[name])
    folds = {f["held_out_fold"]: f["selected_on_other_folds"] for f in plan.nested_crossfit(gold, broken, CONFIG)["folds"]}
    assert folds == {1: "C", 2: "R1", 3: "R1", 4: "R1", 5: "R1"}


def test_v2_part_averages_and_rounds():
    frame = pd.DataFrame({"V2": [.1], "V2_kernel": [.2], "V2_emotion8": [.4]})
    assert plan.v2_part(frame, plan.RECIPES["R1"][1])[0] == .1
    assert plan.v2_part(frame, plan.RECIPES["A"][1])[0] == .15
    assert plan.v2_part(frame, plan.RECIPES["ABC"][1])[0] == .233333


def test_optimizer_continues_when_the_reduction_test_stops_early():
    scale = np.logspace(0, -3, 30)

    def loss_grad(theta):
        return float(.5 * np.sum(scale * (theta - 1) ** 2)) + 1, scale * (theta - 1)

    _, receipt = plan._optimize(loss_grad, np.zeros(30), RULE | {"ftol": 1e-8})
    assert receipt["continued"] and receipt["max_abs_gradient"] <= RULE["max_final_gradient"]
    _, receipt = plan._optimize(loss_grad, np.zeros(30), RULE)
    assert not receipt["continued"]
    with pytest.raises(RuntimeError, match="did not converge"):
        plan._optimize(lambda t: (float(t.sum()), np.ones(2)), np.zeros(2), RULE | {"maxiter": 2})
