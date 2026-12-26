"""EXP-048 heads, features, composition and rule on small synthetic data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from st3 import exp046 as plan46
from st3 import exp048 as plan
from st3.data import KEYS
from test_exp046 import LANGUAGES, RULE, annotations

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/exp048.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def world():
    rows = plan46.vote_table(annotations())
    rng, names = np.random.default_rng(1), sorted(rows.painting.unique())
    v2 = pd.DataFrame(rng.normal(size=(len(names), 40)), index=names)
    v2 = v2.div(np.linalg.norm(v2, axis=1), axis=0)
    z = rng.normal(size=(len(names), 3, 12))
    # Urdu stays outside the grid, like the three languages with low-count pairs only.
    u = plan.LanguageFeatures(tuple(names), LANGUAGES[:3], plan.language_part(z))
    return rows, v2, u


def fitted(world, name="free", **options):
    rows, v2, u = world
    x = v2.loc[sorted(rows.painting.unique())].to_numpy()
    free, receipt = plan46.fit_sub5_head(rows, x, RULE)
    if name == "free":
        return free, receipt
    if name == "language":
        return plan.fit_language_head(rows, x, options.get("u", u).rows(rows), RULE)
    return plan.fit_lowrank_head(rows, x, RULE, options["rank"], free)


def test_templates_differ_only_in_the_language_name():
    cfg = CONFIG["H1"]
    texts = {l: plan.instruction(cfg["template"], l) for l in cfg["languages"]}
    assert len(set(texts.values())) == len(cfg["languages"]) == 25
    before, after = cfg["template"].split("{LANGUAGE_NAME}")
    assert all(t == before + l + after for l, t in texts.items())
    assert "{" not in "".join(texts.values()) + cfg["neutral_template"]


def test_language_part_sums_to_zero_and_the_neutral_copies_vanish():
    z = np.random.default_rng(0).normal(size=(5, 25, 7))
    assert np.abs(plan.language_part(z).sum(axis=1)).max() < 1e-12
    assert not plan.language_part(np.repeat(z[:, :1], 25, axis=1)).round(12).any()


def test_unknown_language_gets_zero_and_unknown_painting_stops(world):
    rows, _, u = world
    values = u.rows(rows)
    assert not values[rows.language.eq("Urdu")].any() and values[rows.language.ne("Urdu")].any(1).all()
    with pytest.raises(ValueError, match="no language features"):
        u.rows(pd.DataFrame({"painting": ["new"], "language": ["Tamil"]}))


def test_shuffled_control_moves_every_language(world):
    u = world[2]
    other = u.shuffled(CONFIG["H1"]["shuffle_seed"])
    assert all((u.values[:, j] != other.values[:, j]).any() for j in range(3))
    assert np.allclose(other.values.sum(1), 0)


def test_neutral_control_is_the_v2_head(world):
    rows, v2, u = world
    neutral = plan.LanguageFeatures(u.paintings, u.languages, np.zeros_like(u.values))
    head, _ = fitted(world, "language", u=neutral)
    free, _ = fitted(world)
    keys = rows[KEYS]
    assert not head.gamma.any()
    assert np.array_equal(plan.language_predictions(head, keys, v2, neutral),
                          plan.head_probabilities(free, keys, v2))


def objective(rows, x, u, head, sub5, low, rule):
    """The penalized likelihood written from its definition, for the gradient-free check below."""
    from st3.competition_ridge import make_panel

    panel = make_panel(rows)
    votes = rows.n.sum()
    ridge = 1 / (rule["reference_c"] * votes)
    z = head.head.logits(x, panel.languages)[pd.Index(panel.paintings).get_indexer(rows.painting),
                                              pd.Index(panel.languages).get_indexer(rows.language)]
    z = z + u @ head.gamma + low * sub5
    nll = (rows.n * np.logaddexp(0, z) - rows.k * z).sum() / votes
    h = head.head
    return nll + .5 * ridge * (h.shared @ h.shared + h.language_intercepts @ h.language_intercepts
                               + head.gamma @ head.gamma + rule["deviation_ratio"] * np.sum(h.deviations ** 2))


def test_language_head_objective_matches_its_definition(world):
    rows, v2, u = world
    rows = rows.loc[rows.n.ge(5)].reset_index(drop=True)  # no low-count term, so the objective is complete
    x = v2.loc[sorted(rows.painting.unique())].to_numpy()
    d = u.rows(rows)
    head, receipt = plan.fit_language_head(rows, x, d, RULE)
    assert objective(rows, x, d, head, 0, 0, RULE) == pytest.approx(receipt["objective"], abs=1e-12)
    worse = plan.science.PairHead(head.head, head.gamma + 1e-2)
    assert objective(rows, x, d, worse, 0, 0, RULE) > receipt["objective"]


def test_full_rank_is_the_free_head_and_rank_binds(world):
    rows, v2, _ = world
    free, base = fitted(world)
    full, receipt = fitted(world, "lowrank", rank=3)
    assert receipt["objective"] == pytest.approx(base["objective"], abs=1e-9)
    p = [plan.head_probabilities(h, rows[KEYS], v2) for h in (free, full)]
    assert np.abs(p[0] - p[1]).max() < 1e-4
    one, receipt = fitted(world, "lowrank", rank=1)
    assert np.linalg.matrix_rank(one.deviations, tol=1e-8) == 1
    assert receipt["objective"] > base["objective"]
    assert np.abs(one.deviations.sum(0)).max() < 1e-9  # still zero-sum over languages
    with pytest.raises(ValueError, match="rank"):
        fitted(world, "lowrank", rank=4)


def test_rank_splits_stay_inside_the_training_paintings(world):
    rows = world[0]
    train = rows.loc[rows.n.ge(5) & rows.painting.lt("p18")]
    held = []
    for fit, query in plan.rank_splits(train, 1, 4):
        assert not set(fit.painting) & set(query.painting)
        assert set(fit.painting) | set(query.painting) == set(train.painting)
        held += sorted(query.painting.unique())
    assert sorted(held) == sorted(train.painting.unique())
    assert plan.choose_rank({2: .5, 4: .6, 8: .6, 16: .1}) == 4


def test_rows_parts_and_dropped_arms():
    assert plan.available_rows({"H1", "H2", "H3"}) == tuple(plan.ROWS)
    assert plan.available_rows({"H3"}) == ("H3",)
    assert plan.available_rows({"H2", "H3"}) == ("H2", "H3", "H2+H3")
    assert plan.row_parts("ABC") == plan.PARTS == plan.row_parts("H2")
    assert plan.row_parts("H1+H2+H3") == (*plan.PARTS, plan.H1, plan.H3)
    assert sorted(CONFIG["decision"]["tie_order"]) == sorted(plan.ROWS)


def test_c6_ensemble_and_heldout_guard():
    gold = pd.DataFrame({"painting": ["a", "a", "b", "c"], "language": ["x", "y", "x", "x"], "fold": [1, 1, 2, 2]})
    keys = gold[KEYS]
    frames = [keys.assign(p_positive=p) for p in (.1, .2, .400001)]
    assert plan.c6_ensemble(frames, keys).p_positive.eq(round(.700001 / 3, 6)).all()
    with pytest.raises(ValueError):
        plan.c6_ensemble(frames[:2], keys)
    held = keys.iloc[:2].assign(p_positive=.5)
    assert plan.check_heldout(held, gold, 1) is held
    for wrong in (keys.iloc[2:].assign(p_positive=.5), keys.assign(p_positive=.5)):
        with pytest.raises(ValueError):
            plan.check_heldout(wrong, gold, 1)


def report(filtered, low=.001, wins=5, full=.001, loss=0.):
    comparisons = {f"{n}_minus_ABC": {"pooled_contrast_delta": d, "fold_wins": wins, "fold_deltas": {},
                                     "log_loss_delta": loss, "bootstrap_95": [low, .1], "trimmed_contrast_delta": d}
                   for n, d in filtered.items()}
    systems = {n: {"pooled": {"cultural_contrast": .48 + d}} for n, d in (filtered | {"ABC": 0.}).items()}
    whole = {k: v | {"pooled_contrast_delta": full} for k, v in comparisons.items()}
    return {"filtered": {"systems": systems, "comparisons": comparisons}, "full": {"systems": systems,
                                                                                  "comparisons": whole}}


@pytest.mark.parametrize("change", [{"low": 0.}, {"low": -.001}, {"wins": 3}, {"full": -1e-6}, {"loss": .0031}])
def test_each_check_can_fail_a_row(change):
    rule = CONFIG["decision"]
    assert plan.decide_rows(report({"H1": .01}), ["H1"], rule)["selected"] == "H1"
    assert plan.decide_rows(report({"H1": .01}, **change), ["H1"], rule)["selected"] == "ABC"


def test_tie_order_and_nested_gate():
    rule = CONFIG["decision"]
    deltas = {"H1": .0105, "H2": .0100, "H3": .0090, "H1+H2+H3": .0109}
    decided = plan.decide_rows(report(deltas), list(deltas), rule)
    assert decided["selected"] == "H2"  # H3 is 0.0019 away; H2 and H1 are tied with the best
    assert plan.final_decision(decided, {"mean_filtered_delta": .001})["decision"] == "CHANGED"
    kept = plan.final_decision(decided, {"mean_filtered_delta": 0.})
    assert kept["selected"] == "ABC" and kept["decision"] == "NO_CHANGE" and "not positive" in kept["reason"]


def test_nested_crossfit_without_a_passing_row_counts_zero():
    rng, gold = np.random.default_rng(0), []
    for i in range(40):
        for language in ("Hausa", "Korean", "Tamil", "Urdu"):
            gold.append((f"p{i:02d}", language, i % 5 + 1, int(rng.integers(0, 9)), 8))
    gold = pd.DataFrame(gold, columns=[*KEYS, "fold", "k", "n"])
    frame = gold[[*KEYS, "fold"]].assign(ABC=rng.uniform(.2, .8, len(gold)).round(6))
    frame["H3"] = frame.ABC
    config = CONFIG | {"decision": CONFIG["decision"] | {"bootstrap_draws": 200}}
    out = plan.nested_crossfit(gold, frame, ["H3"], config)
    assert out["selections"] == ["ABC"] and out["mean_filtered_delta"] == 0
    frame["H3"] = (.5 * frame.ABC + .5 * gold.k / gold.n).round(6)
    out = plan.nested_crossfit(gold, frame, ["H3"], config)
    assert out["selections"] == ["H3"] and out["mean_filtered_delta"] > 0


def test_development_stop_uses_the_limit():
    scores = {n: {"full": {"cultural_contrast": v}} for n, v in {"ABC": .49, "H1": .471, "H2": .469}.items()}
    assert not plan.development_stop(scores, "ABC", .02) and not plan.development_stop(scores, "H1", .02)
    assert plan.development_stop(scores, "H2", .02)


def test_seeds_are_new_and_fixed():
    cfg = CONFIG["H2"]
    assert cfg["original_seed"] == json.loads((ROOT / "configs/exp037.json").read_text())["seed"]
    assert len({cfg["original_seed"], *cfg["seeds"]}) == 3
