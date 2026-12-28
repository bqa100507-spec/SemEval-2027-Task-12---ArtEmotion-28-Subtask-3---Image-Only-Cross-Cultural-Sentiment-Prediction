"""EXP-049 views, grid, fast scorer and nested decision on small synthetic data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from st3 import exp038 as science
from st3 import exp045 as plan45
from st3 import exp046 as plan46
from st3 import exp048 as plan48
from st3 import exp049 as plan
from st3 import exp049_gpu as gpu
from st3.competition_stack import ENCODERS
from st3.data import KEYS
from test_exp046 import RULE, annotations

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/exp049.json").read_text(encoding="utf-8"))
GRID, MODELS = CONFIG["grid"], CONFIG["grid"]["order"]
LANGUAGES = [f"L{i:02d}" for i in range(9)] + ["English", "Arabic", "Chinese"]
EXCLUDED = CONFIG["test_like_excluded"]
NEIGHBORHOOD = {"neighbors": 5, "kernel_temperature": .1, "zero_residual_pseudovotes": 5, "minimum_bank_languages": 2}


@pytest.fixture(scope="module")
def gold():
    rng, rows = np.random.default_rng(3), []
    for i in range(300):
        for language in rng.choice(LANGUAGES, rng.integers(2, 10), replace=False):
            n = int(rng.integers(5, 9))
            k = n if i % 40 == 0 else int(rng.binomial(n, .5))
            rows.append((f"p{i:03d}", language, i % 5 + 1, k, n))
    return pd.DataFrame(rows, columns=[*KEYS, "fold", "k", "n"]).sort_values(KEYS, ignore_index=True)


def noisy(gold, scale, seed):
    noise = np.random.default_rng(seed).normal(size=len(gold)) * scale
    return (.5 + .3 * (gold.k / gold.n - .5) + noise).clip(0, 1).round(6).to_numpy()


@pytest.fixture(scope="module")
def world(gold):
    """Grid values from made-up K1' variants and C components."""
    components = {c: noisy(gold, .2, i) for i, c in enumerate([*GRID["C_old"], plan.C32])}
    base = noisy(gold, .15, 50)
    cores = {}
    for i, (members, a, f) in enumerate(plan.cores(GRID, MODELS)):
        cores[(plan.label(members), a, f)] = plan.mix(base, noisy(gold, .15, 60 + i), .4)
    table = plan.rows(GRID, MODELS, True)
    reference = plan.reference_row(table, GRID)
    scores = plan.score_grid(gold, table, plan.grid_values(table, cores, components), EXCLUDED)
    return table, reference, cores, components, scores


def test_the_grid_is_the_registered_one():
    table = plan.rows(GRID, MODELS, True)
    assert len(plan.v_members(GRID, MODELS)) == 11 and len(plan.cores(GRID, MODELS)) == 135
    assert len(plan.c_parts(GRID, True)) == 13 and len(table) == 135 * (1 + 5 * 13)
    assert table.new_models.max() == 5 and table.loc[table.V_new.eq("none") & table.b.eq(0)].new_models.eq(0).all()
    assert len(plan.rows(GRID, MODELS, False)) == 135 * 16
    # Two models: their pair mean is also the mean of all, so it appears once.
    assert [plan.label(m) for m in plan.v_members(GRID, ["VW", "V32"])] == ["V32", "VW", "V32+VW"]


def test_abc_is_one_grid_row_and_its_composition_is_the_exp046_code(gold, world):
    table, reference, cores, components, _ = world
    assert plan.row_dict(table, reference) == {"V_new": "none", "a": 0, "f": .5, "C_old": "C6_4B", "b": 0, "w": .2,
                                               "new_models": 0}
    mine = next(b[i == reference][0] for i, b in plan.grid_values(table, cores, components) if reference in i)
    frame = lambda v: gold[KEYS].assign(p_positive=v)  # noqa: E731
    old = plan45.final(frame(cores[("none", 0, .5)]), frame(components["C6_4B"]), gold,
                       {"final": {"weights": {"K1": .8, "C6": .2}}})
    assert np.array_equal(mine, old.p_positive.to_numpy())


def component_frame(gold, models, seed):
    rng = np.random.default_rng(seed)
    names = [*ENCODERS, *plan.PARTS, *(f"{m}_{h}" for m in models for h in plan.HEADS)]
    return gold[KEYS].assign(**{n: rng.uniform(.1, .9, len(gold)).round(6) for n in names})


def test_the_uncorrected_and_corrected_reference_core_equal_exp046(gold):
    train, query = gold.loc[gold.fold.ne(1)], gold.loc[gold.fold.eq(1)].reset_index(drop=True)
    inner, outer = component_frame(train.reset_index(drop=True), ["V32"], 1), component_frame(query, ["V32"], 2)
    names = sorted(gold.painting.unique())
    x = pd.DataFrame(np.random.default_rng(4).normal(size=(len(names), 6)), index=names)
    visual = x.div(np.linalg.norm(x, axis=1), axis=0)
    spaces = {"R0": visual, "K1": visual}
    banks = plan46.k1_banks(train, inner, plan.PARTS, spaces, NEIGHBORHOOD["minimum_bank_languages"])
    old = plan46.corrected_k1(banks, query[KEYS], outer, plan.PARTS, spaces, NEIGHBORHOOD)
    new = plan.corrected(train, inner, outer, visual, NEIGHBORHOOD, (), 0, .5)
    both = old.merge(new, on=KEYS, validate="one_to_one")
    assert np.array_equal(both.K1, both.p_positive) and (both.K1 != both.K1_mix).any()
    other = plan.corrected(train, inner, outer, visual, NEIGHBORHOOD, ("V32",), .5, .5)
    assert not np.array_equal(other.p_positive, new.p_positive)
    with pytest.raises(ValueError, match="five votes"):
        plan.corrected(train.assign(n=4), inner, outer, visual, NEIGHBORHOOD, (), 0, .5)


def test_weights_mean_what_they_say(gold):
    frame = component_frame(gold, ["V32", "VW"], 5)
    parts = [plan.model_part(frame, m) for m in ("V32", "VW")]
    fixed = science.mix_columns(frame[[*KEYS, *ENCODERS]], {}).fixed.to_numpy()
    expected = (.2 * fixed + .8 * np.mean(parts, axis=0).round(6)).round(6)
    assert np.allclose(plan.k1_mix(frame, ("V32", "VW"), 1, .2), expected, atol=1.1e-6)
    assert np.array_equal(plan.k1_mix(frame, (), 0, .5), plan46.core_frame(frame, plan.PARTS).K1.to_numpy())


def test_fast_scores_equal_the_official_scorer(gold, world):
    table, _, cores, components, scores = world
    summary, picked = scores.summary(), {5, 777, len(table) - 1}
    for index, block in plan.grid_values(table, cores, components):
        for i in picked & set(index.tolist()):
            frame = gold[KEYS].assign(p_positive=block[index == i][0])
            slow = science.development_scores(gold[[*KEYS, "k", "n"]], {"x": frame}, EXCLUDED)["x"]
            for scope, name in (("full", "full"), ("filtered", "evaluation_like")):
                assert summary[scope][0][i] == pytest.approx(slow[name]["cultural_contrast"], abs=1e-12)
                assert summary[scope][1][i] == pytest.approx(slow[name]["log_loss"], abs=1e-12)


def test_fast_scores_on_four_folds_and_constant_predictions(gold):
    table = pd.DataFrame({"new_models": [0, 0]})
    values = np.stack([noisy(gold, .1, 1), np.full(len(gold), .4)])
    scores = plan.score_grid(gold, table, [(np.arange(2), values)], EXCLUDED)
    part = gold.loc[gold.fold.ne(2)]
    slow = science.development_scores(part[[*KEYS, "k", "n"]], {"x": part[KEYS].assign(
        p_positive=values[0][part.index])}, EXCLUDED)["x"]
    fast = scores.summary([1, 3, 4, 5])
    assert fast["filtered"][0][0] == pytest.approx(slow["evaluation_like"]["cultural_contrast"], abs=1e-12)
    assert fast["full"][1][0] == pytest.approx(slow["full"]["log_loss"], abs=1e-12)
    assert fast["full"][0][1] == 0


def test_choice_needs_full_contrast_and_log_loss_and_prefers_fewer_models():
    table = pd.DataFrame({"new_models": [0, 3, 1, 1, 2, 2]})
    contrast = np.array([.40, .4502, .4501, .45015, .47, .48])
    full = np.array([.40, .41, .41, .41, .39, .41])
    loss = np.array([.70, .70, .70, .70, .70, .7031])
    summary = {"full": (full, loss), "filtered": (contrast, np.full(6, .7))}
    assert plan.choose(table, summary, 0, CONFIG["decision"], GRID["tie_tolerance"]) == 3
    worse = {"full": (full - np.arange(6) * .1, loss), "filtered": (contrast, loss)}
    assert plan.choose(table, worse, 0, CONFIG["decision"], GRID["tie_tolerance"]) == 0


def test_the_nested_choice_never_sees_the_held_out_fold(gold, world):
    _, _, cores, components, _ = world
    table = plan.rows(GRID, ["V32", "VW"], True)
    reference = plan.reference_row(table, GRID)
    scores = plan.score_grid(gold, table, plan.grid_values(table, cores, components), EXCLUDED)
    config = CONFIG | {"decision": CONFIG["decision"] | {"bootstrap_draws": 200}}
    before = plan.nested(table, scores, reference, config)
    for held in range(1, 6):
        changed, at = gold.copy(), gold.fold.eq(held)
        changed.loc[at, "k"] = np.random.default_rng(held).binomial(changed.loc[at, "n"], .5)
        rescored = plan.score_grid(changed, table, plan.grid_values(table, cores, components), EXCLUDED)
        after = plan.nested(table, rescored, reference, config)
        a, b = before["folds"][held - 1], after["folds"][held - 1]
        assert a["held_out_fold"] == held and a["row"] == b["row"]
        assert a["held_out_filtered_delta"] != b["held_out_filtered_delta"] or a["row"] == reference


def test_noise_is_not_accepted_and_a_real_gain_is(gold):
    grid = GRID | {"a": [0, 1], "f": [.5], "C_old": ["C6_4B"], "w": [.2]}
    config = CONFIG | {"grid": grid, "decision": CONFIG["decision"] | {"bootstrap_draws": 2000}}
    table = plan.rows(grid, ["V32"], False)
    reference, c = plan.reference_row(table, grid), {"C6_4B": noisy(gold, .2, 1)}
    base = noisy(gold, .2, 2)
    for scale, expected in ((.3, "NO_CHANGE"), (.03, "CHANGED")):
        cores = {("none", 0, .5): base, ("V32", 1, .5): noisy(gold, scale, 9)}
        scores = plan.score_grid(gold, table, plan.grid_values(table, cores, c), EXCLUDED)
        result = plan.decide(table, scores, reference, config)
        assert result["decision"] == expected
        assert (result["selected"] == reference) == (expected == "NO_CHANGE")
    assert result["nested"]["fold_wins"] == 5 and result["in_sample"]["filtered"]["contrast_delta"] > 0


def test_pair_table_has_one_best_row_per_pair(world):
    table, reference, _, _, scores = world
    pairs = plan.pair_table(table, scores, reference, CONFIG["decision"])
    assert len(pairs) == 12 * (1 + 3 + 3 + 1) and not pairs.duplicated(["V_new", "C_choice"]).any()


# Views and heads.

def test_view_choice_uses_only_the_given_training_paintings(gold):
    train = gold.loc[gold.fold.ne(3)]
    for fit, query in plan48.rank_splits(train, CONFIG["V"]["view_seed"] + 3, CONFIG["V"]["view_folds"]):
        assert not set(fit.painting) & set(query.painting)
        assert (set(fit.painting) | set(query.painting)) == set(train.painting)
    order = gpu.view_names(CONFIG["V"]["depths"])
    assert len(order) == 6 and plan.choose_view(dict.fromkeys(order, .4), order) == order[0]
    with pytest.raises(ValueError):
        plan.choose_view({order[0]: .4}, order)


def test_new_heads_equal_the_abc_heads_on_the_same_features():
    rows = plan46.vote_table(annotations())
    names = sorted(rows.painting.unique())
    x = pd.DataFrame(np.random.default_rng(1).normal(size=(len(names), 40)), index=names)
    x = x.div(np.linalg.norm(x, axis=1), axis=0)
    small = {n: x.iloc[:, :5] for n in ENCODERS} | {plan46.ARM: x}
    config = json.loads((ROOT / "configs/exp046.json").read_text(encoding="utf-8"))
    reference = rows.loc[rows.n.ge(5), [*KEYS, "k", "n"]]
    old, _ = plan46.fit_family(reference, rows, small, {"ridge": RULE}, config, True, plan46.HEADS)
    new, _ = plan.fit_model(plan46.training_rows(rows, reference, True), x, RULE, config["kernel"])
    a = plan46.head_predictions(old, rows[KEYS], small)
    b = plan.model_predictions(new, rows[KEYS], x, "V32")
    assert np.array_equal(a[list(plan.PARTS)].to_numpy(), b[[f"V32_{h}" for h in plan.HEADS]].to_numpy())


def test_depths_are_whole_layers():
    assert depth_of(64) == {50: 32, 75: 48, 100: 64} and depth_of(60) == {50: 30, 75: 45, 100: 60}
    with pytest.raises(ValueError):
        depth_of(30)


def depth_of(layers):
    return gpu.depth_layers(layers, CONFIG["V"]["depths"])


def test_replay_reads_the_same_images_in_reverse_order():
    seen = []

    def reader(path):
        seen.append(path)
        return np.full((2, 3), float(path), dtype=np.float32)

    first, receipt, again = gpu.replay(reader, ["1", "2", "3"])
    assert seen == ["1", "2", "3", "3", "2", "1"] and receipt["bitwise"] and np.array_equal(first, again)
