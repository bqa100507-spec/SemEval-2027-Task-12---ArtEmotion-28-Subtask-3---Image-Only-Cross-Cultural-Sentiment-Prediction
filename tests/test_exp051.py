"""EXP-051 config and arm N on small synthetic data."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from st3 import exp050 as plan50  # noqa: E402
from st3 import exp051 as plan  # noqa: E402
from st3.competition_stack import ENCODERS  # noqa: E402
from st3.data import KEYS  # noqa: E402

CONFIG = json.loads((ROOT / "configs/exp051.json").read_text(encoding="utf-8"))
ABC = json.loads((ROOT / "configs/competition_neighborhood_residual.json").read_text(encoding="utf-8"))
HEADS = [*ENCODERS, *plan50.block_columns(plan50.ORIGINAL, False)]


@pytest.fixture(scope="module")
def world():
    rng, languages = np.random.default_rng(5), ["Thai", "Hindi", "Korean"]
    names = [f"p{i:03d}" for i in range(180)]
    pairs = pd.DataFrame([(p, l) for p in names for l in languages], columns=KEYS)
    pairs = pairs.assign(n=6, k=rng.integers(0, 7, len(pairs)))
    x = rng.normal(size=(len(names), 8))
    visual = pd.DataFrame(x / np.linalg.norm(x, axis=1, keepdims=True), index=names)
    parts = pairs[KEYS].assign(**{h: rng.uniform(.2, .8, len(pairs)).round(6) for h in HEADS})
    held = pairs.painting.ge("p150")
    return (pairs[~held].reset_index(drop=True), parts[~held].reset_index(drop=True),
            parts[held].reset_index(drop=True), visual)


def by_hand(train, inner, outer, visual, k, temperature, pseudo):
    inner = inner.assign(q=plan50.k1_mix(inner, "ABC")).merge(train, on=KEYS)
    inner["e"] = inner.k - inner.n * inner.q
    inner["e"] -= inner.n * inner.groupby("painting").e.transform("sum") / inner.groupby("painting").n.transform("sum")
    names, out = sorted(inner.painting.unique()), []
    cells = inner.set_index(KEYS)
    for painting, language, q in outer.assign(q=plan50.k1_mix(outer, "ABC"))[[*KEYS, "q"]].itertuples(index=False):
        s = np.clip(visual.loc[names].to_numpy() @ visual.loc[painting].to_numpy(), -1, 1)
        near = np.argsort(-s, kind="stable")[:k]
        w = np.exp((s[near] - 1) / temperature)
        block = cells.loc[[(names[i], language) for i in near]]
        out.append(np.clip(q + (w @ block.e.to_numpy()) / (w @ block.n.to_numpy() + pseudo), 0, 1))
    return np.array(out)


def test_the_config_is_the_registered_one():
    assert CONFIG["N"] == {"neighbors": 128, "kernel_temperature": .05, "zero_residual_pseudovotes": 5}
    assert CONFIG["rows"] == ["N", "E", "M", "NE", "NM", "EM", "NEM"]
    assert CONFIG["decision"]["tie_order"] == ["N", "M", "E", "NM", "NE", "EM", "NEM"]
    assert (CONFIG["decision"]["minimum_fold_wins"], CONFIG["decision"]["bootstrap_draws"]) == (4, 20000)
    assert CONFIG["E"]["scales"] == [0, .5, 1, 2]


def test_only_rows_with_n_change_the_correction():
    for row in ("ABC", "E", "M", "EM"):
        assert plan.correction_rule(ABC, CONFIG, row) == ABC
    for row in ("N", "NE", "NM", "NEM"):
        rule = plan.correction_rule(ABC, CONFIG, row)
        assert {k for k in ABC if rule[k] != ABC[k]} == set(plan.SETTING) and set(rule) == set(ABC)
    with pytest.raises(ValueError):
        plan.correction_rule(ABC, CONFIG, "X")
    with pytest.raises(ValueError):
        plan.correction_rule(ABC | {"neighbors": 32}, CONFIG, "N")


def test_abc_is_unchanged_and_n_matches_plain_loops(world):
    train, inner, outer, visual = world
    base = plan.corrected(train, inner, outer, visual, ABC, CONFIG, "ABC")
    old = plan50.corrected(train, inner, outer, visual, ABC, "ABC")
    pd.testing.assert_frame_equal(base, old)
    new = plan.corrected(train, inner, outer, visual, ABC, CONFIG, "N")
    np.testing.assert_allclose(new.p_positive, by_hand(train, inner, outer, visual, 128, .05, 5), atol=1e-6)
    np.testing.assert_allclose(base.p_positive, by_hand(train, inner, outer, visual, 64, .1, 20), atol=1e-6)
    assert not np.allclose(new.p_positive, base.p_positive)


def test_external_rows_are_refused_without_the_external_model(world):
    with pytest.raises(ValueError):
        plan.corrected(*world, ABC, CONFIG, "NE")
