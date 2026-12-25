"""EXP-047 bank and rule on small synthetic data."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from st3 import exp046 as plan46
from st3 import exp047 as plan
from st3.data import KEYS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import package_exp047 as packer  # noqa: E402

CONFIG = json.loads((ROOT / "configs/exp047.json").read_text())
LANGUAGES = ("Hausa", "Korean", "Tamil", "Urdu")


@pytest.fixture(scope="module")
def world():
    rng, rows = np.random.default_rng(0), []
    for i in range(12):
        for j, language in enumerate(LANGUAGES):
            n = rng.integers(1, 5) if (i + j) % 3 == 0 or language == "Urdu" else rng.integers(5, 9)
            rows += [(f"p{i:02d}", language, e) for e in rng.choice(plan46.EMOTIONS, n)]
    table = plan46.vote_table(pd.DataFrame(rows, columns=[*KEYS, "emotion"]))
    names = sorted(table.painting.unique())
    space = pd.DataFrame(rng.normal(size=(12, 5)), index=names).pipe(
        lambda x: x.div(np.linalg.norm(x, axis=1), axis=0))
    inner = table[KEYS].assign(**{n: rng.uniform(.2, .8, len(table)).round(6) for n in plan46.HEADS})
    return table, table.loc[table.n.ge(5), [*KEYS, "k", "n"]], inner, {"R0": space, "K1": space}


def test_the_n5_bank_is_the_exp046_bank(world):
    table, train, inner, visual = world
    old = plan46.k1_banks(train, inner.merge(train[KEYS], on=KEYS), plan.PARTS, visual, 2)
    new = plan.make_banks(plan.bank_rows(train, table, "n5"), inner, visual, 2)
    for system in old:
        for part in ("visual", "numerator", "votes"):
            pd.testing.assert_frame_equal(getattr(old[system], part), getattr(new[system], part), check_exact=True)


def test_the_n1_bank_adds_the_low_count_votes(world):
    table, train, inner, visual = world
    bank = plan.make_banks(plan.bank_rows(train, table, "n1"), inner, visual, 2)["K1"]
    assert "Urdu" in bank.votes and bank.votes.to_numpy().sum() == table.n.sum() > train.n.sum()
    # centred per painting: the vote-weighted residuals of every painting sum to zero
    np.testing.assert_allclose(bank.numerator.sum(axis=1), 0, atol=1e-12)
    base = plan46.core_frame(inner, plan.PARTS).K1
    rows = table.assign(e=table.k - table.n * base)
    one = rows.loc[rows.painting.eq("p03")]
    expected = one.e - one.n * one.e.sum() / one.n.sum()
    np.testing.assert_allclose(bank.numerator.loc["p03", one.language], expected, atol=1e-12)


def test_other_paintings_cannot_reach_the_bank(world):
    table, train, inner, visual = world
    fit = train.loc[train.painting.lt("p08")]
    changed = table.copy()
    outside = changed.painting.ge("p08")
    changed.loc[outside, ["k", "n"]] = [1, 9]
    for bank in plan.BANKS:
        rows = plan.bank_rows(fit, table, bank)
        pd.testing.assert_frame_equal(rows, plan.bank_rows(fit, changed, bank))
        assert set(plan.make_banks(rows, inner, visual, 2)["K1"].votes.index) <= set(fit.painting)


def test_missing_crossfit_predictions_are_refused(world):
    table, train, inner, visual = world
    with pytest.raises(ValueError, match="cover"):
        plan.make_banks(plan.bank_rows(train, table, "n1"), inner.merge(train[KEYS], on=KEYS), visual, 2)


def test_final_row_weights(world):
    keys = world[0][KEYS]
    k1, c6 = keys.assign(K1=.4), keys.assign(p_positive=.9)
    for weight, value in ((.1, .45), (.2, .5), (.3, .55)):
        assert plan.final_row(k1, c6, keys, weight).p_positive.eq(value).all()


def make_report(contrasts, wins=5, full=.001, loss=0.):
    systems = {n: {"pooled": {"cultural_contrast": v}} for n, v in contrasts.items()}
    comparisons = {f"{n}_minus_Q0": {
        "pooled_contrast_delta": v - contrasts["Q0"], "fold_wins": wins, "fold_deltas": {}, "log_loss_delta": loss,
        "bootstrap_95": [0, 0], "trimmed_contrast_delta": 0} for n, v in contrasts.items()}
    return {"filtered": {"systems": systems, "comparisons": comparisons},
            "full": {"systems": systems, "comparisons": {
                n: c | {"pooled_contrast_delta": full} for n, c in comparisons.items()}}}


@pytest.mark.parametrize("gains,options,nested,expected", [
    ((.001, .001, .0012, .0014, .0015), {}, .001, "Q3"),  # all tied: one change, weight kept
    ((.0012, .001, .0002, .0014, .0015), {}, .001, "Q1"),  # tied without Q3
    ((.001, .001, .001, .0014, .0021), {}, .001, "Q5"),
    ((.001, .001, .001, .001, .001), {}, -.001, "Q0"),
    ((-.001,) * 5, {}, .001, "Q0"),
    ((.01,) * 5, {"wins": 3}, .001, "Q0"),
    ((.01,) * 5, {"full": -1e-6}, .001, "Q0"),
    ((.01,) * 5, {"loss": .0031}, .001, "Q0"),
])
def test_rule(gains, options, nested, expected):
    contrasts = {"Q0": .48} | {n: .48 + g for n, g in zip(plan.ROWS, gains)}
    _, decision = plan.decide(make_report(contrasts, **options), {"mean_filtered_delta": nested}, CONFIG["decision"])
    assert decision["selected"] == expected
    assert decision["decision"] == ("NO_CHANGE" if expected == "Q0" else "CHANGED")


def test_grid_is_the_registered_one():
    assert {n: (c["bank"], c["C6"]) for n, c in CONFIG["grid"].items()} == {
        "Q0": ("n5", .2), "Q1": ("n5", .1), "Q2": ("n5", .3), "Q3": ("n1", .2), "Q4": ("n1", .1), "Q5": ("n1", .3)}
    assert sorted(CONFIG["decision"]["tie_order"]) == list(plan.ROWS)


# The package.

def parent_package():
    import package_exp046 as p46

    files = {"c6/trainval/a.pt": b"c6", "k1/trainonly/heads.npz": b"r1", "k1/trainval/heads.npz": b"heads",
             "k1/trainval/banks.npz": b"old", "k1/trainval/manifest.json": b"{}", "runtime/scripts/a.py": b"a"}
    meta = {"experiment": "EXP-046", "source": "s46", "files": {n: packer.digest(c) for n, c in files.items()}}
    return files | {packer.META: p46.as_json(meta), "export_manifest.json": p46.as_json({"identity": "i"})}


def test_package_changes_only_the_bank():
    parent = parent_package()
    bundle = {"heads.npz": b"heads", "banks.npz": b"new", "manifest.json": b'{"bank_row": "Q3"}'}
    files = packer.package_files(parent, bundle)
    assert {n for n in files if files[n] != parent.get(n)} == set(packer.CHANGED)
    meta = json.loads(files[packer.META])
    assert (meta["experiment"], meta["source"], meta["bank_row"]) == ("EXP-047", "s46", "Q3")
    assert meta["files"] == {n: packer.digest(c) for n, c in files.items() if n not in packer.CHANGED[:2]}
    with pytest.raises(ValueError, match="Unexpected package changes"):
        packer.package_files(parent, bundle | {"heads.npz": b"other"})
    with pytest.raises(ValueError, match="own manifest"):
        packer.package_files(parent | {"runtime/scripts/a.py": b"edited"}, bundle)


def test_january_notebook_accepts_the_new_package_through_its_settings():
    text = (ROOT / "notebooks/ST3_January_EXP046_Kaggle.ipynb").read_text(encoding="utf-8")
    assert r'PACKAGE_INPUT = \"\"' in text and "found = [Path(PACKAGE_INPUT)] if PACKAGE_INPUT else" in text
