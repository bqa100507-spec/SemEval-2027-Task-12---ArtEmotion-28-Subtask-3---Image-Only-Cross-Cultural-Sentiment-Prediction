"""EXP-052 on small synthetic data: psi models, rows, choices, the leak guard and the rule."""

import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import exp052_captions as captions  # noqa: E402
import run_exp052 as runner  # noqa: E402
from st3 import exp051 as plan51  # noqa: E402
from st3 import exp051_model as model51  # noqa: E402
from st3 import exp052 as plan  # noqa: E402
from st3 import exp052_model as model  # noqa: E402
from st3.competition_stack import ENCODERS  # noqa: E402
from st3.data import KEYS  # noqa: E402

CONFIG = json.loads((ROOT / "configs/exp052.json").read_text(encoding="utf-8"))
CONFIG51 = json.loads((ROOT / "configs/exp051.json").read_text(encoding="utf-8"))
ABC = json.loads((ROOT / "configs/competition_neighborhood_residual.json").read_text(encoding="utf-8"))
LANGUAGES = ("english", "arabic", "chinese")


def small_rule():
    rule = json.loads(json.dumps(CONFIG["external_model"]))
    rule["mlp"] |= {"hidden": 6, "components": 5, "batch": 64, "maximum_epochs": 4, "seeds": [1, 2], "learning_rate": .01}
    rule["text"] |= {"components": 3}
    return rule


@pytest.fixture(scope="module")
def outside():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 12)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    share = np.exp(3 * x @ rng.normal(size=(12, 24))).reshape(-1, 3, 8)
    counts = np.array([[rng.multinomial(5, p / p.sum()) for p in row] for row in share], dtype=float)
    names = pd.Index([f"e{i:03d}" for i in range(600)])
    index = pd.DataFrame([(n, l) for n in names[:590] for l in LANGUAGES for _ in range(2)], columns=["painting", "language"])
    values = np.repeat(x[:590], 6, axis=0) @ rng.normal(size=(12, 10)) + .1 * rng.normal(size=(3540, 10))
    return x, counts, names, index, values.astype(np.float16)


def test_the_config_is_the_registered_one():
    assert CONFIG["rows"] == list(plan.ROWS) == ["F", "R", "T", "FR", "FT", "RT", "FRT"]
    assert CONFIG["phi"]["scales"] == CONFIG51["E"]["scales"] == [0, .5, 1, 2]
    assert (CONFIG["inner_choice"]["folds"], CONFIG["inner_choice"]["seed"]) == (CONFIG51["E"]["inner_folds"], CONFIG51["E"]["inner_seed"])
    rule = CONFIG["decision"]
    assert rule["tie_order"] == ["F", "T", "R", "FT", "FR", "RT", "FRT"]
    assert (rule["minimum_filtered_gain"], rule["minimum_fold_wins"], rule["maximum_log_loss_delta"]) == (.001, 4, .003)
    assert (rule["bootstrap_draws"], rule["tie_tolerance"], CONFIG["development_stop"]) == (20000, .0005, .02)
    ext = CONFIG["external_model"]
    assert (ext["split_seed"], ext["held_out_share"]) == (CONFIG51["external_model"]["split_seed"], .2)
    assert (ext["mlp"]["hidden"], ext["mlp"]["dropout"], ext["mlp"]["components"], len(ext["mlp"]["seeds"])) == (128, .2, 96, 3)
    assert plan.psi_options(CONFIG["psi"]) == ["0", "mlp@0.5", "mlp@1", "text@0.5", "text@1", "both@0.5", "both@1"]


# psi.

def test_the_mlp_is_repeatable_and_its_hidden_layer_matches_torch(outside):
    import torch

    x, counts, *_ = outside
    fitted, receipt = model.fit_mlp(x, counts, small_rule())
    again, _ = model.fit_mlp(x, counts, small_rule())
    psi = fitted(x)
    assert psi.shape == (600, 5) and np.array_equal(psi, again(x)) and np.abs(psi.mean(0)).max() < 1e-6
    np.testing.assert_allclose(psi[:7], fitted(x[:7]), atol=1e-12)
    net = fitted.nets[0]
    z = torch.from_numpy(x.astype(float) * np.sqrt(12) @ net.w1.T.astype(float) + net.b1)
    np.testing.assert_allclose(net.hidden(x), torch.nn.functional.gelu(z).numpy(), atol=1e-6)
    assert all(np.isfinite(receipt["held_out_loss_of_the_mean"]))
    shares = [model51.loss_of(np.tile(np.log(counts[:, i].sum(0)), (600, 1)), counts[:, i]) for i in range(3)]
    assert sum(receipt["held_out_loss_of_the_mean"]) < sum(shares)


def test_pca_and_ridge_match_plain_formulas(outside):
    x = outside[0].astype(float)
    pca, share = model.fit_pca(x, 4)
    centred = x - x.mean(0)
    s = np.linalg.svd(centred, compute_uv=False)
    assert share == pytest.approx((s[:4] ** 2).sum() / (s ** 2).sum())
    np.testing.assert_allclose((pca(x) ** 2).sum(0), s[:4] ** 2)
    y = x[:, :2] * 3 + 1
    w, b = model.ridge_path(x, y, [.01])[.01]
    want = np.linalg.solve(centred.T @ centred / 600 + .01 * np.eye(12), centred.T @ (y - y.mean(0)) / 600)
    np.testing.assert_allclose(w, want.T, atol=1e-10)
    np.testing.assert_allclose((x @ w.T + b).mean(0), y.mean(0), atol=1e-10)


def test_captions_are_averaged_and_predicted_from_the_picture(outside):
    x, _, names, index, values = outside
    means = model.caption_means(values, index, names, LANGUAGES)
    seen, mean = means["arabic"]
    assert len(seen) == 590
    np.testing.assert_allclose(mean[3], values[index.painting.eq("e003") & index.language.eq("arabic")].astype(float).mean(0))
    fitted, receipt = model.fit_text(x, means, small_rule())
    psi = fitted(x)
    assert psi.shape == (600, 9) and np.abs(psi.mean(0)).max() < 1e-9
    assert max(receipt["english"]["held_out_r2"].values()) > .9
    with pytest.raises(ValueError, match="outside the kept"):
        model.caption_means(values, index, names[1:], LANGUAGES)


def test_the_external_fits_take_no_competition_annotation(outside):
    """phi and psi cannot move with competition annotations: no fitting function can see one."""
    for function in (model.fit_mlp, model.fit_text, model.train_net, model.caption_means, model51.fit_external):
        assert not {"annotations", "gold", "train", "table"} & set(inspect.signature(function).parameters)
    source = (ROOT / "scripts/fit_exp052_external.py").read_text(encoding="utf-8")
    assert "annotations.csv" not in source and "training/" not in source and "r46" not in source


def test_only_captions_of_kept_paintings_are_exported():
    table = pd.DataFrame({"painting": ["a", "a", "blocked", "b", "b"], "language": ["english", "chinese", "english", "arabic", "none"],
                          "utterance": [" x  y ", None, "secret", "z", "w"]})
    got = captions.kept_captions(table, {"a", "b"})
    assert got.values.tolist() == [["a", "english", "x y"], ["b", "arabic", "z"]]


# Blocks and rows.

def test_scale_zero_is_the_feature_itself_and_both_is_a_unit_block(outside, monkeypatch, tmp_path):
    names = [f"p{i}" for i in range(20)]
    rng = np.random.default_rng(1)
    base = pd.DataFrame(rng.normal(size=(20, 6)), index=names)
    psi = {k: pd.DataFrame(rng.normal(size=(20, 4)) * 7, index=names) for k in model.SOURCES}
    phi = pd.DataFrame(rng.normal(size=(20, 3)), index=names)
    monkeypatch.setattr(runner, "tables", lambda root: (phi, psi))
    monkeypatch.setattr(runner, "raw_features", lambda ctx, block: base)
    ctx = SimpleNamespace(root=tmp_path)
    assert runner.with_phi(ctx, "clip", 0.) is base
    first = runner.with_phi(ctx, "clip", 2.)
    assert runner.with_psi(ctx, first, "0") is first
    got = runner.with_psi(ctx, first, "both@0.5").to_numpy()
    assert got.shape == (20, 6 + 3 + 8) and np.array_equal(got[:, :9], first.to_numpy())
    np.testing.assert_allclose(np.linalg.norm(got[:, 6:9], axis=1), 2)
    np.testing.assert_allclose(np.linalg.norm(got[:, 9:], axis=1), .5)
    np.testing.assert_allclose(np.linalg.norm(got[:, 9:13], axis=1), .5 / np.sqrt(2))


def test_every_row_reads_its_own_columns():
    assert plan.parts("NE") == ({e: e for e in ENCODERS}, ["V_phi_linear", "V_phi_kernel", "V_phi_emotion8"])
    assert plan.parts("F")[0] == {e: f"{e}_phi" for e in ENCODERS} and plan.parts("F")[1] == plan.parts("NE")[1]
    assert plan.parts("R")[0] == {e: e for e in ENCODERS} and plan.parts("R")[1][0] == "V_psi_linear"
    assert plan.parts("FRT") == ({e: f"{e}_psi" for e in ENCODERS}, ["VL_psi_linear", "VL_psi_kernel", "VL_psi_emotion8"])
    assert plan.needed(["F", "T", "FT"]) == [("phi", "V"), ("phi", "VL"), *(("phi", e) for e in ENCODERS)]
    assert len(plan.needed(plan.ROWS)) == 10
    with pytest.raises(ValueError):
        plan.parts("N")


@pytest.fixture(scope="module")
def world():
    rng, languages = np.random.default_rng(5), ["Thai", "Hindi", "Korean"]
    names = [f"p{i:03d}" for i in range(180)]
    pairs = pd.DataFrame([(p, l) for p in names for l in languages], columns=KEYS)
    pairs = pairs.assign(n=6, k=rng.integers(0, 7, len(pairs)))
    x = rng.normal(size=(len(names), 8))
    visual = pd.DataFrame(x / np.linalg.norm(x, axis=1, keepdims=True), index=names)
    heads = [*ENCODERS, *(c for k, b in plan.needed(plan.ROWS) for c in plan.columns(b, k))]
    parts = pairs[KEYS].assign(**{h: rng.uniform(.2, .8, len(pairs)).round(6) for h in heads})
    held = pairs.painting.ge("p150")
    return tuple(t.reset_index(drop=True) for t in (pairs[~held], parts[~held], parts[held])) + (visual,)


def test_ne_is_the_exp051_row_and_zero_scales_reproduce_it(world):
    train, inner, outer, visual = world
    rule = plan51.correction_rule(ABC, CONFIG51, "NE")
    mine = plan.corrected(train, inner, outer, visual, rule, "NE")
    names = dict(zip(plan.columns("V", "phi"), plan51.E_COLUMNS))
    old = plan51.corrected(train, inner.rename(columns=names), outer.rename(columns=names), visual, ABC, CONFIG51, "NE")
    pd.testing.assert_frame_equal(mine, old)
    # Scale 0 everywhere: every new column equals the one it replaces.
    def zero(frame):
        same = {f"{e}_{k}": frame[e] for e in ENCODERS for k in ("phi", "psi")}
        same |= {c: frame[f"V_phi_{c.rsplit('_', 1)[1]}"] for k, b in (("psi", "V"), ("phi", "VL"), ("psi", "VL"))
                 for c in plan.columns(b, k)}
        return frame.assign(**same)
    for row in plan.ROWS:
        pd.testing.assert_frame_equal(plan.corrected(train, zero(inner), zero(outer), visual, rule, row), mine)
        assert not plan.corrected(train, inner, outer, visual, rule, row).equals(mine)
    with pytest.raises(ValueError):
        plan.corrected(train.assign(n=4), inner, outer, visual, rule, "F")


def test_the_choice_prefers_scale_zero_on_a_tie():
    options = plan.psi_options(CONFIG["psi"])
    assert plan.choose_option(dict.fromkeys(options, .3), options) == "0"
    assert plan.choose_option(dict.fromkeys(options, .3) | {"text@1": .31}, options) == "text@1"
    assert plan.split_option("both@0.5") == ("both", .5) and plan.split_option("0") == (None, 0)
    with pytest.raises(ValueError):
        plan.choose_option({"0": 1}, options)


# The rule.

def report(**rows):
    """row: (filtered delta, lower bound, wins, full delta, log loss delta)."""
    out = {s: {"systems": {"NE": {"pooled": {"cultural_contrast": .49}}}, "comparisons": {}} for s in ("full", "filtered")}
    for name, (gain, low, wins, full, loss) in rows.items():
        for scope, delta in (("filtered", gain), ("full", full)):
            out[scope]["systems"][name] = {"pooled": {"cultural_contrast": .49 + delta}}
            out[scope]["comparisons"][f"{name}_minus_NE"] = {
                "pooled_contrast_delta": delta, "fold_wins": wins, "log_loss_delta": loss, "fold_deltas": {},
                "bootstrap_95": [low, 1], "trimmed_contrast_delta": delta}
    return out


GOOD = (.002, .0001, 4, .001, 0.)


def choose(**rows):
    return plan.decide_rows(report(**rows), list(rows), CONFIG["decision"])["selected"]


@pytest.mark.parametrize("change", [(.00099, .0001, 5, .001, 0), (.002, 0, 5, .001, 0), (.002, .0001, 3, .001, 0),
                                    (.002, .0001, 5, -.0001, 0), (.002, .0001, 5, .001, .0031)])
def test_each_check_can_stop_a_row(change):
    assert choose(F=GOOD) == "F" and choose(F=change) == "NE" and choose(F=change, T=GOOD) == "T"


def test_ties_take_the_simpler_row_and_the_nested_mean_can_stop_it():
    assert choose(F=(.0020, .0001, 4, .001, 0), FRT=(.0024, .0001, 5, .001, 0)) == "F"
    assert choose(F=(.0018, .0001, 4, .001, 0), FRT=(.0024, .0001, 5, .001, 0)) == "FRT"
    assert choose(T=GOOD, R=GOOD) == "T"
    picked = {"selected": "F", "reason": "x"}
    assert plan.final_decision(picked, {"mean_filtered_delta": 0.})["decision"] == "NO_CHANGE"
    assert plan.final_decision(picked, {"mean_filtered_delta": .001})["selected"] == "F"
    assert plan.final_decision({"selected": "NE", "reason": "none"}, {"mean_filtered_delta": .001})["decision"] == "NO_CHANGE"
    scores = {"NE": {"full": {"cultural_contrast": .5}}, "F": {"full": {"cultural_contrast": .479}}}
    assert plan.development_stop(scores, "F", .02) and not plan.development_stop(scores, "NE", .02)


def test_an_inner_choice_never_leaves_the_outer_training_paintings(monkeypatch):
    pairs = pd.DataFrame([(f"p{i:02d}", l) for i in range(40) for l in ("Thai", "Hindi")], columns=KEYS).assign(k=3, n=6)
    train = pairs[pairs.painting.lt("p32")]
    monkeypatch.setattr(runner.r48, "population", lambda ctx, name, scrambled=False: (train, pairs, 1, None))
    monkeypatch.setattr(runner.plan46, "training_rows", lambda table, fit, every: table[table.painting.isin(set(fit.painting))])
    seen = []
    for split in range(4):
        rows, query = runner.inner_fold(None, 1, split, False)
        assert not set(rows.painting) & set(query.painting)
        assert set(rows.painting) | set(query.painting) == set(train.painting)
        seen += query.painting.unique().tolist()
    assert sorted(seen) == sorted(train.painting.unique())
