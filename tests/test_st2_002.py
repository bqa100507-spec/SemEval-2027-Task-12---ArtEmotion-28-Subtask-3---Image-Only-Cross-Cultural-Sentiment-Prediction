"""ST2-002: the current options reproduce S4, no leakage, valid weights, the rule and the January path."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from st2 import blend, core, fit, study
from test_st2 import NAMES, SMALL, official_input

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/st2_002.json").read_text(encoding="utf-8"))
TINY = json.loads(json.dumps(CONFIG))
TINY["arms"]["C"]["options"] = [1, 2]
TINY["arms"]["B"]["options"] = [0, .5]
TINY["arms"]["D"] |= {"ridge_grid": [30, 1000], "strengths": ["only", 10, 0]}
SMALL_BASE = SMALL | {"kappa_grid": [10, 100]}


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def toy(paintings=60, seed=0):
    rng, rows, means = np.random.default_rng(seed), [], []
    for i in range(paintings):
        level = rng.normal(0, .2)
        for j, name in enumerate(rng.permutation(NAMES)):
            p = np.clip(.65 + level + rng.normal(0, .1), .02, .98)
            n = int(rng.choice([5, 5, 6, 7])) if j < 8 else int(rng.integers(1, 5))
            rows.append((f"p{i}", name, int(rng.binomial(n, p)), n))
            means.append((f"p{i}", name, float(np.clip(.65 + .5 * level + rng.normal(0, .02), .02, .98)),
                          float(np.clip(.65 + .4 * level, .02, .98))))
    cells = pd.DataFrame(rows, columns=["painting", "language", "k", "n"])
    table = pd.DataFrame(means, columns=["painting", "language", "NE", "ABC"])
    return fit.Cells(cells, {f"p{i}": i % 5 + 1 for i in range(paintings)},
                     {m: table[["painting", "language"]].assign(p=table[m]) for m in ("NE", "ABC")})


@pytest.fixture(scope="module")
def data():
    return toy()


@pytest.fixture(scope="module")
def revealed(data):
    return study.simulate(data, np.zeros(study.SIZE), 2, 1)


@pytest.fixture(scope="module")
def models(data, revealed):
    return fit.fit_rows(data, data.fold != 1, revealed, blend.MAIN, TINY, SMALL_BASE, TINY["rows"])


# ---------------------------------------------------------------- the current options are S4

def test_current_options_equal_the_st2_001_code_to_the_last_bit(data, revealed):
    train, held = data.fold != 1, data.fold == 1
    for kappa in (3, 300):
        old = study.fit_sigma(data, train, "S4", kappa)
        new = fit.covariance(fit.parts_of(data, train, "NE", blend.CURRENT), kappa)
        assert np.array_equal(old, new)
        q = study.predict_kriging(data, train, revealed, "S4", kappa, held)
        assert np.array_equal(q[:, held], fit.predict_kriging(data, train, revealed, "NE", blend.CURRENT, kappa, held)[:, held])


def test_every_grid_starts_with_the_current_option():
    for row in CONFIG["rows"]:
        options = fit.grid(CONFIG, row)
        assert options[0] == blend.CURRENT
        assert len(options) == (2 if "A" in row else 1) * (3 if "B" in row else 1) * (25 if "C" in row else 1)
    assert len(CONFIG["rows"]) == 15 == len(set(CONFIG["rows"]))


def test_an_arm_restricted_to_current_reproduces_the_reference(data, revealed):
    frozen = json.loads(json.dumps(TINY))
    frozen["arms"]["A"]["options"], frozen["arms"]["B"]["options"], frozen["arms"]["C"]["options"] = ["current"], [0], [1]
    frozen["arms"]["D"]["strengths"] = ["only"]
    train, held = data.fold != 1, data.fold == 1
    out = fit.fit_rows(data, train, revealed, None, frozen, SMALL_BASE, ["ABC", "ABCD"])
    want = core.clip(fit.predict(out["S4N"], data, revealed, held)[:, held])
    assert np.array_equal(core.clip(fit.predict(out["ABC"], data, revealed, held)[:, held]), want)
    assert np.abs(core.clip(fit.predict(out["ABCD"], data, revealed, held)[:, held]) - want).max() < 1e-12


# ---------------------------------------------------------------- arms

def test_weighted_covariance_recovers_a_known_matrix_with_few_votes():
    rng, size = np.random.default_rng(1), 4
    truth = .02 * (.6 * np.ones((size, size)) + .4 * np.eye(size))
    theta = np.clip(.5 + rng.multivariate_normal(np.zeros(size), truth, 80000), 0, 1)
    n = rng.integers(1, 8, theta.shape)
    k = rng.binomial(n, theta)
    for weighted in (False, True):
        found = fit.covariance(fit.moments(k, n, np.full(theta.shape, .5), n >= 5, 0, weighted), 1)
        assert np.abs(found - truth).max() < .002


def test_a_single_vote_never_enters_a_variance():
    n, k, mean = np.full((40, 3), 5), np.random.default_rng(0).binomial(5, .6, (40, 3)), np.full((40, 3), .6)
    n[:, 2], k[:, 2] = 1, 1
    top, bottom, count, both, _ = fit.moments(k, n, mean, n >= 5, 0, True)
    assert top[2] == bottom[2] == count[2] == 0 and 0 < both[0, 2] < both[0, 1]


def test_covariances_stay_positive_semidefinite(data):
    everything = np.ones(len(data.paintings), bool)
    for option in fit.grid(CONFIG, "AB"):
        for name in ("NE", "ABC", "S3"):
            for kappa in (3, 1000):
                sigma = fit.covariance(fit.parts_of(data, everything, name, option), kappa)
                assert np.linalg.eigvalsh(sigma).min() > 0 and np.allclose(sigma, sigma.T)


def test_kriging_with_scale_and_reliability_by_hand():
    sigma = np.full((study.SIZE, study.SIZE), .3) + .2 * np.eye(study.SIZE)
    hausa, english, igbo = (core.INDEX[x] for x in ("Hausa", "English", "Igbo"))
    mean, shown = np.full((1, study.SIZE), .5), np.zeros((1, study.SIZE), bool)
    mean[0, igbo] = .2
    observed, n = np.zeros((1, study.SIZE)), np.full((1, study.SIZE), 5)
    for source, factor in ((hausa, 2), (english, .5)):
        shown[:], observed[:] = False, 9.
        shown[0, source], observed[0, source] = True, .9
        q, v = blend.krige(sigma, mean, observed, n, shown, {"gamma": .5, "c_main": .5, "c_other": 2}, True)
        s, noise = .5, .25 / 5 * factor / .25
        gain = .3 / (.5 + noise)
        assert q[0, igbo] == pytest.approx(.2 + .4 * gain * (.4 / s))
        assert v[0, igbo] == pytest.approx(.16 * (.5 - .3 * gain))


def test_multi_source_export_equals_scikit_learn(data, revealed):
    train = data.fold != 1
    old, new = study.fit_multi_source(data, train), fit.fit_multi(data, train)
    want = study.predict_multi(old, data, revealed, data.fold == 1)
    for d in range(2):
        got = blend.multi_source(new, data.x, revealed[d])
        mask = ~np.isnan(want[d])
        assert np.abs(got[mask] - want[d][mask]).max() < 1e-12


def test_ensemble_weights_are_valid_and_shrink_to_kriging():
    rng = np.random.default_rng(0)
    truth = rng.normal(0, 1, 4000)
    z = np.c_[truth + rng.normal(0, 1, 4000), truth, rng.normal(0, 1, (4000, 3))]
    k, n = rng.binomial(5, 1 / (1 + np.exp(-truth))), np.full(4000, 5)
    weights = {s: fit.fit_weights(z, k, n, np.ones(4000), s) for s in ("only", 1e7, 1000, 0)}
    for w in weights.values():
        assert (w >= 0).all() and w.sum() == pytest.approx(1, abs=1e-12)
    assert weights["only"].tolist() == [1, 0, 0, 0, 0] and weights[1e7][0] > .99
    assert weights[0][1] > .6 and weights[1000][0] >= weights[0][0]


def test_models_carry_the_research_label_and_valid_weights(models):
    assert set(models) == {"S4", "S4N", *CONFIG["rows"]}
    for name, model in models.items():
        assert model["label"] == "NOT_FOR_SUBMISSION" and (model["D"] is None) == ("D" not in name)
        if model["D"]:
            w = np.array(model["D"]["weights"])
            assert len(w) == 5 and (w >= 0).all() and w.sum() == pytest.approx(1)


# ---------------------------------------------------------------- scoring

def test_cell_weights_give_the_official_macro(data, revealed):
    rng, rows = np.random.default_rng(0), data.fold != 2
    q = rng.random(revealed.shape)
    for drop in (None, blend.MAIN):
        w = fit.cell_weights(data, revealed, rows, drop)
        assert (w * study.losses(q, data.k, data.n)).sum() == pytest.approx(study.score(data, revealed, q, rows, drop), abs=1e-12)


def test_bootstrap_equals_the_metric_on_repeated_paintings(data, revealed):
    q = {s: np.random.default_rng(i).random(revealed.shape) for i, s in enumerate("ab")}
    rows = data.fold != 3
    got = fit.bootstrap(data, revealed, q, rows, blend.MAIN, 7, 5, chunk=3)
    rng, keep = np.random.default_rng(5), np.flatnonzero(rows)
    hidden = data.seen & ~revealed & ~blend.MAIN
    for line in got:
        weight = np.bincount(rng.integers(len(keep), size=len(keep)), minlength=len(keep)).astype(float)
        for j, s in enumerate(q):
            want = np.mean([study.macro(study.losses(q[s][d], data.k, data.n)[keep], revealed[d][keep], hidden[d][keep], weight)
                            for d in range(2)])
            assert line[j] == pytest.approx(want, abs=1e-12)


# ---------------------------------------------------------------- leakage

def test_hidden_cells_and_the_held_out_fold_change_nothing(revealed, models):
    """Scramble every hidden vote of fold 1 and, separately, every vote of fold 1 for the fitting: difference 0.0."""
    held, other = toy().fold == 1, toy()
    before = {s: fit.predict(m, other, revealed, held) for s, m in models.items()}
    for d in range(2):
        changed = toy()
        hidden = changed.seen & ~revealed[d] & held[:, None]
        changed.k = np.where(hidden, changed.n - changed.k, changed.k)
        changed.x = np.where(changed.seen, np.round(changed.k / np.maximum(changed.n, 1), 6), 0.)
        changed.shown_n = np.where(changed.seen, core.infer_counts(changed.x), 0)
        for s, m in models.items():
            assert np.array_equal(fit.predict(m, changed, revealed, held)[d][held], before[s][d][held]), s
    changed = toy()
    for k, n in (("k", "n"), ("k1", "n1")):
        setattr(changed, k, np.where(held[:, None], getattr(changed, n) - getattr(changed, k), getattr(changed, k)))
    changed.x = np.where(changed.seen, np.round(changed.k / np.maximum(changed.n, 1), 6), 0.)
    again = fit.fit_rows(changed, ~held, revealed, blend.MAIN, TINY, SMALL_BASE, ["ABCD"])
    assert again["ABCD"] == models["ABCD"] and again["S4N"] == models["S4N"]


def test_filled_c6_uses_no_vote_and_keeps_stored_values():
    run = script("st2_002_run")
    table = pd.DataFrame({"painting": list("aaabbb"), "language": ["Hausa", "Igbo", "Thai"] * 2, "K1_NE": .5, "K1_ABC": .4,
                          "C6": [.7, .7, np.nan, .5, .5, np.nan], "NE": [.54, .54, np.nan, .5, .5, np.nan],
                          "ABC": [.46, .46, np.nan, .42, .42, np.nan]})
    out, report = run.compose(table)
    assert out.NE.tolist() == pytest.approx([.54, .54, .54, .5, .5, .5]) and report["NE"]["filled_pairs"] == 2
    assert not {"k", "n"} & set(table)


# ---------------------------------------------------------------- the rule

def report(**changes):
    rows = {}
    for s, loss in (("A", .6300), ("AB", .6298), ("ABD", .6296), ("D", .6301)):
        gain = .6320 - loss
        rows[s] = {"log_loss": loss, "gain": gain, "gain_95": [.0001, .003], "fold_wins": 5,
                   "sensitivity_gain": {"official": .001, "uniform": 0.}} | changes.get(s, {})
    return {"rows": rows}


def test_rule_takes_the_simplest_row_within_the_tie():
    assert fit.decide(report(), CONFIG, 4)["selected"] == "AB"  # A is 0.0004 from the best row
    assert fit.decide(report(A={"log_loss": .62985}), CONFIG, 4)["selected"] == "A"
    assert fit.decide(report(D={"log_loss": .62975}, A={"log_loss": .62985}), CONFIG, 4)["selected"] == "A"


@pytest.mark.parametrize("bad", [{"gain": .0004}, {"gain_95": [0., .01]}, {"fold_wins": 3},
                                 {"sensitivity_gain": {"official": -1e-9, "uniform": 1}}])
def test_every_check_can_reject(bad):
    chosen = fit.decide(report(**{s: bad for s in ("A", "AB", "ABD", "D")}), CONFIG, 4)
    assert chosen["selected"] == "S4N" and chosen["passing"] == []


# ---------------------------------------------------------------- January prediction

def grid_file(data, path, ne=True, abc=True, old=False):
    p, l = np.nonzero(data.n1 > 0)
    frame = pd.DataFrame({"painting": np.array(data.paintings, dtype=object)[p], "language": np.array(core.LANGUAGES)[l],
                          "p_primary": .5, "p_fallback": .5, "p_NE": data.mean["NE"][p, l], "p_ABC": data.mean["ABC"][p, l]})
    if old:
        frame = frame.assign(p_primary=frame.p_ABC).drop(columns=["p_NE", "p_ABC"])
    else:
        frame = frame.drop(columns=[c for c, keep in (("p_NE", ne), ("p_ABC", abc)) if not keep])
    frame.to_csv(path, index=False)
    return frame


@pytest.fixture(scope="module")
def old_model(data):
    return study.final_model(data, data, np.zeros(study.SIZE), SMALL, "S4", "old")


def test_january_uses_the_named_columns(data, revealed, models, old_model, tmp_path):
    test = official_input(data, revealed[0])
    test.to_csv(tmp_path / "test.csv", index=False)
    grid_file(data, tmp_path / "grid.csv")
    clean = models["ABCD"] | {"label": "EVALUATION_DAY"}
    receipt = blend.january(tmp_path / "test.csv", clean, old_model, tmp_path / "o", tmp_path / "grid.csv", log=lambda *_: 0)
    assert receipt["submit"] == "st2_primary_submission.zip" and not receipt["warnings"] and len(receipt["submissions"]) == 3
    want = study.triples_of(data, revealed[0], fit.predict(models["ABCD"], data, revealed, np.ones(60, bool))[0])
    got = pd.read_csv(tmp_path / "o/st2_primary_submission.zip").merge(want, on=core.KEYS, validate="one_to_one")
    assert len(got) == len(test) and np.abs(got.p_positive_x - got.p_positive_y).max() <= 1.1e-6


@pytest.mark.parametrize("case", [{"ne": False}, {"old": True}])
def test_january_names_abc_when_ne_is_absent(data, revealed, models, old_model, tmp_path, case):
    official_input(data, revealed[0]).to_csv(tmp_path / "test.csv", index=False)
    grid_file(data, tmp_path / "grid.csv", **case)
    receipt = blend.january(tmp_path / "test.csv", models["AB"], old_model, tmp_path / "o", tmp_path / "grid.csv", log=lambda *_: 0)
    assert receipt["submit"] == "st2_fallback_ABC_submission.zip" and receipt["warnings"]
    st3 = pd.DataFrame(grid_file(data, tmp_path / "again.csv"))[["painting", "language", "p_ABC"]].rename(columns={"p_ABC": "p"})
    got = pd.read_csv(tmp_path / "o" / receipt["submit"])
    assert np.array_equal(got.p_positive, core.predict(core.read_test(tmp_path / "test.csv"), old_model, st3, "S4").p_positive)


def test_january_refuses_a_research_model_outside_a_rehearsal(data, revealed, models, old_model, tmp_path):
    official_input(data, revealed[0]).to_csv(tmp_path / "test.csv", index=False)
    grid_file(data, tmp_path / "grid.csv")
    run = lambda **k: blend.january(tmp_path / "test.csv", models["AB"], old_model, tmp_path / "o", tmp_path / "grid.csv", log=lambda *_: 0, **k)
    receipt = run()
    assert receipt["submit"] == "st2_fallback_ABC_submission.zip" and "NOT_FOR_SUBMISSION" in receipt["warnings"][0]
    assert not (tmp_path / "o/st2_primary_submission.zip").exists()
    receipt = run(rehearsal=True)
    assert receipt["submit"].startswith("NOTHING") and all(n.startswith("rehearsal_") for n in receipt["submissions"])
    assert not (tmp_path / "o/st2_fallback_ABC_submission.zip").exists()


# ---------------------------------------------------------------- clean refit

def exported(folder, rehearsal=False, label="EVALUATION_DAY", left=0):
    from hashlib import sha256
    folder.mkdir()
    digest = lambda name: sha256((folder / name).read_bytes()).hexdigest()
    (folder / "external_model_after_filter.npz").write_bytes(b"model")
    (folder / "evaluation_filter.json").write_text(json.dumps({
        "rehearsal": rehearsal, "checked_again": {"left": left}, "competition_paintings_left": 0, "evaluation_paintings": 3,
        "removed_external": {"kept": 9}}))
    (folder / "exp051_receipt.json").write_text(json.dumps({
        "rehearsal": rehearsal, "input_sha256": "x", "external_model": {
            "label": label, "fitted_after_evaluation_filter": label == "EVALUATION_DAY",
            "model_sha256": digest("external_model_after_filter.npz"), "filter_sha256": digest("evaluation_filter.json")}}))
    return folder


def test_clean_refit_guard(tmp_path):
    refit = script("refit_st2_evaluation")
    good = exported(tmp_path / "good")
    assert refit.guard(good, False)["label"] == "EVALUATION_DAY"
    trial = exported(tmp_path / "trial", rehearsal=True)
    assert refit.guard(trial, True)["label"] == "NOT_FOR_SUBMISSION"
    bad = {"rehearsal": trial, "label NOT_FOR_SUBMISSION": exported(tmp_path / "research", label="NOT_FOR_SUBMISSION"),
           "left an evaluation": exported(tmp_path / "left", left=1)}
    for name, missing in (("filter", "evaluation_filter.json"), ("model", "external_model_after_filter.npz")):
        bad[f"{missing} is missing"] = exported(tmp_path / name)
        (tmp_path / name / missing).unlink()
    changed = exported(tmp_path / "changed")
    (changed / "evaluation_filter.json").write_text((changed / "evaluation_filter.json").read_text() + " ")
    bad["is not the one of this run"] = changed
    for message, folder in bad.items():
        with pytest.raises(SystemExit, match=message):
            refit.guard(folder, False)
    with pytest.raises(SystemExit, match="research external model"):
        refit.guard(good, False, [refit.digest(good / refit.MODEL)])


def test_refit_with_the_chosen_options_equals_the_study_fit(data, revealed):
    full = np.ones(len(data.paintings), bool)
    old = fit.fit_rows(data, full, revealed, blend.MAIN, TINY, SMALL_BASE, ["ABCD"])["ABCD"]
    new = fit.refit(data, revealed, blend.MAIN, TINY, SMALL_BASE, {
        "selected": "ABCD", "options": old["options"], "ridge": old["D"]["ridge"], "strength": old["D"]["strength"]})
    assert new["kappa"] == old["kappa"] and np.allclose(new["sigma"], old["sigma"], atol=1e-9)
    assert np.allclose(new["D"]["weights"], old["D"]["weights"], atol=1e-6)


# ---------------------------------------------------------------- the notebook

def test_notebook_is_built_from_the_current_sources():
    notebook = (ROOT / "notebooks/ST2_January_002.ipynb").read_text(encoding="utf-8")
    assert notebook == script("st2_002_build_notebook").build()
    cells = json.loads(notebook)["cells"]
    assert all(not c.get("outputs") for c in cells)
    for cell in cells:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "cell", "exec")


def test_only_a_clean_refit_may_drop_the_research_label():
    trial = json.loads((ROOT / "configs/st2_002_model_NOT_FOR_SUBMISSION.json").read_text(encoding="utf-8"))
    choice = json.loads((ROOT / "configs/st2_002_choice.json").read_text(encoding="utf-8"))
    assert trial["label"] == "NOT_FOR_SUBMISSION" and blend.refusal(trial, False) and not blend.refusal(trial, True)
    assert trial["options"] == choice["options"] and trial["D"]["strength"] == choice["strength"]
    clean = ROOT / "configs/st2_002_january_model.json"
    if clean.is_file():
        model = json.loads(clean.read_text(encoding="utf-8"))
        assert model["label"] == "EVALUATION_DAY" and model["options"] == choice["options"] and model["provenance"]
