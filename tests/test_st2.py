"""ST2-001: scorer, leakage, reveal simulation, kriging, clipping, coverage, determinism and the fallback path."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from st2 import core, study
from st2.official import scoring

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/st2_001.json").read_text(encoding="utf-8"))
SMALL = CONFIG | {"draws": 2, "kappa_grid": [10, 100], "ridge_grid": [30, 300], "tau_grid": [0, 1]}
NAMES = ["Hausa", "Igbo", "Korean", "Swahili", "Tamil", "Thai", "Turkish", "Uzbek", "Yoruba", "English"]


def toy(paintings=60, seed=0, prefix="p"):
    rng, rows, st3 = np.random.default_rng(seed), [], []
    for i in range(paintings):
        level = rng.normal(0, .2)
        for name in rng.permutation(NAMES)[:rng.integers(6, 10)]:
            p = np.clip(.65 + level + rng.normal(0, .1), .02, .98)
            n = int(rng.choice([5, 5, 5, 6, 7]))
            rows.append((f"{prefix}{i}", name, int(rng.binomial(n, p)), n))
            st3.append((f"{prefix}{i}", name, float(np.clip(.65 + .5 * level, .02, .98))))
    cells = pd.DataFrame(rows, columns=["painting", "language", "k", "n"])
    folds = {f"{prefix}{i}": i % 5 + 1 for i in range(paintings)}
    return study.Data(cells, folds, pd.DataFrame(st3, columns=["painting", "language", "p"]))


@pytest.fixture(scope="module")
def data():
    return toy()


@pytest.fixture(scope="module")
def revealed(data):
    return study.simulate(data, np.zeros(study.SIZE), 2, 1)


@pytest.fixture(scope="module")
def model(data):
    return study.final_model(data, data, np.zeros(study.SIZE), SMALL, "S5", "toy")


def official_input(data, revealed):
    frame = study.triples_of(data, revealed, data.x)
    p = frame.painting.map({p: i for i, p in enumerate(data.paintings)}).to_numpy()
    return frame[core.KEYS].assign(source_p_positive=data.x[p, frame.source_language.map(core.INDEX).to_numpy()])


def grid(data):
    p, l = np.nonzero(data.seen)
    return pd.DataFrame({"painting": np.array(data.paintings, dtype=object)[p],
                         "language": np.array(core.LANGUAGES)[l], "p_primary": data.st3[p, l]})


# ---------------------------------------------------------------- scorer

def test_scorer_is_the_pinned_organizer_file():
    # Git may check the file out with CRLF on Windows.
    data = (ROOT / "src/st2/official/scoring.py").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == CONFIG["organizer"]["scorer_sha256"]


def test_fast_scorer_equals_official_scorer(data, revealed):
    rng, gold = np.random.default_rng(3), study.reference_of(data)
    for shape in ((study.SIZE,), (study.SIZE, study.SIZE)):  # one value per target, and one per source and target
        q = np.round(rng.random((len(data.paintings), *shape)), 6)
        k, n = (data.k, data.n) if len(shape) == 1 else (data.k[:, None, :], data.n[:, None, :])
        fast = study.macro(study.losses(q, k, n), revealed[0], data.seen & ~revealed[0])
        slow = study.official(study.triples_of(data, revealed[0], q), gold)
        assert slow["log_loss"] == pytest.approx(fast, abs=1e-6)


def test_loss_by_hand():
    assert study.losses(np.array(.75), 3, 4) == pytest.approx(-(3 * math.log2(.75) + math.log2(.25)) / 4)
    assert study.losses(np.array(1.), 4, 5) == pytest.approx(scoring.log_loss(1., 4, 5))  # clipped to 0.99


def test_bootstrap_weights_equal_repeated_paintings(data, revealed):
    q = np.random.default_rng(4).random(data.seen.shape)
    loss, hidden = study.losses(q, data.k, data.n), data.seen & ~revealed[0]
    weight = np.ones(len(data.paintings))
    weight[3], weight[5] = 3, 0
    rows = np.repeat(np.arange(len(weight)), weight.astype(int))
    assert study.macro(loss, revealed[0], hidden, weight) == pytest.approx(
        study.macro(loss[rows], revealed[0][rows], hidden[rows]))


# ---------------------------------------------------------------- kriging

def test_kriging_two_languages_by_hand():
    sigma = np.array([[.04, .03], [.03, .05]])
    q = core.krige(sigma, np.array([[.6, .5]]), np.array([[1., 9.]]), np.array([[5, 0]]), np.array([[True, False]]))
    gain = .4 / (.04 + .6 * .4 / 5)
    assert q[0] == pytest.approx([.6 + .04 * gain, .5 + .03 * gain])


def test_kriging_matches_joint_gaussian_and_ignores_unrevealed_values():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(6, 6)) * .1
    sigma, mean = a @ a.T + .01 * np.eye(6), rng.uniform(.3, .8, (1, 6))
    observed, n, shown = rng.random((1, 6)), np.full((1, 6), 5), np.array([[1, 0, 1, 1, 0, 0]], dtype=bool)
    r = np.flatnonzero(shown[0])
    noise = np.diag((mean * (1 - mean) / 5)[0, r])
    want = mean[0] + sigma[:, r] @ np.linalg.inv(sigma[np.ix_(r, r)] + noise) @ (observed - mean)[0, r]
    got = core.krige(sigma, mean, observed, n, shown)
    assert got[0] == pytest.approx(want)
    other = np.where(shown, observed, np.nan)
    assert np.array_equal(core.krige(sigma, mean, other, n, shown), got)
    nothing = core.krige(sigma, mean, observed, n, np.zeros((1, 6), dtype=bool))
    assert np.allclose(nothing, mean)


def test_covariance_recovers_a_known_matrix_despite_binomial_noise():
    rng, size = np.random.default_rng(1), 4
    truth = .02 * (.6 * np.ones((size, size)) + .4 * np.eye(size))
    theta = np.clip(.5 + rng.multivariate_normal(np.zeros(size), truth, 60000), 0, 1)
    n = np.full(theta.shape, 5)
    share = rng.binomial(n, theta) / n
    found = core.covariance(share - .5, np.full(theta.shape, .5), n, 1)
    assert np.abs(found - truth).max() < .0015


def test_covariance_shrinks_unseen_languages_and_stays_positive():
    data = toy()
    sigma = study.fit_sigma(data, np.ones(len(data.paintings), bool), "S4", 30)
    assert np.linalg.eigvalsh(sigma).min() > 0 and np.allclose(sigma, sigma.T)
    unseen = core.INDEX["Kazakh"]
    assert sigma[unseen, unseen] > 0 and np.isfinite(sigma).all()


def test_calibration_recovers_offset_and_temperature():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 40000)
    k = rng.binomial(5, 1 / (1 + np.exp(-(.3 + .7 * x))))
    assert core.calibrate(x, k, np.full(len(x), 5), np.ones(len(x)), 1) == pytest.approx((.3, .7), abs=.03)
    assert core.calibrate(x[:50], k[:50], np.full(50, 5), np.ones(50), 1e9) == pytest.approx((0, 1), abs=1e-3)


def test_infer_counts():
    share = np.round([4 / 5, 1, 0, 4 / 6, 5 / 7, 3 / 8, 5 / 9, .5], 6)
    assert core.infer_counts(share).tolist() == [5, 5, 5, 6, 7, 8, 9, 6]


# ---------------------------------------------------------------- reveal simulation

def test_simulation_reveals_floor_half_and_does_not_depend_on_order(data, revealed):
    count = data.seen.sum(1)
    assert (revealed.sum(2) == count // 2).all() and not (revealed & ~data.seen).any()
    other = toy()
    keep = np.arange(len(other.paintings))[::-1]
    for name in ("seen", "k", "n", "x", "shown_n", "fold", "st3"):
        setattr(other, name, getattr(other, name)[keep])
    other.paintings = [other.paintings[i] for i in keep]
    assert np.array_equal(study.simulate(other, np.zeros(study.SIZE), 2, 1)[:, ::-1], revealed)


def test_subset_draws_follow_their_weights():
    weights, rng = np.array([1., 2., 4.]), np.random.default_rng(0)
    draws = np.array([study.draw_subset(weights, 2, rng) for _ in range(20000)])
    pairs = {(0, 1): 2 / 14, (0, 2): 4 / 14, (1, 2): 8 / 14}
    for pair, p in pairs.items():
        assert (draws[:, pair].all(1)).mean() == pytest.approx(p, abs=.012)


def test_fitted_propensities_reproduce_the_reveal_rates():
    rng, truth = np.random.default_rng(5), np.zeros(study.SIZE)
    truth[:10] = np.linspace(-1, 1, 10)
    patterns = [(np.arange(10), study.draw_subset(np.exp(truth[:10]), 5, rng)) for _ in range(1500)]
    fitted = study.fit_propensity(patterns)
    observed = np.mean([p[1] for p in patterns], axis=0)
    simulated = np.mean([study.draw_subset(np.exp(fitted[:10]), 5, rng) for _ in range(8000)], axis=0)
    assert np.abs(observed - simulated).max() < .03


def test_pinned_propensities_match_the_official_input():
    """Against the official Development reveal counts per language (input file only, no target value)."""
    saved = json.loads((ROOT / "configs/st2_reveal_propensity.json").read_text(encoding="utf-8"))
    assert saved["test_sha256"] == CONFIG["organizer"]["test_sha256"] and saved["languages"] == core.LANGUAGES
    path = ROOT.parents[1] / "st2_001/official/phase_inputs/dev/st2_test.csv"
    if not path.is_file():
        pytest.skip("official input not on this machine")
    patterns = study.official_patterns(core.read_test(path))
    assert all(r.sum() == len(l) // 2 for l, r in patterns)
    observed, rng = np.zeros(study.SIZE), np.random.default_rng(0)
    for l, r in patterns:
        observed[l[r]] += 1
    weights, runs = np.exp(np.array(saved["log_weights"])), np.zeros((400, study.SIZE))
    for run in runs:
        for l, r in patterns:
            run[l[study.draw_subset(weights[l], int(r.sum()), rng)]] += 1
    used = runs.std(0) > 0
    distance = lambda counts: (((counts - runs.mean(0)) ** 2)[..., used] / runs.var(0)[used]).sum(-1)
    assert (distance(runs) >= distance(observed)).mean() > .05


# ---------------------------------------------------------------- leakage

def test_no_target_annotation_reaches_its_own_prediction(data, revealed):
    """Changing every hidden annotation of the held-out fold changes no prediction of that fold, for any system."""
    held = data.fold == 1
    before, _ = study.fit_predict(data, ~held, revealed, data, revealed, SMALL)
    for d in range(2):
        other = toy()
        hidden = other.seen & ~revealed[d] & held[:, None]
        other.k = np.where(hidden, other.n - other.k, other.k)
        other.x = np.where(other.seen, np.round(other.k / np.maximum(other.n, 1), 6), 0.)
        other.shown_n = np.where(other.seen, core.infer_counts(other.x), 0)
        after, _ = study.fit_predict(other, ~held, revealed, other, revealed, SMALL)
        for name in before:
            if name == "S0":  # one value per source: compare the revealed sources only
                assert np.array_equal(before[name][d][held][revealed[d][held]], after[name][d][held][revealed[d][held]])
            else:
                mask = hidden[held]
                assert np.array_equal(before[name][d][held][mask], after[name][d][held][mask]), name


def test_cross_predictions_exclude_their_own_fold(data, revealed):
    train, held = np.ones(len(data.paintings), bool), data.fold == 2
    before = study.cross_predict(data, train, revealed, "S3", 30)
    direct = study.predict_kriging(data, ~held, revealed, "S3", 30, held)
    assert np.array_equal(before[:, held], direct[:, held])


# ---------------------------------------------------------------- January path

def test_january_writes_valid_deterministic_zips_for_any_row_order(data, revealed, model, tmp_path):
    test = official_input(data, revealed[0])
    grid(data).to_csv(tmp_path / "grid.csv", index=False)
    values = []
    for name, frame in (("a", test), ("b", test), ("c", test.sample(frac=1, random_state=1))):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
        receipt = core.january(tmp_path / f"{name}.csv", model, tmp_path / name, tmp_path / "grid.csv", log=lambda *_: 0)
        assert receipt["submit"] == "st2_primary_submission.zip"
        values.append((receipt, pd.read_csv(tmp_path / name / receipt["submit"]).set_index(core.KEYS).p_positive))
    assert values[0][0]["submissions"] == values[1][0]["submissions"]
    assert values[2][1].reindex(values[0][1].index).equals(values[0][1])
    assert values[0][1].between(.01, .99).all()


def test_january_equals_the_study_path(data, revealed, model):
    test, st3 = official_input(data, revealed[0]), grid(data).rename(columns={"p_primary": "p"})
    everything = np.ones(len(data.paintings), bool)
    q = study.predict_kriging(data, everything, revealed, "S4", model["S4"]["kappa"], everything)
    want = study.triples_of(data, revealed[0], q[0])
    got = core.predict(test, model, st3, "S4")
    both = want.merge(got, on=core.KEYS, validate="one_to_one")
    assert len(both) == len(test) and np.abs(both.p_positive_x - both.p_positive_y).max() <= 1.1e-6


def test_fallback_without_the_grid(data, revealed, model, tmp_path):
    test = official_input(data, revealed[0])
    test.to_csv(tmp_path / "test.csv", index=False)
    receipt = core.january(tmp_path / "test.csv", model, tmp_path / "out", None, log=lambda *_: 0)
    assert receipt["submit"] == "st2_fallback_submission.zip" and list(receipt["submissions"]) == [receipt["submit"]]
    core.check_predictions(pd.read_csv(tmp_path / "out" / receipt["submit"]), test)
    with pytest.raises(core.InputError, match="leave the path empty"):
        core.january(tmp_path / "test.csv", model, tmp_path / "out", tmp_path / "nowhere.csv", log=lambda *_: 0)


@pytest.mark.parametrize("role", ["source_language", "target_language"])
def test_incomplete_grid_stops(data, revealed, model, role):
    test, st3 = official_input(data, revealed[0]), grid(data).rename(columns={"p_primary": "p"})
    cell = test.iloc[0]
    st3 = st3[~((st3.painting == cell.painting) & (st3.language == cell[role]))]
    with pytest.raises(core.InputError, match="misses 1 of"):
        core.predict(test, model, st3)


def test_bad_inputs_stop(data, revealed, tmp_path):
    test, path = official_input(data, revealed[0]), tmp_path / "t.csv"
    leak = test.iloc[[0]].assign(target_language=test.iloc[0].source_language)
    cases = {"missing columns": test.drop(columns="source_p_positive"),
             "duplicate triples": pd.concat([test, test.iloc[:1]]),
             "not in": test.assign(source_p_positive=1.2), "unknown languages": pd.concat([test.iloc[1:], test.iloc[:1].assign(target_language="Klingon")]),
             "also a revealed source": pd.concat([test, leak])}
    for message, frame in cases.items():
        frame.to_csv(path, index=False)
        with pytest.raises(core.InputError, match=message):
            core.read_test(path)
    st3 = grid(data)
    for frame in (st3.assign(p_primary=np.nan), pd.concat([st3, st3.iloc[:1]]), st3.drop(columns="p_primary")):
        frame.to_csv(path, index=False)
        with pytest.raises(core.InputError):
            core.read_st3(path)


def test_submission_check_rejects_bad_frames(data, revealed, model):
    test = official_input(data, revealed[0])
    good = core.predict(test, model)
    core.check_predictions(good, test)
    for bad in (good.iloc[1:], pd.concat([good, good.iloc[:1]]), good.assign(p_positive=np.nan),
                good.assign(p_positive=.995), good.assign(painting="x"), good[core.COLUMNS[::-1]]):
        with pytest.raises(core.InputError):
            core.check_predictions(bad, test)


def test_predictions_are_clipped(data, revealed, model):
    st3 = grid(data).rename(columns={"p_primary": "p"}).assign(p=1.)
    got = core.predict(official_input(data, revealed[0]).assign(source_p_positive=1.), model, st3, "S4")
    assert (got.p_positive == .99).all()


# ---------------------------------------------------------------- decision rule and boundaries

def test_decision_rule():
    import importlib.util
    spec = importlib.util.spec_from_file_location("st2_run", ROOT / "scripts/st2_run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)

    def result(s5=-.003, folds=4, nested=-.001, s3=.72):
        losses = {"S0": .8, "S0m": .73, "S1": .8, "S2": .75, "S3": s3, "S4": .70}
        return {"systems": {s: {"log_loss": v} for s, v in losses.items()},
                "vs_S4": {"S5": {"delta": s5, "folds_better": folds}, "S5_nested": {"delta": nested}}}
    assert run.decide(result())["selected"] == "S5"
    for bad in ({"s5": -.0019}, {"folds": 3}, {"nested": .0001}):
        assert run.decide(result(**bad))["selected"] == "S4"
    assert run.decide(result(s3=.69))["selected"] == "S3"


def test_st2_does_not_import_st3():
    for path in (*(ROOT / "src/st2").glob("*.py"), *(ROOT / "scripts").glob("st2_*.py")):
        text = path.read_text(encoding="utf-8")
        assert "import st3" not in text and "from st3" not in text, path


# ---------------------------------------------------------------- January notebook

def test_notebook_embeds_the_current_code_and_model():
    import importlib.util
    spec = importlib.util.spec_from_file_location("st2_build", ROOT / "scripts/st2_build_notebook.py")
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    assert json.loads(build.build()) == json.loads(build.NOTEBOOK.read_text(encoding="utf-8"))


def test_notebook_cells_run_with_the_pinned_model(data, revealed, tmp_path):
    test = official_input(data, revealed[0])
    test.to_csv(tmp_path / "test.csv", index=False)
    grid(data).to_csv(tmp_path / "grid.csv", index=False)
    cells = json.loads((ROOT / "notebooks/ST2_January.ipynb").read_text(encoding="utf-8"))["cells"]
    source = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    source[0] = (f"TEST_CSV = {str(tmp_path / 'test.csv')!r}\nST3_CSV = {str(tmp_path / 'grid.csv')!r}\n"
                 f"OUTPUT = {str(tmp_path / 'out')!r}")
    exec("\n\n".join(source), {})
    pinned = json.loads((ROOT / "configs/st2_january_model.json").read_text(encoding="utf-8"))
    st3 = core.read_st3(tmp_path / "grid.csv")
    got = pd.read_csv(tmp_path / "out/st2_primary_submission.zip")
    assert np.array_equal(got.p_positive, core.predict(test, pinned, st3).p_positive)
