"""EXP-050 heads, choices, rows, looks, rule and GPU loop on small synthetic data."""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from st3 import exp046 as plan46  # noqa: E402
from st3 import exp048 as plan48  # noqa: E402
from st3 import exp049 as plan49  # noqa: E402
from st3 import exp050 as plan  # noqa: E402
from st3 import exp050_gpu as gpu  # noqa: E402
from st3.competition_ridge import make_panel  # noqa: E402
from st3.competition_stack import ENCODERS  # noqa: E402
from st3.data import KEYS  # noqa: E402
from test_exp046 import RULE, annotations  # noqa: E402
from test_exp049 import NEIGHBORHOOD, gold, noisy  # noqa: E402, F401

CONFIG = json.loads((ROOT / "configs/exp050.json").read_text(encoding="utf-8"))
OPTIONS = plan.options_of(CONFIG["T2"])
EPSILON = CONFIG["T2"]["pearson_epsilon"]


@pytest.fixture(scope="module")
def world():
    rows = plan46.vote_table(annotations())
    names = sorted(rows.painting.unique())
    x = pd.DataFrame(np.random.default_rng(1).normal(size=(len(names), 40)), index=names)
    return rows, x.div(np.linalg.norm(x, axis=1), axis=0)


@pytest.fixture(scope="module")
def voted(world):
    """Three times the votes on 18 of the 24 paintings, so that they have three languages with n >= 5."""
    more = pd.concat([annotations(seed=s) for s in range(3)])
    rows = plan46.vote_table(pd.concat([annotations(), more[more.painting.lt("p18")]], ignore_index=True))
    assert rows.n.lt(5).any()
    return rows, world[1]


def metric(world):
    rows, x = world
    return plan.MetricFit(rows, x.loc[sorted(rows.painting.unique())].to_numpy(), RULE, EPSILON)


# Config and rows.

def test_the_config_is_the_registered_one():
    assert tuple(CONFIG["rows"]) == plan.ROWS and tuple(CONFIG["T3"]["looks"]) == plan.LOOK_NAMES
    assert CONFIG["T1"]["views"] == gpu.view_names(CONFIG["T1"]["depths"])
    assert CONFIG["decision"]["tie_order"] == ["T2", "T3", "T1", "T23", "T12", "T13", "T123"]
    assert len(OPTIONS) == 8 and OPTIONS[0] == (False, 0)
    v2 = json.loads((ROOT / "configs/exp045.json").read_text(encoding="utf-8"))["arms"]["V2"]
    assert {k: v2[k] for k in CONFIG["encoder"]} == CONFIG["encoder"]
    epsilon = json.loads((ROOT / "configs/exp004.json").read_text(encoding="utf-8"))["pearson_epsilon"]
    assert CONFIG["T2"]["pearson_epsilon"] == epsilon


def test_the_seven_rows_are_the_seven_combinations():
    combos = {frozenset(c) for n in (1, 2, 3) for c in itertools.combinations("123", n)}
    assert {frozenset(plan.arms(r)) for r in plan.ROWS} == combos and len(plan.ROWS) == 7
    assert plan.arms(plan.REFERENCE) == set()
    with pytest.raises(ValueError):
        plan.arms("T4")


def components(pairs, seed):
    rng = np.random.default_rng(seed)
    blocks = (plan.ORIGINAL, plan.VIEW, plan.LOOKS)
    names = {c for b in blocks for m in (False, True) for c in plan.block_columns(b, m)}
    return pairs[KEYS].assign(**{n: rng.uniform(.1, .9, len(pairs)).round(6) for n in [*ENCODERS, *sorted(names)]})


@pytest.mark.parametrize("row", plan.ROWS)
def test_each_row_reads_exactly_its_own_heads(gold, row):  # noqa: F811
    frame, on = components(gold, 3), plan.arms(row)
    main, linear = plan.LOOKS if "3" in on else plan.ORIGINAL, "metric" if "2" in on else "linear"
    names = {plan.ORIGINAL: ["V2", "V2_kernel", "V2_emotion8"]}
    mean = lambda b: frame[[f"{b}_metric" if linear == "metric" else names.get(b, [f"{b}_linear"])[0],  # noqa: E731
                            *names.get(b, [0, f"{b}_kernel", f"{b}_emotion8"])[1:]]].mean(axis=1).round(6)
    expected = mean(main) if "1" not in on else (.5 * mean(main) + .5 * mean(plan.VIEW)).round(6)
    assert np.allclose(plan.v_part(frame, row), expected, atol=1.1e-6)
    used = {c for c in frame if c not in KEYS and not np.array_equal(
        plan.v_part(frame.assign(**{c: .5}), row), plan.v_part(frame, row))}
    assert used == {c for b in ([main, plan.VIEW] if "1" in on else [main]) for c in plan.block_columns(b, "2" in on)}


def test_the_reference_row_is_the_exp046_core(gold):  # noqa: F811
    train, query = gold.loc[gold.fold.ne(1)], gold.loc[gold.fold.eq(1)].reset_index(drop=True)
    inner, outer = components(train.reset_index(drop=True), 1), components(query, 2)
    names = sorted(gold.painting.unique())
    x = pd.DataFrame(np.random.default_rng(4).normal(size=(len(names), 6)), index=names)
    visual = x.div(np.linalg.norm(x, axis=1), axis=0)
    old = plan49.corrected(train, inner, outer, visual, NEIGHBORHOOD, (), 0, .5)
    new = plan.corrected(train, inner, outer, visual, NEIGHBORHOOD, plan.REFERENCE)
    assert np.array_equal(plan.k1_mix(outer, plan.REFERENCE), plan49.k1_mix(outer, (), 0, .5))
    assert np.array_equal(old.p_positive, new.p_positive)
    with pytest.raises(ValueError, match="five votes"):
        plan.corrected(train.assign(n=4), inner, outer, visual, NEIGHBORHOOD, "T1")


# T1.

def test_the_factor_multiplies_the_penalty(world):
    rows, x = world
    values = x.loc[sorted(rows.painting.unique())].to_numpy()
    assert plan.scaled_rule(RULE, 1) == RULE
    size = [np.linalg.norm(plan46.fit_sub5_head(rows, values, plan.scaled_rule(RULE, f))[0].shared)
            for f in CONFIG["T1"]["ridge_factors"]]
    assert size == sorted(size, reverse=True) and size[0] > 1.5 * size[-1]


def test_view_ties_go_to_the_factor_nearest_one_then_the_listed_view():
    views, factors = CONFIG["T1"]["views"], CONFIG["T1"]["ridge_factors"]
    flat = {(v, f): .4 for v in views for f in factors}
    assert plan.choose_view(flat, views, factors) == (views[0], 1)
    assert plan.choose_view(flat | {(views[3], .25): .41}, views, factors) == (views[3], .25)
    tied = flat | {(views[4], .5): .5, (views[2], 2): .5, (views[5], .25): .5}
    assert plan.choose_view(tied, views, factors) == (views[2], 2)
    with pytest.raises(ValueError):
        plan.choose_view({(views[0], 1): .4}, views, factors)


# T2.

def test_the_current_option_is_the_abc_linear_head(world):
    rows, x = world
    old, _ = plan46.fit_sub5_head(rows, x.loc[sorted(rows.painting.unique())].to_numpy(), RULE)
    new, receipt = metric(world).fit((False, 0))
    assert old.intercept == new.intercept and receipt["converged"]
    for name in ("language_intercepts", "shared", "deviations"):
        assert np.array_equal(getattr(old, name), getattr(new, name))


@pytest.mark.parametrize("option", [(False, .3), (True, 0), (True, 1)])
def test_metric_gradient(voted, option):
    loss_grad, _, first = metric(voted).problem(*option)
    point = np.random.default_rng(3).normal(scale=.3, size=first.shape)
    numeric = approx_fprime(point, lambda t: loss_grad(t)[0], 1e-6)
    assert np.abs(numeric - loss_grad(point)[1]).max() < 1e-6


def test_painting_weights_are_equal_and_keep_the_vote_total(voted):
    panel = make_panel(voted[0])
    k, n = plan.painting_weighted(panel)
    assert np.allclose(n.sum(1), n.sum(1)[0]) and n.sum() == pytest.approx(panel.n.sum())
    seen = panel.n > 0
    assert np.allclose(k[seen] / n[seen], panel.k[seen] / panel.n[seen]) and not n[~seen].any()


def test_the_pearson_term_uses_high_count_pairs_only_and_improves(voted):
    fits = metric(voted)
    assert np.array_equal(fits.pearson.mask, (fits.panel.n >= 5)[fits.pearson.eligible])
    assert fits.pearson.eligible.sum() >= 10
    base, _ = fits.fit((False, 0))
    for option in ((False, 1), (True, .1)):
        head, receipt = fits.fit(option)
        assert receipt["pearson_loss"] < receipt["pearson_loss_at_start"]
        assert receipt["objective"] <= receipt["start_objective"] and receipt["lambda"] == option[1]
        assert np.isfinite(head.shared).all() and not np.array_equal(head.shared, base.shared)


def test_option_ties_go_to_the_current_head():
    flat = dict.fromkeys(OPTIONS, .4)
    assert plan.choose_option(flat, OPTIONS) == (False, 0)
    assert plan.choose_option(flat | {(True, 1): .5, (False, .3): .5}, OPTIONS) == (False, .3)
    with pytest.raises(ValueError):
        plan.choose_option({(False, 0): .4}, OPTIONS)


# T3.

def test_the_looks_are_the_picture_its_mirror_and_five_crops():
    from PIL import Image

    pixels = np.arange(50 * 100 * 3, dtype=np.uint32).reshape(50, 100, 3).astype(np.uint8)
    image, share = Image.fromarray(pixels), CONFIG["T3"]["crop_share"]
    out = {n: np.asarray(plan.look_at(image, n, share)) for n in plan.LOOK_NAMES}
    assert np.array_equal(out["original"], pixels) and np.array_equal(out["flip"], pixels[:, ::-1])
    assert np.array_equal(out["top_left"], pixels[:40, :80]) and np.array_equal(out["top_right"], pixels[:40, 20:])
    assert np.array_equal(out["bottom_left"], pixels[10:, :80])
    assert np.array_equal(out["bottom_right"], pixels[10:, 20:])
    assert np.array_equal(out["centre"], pixels[5:45, 10:90])
    with pytest.raises(ValueError):
        plan.look_at(image, "zoom", share)


def test_the_looks_feature_is_the_unit_mean():
    rows = np.random.default_rng(0).normal(size=(7, 4, 6))
    mean = plan.mean_look(rows)
    assert mean.dtype == np.float32 and np.allclose(np.linalg.norm(mean, axis=1), 1)
    assert np.allclose(np.cross(mean[0, :3], rows.mean(0)[0, :3]), 0, atol=1e-6)
    assert np.allclose(plan.mean_look(np.repeat(mean[None], 7, 0)), mean)


# Inner choices and the rule.

def test_inner_choices_stay_in_the_outer_training_paintings(gold):  # noqa: F811
    for fold in range(1, 6):
        train, seen = gold.loc[gold.fold.ne(fold)], set()
        for fit, query in plan48.rank_splits(train, CONFIG["inner_seed"] + fold, CONFIG["inner_folds"]):
            assert not set(fit.painting) & set(query.painting)
            assert not (set(fit.painting) | set(query.painting)) & set(gold.painting[gold.fold.eq(fold)])
            seen |= set(query.painting)
        assert seen == set(train.painting)


def test_the_rule_keeps_abc_without_a_passing_row_and_resolves_ties(gold):  # noqa: F811
    from st3 import exp038 as science

    config = CONFIG | {"decision": CONFIG["decision"] | {"bootstrap_draws": 2000}}
    base = noisy(gold, .15, 2)

    def decided(scales):
        table = gold[[*KEYS, "fold"]].assign(ABC=base, **{r: noisy(gold, s, 9) for r, s in scales.items()})
        report, _, _ = science.p2_report(gold, table, ["ABC", *scales], {}, config | {"gate": config["decision"]})
        rows = plan48.decide_rows(report, list(scales), config["decision"])
        return plan48.final_decision(rows, plan48.nested_crossfit(gold, table, list(scales), config))

    assert decided(dict.fromkeys(plan.ROWS, .3)) | {"reason": 0} == {
        "selected": "ABC", "decision": "NO_CHANGE", "nested_positive": False, "reason": 0}
    better = decided(dict.fromkeys(plan.ROWS, .03))  # equal rows: the simplest one wins the tie
    assert better["decision"] == "CHANGED" and better["selected"] == "T2"


# The CPU runner.

def test_runner_plans_the_fits_of_every_row():
    import run_exp050 as cpu

    assert cpu.needed({"2"}) == [("metric", "original")]
    assert cpu.needed({"1", "3"}) == [("heads", "view"), ("heads", "looks")]
    assert cpu.needed(set("123")) == [("heads", "view"), ("heads", "looks"), ("metric", "original"),
                                      ("metric", "view"), ("metric", "looks")]
    labels = {cpu.option_label(o) for o in OPTIONS}
    assert len(labels) == 8 and "votes@0" in labels
    for row in plan.ROWS:  # the stored columns cover what a row reads
        on = plan.arms(row)
        columns = set(plan49.PARTS)
        for kind, block in cpu.needed(on):
            columns |= {f"{block}_metric"} if kind == "metric" else {f"{block}_{h}" for h in plan49.HEADS}
        blocks = [plan.LOOKS if "3" in on else plan.ORIGINAL, *([plan.VIEW] if "1" in on else [])]
        assert {c for b in blocks for c in plan.block_columns(b, "2" in on)} <= columns


# The GPU loop with a stand-in encoder.

@pytest.fixture()
def job(tmp_path):
    from PIL import Image

    rng, items = np.random.default_rng(0), []
    for i in range(10):
        path = tmp_path / f"{i}.png"
        Image.fromarray(rng.integers(0, 255, (20, 30, 3), dtype=np.uint8)).save(path)
        items.append((f"k{i}", str(path)))
    v2 = rng.normal(size=(10, 5)).astype(np.float32)
    v2 /= np.linalg.norm(v2, axis=1, keepdims=True)
    np.savez(tmp_path / "v2.npz", keys=np.array([k for k, _ in items]), values=v2)
    return {"folder": str(tmp_path / "out"), "items": items, "spec": {"batch": 2, "width": 5, "instruction": "x"},
            "chunk": 4, "depths": [50, 75, 100], "crop_share": .8, "gate_images": 4, "gate_tolerance": 1e-3,
            "first_estimate": 0, "deadline": time.time() + 600, "v2_features": str(tmp_path / "v2.npz"),
            "identity": {"experiment": "EXP-050", "overlay": "o"}}, v2


def test_gpu_loop_gates_resumes_and_assembles(job, monkeypatch):
    import exp050_fake as fake
    import run_exp050 as cpu
    from st3.exp036_io import write

    body, v2 = job
    with pytest.raises(ValueError, match="does not reproduce"):
        gpu.run(body, fake.encoder(body, wrong=.01))
    folder = Path(body["folder"])
    assert not list(folder.glob("*.npy"))
    stopped = gpu.run(body | {"deadline": 0}, fake.encoder(body))
    assert len(stopped["missing"]) == 21 and stopped["gate"]["bitwise"]
    first = gpu.run(body, fake.encoder(body))
    assert not first["missing"] and first["original_max_difference_from_v2"] == 0
    kept = (folder / "flip_00004.npy").stat().st_mtime_ns
    (folder / "flip_00000.json").unlink()
    assert not gpu.run(body, fake.encoder(body))["missing"]
    assert (folder / "flip_00004.npy").stat().st_mtime_ns == kept
    write(folder / "keys.json", [k for k, _ in body["items"]])
    write(folder / "run.json", {"overlay": "o", "result": first})
    monkeypatch.setattr(cpu, "config", lambda: CONFIG | {"images": 10, "chunk_images": 4})
    arrays, gap = cpu.assemble(folder, [k for k, _ in body["items"]], v2)
    assert gap == 0 and set(arrays) == {*CONFIG["T1"]["views"], "looks"} and arrays["75_image"].shape == (10, 5)
    assert np.array_equal(arrays["100_last"], v2) and np.allclose(np.linalg.norm(arrays["looks"], axis=1), 1)
    np.save(folder / "centre_00008.npy", np.zeros((2, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="damaged"):
        cpu.assemble(folder, [k for k, _ in body["items"]], v2)
    with pytest.raises(ValueError, match="damaged"):
        gpu.run(body | {"identity": {"experiment": "EXP-050", "overlay": "other"}}, fake.encoder(body))


def test_views_come_from_the_right_layers_and_tokens(monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from st3 import exp038_gpu

    class Layer(torch.nn.Module):
        def __init__(self, add):
            super().__init__()
            self.add = add

        def forward(self, x):
            return x + self.add

    class Body(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = torch.nn.Module()
            self.language_model.layers = torch.nn.ModuleList(Layer(torch.eye(4)[i]) for i in range(4))

        def forward(self, input_ids, attention_mask):
            x = input_ids[..., None].float() * torch.tensor([1., 2., 3., 4.])
            for layer in self.language_model.layers:
                x = layer(x)
            return SimpleNamespace(last_hidden_state=x * 2)

    class Stub:
        def __init__(self, spec, directory, device):
            self.model = SimpleNamespace(model=Body(), config=SimpleNamespace(image_token_id=7))

        def __call__(self, images, instructions):
            inputs = {"input_ids": torch.tensor([[1, 7, 7, 3], [7, 5, 0, 0]]),
                      "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])}
            hidden = self.model.model(**inputs).last_hidden_state
            return exp038_gpu.normalized(exp038_gpu.last_token(hidden, inputs["attention_mask"]))

    monkeypatch.setattr(exp038_gpu, "QwenEmbedder", Stub)
    values = gpu.reader({}, "", [50, 75, 100])(["a", "b"], ["x", "x"])
    unit = lambda v: np.asarray(v, dtype=float) / np.linalg.norm(v)  # noqa: E731
    scale = np.array([1., 2, 3, 4])
    assert values.shape == (2, 6, 4) and values.dtype == np.float32
    assert np.allclose(values[0, 0], unit(3 * scale + [1, 1, 0, 0]), atol=1e-6)  # 50_last
    assert np.allclose(values[1, 3], unit(7 * scale + [1, 1, 1, 0]), atol=1e-6)  # 75_image
    assert np.allclose(values[1, 4], unit(5 * scale + 1), atol=1e-6)  # 100_last at the last real token


# Kaggle.

def test_the_notebook_is_valid_pinned_and_needs_authorization():
    import kaggle_exp050 as kaggle

    handoff = {k: k for k in ("archive", "manifest", "source", "base_archive", "base_manifest")}
    made = kaggle.make_notebook(handoff)
    code = ["".join(c["source"]) for c in made["cells"] if c["cell_type"] == "code"]
    for text in code:
        compile(text, "notebook", "exec")
    assert code[0].startswith("AUTHORIZE_RUN = False") and '"base_manifest", "manifest"' in code[2]
    assert "AUTHORIZE_RUN = True" in kaggle.authorized(json.dumps(made))


def test_a_pushed_or_uploaded_run_is_never_repeated(tmp_path):
    import kaggle_exp050 as kaggle
    from st3.exp036_io import write

    (tmp_path / "handoff").mkdir()
    write(tmp_path / "handoff/exp050_handoff.json", {"archive": "a"})
    write(tmp_path / "kaggle_state.json", {"user": "u", "kernel": {"ref": "u/x"}, "dataset": {"ref": "u/y"}})
    run = kaggle.Run(tmp_path, cli=lambda *a, **k: pytest.fail("the CLI was called"))
    for step in (run.push, run.upload):
        with pytest.raises(SystemExit):
            step()
