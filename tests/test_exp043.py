"""CPU/synthetic tests for EXP-043 (GPU children are the entrypoint dry run's fakes; no downloads)."""

import argparse
import base64
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

import exp039_fixture as fx39  # noqa: E402
import exp043_fixture as fx  # noqa: E402
import run_exp043 as worker  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3 import exp043 as plan  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402

LEGACY_E7A48D8F = ROOT.parents[1] / "exp042/closure/exp042_best_submission.zip"  # runs/exp042/closure when present


@pytest.fixture(autouse=True)
def class_keys(monkeypatch):
    from st3 import key_audit

    monkeypatch.setattr(key_audit, "qwen_class_keys", fx39.fake_class_keys)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from st3 import key_audit

    with mock.patch.object(key_audit, "qwen_class_keys", fx39.fake_class_keys):
        return fx.build(tmp_path_factory.mktemp("exp043"))


@pytest.fixture(scope="module")
def full(built, tmp_path_factory):
    """One complete SESSION=ALL run with the real decision rules."""
    from st3 import key_audit

    tmp = tmp_path_factory.mktemp("full")
    ctx = fx.context(built, tmp)
    backend = fx.Backend(ctx)
    with mock.patch.object(key_audit, "qwen_class_keys", fx39.fake_class_keys):
        decision = worker.run_pipeline(ctx, backend)
    return ctx, backend, decision


def run(built, tmp_path, hours=10., settings=None, job_fail=None, **extra):
    ctx = fx.context(built, tmp_path, hours=hours, **extra)
    return ctx, fx.Backend(ctx, settings=settings, job_fail=job_fail)


# Section 7: deterministic ZIPs.

def predictions(tmp, values, name="a"):
    keys = pd.DataFrame({"painting": ["p1", "p1", "p2"], "language": ["Hausa", "Arabic", "Hausa"]})
    folder = tmp / name
    folder.mkdir()
    csv = folder / submission.FILENAME
    keys.assign(p_positive=values).to_csv(csv, index=False, lineterminator="\n", float_format="%.6f")
    return keys, csv


def test_the_same_predictions_give_the_same_zip_bytes(tmp_path):
    keys, csv = predictions(tmp_path, [.1, .2, .3])
    first = tmp_path / "first.zip"
    submission.pack(csv, first, keys)
    time.sleep(2.1)  # ZIP times have two-second resolution; a time-stamped writer would now differ.
    csv.touch()
    second = tmp_path / "second.zip"
    submission.pack(csv, second, keys)
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as z:
        (info,) = z.infolist()
        assert (info.filename, info.date_time, info.compress_type) == (submission.FILENAME, (1980, 1, 1, 0, 0, 0),
                                                                       zipfile.ZIP_DEFLATED)
        assert (info.create_system, info.external_attr >> 16) == (3, 0o100644)
    _, other = predictions(tmp_path, [.1, .2, .300001], "b")
    third = tmp_path / "third.zip"
    submission.pack(other, third, keys)
    assert third.read_bytes() != first.read_bytes()


def test_members_are_written_sorted(tmp_path):
    submission.write_zip(tmp_path / "x.zip", {"b.txt": b"2", "a.txt": b"1"})
    with zipfile.ZipFile(tmp_path / "x.zip") as z:
        assert z.namelist() == ["a.txt", "b.txt"]


@pytest.mark.skipif(not LEGACY_E7A48D8F.is_file(), reason="the EXP-042 closure ZIP is not on this machine")
def test_the_legacy_b2_k1_container_rebuilds_byte_for_byte():
    config = read(ROOT / "configs/exp043.json")
    legacy = config["reuse"]["exp042"]["legacy_member"]
    content = LEGACY_E7A48D8F.read_bytes()
    assert sha(LEGACY_E7A48D8F) == config["reuse"]["exp042"]["best_sha256"]
    with zipfile.ZipFile(LEGACY_E7A48D8F) as z:
        member = z.read(submission.FILENAME)
    import io

    buffer = io.BytesIO()
    submission.write_zip(buffer, {submission.FILENAME: member}, date_time=tuple(legacy["date_time"]),
                         mode=int(legacy["mode"], 8))
    assert buffer.getvalue() == content


# Folds and leakage.

def test_fold_pairs_and_the_leakage_assertion(built, tmp_path):
    ctx, _ = run(built, tmp_path)
    pop = worker.r38.population(ctx)
    gold = pop["gold"]
    for fold in sorted(gold.fold.unique()):
        train, held = plan.fold_split(gold, fold)
        index, rows, keys = plan.fold_pairs(pop["train"], gold, fold)
        assert set(rows.painting) == set(train) and not set(rows.painting) & set(held)
        assert set(keys.painting) == set(held) and len(rows) == gold.fold.ne(fold).sum()
        receipt = plan.assert_fold_clean(fold, gold, rows, rows, rows.painting, rows.painting)
        assert receipt["held_out_in_training_list"] == receipt["held_out_in_caption_targets"] == 0
        assert receipt["held_out_in_sampler"] == receipt["held_out_in_statistics"] == 0
    rows = plan.fold_pairs(pop["train"], gold, 1)[1]
    sneaky = pd.concat([rows, pop["train"].loc[pop["train"].painting.eq(plan.fold_split(gold, 1)[1][0])]])
    for kwargs in ({"train_pairs": sneaky, "target_rows": sneaky}, {"sampler_paintings": list(sneaky.painting)},
                   {"statistics_paintings": list(sneaky.painting)}):
        args = {"train_pairs": rows, "target_rows": rows, "sampler_paintings": list(rows.painting),
                "statistics_paintings": list(rows.painting)} | kwargs
        with pytest.raises(ValueError, match="leakage"):
            plan.assert_fold_clean(1, gold, **args)
    with pytest.raises(ValueError, match="not aligned"):
        plan.assert_fold_clean(1, gold, rows, rows.iloc[1:], rows.painting)


def test_fold_caption_targets_ignore_held_out_rows():
    rng = np.random.default_rng(0)
    pairs = pd.DataFrame({"painting": ["a", "a", "b", "b", "c", "c"], "language": ["x", "y"] * 3})
    raw = rng.normal(size=(6, 5)).astype(np.float32)
    counts = np.full(6, 3)
    index = np.flatnonzero(pairs.painting.ne("c").to_numpy())
    values, mask, _ = plan.fold_targets(raw, counts, pairs, index, 1e-6)
    moved = raw.copy()
    moved[4:] += 100.  # Held-out painting c: its captions must not move any fold target or statistic.
    again, mask2, _ = plan.fold_targets(moved, counts, pairs, index, 1e-6)
    assert np.array_equal(values, again) and np.array_equal(mask, mask2) and len(values) == len(index)


def test_fixed_epochs_and_recipe_in_the_committed_config():
    config = read(ROOT / "configs/exp043.json")
    oof = config["oof"]
    assert oof["cscva_seeds"] == [203036, 203836, 203936] and oof["cscva_freeze_epoch"] == 5
    assert oof["c6_stops"] == {"A": 4, "B": 6, "C": 6} and not oof["epoch_selection"]
    assert read(ROOT / "configs/exp036.json")["epochs"] == 6
    assert [read(ROOT / "configs/exp037.json")["stages"][s]["epochs"] for s in "ABC"] == [4, 6, 8]
    assert (oof["microbatch"], oof["effective_batch"]) == (4, 8)


# Composition rows and the decision rule.

def rows():
    return plan.row_weights(read(ROOT / "configs/exp043.json"))


def test_composition_arithmetic_and_nested_w0():
    config = read(ROOT / "configs/exp043.json")
    keys = pd.DataFrame({"painting": ["p", "q"], "language": ["Hausa", "Hausa"]})
    frames = {"K": keys.assign(p_positive=[.5, .1234567]), "CSCVA3": keys.assign(p_positive=[.3333333, .9]),
              "C6": keys.assign(p_positive=[.7777777, .2])}
    with mock.patch.object(science, "canonical", lambda frame, dev: frame.reset_index(drop=True)):
        w0 = plan.compose("W0", rows()["W0"], frames, keys, config)
        b1 = round(.75 * .5 + .25 * .3333333, 6)
        assert w0.p_positive[0] == round(.8 * b1 + .2 * .7777777, 6)
        w4 = plan.compose("W4", rows()["W4"], frames, keys, config)
        assert w4.p_positive[1] == round(.8 * .1234567 + .1 * .9 + .1 * .2, 6)
        w1 = plan.compose("W1", rows()["W1"], frames, keys, config)
        assert list(w1.p_positive) == [.5, round(.1234567, 6)]
        bad = config | {"rows": config["rows"] | {"W0": config["rows"]["W0"] | {"K": .5, "CSCVA3": .3}}}
        with pytest.raises(ValueError, match="nested B2"):
            plan.compose("W0", plan.row_weights(bad)["W0"], frames, keys, bad)
    assert rows()["W0"] == {"K": .6, "CSCVA3": .2, "C6": .2}
    with pytest.raises(ValueError, match="sum to 1"):
        plan.row_weights({"rows": {"W0": {"K": .5, "CSCVA3": .2, "C6": .2, "nested": True}}})


def check(passed=True):
    return {"passed": passed, "checks": {"filtered_gain_positive": passed}}


def test_tie_and_fewer_components_rules():
    w = rows()
    names = list(w)
    base = {n: .470 for n in names}
    ok = {n: check() for n in names}
    # The reference wins outright.
    assert plan.choose_row(base | {"W0": .471}, ok, w, "W0", .0005)[0] == "W0"
    # Within 0.0005 of W0: keep W0.
    assert plan.choose_row(base | {"W0": .471, "W6": .4714}, ok, w, "W0", .0005)[0] == "W0"
    # A clear winner passes every check.
    assert plan.choose_row(base | {"W0": .470, "W6": .473}, ok, w, "W0", .0005) == ("W6", "W6 passes every check")
    # Tied leaders: the one with fewer components (W2 has two, W6 three).
    assert plan.choose_row(base | {"W0": .470, "W6": .473, "W2": .4726}, ok, w, "W0", .0005)[0] == "W2"
    # Same component count: closer to W0 (W5 is 0.2 away, W6 0.2, W4 0.4): W5 before W4.
    assert plan.choose_row(base | {"W0": .470, "W4": .473, "W5": .4729}, ok, w, "W0", .0005)[0] == "W5"
    # The pick fails a check: W0 stays.
    picked, reason = plan.choose_row(base | {"W0": .470, "W6": .473}, ok | {"W6": check(False)}, w, "W0", .0005)
    assert picked == "W0" and "fails" in reason
    # W0 dropped (a failed component): ties fall back to closeness to the restricted reference.
    custom = {"R": {"K": .8, "CSCVA3": .2, "C6": 0.}, "A": {"K": .9, "CSCVA3": .1, "C6": 0.},
              "B": {"K": .6, "CSCVA3": .4, "C6": 0.}}
    assert plan.choose_row({"R": .470, "A": .474, "B": .4741}, {"A": check(), "B": check()}, custom, "R",
                           .0005)[0] == "A"
    # The tie group picks W1 (one component) but it is within tolerance of W0: keep W0.
    assert plan.choose_row(base | {"W0": .4728, "W6": .473, "W1": .4726}, ok, w, "W0", .0005)[0] == "W0"


def report(rows_, reference, deltas):
    def comparison(v):
        return {"pooled_contrast_delta": v.get("filtered", 0.), "log_loss_delta": v.get("ll", 0.),
                "fold_wins": v.get("wins", 5), "fold_deltas": {}, "bootstrap_95": [0, 0], "trimmed_contrast_delta": 0}

    out = {}
    for scope in ("full", "filtered"):
        out[scope] = {"comparisons": {f"{n}_minus_{reference}": comparison(
            deltas.get(n, {}) | ({"filtered": deltas.get(n, {}).get("full", deltas.get(n, {}).get("filtered", 0.))}
                                 if scope == "full" else {})) for n in rows_ if n != reference},
                      "systems": {n: {"pooled": {"cultural_contrast": .47 + deltas.get(n, {}).get("filtered", 0.)}}
                                  for n in rows_}}
    return out


def test_decision_checks_each_guard():
    w, rule = rows(), read(ROOT / "configs/exp043.json")["decision"]
    assert plan.decide(report(w, "W0", {"W3": {"filtered": .002}}), w, "W0", rule)["selected"] == "W3"
    for bad in ({"wins": 2}, {"full": -.0001}, {"ll": .0011}):
        decision = plan.decide(report(w, "W0", {"W3": {"filtered": .002} | bad}), w, "W0", rule)
        assert decision["selected"] == "W0" and not decision["replaces_reference"]


def test_rows_drop_with_a_failed_component():
    w = rows()
    keep, reference, restricted = plan.available_rows(w, {"C6"})
    assert set(keep) == {"W1", "W3"} and reference == "W3" and restricted == {"K": .8, "CSCVA3": .2, "C6": 0.}
    keep, reference, _ = plan.available_rows(w, {"CSCVA3"})
    assert set(keep) == {"W1", "W2"} and reference == "W2"
    keep, reference, _ = plan.available_rows(w, {"CSCVA3", "C6"})
    assert set(keep) == {"W1"} and reference == "W1"
    assert plan.available_rows(w, set()) == (w, "W0", None)


# K1r.

def test_k1r_grid_median_and_strength_patch():
    assert plan.v2_rule({"reference_c": .3, "x": 1}, 2.) == {"reference_c": .15, "x": 1}
    with pytest.raises(ValueError):
        plan.v2_rule({"reference_c": .3}, 0.)
    assert plan.choose_factor({.25: .4, .5: .41, 1.: .41, 2.: .41}) == 1.
    assert plan.choose_factor({.25: .4, .5: .41, 2.: .41, 4.: .39}) == 2.  # tie at equal distance: stronger
    grid = [.25, .5, 1., 2., 4.]
    assert plan.median_factor([4., .25, .25, 4., 2.], grid) == 2.
    with pytest.raises(ValueError, match="off the pre-registered grid"):
        plan.median_factor([.25, .5, 1., 2.], grid)
    original = science.fit_all
    calls = []

    def fake_arm(arm, gold, features, delta, rule):
        calls.append(rule["reference_c"])
        return "head", {"iterations": 1}

    with mock.patch.object(science, "fit_all", lambda g, f, d, arms, t: ({a: "base" for a in arms}, {})), \
            mock.patch.object(science, "fit_arm", fake_arm):
        patched_original = science.fit_all
        with plan.v2_strength(4.):
            heads, receipts = science.fit_all(None, None, None, ["E1", "V2"], {"ridge": {"reference_c": .3}})
        assert science.fit_all is patched_original
    assert heads == {"E1": "base", "V2": "head"} and calls == [.3 / 4] and receipts["V2"]["strength_factor"] == 4.
    assert science.fit_all is original


def test_k1r_gate_and_fold_assembly():
    rule = read(ROOT / "configs/exp043.json")["decision"]
    good = report(["K1", "K1r"], "K1", {"K1r": {"filtered": .001, "wins": 3}})
    assert plan.k1r_gate(good, rule)["passed"]
    assert not plan.k1r_gate(report(["K1", "K1r"], "K1", {"K1r": {"filtered": .001, "wins": 2}}), rule)["passed"]
    assert not plan.k1r_gate(report(["K1", "K1r"], "K1", {"K1r": {"filtered": 0.}}), rule)["passed"]
    frames = {f: pd.DataFrame({"painting": ["a", "b"], "language": ["x", "x"], "fold": [1, 2], "K1": [f, f]})
              for f in (.5, 2.)}
    out = plan.assemble_by_fold(frames, {1: .5, 2: 2.})
    assert list(out.K1) == [.5, 2.]


# Nested cross-fit and the C6 gate on the fixture population.

def synthetic_table(gold, seed=0):
    rng = np.random.default_rng(seed)
    table = gold[[*KEYS, "fold"]].sort_values(KEYS, ignore_index=True)
    truth = gold.set_index(KEYS).loc[pd.MultiIndex.from_frame(table[KEYS])]
    rate = (truth.k / truth.n).to_numpy()
    for i, name in enumerate(rows()):
        table[name] = np.round(np.clip(.5 * rate + .25 + rng.normal(scale=.05 + .02 * i, size=len(table)), .01, .99), 6)
    return table


def test_nested_crossfit_and_c6_gate(built, tmp_path):
    ctx, _ = run(built, tmp_path)
    gold = worker.gold(ctx)
    config = ctx.config
    table = synthetic_table(gold)
    nested = plan.nested_crossfit(gold, table, rows(), "W0", config)
    assert [f["held_out_fold"] for f in nested["folds"]] == sorted(gold.fold.unique())
    assert nested["mean_filtered_delta"] == pytest.approx(np.mean([f["held_out_filtered_delta"] for f in nested["folds"]]))
    gate_table = table[[*KEYS, "fold", "W6"]].assign(no_c6=table["W0"].to_numpy())
    verdict = plan.c6_gate(gold, gate_table, "W6", rows(), config)
    assert verdict["decision"] in {"GO", "NO_GO"} and "filtered_cost_of_removing_c6" in verdict
    go = verdict["filtered_cost_of_removing_c6"] >= .001 and verdict["fold_wins"] >= 3
    assert (verdict["decision"] == "GO") == go
    assert plan.c6_gate(gold, gate_table, "W3", rows(), config)["decision"] == "NO_GO"  # C6 weight 0 < 0.10
    assert plan.c6_gate(gold, gate_table, "W6", rows(), config, failed={"C6"})["decision"] == "NO_GO"
    flipped = gate_table.assign(W6=gate_table.no_c6, no_c6=gate_table.W6)
    assert plan.c6_gate(gold, flipped, "W6", rows(), config)["filtered_cost_of_removing_c6"] == pytest.approx(
        -verdict["filtered_cost_of_removing_c6"])
    assert plan.without_c6(rows()["W6"]) == {"K": .75, "CSCVA3": .25, "C6": 0.}


# Session planning.

def test_session_plans_never_start_an_unfinishable_job():
    jobs = plan.jobs([1, 2, 3, 4, 5], [1, 2, 3])
    assert [j.name for j in jobs[:5]] == [f"C6_fold{f}" for f in range(1, 6)] and len(jobs) == 20
    estimates = {"C6": 7200., "CSCVA": 1200.}
    run_, skip, end = plan.plan_queue(jobs, estimates, 2, 0., 4 * 3600., 1.15)
    assert all(end_ <= 4 * 3600. for end_ in [end]) and skip and run_
    fixed = {"setup": 600, "validate": 1500, "benchmark": 2400, "captions": 900, "cpu": 3600, "export": 600}
    plans = plan.session_plans(jobs, estimates, 2, fixed, 10.5 * 3600 - 1200, 1.15)
    assert not plans["ALL"]["fits_session"] and plans["A"]["fits_session"] and plans["B"]["fits_session"]
    assert set(plans["A"]["jobs"]) | set(plans["A"]["left_for_B"]) == {j.name for j in jobs}
    assert plans["recommended"] == "A+B"
    small = plan.session_plans(jobs, {"C6": 600., "CSCVA": 120.}, 2, fixed, 10.5 * 3600 - 1200, 1.15)
    assert small["recommended"] == "ALL"
    assert not plan.can_start(100., 0., 114., 1.15) and plan.can_start(100., 0., 115., 1.15)


# Pipeline.

def test_full_run_outputs(built, full):
    ctx, backend, decision = full
    status = read(ctx.root / "status.json")
    assert status["state"] == "COMPLETE" and status["completed_stages"] == list(worker.STAGES)
    assert "Progress export failed" not in (ctx.root / "events.log").read_text(encoding="utf-8")
    p2 = read(ctx.root / "p2/p2.json")
    assert set(p2["rows"]) == set(rows()) and p2["selection_uses_development"] is False
    assert set(p2["k1r"]["choices"]) == {"1", "2", "3", "4", "5"} and p2["k1r"]["deployment_factor"] in [.25, .5, 1., 2., 4.]
    assert {"CSCVA3", "C6", "K"} == set(p2["standalone"]["full"]) and p2["nested_crossfit"]["folds"]
    assert (ctx.output / "c6_scaling_gate.json").is_file()
    scores = read(ctx.root / "development/scores.json")
    expected = set(rows()) | ({"K1r"} if p2["core"] == "K1r" else set())
    assert set(scores["archives"]) == expected
    for name in expected:
        assert (ctx.output / f"exp043_{name}_submission.zip").is_file()
    assert {"B2_K1_exp042", "incumbent_B2_C2"} <= set(scores["scores"])
    best = ctx.output / "exp043_best_submission.zip"
    selection = read(ctx.root / "selection.json")
    assert sha(best) == selection["best_sha256"] and selection["eligibility"] == "UNCONFIRMED_QWEN_ST3"
    if selection["decision"] == "CHANGED":
        assert sha(best) == scores["archives"][selection["selected_row"]]["sha256"]
    validate = read(ctx.root / "validate/validate.json")
    assert {v["status"] for v in validate.values() if isinstance(v, dict) and "status" in v} == {"PASS"}
    assert validate["k1_replay"]["result"]["exact"] and validate["worker_pins"]["result"]["files"] == 20
    replay = validate["b2_k1_replay"]["result"]
    assert replay["legacy_rebuild_sha256"] == sha(built["best42"])
    jobs = [j for j in backend.jobs if j[0] in ("cscva_fold", "c6_fold")]
    assert len(jobs) == 20 and {j[2] for j in jobs} == {0, 1}
    for job in plan.jobs(range(1, 6), [203036, 203836, 203936]):
        leak = read(ctx.root / "oof" / job.name / "train.json")["leakage"]
        assert leak["fold"] == job.fold and leak["held_out_in_caption_targets"] == 0


def test_gpu_threads_share_request_files_and_progress_safely(built, tmp_path):
    """Two GPU queues write the shared request files and the progress ZIP; the Windows dry run once lost both."""
    import threading

    ctx, _ = run(built, tmp_path)
    gate, errors, bodies = threading.Barrier(8), [], []

    def call(index):
        try:
            gate.wait()
            bodies.append(worker.common(ctx))
            if index % 2:
                with worker.SHARED_FILES:
                    worker.r38.progress(ctx)
        except Exception as error:  # noqa: BLE001 - collected and asserted below
            errors.append(error)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors and len(bodies) == 8 and len({json.dumps(b, sort_keys=True) for b in bodies}) == 1
    assert read(Path(bodies[0]["images"])) == worker.r38.population(ctx)["base_manifest"]["images"]
    frame = pd.read_csv(bodies[0]["gold"], dtype=worker.KEY_TYPES)
    assert len(frame) == len(worker.gold(ctx))
    assert not list((ctx.root / "tmp_requests").glob("*.tmp"))
    events = ctx.root / "events.log"
    assert not events.is_file() or "Progress export failed" not in events.read_text(encoding="utf-8")
    with zipfile.ZipFile(ctx.output / f"{ctx.name}_progress.zip") as archive:
        assert archive.testzip() is None


def test_deploy_selected_only_reproduces_the_best_zip(built, full, tmp_path):
    import deploy_exp043

    ctx, _, _ = full
    deploy_exp043.prepare(argparse.Namespace(results=ctx.output / "exp043_results.zip", output=tmp_path / "bundle",
                                             identity=ctx.overlay_sha))
    selection = read(tmp_path / "bundle/selection.json")
    dev = worker.r38.population(ctx)["dev"]
    scores = read(ctx.root / "development/scores.json")
    cscva3, c6 = worker.r39.components(ctx)
    from st3.exp038_io import write_submission

    parts = {n: write_submission(science.canonical(f, dev), dev, tmp_path / "components", n)
             for n, f in (("cscva", cscva3), ("c6", c6), ("k1", worker.development_k1(ctx)))}
    k = ctx.root / scores["archives"]["K1r"]["zip"] if selection["core"] == "K1r" else parts["k1"]
    args = argparse.Namespace(selection=tmp_path / "bundle/selection.json", config=None, k=k, cscva=[parts["cscva"]],
                              c6=parts["c6"], keys=None, output=tmp_path / "out", selected_only=True)
    with mock.patch.object(deploy_exp043, "read", lambda path: ctx.config if path is None else read(path)):
        receipt = deploy_exp043.compose(args)
    assert receipt["byte_identical_to_archived_best"]
    assert (tmp_path / "out/exp043_best_submission.zip").read_bytes() == (ctx.output / "exp043_best_submission.zip").read_bytes()
    if selection["core"] == "K1r":
        assert (tmp_path / "bundle/k_bundle/bundle/heads.npz").is_file()
        assert read(tmp_path / "bundle/k_bundle/selection.json")["selected_candidate"] == "K1"


def test_no_change_returns_the_b2_k1_bytes(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    real_gate = plan.k1r_gate
    with mock.patch.object(plan, "choose_row", lambda *a, **k: ("W0", "forced: keep W0")), \
            mock.patch.object(plan, "k1r_gate", lambda report, rule: real_gate(report, rule) | {"passed": False}):
        decision = worker.run_pipeline(ctx, backend)
    assert decision["decision"] == "NO_CHANGE" and decision["core"] == "K1"
    best = ctx.output / "exp043_best_submission.zip"
    assert best.read_bytes() == built["best42"].read_bytes()
    scores = read(ctx.root / "development/scores.json")
    assert scores["w0_k1_equals_b2_k1_member"] is True and "K1r" not in scores["archives"]
    # The deployment composer rebuilds the NO_CHANGE container from the same components byte for byte.
    import deploy_exp043

    dev = worker.r38.population(ctx)["dev"]
    cscva3, c6 = worker.r39.components(ctx)
    from st3.exp038_io import write_submission

    parts = {n: write_submission(science.canonical(f, dev), dev, tmp_path / "components", n)
             for n, f in (("k", worker.development_k1(ctx)), ("cscva", cscva3), ("c6", c6))}
    args = argparse.Namespace(selection=ctx.root / "selection.json", config=None, k=parts["k"],
                              cscva=[parts["cscva"]], c6=parts["c6"], keys=None, output=tmp_path / "out",
                              selected_only=True)
    with mock.patch.object(deploy_exp043, "read", lambda path: ctx.config if path is None else read(path)):
        assert deploy_exp043.compose(args)["byte_identical_to_archived_best"]


def test_a_failed_component_drops_its_rows_and_keeps_w0(built, tmp_path):
    ctx, backend = run(built, tmp_path, job_fail={"C6_fold2": RuntimeError("CUDA out of memory")})
    decision = worker.run_pipeline(ctx, backend)
    p2 = read(ctx.root / "p2/p2.json")
    assert "C6" in p2["components_failed"] and p2["reference"] == "W3"
    assert set(p2["dropped_rows"]) == {"W0", "W2", "W4", "W5", "W6"}
    assert p2["decision"]["selected"] == "W0" and "p2_only" in p2["decision"]
    assert p2["c6_gate"]["decision"] == "NO_GO"
    assert read(ctx.root / "status.json")["pieces"]["C6"]["state"] == "FAILED_OPTIONAL"
    assert not [j for j in backend.jobs if j[1] in ("C6_fold3", "C6_fold4", "C6_fold5")]
    assert decision["selected_row"] == "W0"


def test_the_plausibility_guard(built, tmp_path):
    config = json.loads(json.dumps(built["config"]))
    config["plausibility"]["minimum_full_contrast"] = .40
    ctx, backend = run(built, tmp_path, settings={"quality": {"CSCVA": .5}}, config=config)
    worker.run_pipeline(ctx, backend)
    p2 = read(ctx.root / "p2/p2.json")
    assert "CSCVA" in p2["components_failed"] and "< 0.4" in p2["components_failed"]["CSCVA"]
    assert p2["reference"] == "W2"


def test_a_session_stops_before_an_unfinishable_fold(built, tmp_path):
    ctx, backend = run(built, tmp_path, hours=.12)
    receipt = worker.run_pipeline(ctx, backend)
    assert read(ctx.root / "status.json")["state"] == "NEEDS_SESSION_B"
    budget = read(ctx.root / "budget_plan.json")
    assert budget["per_job_seconds"]["C6"] * 1.15 > ctx.clock.work_deadline() - time.time()
    assert not [j for j in backend.jobs if j[0] == "c6_fold"]
    assert receipt["remaining"] and all(n.startswith("C6_") for n in receipt["remaining"])
    assert (ctx.output / "exp043_session_a.b64").is_file() and not list(ctx.output.glob("*submission*.zip"))


def session_a(built, tmp_path):
    ctx, backend = run(built, tmp_path / "a", session="A")
    receipt = worker.run_pipeline(ctx, backend)
    assert read(ctx.root / "status.json")["state"] == "SESSION_A_COMPLETE" and not receipt["remaining"]
    assert not list(ctx.output.glob("*submission*.zip"))
    return ctx.output / "exp043_session_a.b64", receipt


def test_session_a_then_b(built, tmp_path):
    encoded, receipt = session_a(built, tmp_path)
    assert sha(encoded) == receipt["b64_sha256"]
    ctx, backend = run(built, tmp_path / "b", session="B", session_a=encoded, session_a_sha=receipt["zip_sha256"])
    decision = worker.run_pipeline(ctx, backend)
    assert read(ctx.root / "status.json")["state"] == "COMPLETE" and decision["decision"] in {"CHANGED", "NO_CHANGE"}
    assert not [j for j in backend.jobs if j[0] in ("cscva_fold", "c6_fold", "captions")]
    validate = read(ctx.root / "validate/validate.json")
    assert len(validate["session_a"]["result"]["jobs"]) == 20
    with pytest.raises(ValueError, match="needs the Session A input"):
        fx.context(built, tmp_path / "c", session="B")


def test_session_b_stops_on_a_bad_session_a_input(built, tmp_path):
    from st3.exp036_io import export, restore

    encoded, receipt = session_a(built, tmp_path)
    ctx, backend = run(built, tmp_path / "wrong", session="B", session_a=encoded, session_a_sha="0" * 64)
    with pytest.raises(worker.ValidationFailed):
        worker.run_pipeline(ctx, backend)
    assert read(ctx.root / "validate_failures.json")["session_a"]["status"] == "FAIL"
    # A tampered sealed job: re-exported with a valid archive hash, so only its seal can catch it.
    unpacked = tmp_path / "unpacked"
    archive = tmp_path / "a.zip"
    archive.write_bytes(base64.decodebytes(encoded.read_bytes()))
    unpacked.mkdir()
    restore(archive, unpacked, built["overlay_sha"])
    target = unpacked / "oof/C6_fold1/heldout.csv"
    target.write_text(target.read_text().replace("0.", "0.0", 1))
    tampered = tmp_path / "tampered.zip"
    export(tampered, unpacked, [p for p in sorted(unpacked.rglob("*")) if p.is_file()], built["overlay_sha"])
    ctx, backend = run(built, tmp_path / "seal", session="B", session_a=tampered, session_a_sha=sha(tampered))
    with pytest.raises(worker.ValidationFailed):
        worker.run_pipeline(ctx, backend)
    failure = read(ctx.root / "validate_failures.json")["session_a"]
    assert failure["status"] == "FAIL"


def test_smoke_writes_no_submission(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    smoke = worker.run_pipeline(ctx, backend, smoke=True)
    assert smoke["submission_produced"] is False and not list(ctx.output.rglob("*.zip"))
    assert read(ctx.root / "status.json")["state"] == "SMOKE_COMPLETE"
    assert smoke["determinism"]["CSCVA"]["bitwise"] and smoke["determinism"]["C6"]["bitwise"]
    assert smoke["c6_8b"]["measured"] and smoke["c6_8b"]["fits_one_t4"]
    assert set(smoke["forecast"]["plans"]) == {"ALL", "A", "B", "recommended"}
    commands = sorted(j[0] for j in backend.jobs)
    assert commands == ["captions", "probe_c6_8b", "smoke_c6", "smoke_cscva"]
    assert smoke["replays"]["k1_replay"]["exact"]


def test_smoke_reports_an_8b_that_does_not_fit(built, tmp_path):
    ctx, backend = run(built, tmp_path, settings={"fits_8b": False})
    smoke = worker.run_pipeline(ctx, backend, smoke=True)
    assert smoke["c6_8b"]["fits_one_t4"] is False and "device_map" in smoke["c6_8b"]["two_t4_split"]


def test_a_changed_reference_stops_validate(built, tmp_path):
    overlay = tmp_path / "overlay"
    shutil.copytree(built["overlay"], overlay)
    path = overlay / "exp042/p2_oof.csv"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    ctx, backend = run(built, tmp_path, overlay=overlay)
    with pytest.raises(worker.ValidationFailed):
        worker.run_pipeline(ctx, backend)
    failures = read(ctx.root / "validate_failures.json")
    assert "FAIL" in {v["status"] for v in failures.values() if isinstance(v, dict) and "status" in v}
    assert failures["reused_exp042"]["status"] != "PASS" and failures["k1_replay"]["status"] != "PASS"


def test_worker_pins_catch_a_changed_worker_file(built, tmp_path):
    ctx, _ = run(built, tmp_path)
    config = json.loads(json.dumps(ctx.config))
    config["worker_pins"]["files_sha256"]["src/st3/exp037.py"] = "0" * 64
    ctx.config = config
    with pytest.raises(ValueError, match="Pinned worker file differs"):
        worker.worker_pins(ctx)


def test_cpu_validate(built, tmp_path):
    args = argparse.Namespace(base=built["base"], overlay=built["mounted"], output=tmp_path / "v",
                              base_sha=built["base_sha"], overlay_sha=built["overlay_sha"], interpreters=None)
    with mock.patch.object(worker, "configs", lambda: (built["config"], built["track1"], built["neighborhood"])):
        assert worker.cpu_validate(args) == 0
    summary = read(tmp_path / "v/cpu_validate.json")["summary"]
    assert summary["status"] == "PASS" and summary["k1_replay_exact"]
    assert summary["b2_k1_replay"]["legacy_rebuild_sha256"] == sha(built["best42"])


def test_packager_and_config_checks(built):
    import make_exp043_config
    import package_exp043

    assert {"exp042/best_submission.zip", "exp042/p2_oof.csv", "exp041/features/V2/features.npz"} <= set(built["members"])
    assert not [n for n in built["members"] if n.startswith("runtime/") and n != "runtime/scripts/run_exp043.py"]
    config = json.loads(json.dumps(built["config"]))
    config["reuse"]["exp042"]["files_sha256"]["exp042/p2_oof.csv"] = "0" * 64
    with pytest.raises(ValueError, match="differs from its pin"):
        package_exp043.reused_members(built["results42"], config)
    with pytest.raises(ValueError, match="not e7a48d8f|not the pinned"):
        make_exp043_config.reused_pins(built["results42"], built["audit42"])


def test_committed_config_protocol():
    config = read(ROOT / "configs/exp043.json")
    assert {n: {c: config["rows"][n][c] for c in plan.COMPONENTS} for n in config["rows"]} == {
        "W0": {"K": .6, "CSCVA3": .2, "C6": .2}, "W1": {"K": 1., "CSCVA3": 0., "C6": 0.},
        "W2": {"K": .8, "CSCVA3": 0., "C6": .2}, "W3": {"K": .8, "CSCVA3": .2, "C6": 0.},
        "W4": {"K": .8, "CSCVA3": .1, "C6": .1}, "W5": {"K": .7, "CSCVA3": .15, "C6": .15},
        "W6": {"K": .5, "CSCVA3": .25, "C6": .25}}
    decision = config["decision"]
    assert (decision["minimum_fold_wins"], decision["maximum_log_loss_delta"], decision["tie_tolerance"]) == (3, .001, .0005)
    assert (decision["bootstrap_draws"], decision["trim_fraction"]) == (20000, .05)
    assert config["k1r"]["factors"] == [.25, .5, 1., 2., 4.] and config["k1r"]["inner_folds"] == 4
    assert config["c6_gate"] | {"rule": None} == {"rule": None, "minimum_weight": .1, "minimum_cost": .001,
                                                  "minimum_fold_wins": 3}
    assert config["plausibility"]["minimum_full_contrast"] == .40
    reuse = config["reuse"]["exp042"]
    assert reuse["best_sha256"].startswith("e7a48d8f") and reuse["files_sha256"]["exp042/best_submission.zip"] == reuse["best_sha256"]
    assert reuse["legacy_member"] == {"date_time": [2026, 12, 3, 10, 15, 54], "mode": "600"}
    q8 = config["snapshots"]["QWEN8B"]
    assert q8["revision"] == "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b" and len(q8["weights_sha256"]) == 4
    assert config["smoke"]["steps"] == 16 and config["smoke"]["fold"] == 1
    assert len(config["worker_pins"]["files_sha256"]) == 19
    for rel, digest in config["worker_pins"]["files_sha256"].items():
        # The pins hash the EXP-037 base runtime, packaged from a Windows (CRLF) checkout; CI checks out LF.
        raw = (ROOT / rel).read_bytes()
        crlf = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        assert digest in (sha(ROOT / rel), hashlib.sha256(crlf).hexdigest()), rel
