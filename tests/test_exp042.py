"""CPU/synthetic tests for EXP-042 (the V2 child is mocked or faked; no downloads)."""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

import exp039_fixture as fx39  # noqa: E402
import exp042_fixture as fx  # noqa: E402
import run_exp042 as worker  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3 import exp042 as plan  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402


@pytest.fixture(autouse=True)
def class_keys(monkeypatch):
    from st3 import key_audit

    monkeypatch.setattr(key_audit, "qwen_class_keys", fx39.fake_class_keys)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return fx.build(tmp_path_factory.mktemp("exp042"))


def run(built, tmp_path, **backend):
    ctx = fx.context(built, tmp_path)
    return ctx, fx.Backend(ctx, built["v2"], **backend)


# Candidates and the decision rule.

def test_candidate_arithmetic_and_round6_nesting():
    assert plan.CANDIDATES == {"C2": ("E1", "E2", "E3"), "K1": ("V2",), "K2": ("E3", "V2"), "M0": ("E3",)}
    row = {"clip": .2, "siglip2": .2, "clip_large": .2, "E1": .30, "E2": .50, "E3": .6000004, "V2": .8000004}
    mixed = science.mix_columns(pd.DataFrame([row]), plan.CANDIDATES).iloc[0]
    assert mixed.fixed == pytest.approx(.2)
    assert mixed.K1 == round(.5 * .2 + .5 * .8000004, 6) == .5
    assert mixed.K2 == round(.5 * .2 + .5 * (.6000004 + .8000004) / 2, 6) == .45
    assert mixed.M0 == round(.5 * .2 + .5 * .6000004, 6) == .4
    # B2 nests two round6 steps, exactly as the incumbent recipe.
    dev = pd.DataFrame({"painting": ["p"], "language": ["Hausa"]})
    with mock.patch.object(science, "canonical", lambda frame, dev: frame):
        out = science.blends({"K1": dev.assign(p_positive=[.5])}, {"cscva3": dev.assign(p_positive=[.3333333])},
                             dev.assign(p_positive=[.7777777]), dev, {"blends": {"B1_cscva_weight": .25,
                                                                                   "B2_c6_weight": .2}})
    b1 = round(.75 * .5 + .25 * .3333333, 6)
    assert out["B1_K1_cscva3"].p_positive[0] == b1
    assert out["B2_K1_cscva3"].p_positive[0] == round(.8 * b1 + .2 * .7777777, 6)


def report(name_values):
    def comparison(v):
        return {"pooled_contrast_delta": v["delta"], "log_loss_delta": v.get("ll", 0.), "fold_wins": v.get("wins", 5),
                "fold_deltas": {}, "bootstrap_95": [v.get("low", .001), .01], "trimmed_contrast_delta": -1.}

    return {scope: {"comparisons": {f"{n}_minus_C2": comparison(v | ({"delta": v.get("full", v["delta"])}
                                                                     if scope == "full" else {}))
                                    for n, v in name_values.items()},
                    "systems": {n: {"pooled": {"cultural_contrast": .47 + v["delta"]}} for n, v in name_values.items()}}
            for scope in ("full", "filtered")}


def test_bootstrap_lower_bound_guard_and_other_checks(built):
    rule = built["config"]["gate"]
    base = {"delta": .002, "low": .0001}
    accepted = plan.decide(report({"K1": base, "K2": base, "M0": base}), rule)
    assert set(accepted) == {"K1", "K2"} and accepted["K1"]["status"] == "ACCEPTED"
    assert accepted["K1"]["report_only"]["filtered_trimmed_delta"] == -1.  # The trim never decides.
    for change, check in (({"low": 0.}, "bootstrap_lower_bound_positive"), ({"low": -.001}, "bootstrap_lower_bound_positive"),
                          ({"delta": 0., "full": .001}, "filtered_gain_positive"), ({"wins": 2}, "filtered_fold_wins"),
                          ({"full": -1e-9}, "full_no_regression"), ({"ll": .0010001}, "log_loss_full")):
        rejected = plan.decide(report({"K1": base | change, "K2": base}), rule)["K1"]
        assert rejected["status"] == "REJECTED" and not rejected["checks"][check], change
        assert [k for k, ok in rejected["checks"].items() if not ok] == [check] or check == "log_loss_full"


def test_tie_rule_and_m0_never_selectable(built):
    def table(**contrasts):
        return {n: {"passed": v is not None, "numbers": {"filtered_contrast": v or 0.}} for n, v in contrasts.items()}

    assert plan.select(table(K1=.4720, K2=.4724), .0005) == "K1"  # Within 0.0005: the simpler K1.
    assert plan.select(table(K1=.4720, K2=.4726), .0005) == "K2"
    assert plan.select(table(K1=None, K2=.4726), .0005) == "K2"
    assert plan.select(table(K1=None, K2=None, M0=.49), .0005) is None  # M0 is never selectable, even if best.
    assert plan.select({"M0": {"passed": True, "numbers": {"filtered_contrast": .5}}}, .0005) is None
    m0 = plan.diagnostic(report({"M0": {"delta": .01}}))
    assert m0["status"] == "DIAGNOSTIC_ONLY" and m0["selectable"] is False and m0["passed"] is False


def test_original_batches_reproduce_the_exp041_grouping():
    items = [(f"{i:03d}", f"{i}.jpg") for i in range(10)]
    # Chunks of 4, batches of 3: [0 1 2][3] [4 5 6][7] [8 9]
    assert plan.original_batches(items, {"005"}, 4, 3) == items[4:7]
    assert plan.original_batches(items, {"003", "009"}, 4, 3) == [items[3], items[8], items[9]]
    assert plan.original_batches(items, set(), 4, 3) == []


# Reused caches.

def test_a_seal_hash_mismatch_in_reused_features_stops_validate(built, tmp_path):
    # An overlay that is internally consistent but carries another V2 cache than the one pinned.
    for target, match in (("exp041/features/V2/seal.json", "seal differs"),
                          ("exp041/features/V2/features.npz", "features differ")):
        ctx = fx.context(built, tmp_path / target.replace("/", "_"))
        ctx.config["reuse"]["V2"]["files_sha256"][target] = "0" * 64
        with pytest.raises(worker.ValidationFailed, match=f"reused_v2: ValueError: The reused V2 {match}"):
            worker.run_pipeline(ctx, fx.Backend(ctx, built["v2"]))
        failures = read(ctx.root / "validate_failures.json")
        assert failures["v2_replay"]["status"] == "SKIPPED_DEPENDENCY"
        assert failures["V2_key_audit"]["status"] == "PASS"  # Collect-all: the other checks still ran.
    # A corrupted member is caught first by the overlay manifest; the dependent checks are then skipped.
    overlay = tmp_path / "corrupt"
    shutil.copytree(built["overlay"], overlay)
    path = overlay / "exp041/features/V2/features.npz"
    content = path.read_bytes()
    path.write_bytes(content[:100] + bytes([content[100] ^ 1]) + content[101:])
    ctx = fx.context(built, tmp_path / "c", overlay=overlay)
    with pytest.raises(worker.ValidationFailed, match="inputs: ValueError: Missing or corrupt restored archive"):
        worker.run_pipeline(ctx, fx.Backend(ctx, built["v2"]))
    assert read(ctx.root / "validate_failures.json")["reused_v2"]["status"] == "SKIPPED_DEPENDENCY"
    assert not list(ctx.output.rglob("*submission*.zip"))  # Progress archives only; never a submission.


def test_v2_replay_catches_a_changed_reference(built, tmp_path):
    overlay = tmp_path / "overlay"
    shutil.copytree(built["overlay"], overlay)
    ctx = fx.context(built, tmp_path, overlay=overlay)
    receipt = worker.v2_replay(ctx)
    assert receipt["exact"] and {c["check"] for c in receipt["checks"]} == {"V2 replay P2 V2", "V2 replay Development V2"}
    with mock.patch.object(worker, "on_kaggle", return_value=True):
        assert worker.v2_replay(ctx)["exact_required"]
    frame = pd.read_csv(overlay / "exp041/p2_oof.csv")
    frame.loc[0, "V2"] += 1e-6  # Inside the cross-platform tolerance: allowed off Kaggle, refused on Kaggle.
    (overlay / "exp041/p2_oof.csv").write_text(frame.to_csv(index=False, lineterminator="\n", float_format="%.6f"))
    ctx.config["reuse"]["V2"]["files_sha256"]["exp041/p2_oof.csv"] = sha(overlay / "exp041/p2_oof.csv")
    assert not worker.v2_replay(ctx)["exact"]
    with mock.patch.object(worker, "on_kaggle", return_value=True), pytest.raises(ValueError, match="not exact"):
        worker.v2_replay(ctx)
    with pytest.raises(ValueError, match="differs from its pin"):
        worker.reference(fx.context(built, tmp_path / "b", overlay=overlay), "exp041/p2_oof.csv")


# Pipeline.

def test_full_run_no_go_keeps_the_incumbent_bytes(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    with mock.patch.object(plan, "select", lambda decisions, tolerance: None):
        decision = worker.run_pipeline(ctx, backend)
    status = read(ctx.root / "status.json")
    assert status["state"] == "COMPLETE" and status["completed_stages"] == list(worker.STAGES)
    assert decision["decision"] == "NO_GO" and set(decision["gates"]) == {"K1", "K2"}
    assert decision["M0"]["status"] == "DIAGNOSTIC_ONLY"
    assert sha(ctx.output / "exp042_best_submission.zip") == ctx.refs["exp038_carried_sha256"]["incumbent_zip"]
    validate = read(ctx.root / "validate/validate.json")
    assert {v["status"] for v in validate.values() if isinstance(v, dict) and "status" in v} == {"PASS"}
    metrics = read(ctx.root / "p2/metrics.json")
    assert all(c["exact"] for c in metrics["v2_replay"]) and metrics["gate_reference"].startswith("on-platform C2")
    live = read(ctx.root / "live/live.json")
    assert live["passed"] and live["original_batches"]["rows_bitwise_equal"] == live["original_batches"]["rows"]
    assert live["evaluation_day_batches"]["passed"] is None
    scores = read(ctx.root / "development/scores.json")
    assert {"K1", "K2", "M0", "B2_K1_cscva3", "B2_K2_cscva3", "B2_C2_cscva3"} <= set(scores["archives"])
    assert "B2_M0_cscva3" not in scores["archives"] and "incumbent" in scores["scores"]
    assert set(scores["intervals"]["full"]) == {"B2_K1_cscva3_minus_incumbent", "B2_K2_cscva3_minus_incumbent"}
    assert scores["archives"]["K1"]["arms"] == ["V2"] and scores["archives"]["K1"]["flagged_licenses"] == {}
    assert "E2" in scores["archives"]["C2"]["flagged_licenses"]
    effect = scores["evaluation_day_effect"]
    assert effect["available"] and effect["max_abs_contrast_delta"] == 0. and effect["negligible"]
    extracts = [c for c in backend.calls if c[0] == "extract"]
    assert [c[2] for c in extracts] == [(0, 1), (0, 1)]  # V2 split over both GPUs, twice.


def test_accepted_k_becomes_the_best_zip(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    with mock.patch.object(plan, "select", lambda decisions, tolerance: "K1"):
        decision = worker.run_pipeline(ctx, backend)
    selection = read(ctx.root / "selection.json")
    assert decision["decision"] == "ACCEPTED" and selection["submission"] == "B2_K1_cscva3"
    assert selection["arms"] == ["V2"] and "K1" in selection["dependencies"]
    assert sha(ctx.output / "exp042_best_submission.zip") == read(ctx.root / "development/scores.json")[
        "archives"]["B2_K1_cscva3"]["sha256"]


def test_live_mismatch_over_tolerance_is_no_go(built, tmp_path):
    ctx, backend = run(built, tmp_path, live={"original": .002})
    with mock.patch.object(plan, "select", lambda decisions, tolerance: "K1"):
        decision = worker.run_pipeline(ctx, backend)
    assert decision["decision"] == "NO_GO" and decision["p2_selected"] == "K1"
    assert "LIVE_FEATURE_MISMATCH" in decision["reason"] and not decision["live_check"]["passed"]
    assert sha(ctx.output / "exp042_best_submission.zip") == ctx.refs["exp038_carried_sha256"]["incumbent_zip"]


def test_evaluation_day_batches_only_warn(built, tmp_path):
    ctx, backend = run(built, tmp_path, live={"evaluation_day": .05})
    with mock.patch.object(plan, "select", lambda decisions, tolerance: "K1"):
        decision = worker.run_pipeline(ctx, backend)
    assert decision["decision"] == "ACCEPTED"  # Report only: a large Evaluation-day effect never blocks.
    live = read(ctx.root / "live/live.json")
    assert live["passed"] and not live["evaluation_day_batches"]["within_tolerance"]
    effect = read(ctx.root / "development/scores.json")["evaluation_day_effect"]
    assert effect["max_abs_probability_delta"] > 0 and set(effect["contrast_delta"]) == {
        "K1", "K2", "B2_K1_cscva3", "B2_K2_cscva3"}
    assert effect["warning"] == (effect["max_abs_contrast_delta"] >= .001)


def test_a_failed_live_extraction_is_no_go(built, tmp_path):
    ctx, backend = run(built, tmp_path, fail={("extract", "V2"): RuntimeError("CUDA out of memory")})
    decision = worker.run_pipeline(ctx, backend)
    assert decision["decision"] == "NO_GO" and read(ctx.root / "live/live.json")["reason"].startswith("LIVE_CHECK_FAILED")
    assert not read(ctx.root / "development/scores.json")["evaluation_day_effect"]["available"]


def test_development_images_are_ordered_by_image_name(built, tmp_path):
    ctx, _ = run(built, tmp_path)
    pop = worker.r38.population(ctx)
    names = dict(zip(pop["paintings"].image_sha256, pop["paintings"].image))
    order = [names[item[0]] for item in worker.dev_items(ctx)]
    assert order == sorted(order) and len(order) == pop["dev"].painting.nunique()


def test_smoke_writes_no_submission(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    smoke = worker.run_pipeline(ctx, backend, smoke=True)
    assert smoke["submission_produced"] is False and not list(ctx.output.rglob("*.zip"))
    assert not (ctx.output / "exp042_SUCCESS.json").exists()
    assert read(ctx.root / "status.json")["state"] == "SMOKE_COMPLETE"
    assert smoke["validate"]["v2_replay"] == smoke["validate"]["c2_replay"] == "PASS"
    assert smoke["forecast"]["fits_session"] and smoke["evaluation_day"]["images"] == 342
    assert [c[0] for c in backend.calls if c[0] in {"bench", "extract"}] == ["bench"]


def dry_args(built, output):
    return argparse.Namespace(base=built["base"], overlay=built["mounted"], output=output, base_sha=built["base_sha"],
                              overlay_sha=built["overlay_sha"], started=time.time(), hours=10.5, resume=None,
                              interpreters=None, smoke=False, entrypoint_dry_run=True)


def test_entrypoint_dry_run_with_the_real_backend(built, tmp_path):
    with mock.patch.object(worker, "configs", lambda: (built["config"], built["track1"], built["neighborhood"])):
        receipt = worker.run(dry_args(built, tmp_path / "dry"))
    assert receipt["status"] == "PASS" and receipt["backend_class"] == "run_exp041.Backend"
    assert receipt["stages_completed"] == ["Setup", "Validate", "Smoke", "Benchmark"]
    assert {(c["command"], c["environment"], c["visible_devices"]) for c in receipt["child_calls"]} == {
        ("probe", "main", ""), ("bench", "main", "0,1")}


def test_cpu_validate(built, tmp_path):
    args = argparse.Namespace(base=built["base"], overlay=built["mounted"], output=tmp_path / "v",
                              base_sha=built["base_sha"], overlay_sha=built["overlay_sha"], interpreters=None)
    with mock.patch.object(worker, "configs", lambda: (built["config"], built["track1"], built["neighborhood"])):
        assert worker.cpu_validate(args) == 0
    summary = read(tmp_path / "v/cpu_validate.json")["summary"]
    assert summary["status"] == "PASS" and summary["v2_replay_exact"] and summary["key_audit"]["status"] == "PASS"


def test_packager_and_config_checks(built, tmp_path):
    import make_exp042_config
    import package_exp042

    assert not [n for n in built["members"] if n.startswith(("keys/V1", "keys/V3", "keys/V4", "licenses/"))]
    assert {"exp041/features/V2/features.npz", "keys/V2/config.json"} <= set(built["members"])
    config = json.loads(json.dumps(built["config"]))
    config["reuse"]["V2"]["files_sha256"]["exp041/p2_oof.csv"] = "0" * 64
    with pytest.raises(ValueError, match="differs from its pin"):
        package_exp042.reused_members(built["results41"], config)
    with pytest.raises(ValueError, match="not the hash recorded"):
        make_exp042_config.reused_pins(built["results41"], built["audit41"], "no hashes here", fx.WIDTH)


def test_committed_config_protocol():
    config = read(ROOT / "configs/exp042.json")
    assert config["candidates"] == {"C2": ["E1", "E2", "E3"], "K1": ["V2"], "K2": ["E3", "V2"], "M0": ["E3"]}
    assert config["selectable"] == ["K1", "K2"] and config["gate"]["bootstrap_lower_bound_above"] == 0.
    assert config["live_check"]["decides"] == "original_batches" and config["live_check"]["maximum_abs_difference"] == 1e-3
    assert config["live_check"]["evaluation_day_batches"]["negligible_below"] == .001
    reuse = config["reuse"]["V2"]
    assert (reuse["rows"], reuse["width"]) == (1656, 4096)
    assert reuse["files_sha256"]["exp041/features/V2/features.npz"].startswith("5dddf2df")
    assert reuse["files_sha256"]["exp041/features/V2/seal.json"].startswith("670b1f0a")
    assert config["arms"]["V2"]["revision"] == "2c4565515e0f265c6511776e7193b22c0968ddc7"
    assert set(config["environments"]) == {"main"}


def test_deployment_reproduces_development(built, tmp_path):
    import deploy_exp042

    ctx, backend = run(built, tmp_path)
    with mock.patch.object(plan, "select", lambda decisions, tolerance: "K2"):
        worker.run_pipeline(ctx, backend)
    deploy_exp042.prepare(argparse.Namespace(results=ctx.output / "exp042_results.zip", output=tmp_path / "bundle",
                                             identity=ctx.overlay_sha))
    dev = worker.r38.population(ctx)["dev"]
    features = worker.features_for(ctx)
    names = sorted(dev.painting.unique())
    saved = tmp_path / "features.npz"
    np.savez(saved, paintings=np.asarray(names, dtype=str), **{n: f.loc[names].to_numpy() for n, f in features.items()})
    cscva, c6 = worker.r39.components(ctx)
    from st3.exp038_io import write_submission

    archives = {n: write_submission(science.canonical(f, dev), dev, tmp_path / "components", n)
                for n, f in (("cscva", cscva), ("c6", c6))}
    args = argparse.Namespace(bundle=tmp_path / "bundle", input=tmp_path / "input.csv", images=tmp_path,
                              output=tmp_path / "out", cscva=[archives["cscva"]], c6=archives["c6"], features=saved,
                              selected_only=True, interpreters=None)
    with mock.patch.object(deploy_exp042, "read_input", lambda path, languages: dev), \
            mock.patch.object(deploy_exp042, "sha", lambda path: "0" * 64 if path == args.input else sha(path)):
        deploy_exp042.infer(args)
    from st3 import submission

    mine = submission.validate_archive(args.output / "exp042_best_submission.zip", dev)
    expected = submission.validate_archive(ctx.output / "exp042_best_submission.zip", dev)
    assert np.abs(mine.p_positive - expected.p_positive).max() <= 2e-6
    assert read(args.output / "inference_receipt.json")["arms_extracted"] == ["E3", "V2"]
