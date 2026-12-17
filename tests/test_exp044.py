"""CPU/synthetic tests for EXP-044 (GPU children are the entrypoint dry run's fakes; no downloads)."""

import argparse
import base64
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
import exp044_fixture as fx  # noqa: E402
import run_exp044 as worker  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3 import exp044 as plan  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402

LABEL = "CONFIRMED_ELIGIBLE (organizer ruling 2026-12-07)"


@pytest.fixture(autouse=True)
def class_keys(monkeypatch):
    from st3 import key_audit

    monkeypatch.setattr(key_audit, "qwen_class_keys", fx39.fake_class_keys)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from st3 import key_audit

    with mock.patch.object(key_audit, "qwen_class_keys", fx39.fake_class_keys):
        return fx.build(tmp_path_factory.mktemp("exp044"))


@pytest.fixture(scope="module")
def full(built, tmp_path_factory):
    """One complete SESSION=ALL run with the real decision rule."""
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


# Rows and the decision rule (pure).

def committed():
    return read(ROOT / "configs/exp044.json")


def frames_for(keys, seed=0):
    rng = np.random.default_rng(seed)
    return {c: keys.assign(p_positive=rng.uniform(.05, .95, len(keys)).round(6)) for c in plan.COMPONENTS}


def test_row_arithmetic_and_nested_r0():
    config = committed()
    rows = plan.row_weights(config)
    assert list(rows) == ["R0", "R1", "R2", "R3", "R4"]
    assert rows["R0"] == {"K": .6, "CSCVA3": .2, "C6": .2, "C6_8B": 0.}
    assert {n: plan.needs(w) for n, w in rows.items()} == {
        "R0": ("K", "CSCVA3", "C6"), "R1": ("K", "C6"), "R2": ("K", "C6_8B"), "R3": ("K", "C6", "C6_8B"),
        "R4": ("K", "C6", "C6_8B")}
    keys = pd.DataFrame({"painting": [f"p{i}" for i in range(40)], "language": ["Hausa"] * 40})
    frames = frames_for(keys)
    p = {c: f.p_positive.to_numpy() for c, f in frames.items()}
    r0 = plan.compose("R0", rows["R0"], frames, keys, config).p_positive.to_numpy()
    nested = np.round(.8 * np.round(.75 * p["K"] + .25 * p["CSCVA3"], 6) + .2 * p["C6"], 6)
    assert np.array_equal(r0, nested)
    for name in ("R1", "R2", "R3", "R4"):
        w = rows[name]
        flat = np.round(sum(w[c] * p[c] for c in plan.COMPONENTS), 6)
        assert np.array_equal(plan.compose(name, w, frames, keys, config).p_positive.to_numpy(), flat)
    broken = json.loads(json.dumps(config))
    broken["rows"]["R0"]["C6_8B"] = .1
    broken["rows"]["R0"]["K"] = .5
    with pytest.raises(ValueError, match="R0 must be"):
        plan.row_weights(broken)
    broken = json.loads(json.dumps(config))
    broken["rows"]["R0"] |= {"K": .5, "CSCVA3": .3}
    with pytest.raises(ValueError, match="nested B2 recipe"):
        plan.compose("R0", plan.row_weights(broken)["R0"], frames, keys, broken)


def check(passed=True, **flags):
    checks = {"filtered_gain_positive": True, "filtered_fold_wins": True, "full_no_regression": True,
              "log_loss_full": True, "log_loss_filtered": True} | flags
    return {"passed": passed and all(checks.values()), "checks": checks}


RULE = {"tie_tolerance": .0005, "tie_order": ["R1", "R2", "R3", "R4"]}


def test_best_passing_row_when_the_argmax_fails():
    """The EXP-043 regression: the argmax row fails a check, the runner-up passes and is selected."""
    contrasts = {"R0": .470, "R1": .4720, "R2": .4760, "R3": .4740, "R4": .4710}
    checks = {"R1": check(), "R2": check(log_loss_filtered=False), "R3": check(), "R4": check()}
    pick, reason = plan.choose_row(contrasts, checks, "R0", RULE)
    assert pick == "R3" and "best filtered Contrast among passing rows" in reason


def test_tie_order_prefers_fewer_and_smaller_components():
    contrasts = {"R0": .470, "R1": .4742, "R2": .4744, "R3": .4746, "R4": .4730}
    checks = {n: check() for n in ("R1", "R2", "R3", "R4")}
    assert plan.choose_row(contrasts, checks, "R0", RULE)[0] == "R1"  # R3 top; R1 and R2 within 0.0005
    contrasts["R1"] = .4740  # R1 now 0.0006 below R3: no longer tied
    assert plan.choose_row(contrasts, checks, "R0", RULE)[0] == "R2"
    checks["R2"] = check(filtered_fold_wins=False)
    assert plan.choose_row(contrasts, checks, "R0", RULE)[0] == "R3"


def test_no_passing_row_keeps_r0():
    contrasts = {"R0": .47, "R1": .48, "R2": .49, "R3": .46, "R4": .47}
    checks = {"R1": check(full_no_regression=False), "R2": check(log_loss_full=False),
              "R3": check(filtered_gain_positive=False), "R4": check(filtered_fold_wins=False)}
    pick, reason = plan.choose_row(contrasts, checks, "R0", RULE)
    assert pick == "R0" and "no row passes" in reason


def report(rows_, reference, deltas, folds=5, wins=None):
    """A p2_report-shaped dict: deltas maps row -> (filtered, full, ll_filtered, ll_full)."""
    out = {}
    for scope in ("filtered", "full"):
        systems = {reference: {"pooled": {"cultural_contrast": .47}}}
        comparisons = {}
        for name, (f, u, llf, llu) in deltas.items():
            d = f if scope == "filtered" else u
            systems[name] = {"pooled": {"cultural_contrast": .47 + d}}
            w = (wins or {}).get(name, 4)
            comparisons[f"{name}_minus_{reference}"] = {
                "pooled_contrast_delta": d, "log_loss_delta": llf if scope == "filtered" else llu,
                "fold_wins": w, "fold_deltas": {}, "bootstrap_95": [0, 0], "trimmed_contrast_delta": d}
        out[scope] = {"systems": systems, "comparisons": comparisons}
    return out


def test_log_loss_guard_at_plus_0_003_and_every_check():
    rule = committed()["decision"]
    assert rule["maximum_log_loss_delta"] == .003 and rule["minimum_fold_wins"] == 3
    rows = {n: None for n in ("R0", "R1", "R2", "R3", "R4")}
    deltas = {"R1": (.001, .001, .003, .003), "R2": (.002, .002, .0031, 0.), "R3": (.003, -.0001, 0., 0.),
              "R4": (.004, .004, 0., 0.)}
    decision = plan.decide(report(rows, "R0", deltas, wins={"R4": 2}), rows, "R0", rule)
    assert decision["checks"]["R1"]["passed"]  # +0.003 exactly is allowed
    assert not decision["checks"]["R2"]["checks"]["log_loss_filtered"]
    assert not decision["checks"]["R3"]["checks"]["full_no_regression"]
    assert not decision["checks"]["R4"]["checks"]["filtered_fold_wins"]
    assert decision["selected"] == "R1" and decision["passing"] == ["R1"]
    assert decision["argmax_row"] == "R4" and not decision["argmax_passed"]


def test_rows_drop_when_c6_8b_fails():
    rows = plan.row_weights(committed())
    assert list(plan.available_rows(rows, ["C6_8B"])) == ["R0", "R1"]
    assert list(plan.available_rows(rows, [])) == list(rows)
    with pytest.raises(ValueError, match="Only C6_8B"):
        plan.available_rows(rows, ["C6"])


def test_full_job_leakage_rule():
    train = pd.DataFrame({"painting": ["a", "a", "b"], "language": ["Hausa", "Arabic", "Hausa"]})
    dev = pd.DataFrame({"painting": ["d"], "language": ["Hausa"]})
    receipt = plan.assert_full_clean(train, dev, train, ["a", "b"])
    assert receipt["development_in_training_list"] == 0 and receipt["training_paintings"] == 2
    leaked = pd.concat([train, dev], ignore_index=True)
    with pytest.raises(ValueError, match="Development paintings in"):
        plan.assert_full_clean(leaked, dev, leaked, ["a", "b", "d"])
    with pytest.raises(ValueError, match="sampler"):
        plan.assert_full_clean(train, dev, train, ["a", "d"])
    with pytest.raises(ValueError, match="not aligned"):
        plan.assert_full_clean(train, dev, train.iloc[:2], ["a", "b"])


def test_jobs_and_session_plan():
    jobs = plan.jobs([1, 2, 3, 4, 5])
    assert [j.name for j in jobs] == [f"C6_8B_fold{i}" for i in range(1, 6)] + ["C6_8B_full"]
    estimates = {"C6_8B": 12100., "C6_8B_full": 17400.}
    fixed = {"setup": 600, "validate": 1500, "benchmark": 900, "cpu": 1800, "export": 600}
    plans = plan.session_plans(jobs, estimates, 2, fixed, 10.5 * 3600 - 1200, 1.15)
    assert plans["recommended"] == "A+B" and not plans["ALL"]["fits_session"]
    assert plans["A"]["jobs"] == [f"C6_8B_fold{i}" for i in range(1, 5)]
    assert plans["B"]["jobs"] == ["C6_8B_fold5", "C6_8B_full"] and plans["B"]["fits_session"]


# The pipeline with fake GPU children.

def test_full_run_outputs(built, full):
    ctx, backend, decision = full
    status = read(ctx.root / "status.json")
    assert status["state"] == "COMPLETE" and status["completed_stages"] == list(worker.STAGES)
    p2 = read(ctx.root / "p2/p2.json")
    assert set(p2["rows"]) == {"R0", "R1", "R2", "R3", "R4"} and p2["selection_uses_development"] is False
    assert set(p2["standalone"]["full"]) == {"K", "CSCVA3", "C6", "C6_8B"}
    assert set(p2["c6_8b_minus_c6_4b"]) == {"full", "filtered"}
    assert "bootstrap_95" in p2["c6_8b_minus_c6_4b"]["filtered"]
    assert set(p2["centered_residual_r"]["vs_K"]["filtered"]) == {"CSCVA3", "C6", "C6_8B"}
    assert set(p2["centered_residual_r"]["vs_C6_4B"]["filtered"]) == {"CSCVA3", "C6_8B"}
    assert {"R0_minus_K1", "R4_minus_K1"} <= set(p2["versus_bare_k1"]["filtered"])
    assert len(p2["nested_crossfit"]["folds"]) == 5 and "R1" in p2["winners_curse"]
    scores = read(ctx.root / "development/scores.json")
    assert set(scores["archives"]) == {"R0", "R1", "R2", "R3", "R4", "C6_8B_standalone"}
    assert scores["r0_equals_b2_k1_member"] and scores["january"]["evaluation_day_images"] == 342
    for name in scores["archives"]:
        assert (ctx.output / f"exp044_{name}_submission.zip").is_file()
        assert scores["archives"][name]["eligibility"] == LABEL
    assert {"B2_K1_incumbent", "C6_4B_standalone", "K1"} <= set(scores["scores"])
    best = ctx.output / "exp044_best_submission.zip"
    selection = read(ctx.root / "selection.json")
    assert sha(best) == selection["best_sha256"] and selection["eligibility"] == LABEL
    assert selection["development_used_for_selection"] is False
    assert [c["component"] for c in selection["components"]] == [
        {"K": "K1", "CSCVA3": "CS-CVA-3", "C6": "C6-4B", "C6_8B": "C6-8B"}[c]
        for c in plan.needs(selection["weights"])]
    if selection["decision"] == "CHANGED":
        assert sha(best) == scores["archives"][selection["selected_row"]]["sha256"]
    else:
        assert best.read_bytes() == (built["overlay"] / "exp042/best_submission.zip").read_bytes()
    validate = read(ctx.root / "validate/validate.json")
    assert {v["status"] for v in validate.values() if isinstance(v, dict) and "status" in v} == {"PASS"}
    assert validate["reused_exp043"]["result"]["k1_equals_exp042"]
    jobs = [j for j in backend.jobs if j[0] in ("c6_8b_fold", "c6_8b_full")]
    assert len(jobs) == 6 and {j[2] for j in jobs} == {0, 1}
    assert not [j for j in backend.jobs if j[0] not in ("c6_8b_fold", "c6_8b_full", "benchmark_c6_8b")]
    for job in plan.jobs(range(1, 6))[:-1]:
        leak = read(ctx.root / "oof" / job.name / "train.json")["leakage"]
        assert leak["fold"] == job.fold and leak["held_out_in_caption_targets"] == 0
    leak = read(ctx.root / "oof/C6_8B_full/train.json")["leakage"]
    assert leak["development_in_training_list"] == 0 and leak["fold"] == 0


def test_deploy_selected_only_reproduces_the_best_zip(built, full, tmp_path):
    import deploy_exp044

    ctx, _, _ = full
    deploy_exp044.prepare(argparse.Namespace(results=ctx.output / "exp044_results.zip", output=tmp_path / "bundle",
                                             identity=ctx.overlay_sha))
    selection = read(tmp_path / "bundle/selection.json")
    assert (tmp_path / "bundle/c6_8b_bundle/inference.pt").is_file()
    args = component_zips(ctx, tmp_path, selection) | {"selection": tmp_path / "bundle/selection.json",
                                                         "config": None, "keys": None, "output": tmp_path / "out",
                                                         "selected_only": True}
    with mock.patch.object(deploy_exp044, "read", lambda path: ctx.config if path is None else read(path)):
        receipt = deploy_exp044.compose(argparse.Namespace(**args))
    assert receipt["byte_identical_to_archived_best"]
    assert (tmp_path / "out/exp044_best_submission.zip").read_bytes() == (
        ctx.output / "exp044_best_submission.zip").read_bytes()


def component_zips(ctx, tmp_path, selection):
    from st3.exp038_io import write_submission

    dev = worker.r38.population(ctx)["dev"]
    cscva3, c6 = worker.r39.components(ctx)
    parts = {"k": worker.r43.development_k1(ctx), "cscva": cscva3, "c6": c6, "c6_8b": worker.full_frame(ctx)}
    paths = {n: write_submission(science.canonical(f, dev), dev, tmp_path / "components", n) for n, f in parts.items()}
    return {"k": paths["k"], "cscva": [paths["cscva"]], "c6": paths["c6"], "c6_8b": paths["c6_8b"]}


def test_no_change_returns_the_b2_k1_bytes(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    with mock.patch.object(plan, "choose_row", lambda *a, **k: ("R0", "forced: no passing row")):
        decision = worker.run_pipeline(ctx, backend)
    assert decision["decision"] == "NO_CHANGE"
    best = ctx.output / "exp044_best_submission.zip"
    assert best.read_bytes() == (built["overlay"] / "exp042/best_submission.zip").read_bytes()
    import deploy_exp044

    args = component_zips(ctx, tmp_path, None) | {"selection": ctx.root / "selection.json", "config": None,
                                                   "keys": None, "output": tmp_path / "out", "selected_only": True}
    with mock.patch.object(deploy_exp044, "read", lambda path: ctx.config if path is None else read(path)):
        assert deploy_exp044.compose(argparse.Namespace(**args))["byte_identical_to_archived_best"]


def test_a_selected_c6_8b_row_writes_its_zip(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    with mock.patch.object(plan, "choose_row", lambda *a, **k: ("R3", "forced")):
        decision = worker.run_pipeline(ctx, backend)
    selection = read(ctx.root / "selection.json")
    assert decision["decision"] == "CHANGED" and selection["selected_row"] == "R3"
    scores = read(ctx.root / "development/scores.json")
    assert selection["best_sha256"] == scores["archives"]["R3"]["sha256"]
    assert "0.1 * C6-8B" in selection["formula"] and "CS-CVA-3" not in selection["formula"]
    assert [c["component"] for c in selection["components"]] == ["K1", "C6-4B", "C6-8B"]


def test_a_failed_c6_8b_job_drops_its_rows(built, tmp_path):
    ctx, backend = run(built, tmp_path, job_fail={"C6_8B_fold2": RuntimeError("CUDA out of memory")})
    decision = worker.run_pipeline(ctx, backend)
    p2 = read(ctx.root / "p2/p2.json")
    assert "C6_8B" in p2["components_failed"] and p2["reference"] == "R0"
    assert set(p2["dropped_rows"]) == {"R2", "R3", "R4"} and decision["selected_row"] in ("R0", "R1")
    assert read(ctx.root / "status.json")["pieces"]["C6_8B"]["state"] == "FAILED_OPTIONAL"
    scores = read(ctx.root / "development/scores.json")
    assert set(scores["archives"]) == {"R0", "R1"}  # the full job was dropped with its arm


def test_the_plausibility_guard_drops_c6_8b_rows(built, tmp_path):
    config = json.loads(json.dumps(built["config"]))
    config["plausibility"]["minimum_full_contrast"] = .40
    ctx, backend = run(built, tmp_path, settings={"quality": .5}, config=config)
    worker.run_pipeline(ctx, backend)
    p2 = read(ctx.root / "p2/p2.json")
    assert "< 0.4" in p2["components_failed"]["C6_8B"] and set(p2["rows"]) == {"R0", "R1"}
    assert p2["c6_8b_minus_c6_4b"] is not None  # still reported
    scores = read(ctx.root / "development/scores.json")
    assert {"R2", "C6_8B_standalone"} <= set(scores["archives"])  # report-only Development ZIPs


def test_a_session_stops_before_an_unfinishable_job(built, tmp_path):
    ctx, backend = run(built, tmp_path, hours=.12)
    receipt = worker.run_pipeline(ctx, backend)
    assert read(ctx.root / "status.json")["state"] == "NEEDS_SESSION_B"
    assert not [j for j in backend.jobs if j[0] in ("c6_8b_fold", "c6_8b_full")]
    assert receipt["remaining"] and (ctx.output / "exp044_session_a.b64").is_file()
    assert not list(ctx.output.glob("*submission*.zip"))


def session_a(built, tmp_path):
    ctx, backend = run(built, tmp_path / "a", session="A")
    receipt = worker.run_pipeline(ctx, backend)
    assert read(ctx.root / "status.json")["state"] == "SESSION_A_COMPLETE" and not receipt["remaining"]
    assert not list(ctx.output.glob("*submission*.zip"))
    return ctx.output / "exp044_session_a.b64", receipt


def test_session_a_then_b(built, tmp_path):
    encoded, receipt = session_a(built, tmp_path)
    assert sha(encoded) == receipt["b64_sha256"]
    ctx, backend = run(built, tmp_path / "b", session="B", session_a=encoded, session_a_sha=receipt["zip_sha256"])
    decision = worker.run_pipeline(ctx, backend)
    assert read(ctx.root / "status.json")["state"] == "COMPLETE" and decision["decision"] in {"CHANGED", "NO_CHANGE"}
    assert not [j for j in backend.jobs if j[0] in ("c6_8b_fold", "c6_8b_full", "benchmark_c6_8b")]
    assert len(read(ctx.root / "validate/validate.json")["session_a"]["result"]["jobs"]) == 6


def test_session_b_stops_on_a_tampered_session_a_job(built, tmp_path):
    from st3.exp036_io import export, restore

    encoded, receipt = session_a(built, tmp_path)
    ctx, backend = run(built, tmp_path / "wrong", session="B", session_a=encoded, session_a_sha="0" * 64)
    with pytest.raises(worker.ValidationFailed):
        worker.run_pipeline(ctx, backend)
    unpacked, archive = tmp_path / "unpacked", tmp_path / "a.zip"
    archive.write_bytes(base64.decodebytes(encoded.read_bytes()))
    unpacked.mkdir()
    restore(archive, unpacked, built["overlay_sha"])
    target = unpacked / "oof/C6_8B_full/heldout.csv"
    target.write_text(target.read_text().replace("0.", "0.0", 1))
    tampered = tmp_path / "tampered.zip"
    export(tampered, unpacked, [p for p in sorted(unpacked.rglob("*")) if p.is_file()], built["overlay_sha"])
    ctx, backend = run(built, tmp_path / "seal", session="B", session_a=tampered, session_a_sha=sha(tampered))
    with pytest.raises(worker.ValidationFailed):
        worker.run_pipeline(ctx, backend)
    assert read(ctx.root / "validate_failures.json")["session_a"]["status"] == "FAIL"


# Reused EXP-043 seals.

@pytest.mark.parametrize("member", ["exp043/p2/C6_oof.csv", "exp043/captions/captions.json", "exp043/run.json"])
def test_a_changed_reused_exp043_file_stops_validate(built, tmp_path, member):
    overlay = tmp_path / "overlay"
    shutil.copytree(built["overlay"], overlay)
    path = overlay / member
    path.write_bytes(path.read_bytes() + b"\n")
    ctx, backend = run(built, tmp_path, overlay=overlay)
    with pytest.raises(ValueError, match="differs from its pin"):
        worker.reused_exp043(ctx)
    with pytest.raises(worker.ValidationFailed):
        worker.run_pipeline(ctx, backend, smoke=True)
    failures = read(ctx.root / "validate_failures.json")
    assert failures["inputs"]["status"] == "FAIL"  # the overlay manifest catches it first
    assert failures["reused_exp043"]["status"] in ("FAIL", "SKIPPED_DEPENDENCY")
    assert not list(ctx.output.rglob("*submission*.zip"))


def test_a_reused_exp043_seal_mismatch_stops_validate(built, tmp_path):
    """Pins re-made for a tampered file: only the EXP-043 seal can catch it."""
    from st3.exp038_io import BlockedCache

    overlay = tmp_path / "overlay"
    shutil.copytree(built["overlay"], overlay)
    path = overlay / "exp043/p2/C6_oof.csv"
    path.write_text(path.read_text().replace("0.", "0.0", 1))
    config = json.loads(json.dumps(built["config"]))
    config["reuse"]["exp043"]["files_sha256"]["exp043/p2/C6_oof.csv"] = sha(path)
    ctx, backend = run(built, tmp_path, overlay=overlay, config=config)
    with pytest.raises(BlockedCache, match="C6_oof.csv"):
        worker.reused_exp043(ctx)
    (overlay / "exp043/p2/extra.csv").write_text("x\n")
    path.write_bytes((built["overlay"] / "exp043/p2/C6_oof.csv").read_bytes())
    ctx, backend = run(built, tmp_path / "extra", overlay=overlay)
    with pytest.raises(BlockedCache, match="Unsealed extra files"):
        worker.reused_exp043(ctx)


def test_reused_frames_equal_the_sealed_exp043_outputs(built, tmp_path):
    ctx, _ = run(built, tmp_path)
    frames = worker.sealed_frames(ctx)
    archived = pd.read_csv(built["overlay"] / "exp042/p2_oof.csv", dtype=worker.KEY_TYPES)
    k = archived.sort_values(KEYS, ignore_index=True)
    assert np.array_equal(frames["K"].sort_values(KEYS, ignore_index=True).p_positive.to_numpy(), k.K1.to_numpy())
    with __import__("zipfile").ZipFile(built["results43"]) as z:
        c6 = pd.read_csv(__import__("io").BytesIO(z.read("p2/C6_oof.csv")), dtype=worker.KEY_TYPES)
    assert np.array_equal(frames["C6"].sort_values(KEYS, ignore_index=True).p_positive.to_numpy(),
                          c6.sort_values(KEYS, ignore_index=True).p_positive.to_numpy())


# Smoke.

def test_smoke_writes_no_submission(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    smoke = worker.run_pipeline(ctx, backend, smoke=True)
    assert smoke["submission_produced"] is False and not list(ctx.output.rglob("*.zip"))
    assert read(ctx.root / "status.json")["state"] == "SMOKE_COMPLETE"
    assert smoke["determinism"]["bitwise"] and smoke["fits_one_t4"]
    assert smoke["inference"]["images"] == 32
    assert set(smoke["forecast"]["plans"]) == {"ALL", "A", "B", "recommended"}
    for plan_name in ("ALL", "A", "B"):
        assert "fits_session" in smoke["forecast"]["plans"][plan_name]
    assert sorted(j[0] for j in backend.jobs) == ["smoke_c6_8b"]
    assert smoke["replays"]["k1_replay"]["exact"]


def test_smoke_reports_an_8b_that_does_not_fit(built, tmp_path):
    ctx, backend = run(built, tmp_path, settings={"fits_8b": False})
    smoke = worker.run_pipeline(ctx, backend, smoke=True)
    assert smoke["fits_one_t4"] is False and smoke["forecast"]["plans"]["recommended"].startswith("STOP")
    assert not list(ctx.output.rglob("*.zip"))


def test_cpu_validate(built, tmp_path):
    args = argparse.Namespace(base=built["base"], overlay=built["mounted"], output=tmp_path / "v",
                              base_sha=built["base_sha"], overlay_sha=built["overlay_sha"], interpreters=None)
    with mock.patch.object(worker, "configs", lambda: (built["config"], built["track1"], built["neighborhood"])):
        assert worker.cpu_validate(args) == 0
    summary = read(tmp_path / "v/cpu_validate.json")["summary"]
    assert summary["status"] == "PASS" and summary["k1_replay_exact"] and summary["reused_exp043"]["p2_seal"] == "PASS"


def test_packager_and_config_checks(built):
    import make_exp044_config
    import package_exp044

    assert {"exp043/p2/C6_oof.csv", "exp043/captions/raw.npz", "exp043/run.json", "exp042/best_submission.zip"} \
        <= set(built["members"])
    assert not [n for n in built["members"] if n.startswith("runtime/") and n != "runtime/scripts/run_exp044.py"]
    config = json.loads(json.dumps(built["config"]))
    config["reuse"]["exp043"]["files_sha256"]["exp043/p2/C6_oof.csv"] = "0" * 64
    with pytest.raises(ValueError, match="differs from its pin"):
        package_exp044.reused_members(built["results43"], config)
    with pytest.raises(ValueError, match="differs from its closure audit"):
        make_exp044_config.reused_pins(built["results43"], {"files": {"exp043_results.zip": {"sha256": "0" * 64}}})
    with pytest.raises(ValueError, match="pinned git blob"):
        make_exp044_config.qwen8b_shape(b"{}", committed()["snapshots"]["QWEN8B"])


def test_committed_config_protocol():
    config = committed()
    assert config["experiment"] == "EXP-044" and config["owner_approval"] == "2026-12-18"
    assert config["eligibility"]["label"] == LABEL
    assert config["snapshots"]["QWEN8B"]["revision"].startswith("0c351dd01ed8")
    assert config["c6_8b"]["qwen_width"] == 4096 and config["c6_8b"]["qwen_layers"] == 36
    assert config["c6_8b"]["qwen_tail"] == read(ROOT / "configs/exp037.json")["qwen_tail"]
    assert config["oof"]["c6_stops"] == {"A": 4, "B": 6, "C": 6} and config["oof"]["epoch_selection"] is False
    assert config["oof"]["microbatch"] == 4 and config["oof"]["effective_batch"] == 8
    assert config["decision"]["tie_order"] == ["R1", "R2", "R3", "R4"]
    assert config["decision"]["bootstrap_draws"] == 20000 and config["plausibility"]["minimum_full_contrast"] == .4
    assert config["reuse"]["exp043"]["results_zip_sha256"].startswith("a75ea2c1")
    assert config["reuse"]["exp042"]["best_sha256"].startswith("e7a48d8f")
    assert config["references"]["exp043_overlay_zip_sha256"].startswith("02f4e524")
    assert 1.0 < config["forecast"]["calibration"]["real_over_forecast"] < 1.2
    assert "k1r" not in config and "c6_gate" not in config
    worker.check_config_pins(config)


def test_worker_pins_still_hold(built, tmp_path):
    ctx, _ = run(built, tmp_path)
    config = json.loads(json.dumps(ctx.config))
    config["worker_pins"]["files_sha256"]["src/st3/exp037.py"] = "0" * 64
    ctx.config = config
    with pytest.raises(ValueError, match="Pinned worker file differs"):
        worker.r43.worker_pins(ctx)


def test_shape_check_in_the_gpu_child(tmp_path):
    from st3 import exp044_gpu

    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 4096, "num_hidden_layers": 36}}))
    (tmp_path / "q.json").write_text("{}")
    body = {"qwen": str(tmp_path), "qwen_8b_config": str(tmp_path / "q.json"), "qwen_width": 4096, "qwen_layers": 36}
    assert exp044_gpu.backbone(body)[1] == {"qwen_width": 4096, "qwen_layers": 36}
    with pytest.raises(ValueError, match="differs from the config"):
        exp044_gpu.backbone(body | {"qwen_width": 2560})
    _ = time
