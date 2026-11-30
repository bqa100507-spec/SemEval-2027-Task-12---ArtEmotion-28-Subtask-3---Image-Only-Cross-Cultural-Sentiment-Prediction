"""CPU/synthetic tests for EXP-041 (arm children mocked or faked; no downloads)."""

import argparse
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

import exp039_fixture as fx39  # noqa: E402
import exp040_fixture as fx40  # noqa: E402
import exp041_fixture as fx  # noqa: E402
import run_exp041 as worker  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3 import exp038_gpu as gpu38  # noqa: E402
from st3 import exp038_io as io38  # noqa: E402
from st3 import exp041 as plan  # noqa: E402
from st3 import exp041_gpu as gpu  # noqa: E402
from st3 import submission  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402


@pytest.fixture(autouse=True)
def class_keys(monkeypatch):
    from st3 import key_audit

    monkeypatch.setattr(key_audit, "qwen_class_keys", fx39.fake_class_keys)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return fx.build(tmp_path_factory.mktemp("exp041"))


def run(built, tmp_path, hours=10., **backend):
    ctx = fx.context(built, tmp_path, hours)
    return ctx, fx.Backend(ctx, **backend)


def pieces(ctx):
    return {k: v["state"] for k, v in read(ctx.root / "status.json")["pieces"].items()}


# Devices.

def test_last_token_builds_its_indices_on_the_hidden_device():
    attention = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    assert torch.equal(gpu38.last_token(hidden, attention), torch.stack([hidden[0, 2], hidden[1, 3]]))
    # A second device without a GPU: the attention mask is on the CPU and the hidden state on ``meta``.
    moved = []

    class Attention(torch.Tensor):
        def to(self, device, *args, **kwargs):
            moved.append(str(device))
            return torch.Tensor.to(self, device, *args, **kwargs)

    out = gpu38.last_token(hidden.to("meta"), attention.as_subclass(Attention))
    assert moved[0] == "meta" and out.device.type == "meta" and out.shape == (2, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a real second device")
def test_last_token_across_real_devices():
    attention = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    expected = torch.stack([hidden[0, 2], hidden[1, 3]])
    assert torch.equal(gpu38.last_token(hidden, attention.cuda()), expected)  # The EXP-039 run-2 layout.
    assert torch.equal(gpu38.last_token(hidden.cuda(), attention).cpu(), expected)


def test_inputs_go_to_the_input_embedding_device():
    class Model:
        def __init__(self, hook=None):
            self.embedding = torch.nn.Embedding(4, 2)
            if hook is not None:
                self.embedding._hf_hook = hook

        def get_input_embeddings(self):
            return self.embedding

    assert str(gpu.input_device(Model())) == "cpu"
    # The accelerate hook decides, not where the weight happens to be stored. GPU index 0 is a valid device.
    assert gpu.input_device(Model(SimpleNamespace(execution_device="meta"))) == "meta"
    assert gpu.input_device(Model(SimpleNamespace(execution_device=0))) == 0
    moved = gpu.to_device({"input_ids": torch.zeros(1, 2), "note": "kept"}, "meta")
    assert moved["input_ids"].device.type == "meta" and moved["note"] == "kept"
    assert gpu.devices_of(moved) == ["meta"]


def test_remote_families_refuse_batches():
    for cls in (gpu.WemmEncoder, gpu.JinaEncoder, gpu.GmeEncoder):
        with pytest.raises(ValueError, match="batch 1"):
            cls.__call__(object.__new__(cls), [None, None])


# Candidates, the decision rule and scheduling.

def test_candidates_use_every_available_arm():
    everything = plan.candidate_set((*plan.BASE, *plan.NEW))
    assert everything["G1"] == ("E1", "E2", "E3", "V1", "V2", "V3", "V4")
    assert everything["G2"] == science.VlmThird(("E1", "E2"), ("E3", "V1", "V2", "V3", "V4"))
    assert everything["G3"] == ("E3", "V1", "V2", "V3", "V4")
    some = plan.candidate_set(("V4", "V1", *plan.BASE))  # The order of the arguments does not matter.
    assert some["G1"] == ("E1", "E2", "E3", "V1", "V4") and some["G3"] == ("E3", "V1", "V4")
    assert tuple(some["G2"]) == ("E1", "E2", "E3", "V1", "V4")
    only = plan.candidate_set(plan.BASE)
    assert only == {"C2": ("E1", "E2", "E3")}
    missing = plan.unavailable(only, {"V1": {"state": "FAILED_OPTIONAL"}})
    assert set(missing) == {"G1", "G2", "G3"} and not any(m["passed"] for m in missing.values())
    with pytest.raises(ValueError, match="mandatory"):
        plan.candidate_set(("E1", "E3", "V1"))


def test_candidate_mix_arithmetic():
    row = {"clip": .2, "siglip2": .2, "clip_large": .2, "E1": .30, "E2": .50, "E3": .60, "V1": .80}
    mixed = science.mix_columns(pd.DataFrame([row]), plan.candidate_set((*plan.BASE, "V1"))).iloc[0]
    assert mixed.fixed == pytest.approx(.2)
    assert mixed.C2 == pytest.approx(.5 * .2 + .5 * (.3 + .5 + .6) / 3, abs=1e-6)
    assert mixed.G1 == pytest.approx(.5 * .2 + .5 * (.3 + .5 + .6 + .8) / 4, abs=1e-6)
    assert mixed.G2 == pytest.approx((.2 + .4 + .7) / 3, abs=1e-6)
    assert mixed.G3 == pytest.approx(.5 * .2 + .5 * .7, abs=1e-6)


def decision_report(**changes):
    values = {"delta": .001, "wins": 3, "full": 0., "ll_full": .001, "ll_filtered": .001, "contrast": .47} | changes

    def comparison(delta, loss):
        return {"pooled_contrast_delta": delta, "log_loss_delta": loss, "fold_wins": values["wins"],
                "fold_deltas": {}, "bootstrap_95": [-.01, .01], "trimmed_contrast_delta": -.01}

    return {"full": {"comparisons": {"G1_minus_C2": comparison(values["full"], values["ll_full"])}},
            "filtered": {"comparisons": {"G1_minus_C2": comparison(values["delta"], values["ll_filtered"])},
                         "systems": {"G1": {"pooled": {"cultural_contrast": values["contrast"]}}}}}


def test_score_first_rule_boundaries(built):
    rule = built["config"]["gate"]
    assert (rule["minimum_fold_wins"], rule["maximum_log_loss_delta"], rule["tie_tolerance"]) == (3, .001, .0005)
    # Exactly on every inclusive bound: accepted, although the interval spans zero and the trim is negative.
    accepted = plan.decide(decision_report(), ["G1"], rule)["G1"]
    assert accepted["status"] == "ACCEPTED" and accepted["report_only"]["filtered_trimmed_delta"] < 0
    for change, check in (({"delta": 0.}, "filtered_gain_positive"), ({"wins": 2}, "filtered_fold_wins"),
                          ({"full": -1e-9}, "full_no_regression"), ({"ll_full": .0010001}, "log_loss_full"),
                          ({"ll_filtered": .0010001}, "log_loss_filtered")):
        rejected = plan.decide(decision_report(**change), ["G1"], rule)["G1"]
        assert rejected["status"] == "REJECTED"
        assert [k for k, ok in rejected["checks"].items() if not ok] == [check]


def test_selection_and_tie_rule():
    def table(**contrasts):
        return {name: {"passed": value is not None, "numbers": {"filtered_contrast": value or .9}}
                for name, value in contrasts.items()}

    assert plan.select(table(G1=.4700, G2=.4710, G3=.4703), .0005) == "G2"  # Clearly the best.
    assert plan.select(table(G1=.4706, G2=.4710, G3=.4709), .0005) == "G1"  # All are close, so the simplest wins.
    assert plan.select(table(G1=.4700, G2=.4710, G3=.4706), .0005) == "G3"  # G3 is simpler than G2.
    assert plan.select(table(G1=None, G2=.4710, G3=None), .0005) == "G2"  # Rejected candidates never win.
    assert plan.select(table(G1=None, G2=None, G3=None), .0005) is None


def test_schedule_runs_singles_in_parallel_and_the_split_arm_alone():
    seconds = {"V1": 100., "V2": 500., "V3": 80., "V4": 60.}
    schedule = plan.extraction_schedule(seconds, {"V2"}, [0, 1])
    assert schedule["queues"] == {"0": {"arms": ["V1"], "seconds": 100.}, "1": {"arms": ["V3", "V4"], "seconds": 140.}}
    assert schedule["exclusive"] == {"V2": 500.} and schedule["seconds"] == 640.
    assert plan.extraction_schedule({}, set(), [0])["seconds"] == 0.


# Key audits.

def test_key_audit_for_every_arm(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    receipts = {arm: worker.key_audit(ctx, arm, backend) for arm in plan.NEW}
    assert all(r["status"] == "PASS" and r["live"] for r in receipts.values())
    assert receipts["V3"]["tied_missing"] == ["lm_head.weight"] and receipts["V3"]["adapter_keys"] == 2
    assert not worker.key_audit(ctx, "V1")["live"]  # Without its environment, only the recorded names are used.


@pytest.mark.parametrize("arm, change, message", [
    ("V1", lambda r: r["class_keys"].append("model.new"), "missing \\['model.new'\\]"),
    ("V4", lambda r: r["class_keys"].remove("visual.b"), "unexpected \\['visual.b'\\]"),
    ("V3", lambda r: r["tied_keys"].clear(), "missing \\['lm_head.weight'\\]"),
    ("V3", lambda r: r["adapter_keys"].pop(), "adapter names differ"),
    ("V1", lambda r: r.update(transformers="9.9"), "recorded with transformers 9.9")])
def test_key_audit_catches_mismatches(built, tmp_path, arm, change, message):
    overlay = tmp_path / "overlay"
    shutil.copytree(built["overlay"], overlay)
    path = overlay / f"keys/{arm}_class_keys.json"
    recorded = read(path)
    change(recorded)
    path.write_text(json.dumps(recorded), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        worker.key_audit(fx.context(built, tmp_path, overlay=overlay), arm)


def test_key_audit_rejects_changed_code_and_a_different_live_class(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    with mock.patch.object(backend, "audit", lambda arm, d: {"class_keys": []}), \
            pytest.raises(ValueError, match="live class audit differs"):
        worker.key_audit(ctx, "V1", backend)
    overlay = tmp_path / "overlay"
    shutil.copytree(built["overlay"], overlay)
    (overlay / "keys/V4/modeling_gme_qwen2vl.py").write_text("import os\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pinned git blob"):
        worker.key_audit(fx.context(built, tmp_path / "b", overlay=overlay), "V4")


def test_jina_adapter_names_and_key_conversion():
    assert gpu.adapter_name("a.q_proj.lora_B.retrieval.weight") == "a.q_proj.lora_B.default.retrieval.weight"
    mapping = fx.CLASSES["V3"]["conversion_mapping"]
    assert gpu.convert_keys(["visual.b", "model.layers.0", "model.visual.c", "other"], mapping) == [
        "model.language_model.layers.0", "model.visual.b", "model.visual.c", "other"]


# Pipeline.

def test_full_run_uses_all_arms_and_no_go_keeps_the_incumbent(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    with mock.patch.object(plan, "select", lambda decisions, tolerance: None):
        decision = worker.run_pipeline(ctx, backend)
    status = read(ctx.root / "status.json")
    assert status["state"] == "COMPLETE" and status["completed_stages"] == list(worker.STAGES)
    assert pieces(ctx) == {arm: "COMPLETE" for arm in plan.NEW}
    assert decision["decision"] == "NO_GO" and "winner's curse" in decision["note"]
    assert sha(ctx.output / "exp041_best_submission.zip") == ctx.refs["exp038_carried_sha256"]["incumbent_zip"]
    validate = read(ctx.root / "validate/validate.json")
    assert {r["status"] for r in (validate["mandatory"] | validate["optional"]).values()} == {"PASS"}
    gates, metrics = read(ctx.root / "p2/gates.json"), read(ctx.root / "p2/metrics.json")
    assert gates["arms"] == [*plan.BASE, *plan.NEW] and set(gates["gates"]) == {"G1", "G2", "G3"}
    assert metrics["gate_reference"].startswith("on-platform C2")
    assert all(c["max_abs_difference"] <= c["threshold"] for c in metrics["c2_replay"])
    diversity = read(ctx.root / "p2/diagnostics.json")["diversity"]["filtered"]
    assert set(diversity["V1"]) == {"centered_residual_r_vs_E3", "centered_residual_r_vs_fixed", "minus_E3"}
    assert set(diversity["E3"]) == {"centered_residual_r_vs_fixed"}
    deltas = pd.read_csv(ctx.root / "p2/language_deltas.csv")
    assert set(deltas.system) == {"G1", "G2", "G3", *plan.NEW}
    scores = read(ctx.root / "development/scores.json")
    archives = scores["archives"]
    assert {*plan.BASE, *plan.NEW, "G1", "G2", "G3", "B2_G1_cscva3", "B2_G2_cscva3", "B2_G3_cscva3",
            "B2_C2_cscva3"} <= set(archives)
    assert {a["eligibility"] for a in archives.values()} == {"UNCONFIRMED_QWEN_ST3"}
    assert set(archives["B2_G1_cscva3"]["flagged_licenses"]) == {"E2", "V3", "V4"}
    assert set(archives["B2_G3_cscva3"]["flagged_licenses"]) == {"V3", "V4"}
    assert archives["V1"]["flagged_licenses"] == {} and archives["B2_C2_cscva3"]["arms"] == list(plan.BASE)
    # Single-GPU arms get one GPU each; V2 gets both, after every single-GPU arm.
    for step in ("bench", "extract"):
        calls = [c for c in backend.calls if c[0] == step]
        assert calls[-1] == (step, "V2", (0, 1))
        assert {len(c[2]) for c in calls[:-1]} == {1} and {c[1] for c in calls[:-1]} == {"V1", "V3", "V4"}


def test_accepted_candidate_becomes_the_best_zip_and_a_rerun_reuses_everything(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    with mock.patch.object(plan, "select", lambda decisions, tolerance: "G3"):
        worker.run_pipeline(ctx, backend)
    selection = read(ctx.root / "selection.json")
    assert selection["decision"] == "ACCEPTED" and selection["submission"] == "B2_G3_cscva3"
    assert selection["arms"] == ["E3", *plan.NEW] and set(selection["flagged_licenses"]) == {"V3", "V4"}
    assert "NON-COMMERCIAL" not in json.dumps(selection["flagged_licenses"])  # Names only; the text is in the config.
    best = sha(ctx.output / "exp041_best_submission.zip")
    assert best == read(ctx.root / "development/scores.json")["archives"]["B2_G3_cscva3"]["sha256"]
    again = fx.Backend(fx.context(built, tmp_path))
    worker.run_pipeline(again.ctx, again)
    assert again.calls == [] and sha(ctx.output / "exp041_best_submission.zip") == best


@pytest.mark.parametrize("step", ["probe", "audit", "fetch", "bench", "extract"])
def test_one_failing_arm_never_stops_the_others(built, tmp_path, step):
    ctx, backend = run(built, tmp_path, fail={(step, "V3"): OSError(f"{step} broke")})
    decision = worker.run_pipeline(ctx, backend)
    assert pieces(ctx) == {"V1": "COMPLETE", "V2": "COMPLETE", "V3": "FAILED_OPTIONAL", "V4": "COMPLETE"}
    assert f"{step} broke" in decision["pieces"]["V3"]["reason"] and backend.cancels == 0
    assert read(ctx.root / "p2/gates.json")["arms"] == [*plan.BASE, "V1", "V2", "V4"]
    archives = read(ctx.root / "development/scores.json")["archives"]
    assert "V3" not in archives and archives["G1"]["arms"] == [*plan.BASE, "V1", "V2", "V4"]


def test_every_arm_failing_still_reports_no_go(built, tmp_path):
    ctx, backend = run(built, tmp_path, fail={("probe", arm): RuntimeError("no environment") for arm in plan.NEW})
    decision = worker.run_pipeline(ctx, backend)
    assert decision["decision"] == "NO_GO" and {g["status"] for g in decision["gates"].values()} == {"NOT_AVAILABLE"}
    assert sha(ctx.output / "exp041_best_submission.zip") == ctx.refs["exp038_carried_sha256"]["incumbent_zip"]


@pytest.mark.parametrize("bench, message", [
    ({"max_abs_difference": .01}, "two passes differ"), ({"max_abs_difference": float("nan")}, "two passes differ"),
    ({"width": 3}, "width 3"), ({"peak_memory": {"0": {"allocated_bytes": 4e9}}}, "not on exactly its 2 GPU")])
def test_a_bad_benchmark_disables_only_its_arm(built, tmp_path, bench, message):
    ctx, backend = run(built, tmp_path, bench={"V2": bench})
    ctx.root.mkdir(parents=True)
    validate = {"arms": {arm: {"state": "READY"} for arm in plan.NEW}, "gpus": [0, 1]}
    measured = worker.benchmark_arms(ctx, backend, worker.r38.Status(ctx), validate)
    assert message in measured["V2"]["failed"] and not [a for a in ("V1", "V3", "V4") if "failed" in measured[a]]


def test_v2_needs_two_gpus(built, tmp_path):
    ctx, backend = run(built, tmp_path, gpu_count=1)
    worker.run_pipeline(ctx, backend)
    assert pieces(ctx)["V2"] == "FAILED_OPTIONAL" and pieces(ctx)["V4"] == "COMPLETE"
    assert {c[2] for c in backend.calls if c[0] == "extract"} == {(0,)}


def test_an_arm_whose_ridge_fails_is_dropped_from_p2(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    original = science.fit_arm

    def fit(arm, *args):
        if arm == "V1":
            raise RuntimeError("Head did not converge")
        return original(arm, *args)

    with mock.patch.object(science, "fit_arm", fit):
        worker.run_pipeline(ctx, backend)
    assert pieces(ctx)["V1"] == "FAILED_OPTIONAL"
    assert read(ctx.root / "p2/gates.json")["arms"] == [*plan.BASE, "V2", "V3", "V4"]


def test_a_deployment_fit_failure_never_deploys_another_candidate(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    original = worker.r39.c2_development

    def development(ctx_, features, arms=plan.BASE, candidates=None):
        if "V1" in arms:
            raise science.ArmFitError("V1", RuntimeError("Head did not converge"))
        return original(ctx_, features, arms, candidates)

    with mock.patch.object(worker.r39, "c2_development", development), \
            mock.patch.object(plan, "select", lambda decisions, tolerance: "G1"):
        decision = worker.run_pipeline(ctx, backend)
    assert decision["decision"] == "NO_GO" and "DEPLOYMENT_FIT_FAILED V1" in decision["reason"]
    assert "G1" not in read(ctx.root / "development/scores.json")["archives"]
    assert sha(ctx.output / "exp041_best_submission.zip") == ctx.refs["exp038_carried_sha256"]["incumbent_zip"]


def test_a_base_arm_failure_stops_the_run(built, tmp_path):
    ctx, backend = run(built, tmp_path)
    ctx.config["references"] = ctx.config["references"] | {"training_pair_sha256": "c" * 63}
    with pytest.raises(worker.ValidationFailed) as error:
        worker.run_pipeline(ctx, backend)
    assert [f for f in error.value.failures if f.startswith("pin_formats")]
    # The arm checks still ran, so everything is reported in one pass.
    assert set(read(ctx.root / "validate_failures.json")["optional"]) >= {"V1_key_audit", "V4_snapshot"}


def test_forecast_over_the_session_stops_before_extraction(built, tmp_path):
    ctx, backend = run(built, tmp_path, rate=1e-4)
    decision = worker.run_pipeline(ctx, backend)
    assert decision["decision"] == "NO_GO" and "FORECAST_EXCEEDS_ALLOWANCE" in decision["reason"]
    assert not [c for c in backend.calls if c[0] == "extract"]
    assert read(ctx.root / "budget_plan.json")["fits"] is False and set(pieces(ctx).values()) == {"NOT_RUN"}


def test_a_session_timeout_is_resumable_and_never_drops_an_arm(built, tmp_path):
    ctx, backend = run(built, tmp_path, fail={("extract", "V4"): TimeoutError("session allowance")})
    with pytest.raises(TimeoutError):
        worker.run_pipeline(ctx, backend)
    assert read(ctx.root / "status.json")["state"] == "RESUMABLE_STOP" and not (ctx.root / "p2").exists()
    assert pieces(ctx).get("V4") is None and not [c for c in backend.calls if c[:2] == ("extract", "V2")]
    again = fx.Backend(fx.context(built, tmp_path))
    worker.run_pipeline(again.ctx, again)
    assert pieces(again.ctx) == {arm: "COMPLETE" for arm in plan.NEW}
    extracted = {c[1] for c in again.calls if c[0] == "extract"}
    assert {"V2", "V4"} <= extracted and not extracted & {c[1] for c in backend.calls
                                                          if c[0] == "extract" and c[1] != "V4"}


def test_smoke_covers_every_arm_and_writes_no_submission(built, tmp_path):
    ctx, backend = run(built, tmp_path, fail={("bench", "V1"): RuntimeError("CUDA out of memory")})
    worker.run_pipeline(ctx, backend, smoke=True)
    smoke = read(ctx.output / "exp041_smoke.json")
    assert not list(ctx.output.rglob("*.zip")) and not (ctx.output / "exp041_SUCCESS.json").exists()
    assert read(ctx.root / "status.json")["state"] == "SMOKE_COMPLETE" and smoke["submission_produced"] is False
    assert smoke["validate"]["r0_replay"] == smoke["validate"]["c2_replay"] == "PASS"
    assert smoke["arms"]["V1"]["state"] == "FAILED_OPTIONAL" and "out of memory" in smoke["arms"]["V1"]["reason"]
    assert {a for a, s in smoke["arms"].items() if s["state"] == "PASS"} == {"V2", "V3", "V4"}
    assert smoke["evaluation_day"]["images"] == 342
    assert smoke["evaluation_day"]["arms"]["V2"]["seconds"] == pytest.approx(1 + 342 / 50)
    assert smoke["evaluation_day"]["total_seconds"] == pytest.approx(3 * (1 + 342 / 50))
    assert smoke["forecast"]["fits_session"] and smoke["forecast"]["schedule"]["exclusive"]
    assert not [c for c in backend.calls if c[0] == "extract"]


def test_an_error_while_recording_results_stops_the_children(built, tmp_path):
    ctx, backend = run(built, tmp_path)

    def done(arm, result, error):
        raise ValueError("disk full")

    with pytest.raises(ValueError, match="disk full"):
        worker.run_arms(ctx, backend, ["V1", "V3"], [0, 1], lambda arm, gpus: None, done)
    assert backend.cancels == 1 and not [t for t in threading.enumerate() if "worker" in t.name]


def test_clean_unsealed_keeps_sealed_chunks_and_progress_skips_unsealed(built, tmp_path):
    ctx, _ = run(built, tmp_path)
    arm = ctx.root / "features/V1"
    for name, done in (("0000000", True), ("0000064", False)):
        (arm / "chunks" / name).mkdir(parents=True)
        (arm / "chunks" / name / "features.npz").write_bytes(b"x")
        if done:
            (arm / "chunks" / name / "seal.json").write_text("{}", encoding="utf-8")
    (ctx.root / "status.json").write_text("{}", encoding="utf-8")
    worker.progress_snapshot(ctx)
    with ZipFile(ctx.output / "exp041_progress.zip") as z:
        names = z.namelist()
    assert any("0000000/features.npz" in n for n in names) and not any("0000064" in n for n in names)
    (arm / "features.tmp.npz").write_bytes(b"half")
    worker.clean_unsealed(arm)
    assert [p.name for p in (arm / "chunks").iterdir()] == ["0000000"] and not (arm / "features.tmp.npz").exists()
    shutil.rmtree(arm / "chunks")
    (arm / "features.npz").write_bytes(b"no seal")
    worker.clean_unsealed(arm)
    assert not arm.exists()


# The real Backend: interpreters and the snapshot store.

def real_backend(built, tmp_path, interpreters=None):
    ctx = fx.context(built, tmp_path, interpreters=interpreters)
    ctx.root.mkdir(parents=True)
    return ctx, worker.Backend(ctx)


def test_each_arm_runs_in_its_own_interpreter(built, tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "must-not-leak")
    table = {"v1": {"python": sys.executable, "env": {"PYTHONPATH": "only-v1"}}, "v3": {"error": "build failed"}}
    ctx, backend = real_backend(built, tmp_path, table)
    python, env = backend.environment("V1", (1,))
    assert python == sys.executable and env["PYTHONPATH"] == "only-v1" and env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["HF_HUB_OFFLINE"] == "1" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    main, main_env = backend.environment("V2", (0, 1))  # V2 uses the main interpreter.
    assert main == sys.executable and "PYTHONPATH" not in main_env and main_env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert env["HF_MODULES_CACHE"] != main_env["HF_MODULES_CACHE"]  # Remote code copies are never shared.
    with pytest.raises(RuntimeError, match="v3 interpreter is unavailable: build failed"):
        backend.environment("V3", (0,))
    with pytest.raises(RuntimeError, match="v4 interpreter is unavailable: not built"):
        backend.probe("V4", ["numpy"])
    found = backend.probe("V1", ["numpy", "no-such-package"])  # A real child process.
    assert found["packages"] == {"numpy": np.__version__, "no-such-package": None}
    assert Path(found["executable"]) == Path(sys.executable) and not backend.children
    with pytest.raises(RuntimeError, match="interpreter differs from its lock"):
        worker.environment_check(ctx, SimpleNamespace(probe=lambda arm, names: found | {"packages": {}}), "V1", [0])


def test_a_child_limit_is_an_arm_failure_but_the_session_deadline_is_not(built, tmp_path):
    ctx, backend = real_backend(built, tmp_path)
    with mock.patch.object(worker.r40, "run_child", side_effect=TimeoutError("stopped")):
        with pytest.raises(RuntimeError, match="exceeded its 5s limit"):
            backend.child("probe", "V2", {}, (), time.time() + 1000, limit=5)
        with pytest.raises(TimeoutError):
            backend.child("extract", "V2", {}, (), time.time() + 1000)


def test_snapshot_store_evicts_only_idle_scratch_snapshots(built, tmp_path, monkeypatch):
    ctx, backend = real_backend(built, tmp_path)
    scratch, mine = tmp_path / "scratch", tmp_path / "my_cache"
    monkeypatch.setenv("EXP041_SCRATCH_HF", str(scratch))
    fetched = []

    def fetch(spec, local=None):
        arm = next(a for a in plan.NEW if ctx.config["arms"][a]["model"] == spec["model"])
        fetched.append(arm)
        root = mine if arm == "V4" else scratch / "hub"  # V4 stands for a cache the launcher does not own.
        folder = root / f"models--org--{arm}/snapshots/{'d' * 40}"
        folder.mkdir(parents=True, exist_ok=True)
        return folder, {}

    free = [10 ** 12]
    monkeypatch.setattr(gpu38, "fetch_snapshot", fetch)
    monkeypatch.setattr(worker.shutil, "disk_usage", lambda path: SimpleNamespace(free=free[0]))
    removed, real = [], shutil.rmtree

    def rmtree(path, *args, **kwargs):
        removed.append(Path(path).name)
        free[0] += 10 ** 12
        real(path, *args, **kwargs)

    monkeypatch.setattr(worker.shutil, "rmtree", rmtree)
    for arm in ("V1", "V4"):
        with backend.using(arm) as path:
            assert Path(path).is_dir()
    free[0] = 0
    with backend.using("V1"), pytest.raises(RuntimeError, match="DISK: V3"):
        with backend.using("V3"):  # V1 is in use and V4 is not ours, so there is nothing to evict.
            pass
    assert removed == [] and (mine / "models--org--V4").is_dir()
    with backend.using("V3"):  # V1 is idle now.
        pass
    assert removed == ["models--org--V1"] and "V1" not in ctx.models and backend.in_use["V3"] == 0
    with backend.using("V1"):  # Fetched again when it is needed.
        pass
    assert fetched == ["V1", "V4", "V3", "V1"]
    monkeypatch.delenv("EXP041_SCRATCH_HF")
    free[0] = 0
    backend.make_room("V2")  # Outside the launcher nothing is ever evicted.
    assert removed == ["models--org--V1"]


def test_a_network_timeout_is_an_arm_failure(built, tmp_path, monkeypatch):
    _, backend = real_backend(built, tmp_path)
    monkeypatch.setattr(gpu38, "fetch_snapshot", mock.Mock(side_effect=TimeoutError("read timed out")))
    with pytest.raises(RuntimeError, match="V1 snapshot: TimeoutError"):
        with backend.using("V1"):
            pass


def test_child_visible_gpu_count_is_checked():
    import exp041_child

    with mock.patch.object(torch.cuda, "device_count", return_value=1), \
            pytest.raises(RuntimeError, match="exactly 2 visible"):
        exp041_child.load({"arm": "V2", "gpus": 2})


# Launcher, entrypoint dry run, packaging, notebook and deployment.

def test_launcher_isolates_a_failed_environment(built):
    import exp041_kaggle

    builds = []

    def build(uv, venv, locks, deadline, log, env):
        builds.append((venv.name, [p.name for p in locks]))
        if venv.name == "venv_v3":
            raise RuntimeError("uv exited with status 1")
        return venv / "bin/python"

    table = exp041_kaggle.arm_interpreters(built["config"], "uv", Path("/s"), Path("/r"), 0, None, {}, build=build)
    assert builds == [(f"venv_{n}", [f"requirements-exp041-{n}-kaggle.lock.txt"]) for n in ("v1", "v3", "v4")]
    assert "uv exited" in table["v3"]["error"] and set(table["v1"]) == set(table["v4"]) == {"python"}

    def timeout(*args):
        raise TimeoutError("setup")

    with pytest.raises(TimeoutError):  # The session allowance itself is never an arm failure.
        exp041_kaggle.arm_interpreters(built["config"], "uv", Path("/s"), Path("/r"), 0, None, {}, build=timeout)
    environment = exp041_kaggle.environment(Path("/kaggle/temp/exp041"))
    assert environment["EXP041_SCRATCH_HF"] == environment["HF_HOME"] and "PYTHONPATH" not in environment


def dry_args(built, output):
    return argparse.Namespace(base=built["base"], overlay=built["mounted"], output=output, base_sha=built["base_sha"],
                              overlay_sha=built["overlay_sha"], started=time.time(), hours=10.5, resume=None,
                              interpreters=None, smoke=False, entrypoint_dry_run=True)


def patched_configs(built):
    return mock.patch.object(worker, "configs", lambda: (built["config"], built["track1"], built["neighborhood"]))


def test_entrypoint_dry_run_uses_the_real_backend_and_routes_every_arm(built, tmp_path):
    with patched_configs(built):
        receipt = worker.run(dry_args(built, tmp_path / "dry"))
    assert receipt["status"] == "PASS" and receipt["backend_class"] == "run_exp041.Backend"
    assert receipt["stages_completed"] == ["Setup", "Validate", "Smoke", "Benchmark"] and receipt["gpus"] == [0, 1]
    assert {(c["arm"], c["environment"]) for c in receipt["child_calls"]} == {
        ("V1", "v1"), ("V2", "main"), ("V3", "v3"), ("V4", "v4")}
    assert {c["visible_devices"] for c in receipt["child_calls"]
            if c["arm"] == "V2" and c["command"] == "bench"} == {"0,1"}
    assert {c["offline"] for c in receipt["child_calls"]} == {"1"}
    assert len({c["pid"] for c in receipt["child_calls"]}) > 1  # Real subprocesses.
    assert set(receipt["stubs"]) == {"nvidia-smi", "fetch_snapshot", "package_version"}


def test_entrypoint_dry_run_catches_an_unbound_backend_call_and_wrong_routing(built, tmp_path):
    def unbound(self):  # The EXP-040 patch-1 bug.
        return worker.r39.Backend.runtime(self)

    with patched_configs(built), mock.patch.object(worker.Backend, "runtime", unbound), \
            pytest.raises(TypeError, match="super"):
        worker.run(dry_args(built, tmp_path / "a"))
    real = worker.Backend.environment

    def misrouted(self, arm, gpus):
        return real(self, "V1" if arm == "V4" else arm, gpus)

    with patched_configs(built), mock.patch.object(worker.Backend, "environment", misrouted), \
            pytest.raises(RuntimeError, match="V4"):
        worker.run(dry_args(built, tmp_path / "b"))


def test_cpu_validate_fails_hard_on_a_bad_arm_audit(built, tmp_path):
    args = argparse.Namespace(base=built["base"], overlay=built["mounted"], output=tmp_path / "ok",
                              base_sha=built["base_sha"], overlay_sha=built["overlay_sha"], interpreters=None)
    with patched_configs(built):
        assert worker.cpu_validate(args) == 0
        summary = read(tmp_path / "ok/cpu_validate.json")["summary"]
        assert summary["status"] == "PASS" and {r["status"] for r in summary["key_audit"].values()} == {"PASS"}
        args.output = tmp_path / "bad"
        with mock.patch.object(worker, "key_audit", side_effect=ValueError("mismatch")):
            assert worker.cpu_validate(args) == 1


def test_packager_refuses_bad_members_and_survives_recursive_expansion(built, tmp_path):
    import build_exp041_notebook
    import package_exp041

    with pytest.raises(ValueError, match="must not be archives"):
        io38.refuse_archives({"exp038/features/E3/features.npz": b"PK\x03\x04"})
    stored = [p for p in built["mounted"].rglob("*") if p.is_file()]
    assert stored and not [p for p in stored if io38.archive_like(p.name, p.read_bytes())]
    assert not [n for n in built["members"] if n.startswith("keys/E") or "run_exp040" in n]
    pins = tmp_path / "pins"
    shutil.copytree(built["pins"], pins)
    (pins / "V1/files/modeling_wemm_embedding.py").write_bytes(b"changed")
    with pytest.raises(ValueError, match="pinned git blob"):
        package_exp041.audit_members(pins, built["config"])
    changed = json.loads(json.dumps(built["config"]))
    changed["arms"]["V4"]["revision"] = "0" * 40
    with pytest.raises(ValueError, match="V4 pins differ"):
        package_exp041.audit_members(built["pins"], changed)
    changed["arms"]["V4"]["weights_sha256"] = {"model.safetensors": "e" * 63}
    with pytest.raises(ValueError):
        io38.check_config_pins(changed)
    archive = fx40.zip_dir(built["mounted"], tmp_path / "upload/exp041_inputs.zip", "exp041_inputs/")
    mount = tmp_path / "input/datasets/o/exp041-inputs"
    with ZipFile(archive) as z:
        z.extractall(mount)
    scope = {}
    exec(build_exp041_notebook.DEFS, scope)
    for where in (tmp_path / "input", tmp_path / "upload"):
        root, _ = scope["locate"](where, tmp_path / f"w_{where.name}", "exp041_manifest.json", built["overlay_sha"],
                                  "exp041_inputs.zip", sha(archive), "exp041_inputs")
        restored = io38.restore_overlay(root, built["overlay_sha"], built["base_sha"], tmp_path / f"r_{where.name}",
                                        manifest_name="exp041_manifest.json")
        for name in ("exp038/incumbent_submission.zip", "exp038/features/E3/features.npz", "keys/V3/config.json",
                     "licenses/V3_LICENSE.txt"):
            assert (restored / name).read_bytes() == built["members"][name]


def test_notebook_and_launcher_template():
    import build_exp041_notebook

    notebook = build_exp041_notebook.build({"source": "s", "base_manifest_sha256": "a" * 64,
                                            "base_zip_sha256": "b" * 64, "manifest_sha256": "c" * 64,
                                            "archive_sha256": "d" * 64})
    cells = ["".join(c["source"]) for c in notebook["cells"]]
    text = "".join(cells)
    assert "SMOKE_ONLY = True" in text and 'command.append("--smoke")' in text and "AUTHORIZE_RUN = False" in text
    assert "exp040" not in text and "E3_SNAPSHOT" not in text
    for cell, source in zip(notebook["cells"], cells):
        if cell["cell_type"] == "code":
            compile(source, "cell", "exec")
    launcher = (ROOT / "scripts/exp041_kaggle.py").read_text(encoding="utf-8")
    assert "google.colab" not in launcher and "exp040" not in launcher and '"--interpreters"' in launcher


def test_committed_config_matches_its_locks_and_protocol():
    import make_exp041_config

    config = read(ROOT / "configs/exp041.json")
    io38.check_config_pins(config)
    assert config["environments"] == make_exp041_config.environments()
    versions = {n: e["packages"]["transformers"] for n, e in config["environments"].items()}
    assert versions == {"main": "4.57.6", "v1": "5.2.0", "v3": "4.52.4", "v4": "4.51.3"}
    assert {e["packages"]["torch"] for e in config["environments"].values()} == {"2.7.1+cu126"}
    arms = config["arms"]
    assert arms["V2"]["revision"] == "2c4565515e0f265c6511776e7193b22c0968ddc7"
    assert {a: arms[a]["placement"] for a in plan.NEW} == {"V1": "single", "V2": "two_gpu", "V3": "single",
                                                          "V4": "single"}
    assert {arms[a]["dtype"] for a in plan.NEW} == {"float16"}
    assert "FOR NON-COMMERCIAL PURPOSES ONLY" in arms["V3"]["license_verbatim"]
    assert "Built with GME" in arms["V4"]["license_statement_verbatim"]
    assert set(plan.licenses(config, arms)) == {"E2", "V3", "V4"}
    e3 = arms["E3"]
    assert all(arms["V2"][k] == e3[k] for k in ("instruction", "min_pixels", "max_pixels", "max_length"))


def test_deployment_reproduces_development_for_the_selected_candidate(built, tmp_path):
    import deploy_exp041

    ctx, backend = run(built, tmp_path)
    with mock.patch.object(plan, "select", lambda decisions, tolerance: "G2"):
        worker.run_pipeline(ctx, backend)
    deploy_exp041.prepare(argparse.Namespace(results=ctx.output / "exp041_results.zip", output=tmp_path / "bundle",
                                             identity=ctx.overlay_sha))
    dev = worker.r38.population(ctx)["dev"]
    features = worker.features_for(ctx, (*plan.BASE, *plan.NEW))
    names = sorted(dev.painting.unique())
    saved = tmp_path / "features.npz"
    np.savez(saved, paintings=np.asarray(names, dtype=str),
             **{n: f.loc[names].to_numpy() for n, f in features.items()})
    cscva, c6 = worker.r39.components(ctx)
    archives = {n: io38.write_submission(science.canonical(f, dev), dev, tmp_path / "components", n)
                for n, f in (("cscva", cscva), ("c6", c6))}
    args = argparse.Namespace(bundle=tmp_path / "bundle", input=tmp_path / "input.csv", images=tmp_path,
                              output=tmp_path / "out", cscva=[archives["cscva"]], c6=archives["c6"], features=saved,
                              selected_only=True, interpreters=None)
    with mock.patch.object(deploy_exp041, "read_input", lambda path, languages: dev), \
            mock.patch.object(deploy_exp041, "sha", lambda path: "0" * 64 if path == args.input else sha(path)):
        deploy_exp041.infer(args)
    receipt = read(args.output / "inference_receipt.json")
    assert receipt["arms_extracted"] == [*plan.BASE, *plan.NEW]
    assert set(receipt["archives"]["B2_G2_cscva3"]["flagged_licenses"]) == {"E2", "V3", "V4"}
    assert not [n for n in receipt["archives"] if "G1" in n or "G3" in n]
    mine = submission.validate_archive(args.output / "exp041_best_submission.zip", dev)
    expected = submission.validate_archive(ctx.output / "exp041_best_submission.zip", dev)
    assert np.abs(mine.p_positive - expected.p_positive).max() <= 2e-6


def test_deployment_extracts_arms_through_the_worker_backend(built, tmp_path, monkeypatch):
    import deploy_exp041

    calls = []

    def extract(self, arm, items, folder, identity, deadline, gpus):
        calls.append((arm, tuple(gpus)))
        io38.save_features(folder, [i[0] for i in items], np.eye(len(items), 4, dtype=np.float32) + 1, identity)

    monkeypatch.setattr(worker.Backend, "gpus", lambda self: [0, 1])
    monkeypatch.setattr(worker.Backend, "extract", extract)
    monkeypatch.setattr(worker, "environment_check", lambda *args: None)
    out = deploy_exp041.extract_new(["V4", "V2"], [("a", "a.jpg"), ("b", "b.jpg")], built["config"], {}, {}, tmp_path,
                                    {"deploy": "x"})
    assert calls == [("V4", (0,)), ("V2", (0, 1))] and out["V2"][0].shape == (2, 4)
