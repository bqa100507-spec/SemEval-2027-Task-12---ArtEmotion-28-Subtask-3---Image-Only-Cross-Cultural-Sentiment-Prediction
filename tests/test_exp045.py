"""CPU/synthetic tests for EXP-045 (GPU children are the entrypoint dry run's fakes; no downloads)."""

import argparse
import json
import shutil
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

import exp039_fixture as fx39  # noqa: E402
import exp045_fixture as fx  # noqa: E402
import run_exp045 as worker  # noqa: E402
from st3 import data  # noqa: E402
from st3 import exp045 as plan  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402


@pytest.fixture(autouse=True)
def class_keys(monkeypatch):
    from st3 import key_audit

    monkeypatch.setattr(key_audit, "qwen_class_keys", fx39.fake_class_keys)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from st3 import key_audit

    with mock.patch.object(key_audit, "qwen_class_keys", fx39.fake_class_keys):
        return fx.build(tmp_path_factory.mktemp("exp045"))


@pytest.fixture(scope="module")
def full(built, tmp_path_factory):
    from st3 import key_audit

    with mock.patch.object(key_audit, "qwen_class_keys", fx39.fake_class_keys):
        return fx.run(built, tmp_path_factory.mktemp("full"))


# Training population.

def inputs(built):
    base = built["base"]
    train = pd.read_csv(base / "training/annotations.csv", dtype=str, keep_default_na=False)
    return train, data.read_dev_input(base), built["val"].copy(), pd.read_csv(base / "scoring/dev_gold.csv")


def test_population_counts_and_official_votes(built):
    train, dev, val, gold = inputs(built)
    pop = plan.population(train, dev, val, gold)
    assert pop.summary["train_paintings"] == train.painting.nunique()
    assert pop.summary["val_paintings"] == dev.painting.nunique()
    assert pop.summary["val_pairs"] == len(dev)
    assert not pop.pairs[KEYS].duplicated().any() and pop.pairs.n.ge(5).all()
    mine = pop.pairs.loc[pop.pairs.origin.eq("val")].merge(gold, on=KEYS, suffixes=("", "_gold"))
    assert len(mine) == len(gold) and mine.k.eq(mine.k_gold).all() and mine.n.eq(mine.n_gold).all()
    alone = plan.population(train, dev)
    kept = pop.pairs.loc[pop.pairs.origin.eq("train"), [*KEYS, "k", "n"]].reset_index(drop=True)
    assert alone.pairs[[*KEYS, "k", "n"]].equals(kept)


def test_population_rejects_overlap_and_unofficial_votes(built):
    train, dev, val, gold = inputs(built)
    with pytest.raises(ValueError, match="official val split"):
        plan.population(train, dev, val.assign(split="external"), gold)
    with pytest.raises(ValueError, match="non-training split"):
        plan.population(pd.concat([train, val]), dev, val, gold)
    fewer = val.drop(val.index[val.emotion.ne("other")][0])
    with pytest.raises(ValueError):
        plan.population(train, dev, fewer, gold)
    overlap = pd.concat([train, val.assign(split="train")], ignore_index=True)
    with pytest.raises(ValueError):
        plan.population(overlap, dev, val, gold)
    with pytest.raises(ValueError, match="overlaps Development"):
        plan.population(overlap, dev)
    renamed = train.assign(image_name=train.image_name.where(train.painting.ne(train.painting.iloc[0]),
                                                             val.image_name.iloc[0]))
    with pytest.raises(ValueError):
        plan.population(renamed, dev, val, gold)
    names = set(train.image_name) | set(val.image_name)
    content = {n: n for n in names} | {val.image_name.iloc[0]: train.image_name.iloc[0]}
    with pytest.raises(ValueError, match="image contents"):
        plan.population(train, dev, val, gold, content)
    with pytest.raises(ValueError, match="differs from the expected"):
        plan.population(train, dev, val, gold, expected={"paintings": 1656})


def test_val_caption_rule(built):
    _, dev, val, gold = inputs(built)
    pairs = plan.validation_rows(val, dev, gold)
    assert plan.caption_decision(val, pairs)["case"] == "INCLUDED"
    masked = plan.caption_decision(val.assign(caption=" "), pairs)
    assert masked["case"] == "MASKED" and masked["val_caption_rows"] == 0
    rows = plan.caption_rows(val, pairs[KEYS])
    assert not rows.empty and len(rows) == val.emotion.ne("other").sum()  # the ambiguous label has no polarity
    nul = val.assign(caption=val.caption.where(val.index != 0, "a\x00b"))
    assert len(plan.caption_rows(nul, pairs[KEYS])) == len(rows) - 1


def test_population_leakage_receipt(built):
    pop = plan.population(*inputs(built))
    names = sorted(pop.pairs.painting.unique())
    assert plan.population_leakage(pop, names, len(pop.pairs))["sampler_paintings"] == len(names)
    with pytest.raises(ValueError, match="sampler"):
        plan.population_leakage(pop, names[1:], len(pop.pairs))
    with pytest.raises(ValueError, match="not aligned"):
        plan.population_leakage(pop, names, len(pop.pairs) - 1)


def test_committed_config():
    config = read(ROOT / "configs/exp045.json")
    old = read(ROOT / "configs/exp044.json")
    assert config["final"]["weights"] == {"K1": .8, "C6": .2}
    assert config["c6"]["stops"] == {"A": 4, "B": 6, "C": 6} == old["oof"]["c6_stops"]
    tv, alone = config["population"]["trainval"], config["population"]["trainonly"]
    assert (tv["paintings"], tv["train_paintings"], tv["val_paintings"]) == (1656, 1571, 85)
    assert (alone["paintings"], alone["pairs"], tv["pairs"]) == (1571, 16019, 16868)
    assert config["captions"]["val"]["case"] == "INCLUDED"
    assert (config["replay"]["maximum_abs_difference"], config["replay"]["maximum_contrast_difference"]) == (1e-4, 5e-4)
    assert (config["rehearsal"]["maximum_abs_difference"], config["rehearsal"]["maximum_contrast_difference"]) == (
        .002917, 1e-4)
    for key in ("arms", "mix", "blends", "worker_pins", "test_like_excluded"):  # nothing tuned
        assert config[key] == old[key], key
    assert config["snapshots"]["QWEN4B"] == old["snapshots"]["QWEN4B"]
    assert config["reuse"]["exp044"]["best_sha256"].startswith("61246ae3")


# Replays and the composition rule.

def frames(values):
    return pd.DataFrame({"painting": [f"p{i}" for i in range(len(values))], "language": "Thai", "p_positive": values})


def test_c6_replay_tolerance():
    rule = read(ROOT / "configs/exp045.json")["replay"]
    old = frames([.2, .5, .8])

    def verdict(new, contrast=0.):
        r = plan.compare_replay(frames(new), old, {"replay": .4 + contrast, "archived": .4}, rule)
        return r["verdict"], r["kind"]

    assert verdict([.2, .5, .8]) == ("PASS", "bitwise")
    assert verdict([.2001, .5, .8], 5e-4 - 1e-9) == ("PASS", "within_tolerance")
    assert verdict([.2002, .5, .8]) == ("FAIL", "outside_tolerance")
    assert verdict([.2001, .5, .8], 6e-4) == ("FAIL", "outside_tolerance")
    with pytest.raises(ValueError, match="different pairs"):
        plan.compare_replay(old.iloc[::-1], old, {"replay": .4, "archived": .4}, rule)


def test_composition_rule():
    ok, bad = {"verdict": "PASS"}, {"verdict": "FAIL"}
    assert plan.composition(True, ok) == {"case": "K1_TV+C6_TV", "primary_c6": "trainval", "flags": []}
    for choice in (plan.composition(True, bad), plan.composition(True, None), plan.composition(True, ok, "OOM")):
        assert choice["primary_c6"] == "trainonly" and choice["flags"] == ["the C6 refit is not trusted"]
    with pytest.raises(ValueError, match="stops before export"):
        plan.composition(False, ok)


def test_k1_trainonly_replay_is_exact(built, full):
    ctx, _, _ = full
    result = read(ctx.root / "validate/validate.json")["k1_trainonly_replay"]["result"]
    assert result["exact"] and {c["check"].split()[-1] for c in result["checks"]} == {"V2", "K1_mix", "K1"}


def test_an_inexact_k1_replay_stops_on_linux(built, tmp_path):
    ctx = fx.context(built, tmp_path)
    backend = fx.Backend(ctx)
    real = worker.k1_predict

    def shifted(*args, **kwargs):
        frame = real(*args, **kwargs)
        return frame.assign(K1=(frame.K1 + 1e-6).round(6))

    with mock.patch.object(worker, "k1_predict", shifted), \
            mock.patch.object(worker.r42, "on_kaggle", lambda: True), \
            pytest.raises(worker.ValidationFailed, match="not exact"):
        worker.run_pipeline(ctx, backend)
    assert not backend.jobs and not list(ctx.output.glob("*submission*"))


# Full run.

def test_full_run(built, full):
    ctx, backend, decision = full
    status = read(ctx.root / "status.json")
    assert status["state"] == "COMPLETE" and status["completed_stages"] == list(worker.STAGES)
    assert {(c, label): gpu for c, label, gpu in backend.jobs if c != "c6_infer"} == {
        ("c6_full", plan.REPLAY): 0, ("captions", plan.CAPTIONS): 1, ("c6_full", plan.TRAINVAL): 1}
    best = ctx.output / "exp045_best_submission.zip"
    assert best.read_bytes() == built["best44"].read_bytes()  # final_trainonly is R1, byte for byte
    assert (ctx.output / "exp045_final_trainonly_submission.zip").read_bytes() == best.read_bytes()
    assert not (ctx.output / "exp045_final_trainval_submission.zip").exists()
    compose = read(ctx.root / "compose/compose.json")
    assert compose["c6_replay"]["kind"] == "bitwise" and compose["composition"]["primary_c6"] == "trainval"
    sanity = compose["sanity"]
    assert {plan.PRIMARY, plan.FALLBACK} <= set(sanity["development_in_sample_scores"])
    assert set(sanity["c6_training_losses"]) == {plan.REPLAY, plan.TRAINVAL}
    assert -1 <= sanity["correlation_primary_fallback"] <= 1
    table = pd.read_csv(ctx.root / "compose/development_predictions.csv")
    k1, c6 = table.K1_trainval, table[plan.TRAINVAL]
    assert np.allclose(table[plan.PRIMARY], (.8 * k1 + .2 * c6).round(6), atol=1.01e-6)
    rehearsal = read(ctx.root / "rehearsal/rehearsal.json")
    assert rehearsal["verdict"] == "REHEARSAL_PASS" and rehearsal["max_abs_difference"] == 0
    assert rehearsal["input"]["decoy_images"] == 3 and rehearsal["input"]["missing_language_pairs"] > 0
    assert rehearsal["january_budget"]["evaluation_day_images"] == 342
    assert decision["decision"] == "NO_SELECTION"


def test_trainval_bank_holds_the_val_paintings(built, full):
    ctx, _, _ = full
    dev = set(worker.dev_pairs(ctx).painting)
    for name, expected in (("trainval", True), ("trainonly", False)):
        with np.load(ctx.root / "k1" / name / "bundle/banks.npz") as banks:
            names = set(banks["K1:paintings"].tolist())
        assert (dev <= names) is expected and bool(dev & names) is expected
        with np.load(ctx.root / "k1" / name / "bundle/train_features.npz") as saved:
            assert (dev <= set(saved["paintings"].tolist())) is expected


@pytest.mark.parametrize("settings,verdict", [({"replay_shift": .01}, "FAIL"),
                                              ({"fail": {plan.TRAINVAL: "CUDA OOM"}}, "PASS"),
                                              ({"fail": {plan.CAPTIONS: "no teacher"}}, "PASS"),
                                              ({"fail": {plan.REPLAY: "CUDA OOM"}}, "NOT_RUN")])
def test_an_untrusted_c6_refit_falls_back_to_the_archived_c6(built, full, tmp_path, settings, verdict):
    ctx, _, decision = fx.run(built, tmp_path, settings)
    assert decision["c6_replay"] == verdict
    assert decision["composition"]["primary_c6"] == "trainonly"
    assert decision["composition"]["flags"] == ["the C6 refit is not trusted"]
    table = pd.read_csv(ctx.root / "compose/development_predictions.csv")
    assert np.allclose(table[plan.PRIMARY], (.8 * table.K1_trainval + .2 * table.C6_trainonly_archived).round(6),
                       atol=1.01e-6)
    assert not (ctx.root / "tmp_january/c6/trainval").exists()
    assert decision["rehearsal"] == "REHEARSAL_PASS"
    assert (ctx.output / "exp045_best_submission.zip").read_bytes() == built["best44"].read_bytes()


def test_rehearsal_failure_is_reported(built, tmp_path):
    ctx, _, decision = fx.run(built, tmp_path, {"v2_shift": .5})
    rehearsal = read(ctx.root / "rehearsal/rehearsal.json")
    assert decision["rehearsal"] == rehearsal["verdict"] == "REHEARSAL_FAIL"
    assert rehearsal["components"]["C6_trainonly"]["max_abs_difference"] == 0
    assert rehearsal["components"]["K1_trainonly"]["max_abs_difference"] > 0


def test_smoke_writes_no_submission(built, tmp_path):
    ctx, backend, result = fx.run(built, tmp_path, smoke=True)
    assert result["verdict"] == "SMOKE_PASS" and result["submission_produced"] is False
    assert not list(ctx.output.rglob("*submission*.zip")) and not (ctx.output / "exp045_SUCCESS.json").exists()
    assert not (ctx.output / f"{worker.JANUARY}.b64").exists()
    assert [c for c, _, _ in backend.jobs] == ["captions", "smoke"]
    assert result["features"]["fixed_ridge"]["clip"]["bitwise"] and result["determinism"]["bitwise"]
    assert result["forecast"]["recommended"] in ("ALL", "A+B")


def test_smoke_reports_features_that_do_not_replay(built, tmp_path):
    ctx = fx.context(built, tmp_path)
    ctx.config["smoke"]["maximum_base_feature_difference"] = -1.
    backend = fx.Backend(ctx)
    with fx.feature_workers(built, backend.settings):
        result = worker.run_pipeline(ctx, backend, smoke=True)
    assert result["verdict"] == "SMOKE_FAIL" and "Fixed Ridge" in result["problems"][0]


def test_missing_worker_environment_stops_validate(built, tmp_path):
    table = {"clip": {"python": sys.executable}, "siglip2_base": {"error": "pip failed"}}
    ctx = fx.context(built, tmp_path, interpreters=table)
    with pytest.raises(worker.ValidationFailed, match="siglip2_base"):
        worker.run_pipeline(ctx, fx.Backend(ctx))


def test_session_a_then_b(built, tmp_path):
    ctx, _, receipt = fx.run(built, tmp_path / "a", session="A")
    assert read(ctx.root / "status.json")["state"] == "SESSION_A_COMPLETE"
    assert receipt["jobs_done"] == list(plan.JOBS) and not receipt["remaining"]
    assert not list(ctx.output.rglob("*submission*.zip"))
    encoded = ctx.output / f"{worker.SESSION_A}.b64"
    b, backend, decision = fx.run(built, tmp_path / "b", session="B", session_a=encoded,
                                  session_a_sha=receipt["zip_sha256"])
    assert decision["composition"]["primary_c6"] == "trainval"
    assert [c for c, _, _ in backend.jobs if c != "c6_infer"] == []
    with pytest.raises(worker.ValidationFailed, match="SESSION_A_SHA256"):
        fx.run(built, tmp_path / "c", session="B", session_a=encoded, session_a_sha="0" * 64)


def test_an_unfinishable_job_waits_for_session_b(built, tmp_path):
    ctx, backend, receipt = fx.run(built, tmp_path, hours=.13)  # about 7 minutes after the reserve
    assert read(ctx.root / "status.json")["state"] == "NEEDS_SESSION_B"
    assert plan.TRAINVAL in receipt["remaining"] and not list(ctx.output.rglob("*submission*.zip"))


@pytest.mark.parametrize("name", ["exp037/c6/inference.pt", "exp044/best_submission.zip", "exp045/val_annotations.csv",
                                  "exp041/features/V2/features.npz"])
def test_a_changed_reused_file_stops_validate(built, tmp_path, name):
    overlay = tmp_path / "overlay"
    shutil.copytree(built["overlay"], overlay)
    (overlay / name).write_bytes((overlay / name).read_bytes() + b"x")
    ctx = fx.context(built, tmp_path, overlay=overlay)
    with pytest.raises(worker.ValidationFailed):
        worker.run_pipeline(ctx, fx.Backend(fx.context(built, tmp_path / "ok")))


def test_queues_and_forecast(built, tmp_path):
    assert worker.queues([0]) == {0: [plan.CAPTIONS, plan.TRAINVAL, plan.REPLAY]}
    ctx = fx.context(built, tmp_path)
    ctx.config["population"] = read(ROOT / "configs/exp045.json")["population"]
    plan_ = worker.forecast(ctx, worker.estimates(ctx), 2, 900., 900.)
    assert plan_["recommended"] == "ALL" and 3 < plan_["total_seconds"] / 3600 < 6
    slow = worker.forecast(ctx, worker.estimates(ctx, 20.), 2, 900., 900.)
    assert slow["recommended"] == "A+B"


def test_worker_overlay_environment(tmp_path):
    import exp045_kaggle as launcher

    calls, site = [], tmp_path / "site"
    site.mkdir()
    config = read(ROOT / "configs/exp045.json")

    def run(command, *rest):
        calls.append(command)

    def build(uv, venv, main, locks, packages, *rest):
        return launcher.build_overlay(uv, venv, main, locks, packages, *rest, run=run, site=lambda p: str(site))

    table = launcher.overlay_interpreters(config, "uv", tmp_path, ROOT, "main/python", 0, None, {}, build=build)
    assert set(table) == {"clip", "siglip2_base"} and all("python" in v for v in table.values())
    installs = [c for c in calls if "install" in c]
    assert len(installs) == 2 and all("--no-deps" in c for c in installs)
    assert (site / "main-dependencies.pth").read_text().strip() == str(site)
    assert json.loads(calls[2][-1])["transformers"] == "4.49.0"

    def broken(*args):
        raise RuntimeError("pip failed")

    assert "error" in launcher.overlay_interpreters(config, "uv", tmp_path, ROOT, "m", 0, None, {}, build=broken)["clip"]


def test_only_the_january_path_disables_tf32(tmp_path, monkeypatch):
    from st3 import e50_inference

    seen = []

    def stop(command, **kwargs):
        seen.append(read(Path(command[command.index("_e50_worker") + 2])))
        raise RuntimeError("stop")

    monkeypatch.setattr(e50_inference.subprocess, "run", stop)
    for extra in ({}, {"disable_tf32": True}):
        args = argparse.Namespace(clip_batch_size=None, device="cpu", cache_dir=tmp_path, **extra)
        scratch = tmp_path / f"s{len(seen)}"
        scratch.mkdir()
        with pytest.raises(RuntimeError, match="stop"):
            e50_inference.run_feature_worker("clip", {}, args, {"batch_size": 2}, scratch)
    assert "disable_tf32" not in seen[0] and seen[1]["disable_tf32"] is True


def test_notebooks_compile_and_pin_the_handoff():
    import build_exp045_notebook as builder

    handoff = {"source": "s" * 40, "base_manifest_sha256": "a" * 64, "base_zip_sha256": "b" * 64,
               "manifest_sha256": "c" * 64, "archive_sha256": "d" * 64,
               "runtime_sha256": {n: "e" * 64 for n in builder.PATCHED}}
    for notebook in (builder.build(handoff), builder.build_january(handoff)):
        code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        for cell in code:
            compile(cell, "cell", "exec")
        assert "AUTHORIZE_RUN = False" in code[0] and "a" * 64 in code[2]
        assert "exp044" not in "".join(code)


def test_gpu_child_commands_match():
    import exp045_child
    from st3 import exp045_gpu

    assert set(exp045_child.COMMANDS) == set(exp045_gpu.COMMANDS)
    assert set(exp045_gpu.SETUPS) == {plan.REPLAY, plan.TRAINVAL}


# The January notebook's validators.

@pytest.fixture(scope="module")
def january(built, full, tmp_path_factory):
    import dry_run_exp045 as dry

    ctx, _, _ = full
    tmp = tmp_path_factory.mktemp("january")
    package = dry.decode_package(ctx.output / f"{worker.JANUARY}.b64", read(ctx.output / f"{worker.JANUARY}.json"),
                                 tmp / "package")
    return ctx, package, dry.fake_test(tmp / "official")


def january_run(built, january, tmp_path, package=None, csv=None, root=None, mount=None, **options):
    import deploy_exp045 as deploy
    import dry_run_exp045 as dry

    ctx, default, official = january
    args = argparse.Namespace(package=package or default, base=built["base"], base_sha=built["base_sha"],
                              output=tmp_path / "out", work=tmp_path / "work", mount=mount, interpreters=None,
                              input=None if mount else csv or official / "st3_test.csv",
                              images=None if mount else root or official, cache_dir=tmp_path / "cache", hours=1.)
    config = ctx.config
    fake_ctx = deploy.context(config, tmp_path / "ctx", {"clip": {"python": sys.executable},
                                                         "siglip2_base": {"python": sys.executable}}, 1.)
    backend = fx.Backend.__new__(fx.Backend)
    fx.fx41.Backend.__init__(backend, fake_ctx)
    backend.settings = fx.Backend(ctx).settings
    backend.jobs = []
    import threading

    backend.snapshot_lock = threading.Lock()
    stages = deploy.Stages(backend, config, tmp_path / "stages", tmp_path / "cache")
    real = deploy.sha  # The fixture package was built with the fixture's in-memory config.
    pinned = read((package or default) / deploy.PACKAGE)["config_sha256"]
    with fx.feature_workers(built, backend.settings), mock.patch.object(
            deploy, "sha", lambda p: pinned if Path(p) == deploy.ROOT / "configs/exp045.json" else real(p)):
        return deploy.january(args, stages=stages, **options), args, dry


def test_january_writes_two_deterministic_zips(built, january, tmp_path):
    state, args, _ = january_run(built, january, tmp_path / "a")
    again, args2, _ = january_run(built, january, tmp_path / "b")
    assert state["state"] == "COMPLETE" and state["sha256"] == again["sha256"]
    assert sorted(p.name for p in args.output.glob("*.zip")) == ["st3_fallback_submission.zip",
                                                                 "st3_primary_submission.zip"]
    assert len(set(state["sha256"].values())) == 2
    receipt = read(args.output / "inference_receipt.json")
    assert receipt["population_guard"]["overlap"] == 0 and receipt["rehearsal"] is False


def test_the_full_grid_never_changes_the_submissions(built, january, tmp_path):
    import deploy_exp045 as deploy

    official = pd.read_csv(january[2] / "st3_test.csv", dtype=str)
    on, args, _ = january_run(built, january, tmp_path / "on")
    off, bare, _ = january_run(built, january, tmp_path / "off", grid=False)
    for name in (deploy.PRIMARY_ZIP, deploy.FALLBACK_ZIP):
        assert (args.output / name).read_bytes() == (bare.output / name).read_bytes()
    assert not (bare.output / deploy.FULLGRID).exists() and "fullgrid" not in off
    table = pd.read_csv(args.output / deploy.FULLGRID, dtype={"painting": str})
    assert list(table.columns) == ["painting", "language", "p_primary", "p_fallback"]
    assert len(table) == official.painting.nunique() * len(fx.LANGUAGES)
    assert set(map(tuple, table[KEYS].to_numpy())) == {(p, l) for p in official.painting for l in fx.LANGUAGES}
    receipt = read(args.output / "inference_receipt.json")["fullgrid"]
    assert receipt["sha256"] == sha(args.output / deploy.FULLGRID) == on["fullgrid"]["sha256"]
    assert max(receipt["max_abs_difference_grid_pass_vs_submission"].values()) == 0
    known = official.loc[official.language.isin(fx.LANGUAGES)]
    assert receipt["official_rows"] == len(known) and receipt["official_rows_outside_grid"] == len(official) - len(known)
    from st3 import submission

    sent = submission.validate_archive(args.output / deploy.PRIMARY_ZIP, official[data.INPUT_COLUMNS])
    both = sent.merge(table, on=KEYS)
    assert len(both) == len(known) and both.p_positive.equals(both.p_primary)
    shuffled = tmp_path / "shuffled.csv"
    official.sample(frac=1., random_state=9).to_csv(shuffled, index=False)
    again, other, _ = january_run(built, january, tmp_path / "again", csv=shuffled, root=january[2])
    assert again["fullgrid"]["sha256"] == on["fullgrid"]["sha256"]


def test_a_full_grid_failure_keeps_the_submissions(built, january, tmp_path):
    import deploy_exp045 as deploy

    good, _, _ = january_run(built, january, tmp_path / "good", grid=False)
    with mock.patch.object(deploy, "grid_inputs", side_effect=RuntimeError("CUDA OOM")):
        state, args, _ = january_run(built, january, tmp_path / "bad")
    assert state["state"] == "COMPLETE" and state["sha256"] == good["sha256"]
    assert state["fullgrid"] == {"state": "FAILED", "reason": "RuntimeError: CUDA OOM"}
    assert read(args.output / "january_status.json") == state
    assert not (args.output / deploy.FULLGRID).exists()
    assert all(sha(args.output / n) == d for n, d in state["sha256"].items())


def test_january_notebook_updates_only_the_pinned_runtime_files():
    import build_exp045_notebook as builder

    handoff = {"runtime_sha256": {n: "e" * 64 for n in builder.PATCHED}}
    found = builder.updates(handoff)
    committed = json.loads((ROOT / "notebooks/ST3_January_Kaggle.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in committed["cells"]]
    for name, update in found.items():  # the committed notebook carries this checkout's files
        assert update["text"] == (ROOT / name).read_text(encoding="utf-8")
        assert any(update["sha256"] in c and json.dumps(update["text"]) in c for c in cells), name


def test_january_finds_the_upload_form(built, january, tmp_path):
    import package_january_inputs

    official = january[2]
    mount = tmp_path / "mount"
    package_january_inputs.package(official / "st3_test.csv", official, mount / "inputs/january_inputs.zip")
    direct, _, _ = january_run(built, january, tmp_path / "direct")
    packed, _, _ = january_run(built, january, tmp_path / "packed", mount=mount)
    assert packed["sha256"] == direct["sha256"]
    from zipfile import ZipFile

    extracted = tmp_path / "mount2/inputs"  # Kaggle's extracted form
    with ZipFile(mount / "inputs/january_inputs.zip") as z:
        z.extractall(extracted)
    expanded, _, _ = january_run(built, january, tmp_path / "expanded", mount=tmp_path / "mount2")
    assert expanded["sha256"] == direct["sha256"]


def refuse(built, january, tmp_path, error, match, **kwargs):
    with pytest.raises(error, match=match):
        january_run(built, january, tmp_path, **kwargs)
    assert not list((tmp_path / "out").glob("*.zip"))
    assert read(tmp_path / "out/january_status.json")["state"] == "FAILED"


@pytest.mark.parametrize("kind", ["painting", "image name", "image content"])
def test_january_stops_on_a_training_painting(built, january, tmp_path, kind):
    ctx, _, official = january
    root = tmp_path / "test"
    shutil.copytree(official, root)
    frame = pd.read_csv(root / "st3_test.csv", dtype=str)
    known = worker.r38.population(ctx)["paintings"].iloc[0]
    source = worker.image_path(ctx, known.image)
    first = frame.painting.eq("test_000")
    if kind == "painting":
        frame.loc[first, "painting"] = known.painting
    elif kind == "image name":
        frame.loc[first, "image"] = known.image
        (root / "images" / known.image).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "images/Evaluation/test 1.jpg", root / "images" / known.image)
    else:
        shutil.copyfile(source, root / "images/Evaluation/test 0.jpg")
    frame.to_csv(root / "st3_test.csv", index=False)
    refuse(built, january, tmp_path, ValueError, kind, csv=root / "st3_test.csv", root=root)


def test_january_stops_on_missing_inputs(built, january, tmp_path):
    official = january[2]
    root = tmp_path / "test"
    shutil.copytree(official, root)
    (root / "images/Evaluation/test 2.jpg").unlink()
    refuse(built, january, tmp_path / "image", ValueError, "missing or unsafe", csv=root / "st3_test.csv", root=root)
    refuse(built, january, tmp_path / "csv", FileNotFoundError, "st3_test.csv is missing", csv=root / "none.csv",
           root=root)
    empty = tmp_path / "empty"
    empty.mkdir()
    refuse(built, january, tmp_path / "none", FileNotFoundError, "exactly one official", mount=empty)


def test_january_stops_on_a_hash_mismatch(built, january, tmp_path):
    import package_january_inputs
    from zipfile import ZipFile

    package = tmp_path / "package"
    shutil.copytree(january[1], package)
    target = package / "c6/trainval/inference.pt"
    target.write_bytes(target.read_bytes() + b"x")
    refuse(built, january, tmp_path / "package_run", ValueError, "corrupt", package=package)
    mount = tmp_path / "mount"
    archive = tmp_path / "january_inputs.zip"
    package_january_inputs.package(january[2] / "st3_test.csv", january[2], archive)
    with ZipFile(archive) as z:
        z.extractall(mount)
    image = next((mount / "artwork").iterdir())
    image.write_bytes(image.read_bytes() + b"x")
    refuse(built, january, tmp_path / "input_run", ValueError, "corrupt", mount=mount)


def test_final_validation_rules():
    keys = frames([.2, .5])
    plan.check_final(keys, keys, "ok")
    for values, match in (([np.nan, .5], "non-finite"), ([0., .5], "inside"), ([.2, 1.], "inside"),
                          ([.2000001, .5], "six-decimal")):
        with pytest.raises(ValueError, match=match):
            plan.check_final(frames(values), keys, "x")
    with pytest.raises(ValueError):
        plan.check_final(frames([.2]), keys, "x")
    with pytest.raises(ValueError, match="order"):
        plan.check_final(keys.iloc[::-1], keys, "x")


def test_january_budget():
    b = plan.january_budget({"c6": 100.}, {"c6": 40.}, 93, 342, {"setup": 900.})
    assert b["stages"]["c6"]["projected_seconds"] == pytest.approx(40 + 60 * 342 / 93)
    assert b["total_seconds"] == pytest.approx(b["inference_seconds"] + 900)
