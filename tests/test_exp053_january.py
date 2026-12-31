"""EXP-053: nothing fitted may be shipped, removed paintings leave the captions, and every ZIP survives a later failure."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import build_exp051_notebook as nb51  # noqa: E402
import build_exp053_notebook as book  # noqa: E402
import deploy_exp053 as deploy  # noqa: E402
from st3 import exp050, exp053_gpu  # noqa: E402
from st3 import exp052_model as model  # noqa: E402
from st3 import exp053_january as january  # noqa: E402

CONFIG = json.loads((ROOT / "configs/exp053.json").read_text(encoding="utf-8"))
LANGUAGES = ("english", "arabic", "chinese")


# The package.

def digest(content):
    return hashlib.sha256(content).hexdigest()


def package(tmp_path, extra=None, meta=None):
    folder, data = tmp_path / "package", tmp_path / "data"
    folder.mkdir()
    data.mkdir()
    files = {"trainval_votes.csv": b"a", "runtime/configs/x.json": b"{}"} | (extra or {})
    for name, content in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)
    for name in deploy.SHIPPED:
        (data / name).write_bytes(name.encode())
    (folder / deploy.META).write_text(json.dumps({
        "files": {n: digest(c) for n, c in files.items()}, "contains_fitted_external_object": False,
        "data_files": {n: digest(n.encode()) for n in deploy.SHIPPED}, "config_sha256": deploy.sha(ROOT / "configs/exp053.json")} | (meta or {})))
    return folder, data


def test_a_clean_package_passes(tmp_path):
    assert deploy.verify_package(*package(tmp_path))["contains_fitted_external_object"] is False


@pytest.mark.parametrize("name", ["psi.npz", "model_NOT_FOR_SUBMISSION.npz", "pca.npy", "runtime/net.pt", "ridge.json",
                                  "runtime/configs/st2_002_january_model.json"])
def test_a_fitted_object_in_the_package_is_refused(tmp_path, name):
    with pytest.raises(RuntimeError, match="STOP"):
        deploy.verify_package(*package(tmp_path, {name: b"x"}))


def test_an_unlisted_file_or_a_wrong_flag_is_refused(tmp_path):
    folder, data = package(tmp_path)
    (folder / "phi.npz").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="STOP"):
        deploy.verify_package(folder, data)
    (folder / "phi.npz").unlink()
    (data / "exp053_psi.npz").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="STOP"):
        deploy.verify_package(folder, data)
    (tmp_path / "b").mkdir()
    with pytest.raises(RuntimeError, match="STOP"):
        deploy.verify_package(*package(tmp_path / "b", meta={"contains_fitted_external_object": True}))


def test_the_data_files_hold_means_and_looks_only(tmp_path):
    rows = np.eye(3, 8, dtype=np.float32)
    np.savez(tmp_path / deploy.LOOKS, image_sha256=np.array(["a", "b", "c"]), looks=rows)
    assert deploy.load_looks(tmp_path).index.tolist() == ["a", "b", "c"]
    np.savez(tmp_path / deploy.LOOKS, image_sha256=np.array(["a", "b", "c"]), looks=rows, pca_axes=rows)
    with pytest.raises(RuntimeError, match="STOP"):
        deploy.load_looks(tmp_path)
    np.save(tmp_path / deploy.CAPTIONS, np.zeros((3, 32, 768), np.float32))  # PCA components in place of paintings
    pd.DataFrame({"painting": list("ab"), **{l: 1 for l in LANGUAGES}}).to_csv(tmp_path / deploy.COUNTS, index=False)
    with pytest.raises(RuntimeError, match="STOP"):
        deploy.load_captions(tmp_path, ["a", "b"], LANGUAGES)


def test_the_real_configs_of_the_package_hold_no_st2_model():
    import package_exp053 as packager

    assert all(deploy.allowed_member(f"runtime/{n}") for n in packager.CONFIGS)


# Captions and psi.

def test_removed_paintings_leave_the_captions():
    table = pd.DataFrame({"painting": list("dbca"), "english": [2, 1, 0, 3], "arabic": [1, 1, 1, 0], "chinese": 1})
    values = np.arange(3 * 4 * 2, dtype=np.float32).reshape(3, 4, 2)
    values[:, 1] = np.nan  # painting b is removed: its rows must never be read
    got = january.kept_captions(table, values, np.array(["a", "c", "d"]), LANGUAGES)
    assert got["english"][0].tolist() == [0, 2] and got["arabic"][0].tolist() == [1, 2] and got["chinese"][0].tolist() == [0, 1, 2]
    assert np.array_equal(got["english"][1], values[0][[3, 0]]) and all(np.isfinite(v).all() for _, v in got.values())
    with pytest.raises(ValueError):
        january.kept_captions(table, values, np.array(["a", "new"]), LANGUAGES)


def test_psi_models_survive_saving(tmp_path):
    rng = np.random.default_rng(0)
    nets = tuple(model.Net(*(rng.normal(size=s).astype(np.float32) for s in ((5, 4), (5,), (24, 5), (24,)))) for _ in range(3))
    mlp = model.MlpFeatures(nets, model.Projection(rng.normal(size=15), rng.normal(size=(15, 6))))
    text, x = model.TextFeatures(rng.normal(size=(9, 4)), rng.normal(size=9)), rng.normal(size=(7, 4))
    january.save_psi(tmp_path / "psi.npz", mlp, text)
    again = january.load_psi(tmp_path / "psi.npz")
    assert np.array_equal(again[0](x), mlp(x)) and np.array_equal(again[1](x), text(x))


def test_the_filter_must_repeat_the_ne_stage(tmp_path, monkeypatch):
    names = np.array(["c", "a", "b"])
    monkeypatch.setattr(deploy.january51, "evaluation_filter", lambda *a: (np.array([True, True, False]), None, None, {}))
    cfg = {"january": {"evaluation_clip_cosine": .85}}
    pd.DataFrame({"painting": ["b"]}).to_csv(tmp_path / deploy.NE_FILES["removed"], index=False)
    rows, _ = deploy.kept_after_filter(tmp_path, (names, None, None, None), None, None, cfg)
    assert names[rows].tolist() == ["a", "c"]
    pd.DataFrame({"painting": ["a"]}).to_csv(tmp_path / deploy.NE_FILES["removed"], index=False)
    with pytest.raises(RuntimeError, match="STOP"):
        deploy.kept_after_filter(tmp_path, (names, None, None, None), None, None, cfg)


def ne_folder(tmp_path, **changes):
    np.savez(tmp_path / deploy.NE_FILES["model"], weights=np.zeros((3, 8, 4)), intercepts=np.zeros((3, 8)), mean=np.zeros(24), sd=np.ones(24))
    (tmp_path / deploy.NE_FILES["filter"]).write_text(json.dumps({"files": {}, "checked_again": {"left": 0}, "competition_paintings_left": 0}))
    receipt = {"input_sha256": "i", "external_model": {"label": "EVALUATION_DAY", "fitted_after_evaluation_filter": True,
               "model_sha256": deploy.sha(tmp_path / deploy.NE_FILES["model"]), "filter_sha256": deploy.sha(tmp_path / deploy.NE_FILES["filter"])} | changes}
    (tmp_path / deploy.NE_FILES["receipt"]).write_text(json.dumps(receipt))


def test_only_the_external_model_of_this_ne_run_is_used(tmp_path):
    ne_folder(tmp_path)
    assert deploy.ne_stage(tmp_path, "i")[1].weights.shape == (3, 8, 4)
    with pytest.raises(RuntimeError, match="STOP"):
        deploy.ne_stage(tmp_path, "another list")
    ne_folder(tmp_path, label="NOT_FOR_SUBMISSION")
    with pytest.raises(RuntimeError, match="STOP"):
        deploy.ne_stage(tmp_path, "i")
    ne_folder(tmp_path, model_sha256="0" * 64)
    with pytest.raises(ValueError):
        deploy.ne_stage(tmp_path, "i")


# Seven looks.

def test_the_looks_run_in_v2_batches(tmp_path):
    from PIL import Image

    paths = []
    for i in range(6):
        Image.new("RGB", (40, 40), (10 * i, 0, 0)).save(tmp_path / f"{i}.png")
        paths.append(str(tmp_path / f"{i}.png"))
    seen = []

    def encoder(images, instructions):
        seen.append((len(images), images[0].size, instructions[0]))
        return np.stack([np.eye(4, dtype=np.float32)[i.getpixel((0, 0))[0] // 10 % 4] for i in images])

    got = exp053_gpu.embed_looks(encoder, paths, .8, {"batch": 4, "instruction": "x", "width": 4}, log=lambda t: None)
    assert got.shape == (7, 6, 4) and [s[0] for s in seen] == [4, 2] * 7 and seen[0][1] == (40, 40) and seen[4][1] == (32, 32)
    assert np.allclose(exp050.mean_look(got), got[0])


def live(tmp_path, monkeypatch, test, gate, stored, sealed):
    class Done:
        returncode = 0

        def __init__(self, *a, **k):
            pass

        def wait(self):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(deploy.subprocess, "Popen", Done)
    job = deploy.LiveLooks(CONFIG, {}, [], [], stored, sealed, tmp_path)
    np.save(job.folder / "test.npy", test)
    np.save(job.folder / "gate.npy", gate)
    return job


def test_a_live_look_that_differs_stops_frt(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    unit = lambda v: (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)  # noqa: E731
    test, gate = unit(rng.normal(size=(7, 5, 16))), unit(rng.normal(size=(7, 4, 16)))
    sealed = gate[0], exp050.mean_look(gate)
    for i, bad in enumerate((None, 0, 1, 2)):
        refs = [gate[0].copy(), exp050.mean_look(gate), test[0].copy()]
        if bad is not None:
            refs[bad][0, 0] += .002
        folder = tmp_path / str(i)
        folder.mkdir()
        job = live(folder, monkeypatch, test, gate, refs[2], (refs[0], refs[1]))
        if bad is None:
            values, gates = job.result()
            assert np.array_equal(values, exp050.mean_look(test)) and max(g["max_abs_difference"] for g in gates.values()) == 0
        else:
            with pytest.raises(ValueError):
                job.result()
    assert sealed[1].shape == (4, 16)


# The grid and ST2.

def grid_case(tmp_path):
    from st3 import submission
    from st3.data import KEYS

    pairs = pd.DataFrame([(p, l) for p in ("a", "b") for l in ("Hindi", "Korean", "Telugu")], columns=KEYS)
    grid = pairs.assign(p_primary=[.61, .62, .63, .64, .65, .66], p_fallback=[.5, .51, .52, .53, .54, .55])
    grid = grid.assign(p_NE=grid.p_primary, p_ABC=grid.p_fallback)
    grid.to_csv(tmp_path / "st3_fullgrid_predictions.csv", index=False)
    pairs.assign(p_positive=.5).to_csv(tmp_path / "c6.csv", index=False)
    inputs = pairs.iloc[[0, 3]].assign(image="x").reset_index(drop=True)
    frame = inputs[KEYS].assign(p_positive=[.71, .74])
    final = lambda keys, c6: keys[KEYS].assign(p_positive=np.linspace(.7, .75, len(keys)))[submission.COLUMNS]  # noqa: E731
    return grid, inputs, frame, final


def test_the_grid_gets_p_frt_and_st2_keeps_ne(tmp_path, monkeypatch):
    from st2 import blend

    monkeypatch.setattr(deploy.plan45, "check_final", lambda *a: {})
    monkeypatch.setattr(deploy.submission, "read_predictions", lambda path, keys: pd.read_csv(path))
    monkeypatch.setattr(deploy.science, "canonical", lambda frame, keys: frame)
    grid, inputs, frame, final = grid_case(tmp_path)
    before = blend.read_grid(tmp_path / "st3_fullgrid_predictions.csv")
    got = deploy.add_to_grid(tmp_path / "st3_fullgrid_predictions.csv", grid, tmp_path / "c6.csv", inputs, frame, final)
    table = pd.read_csv(tmp_path / "st3_fullgrid_predictions.csv")
    assert got["columns"][-1] == "p_FRT" and table.p_primary.equals(table.p_NE) and table.p_fallback.equals(table.p_ABC)
    assert table.p_FRT[0] == .71 and table.p_FRT[3] == .74 and table.p_FRT[1] == pytest.approx(.71)
    after = blend.read_grid(tmp_path / "st3_fullgrid_predictions.csv")
    assert all(after[k].equals(before[k]) for k in ("NE", "ABC")) and not after["old_schema"]
    old = grid.drop(columns=["p_NE", "p_ABC"])
    with pytest.raises(ValueError):
        deploy.add_to_grid(tmp_path / "st3_fullgrid_predictions.csv", old, tmp_path / "c6.csv", inputs, frame, final)


# The notebook.

SHA = {"source": "s", "zip_sha256": "a" * 64}
HANDOFF = {"source": "s", "base_manifest_sha256": "b", "base_zip_sha256": "c", "manifest_sha256": "d", "archive_sha256": "e"}


def cells():
    return ["".join(c["source"]) for c in book.build(HANDOFF, SHA, SHA, SHA)["cells"] if c["cell_type"] == "code"]


def archive(value):
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as z:
        z.writestr("predictions.csv", f"painting,language,p_positive\na,Korean,{value}\n")
    return content.getvalue()


def scope(tmp_path):
    """The state after the ABC cells, with stand-ins for the NE and FRT programs."""
    out = tmp_path / "working"
    out.mkdir()
    abc = archive("0.500000")
    for name in ("st3_primary_submission.zip", "st3_fallback_submission.zip"):
        (out / name).write_bytes(abc)
    (out / "st3_fullgrid_predictions.csv").write_text("painting,language,p_primary,p_fallback\n")
    (out / "january_status.json").write_text(json.dumps({
        "state": "COMPLETE", "primary": "st3_primary_submission.zip", "fallback": "st3_fallback_submission.zip",
        "sha256": {"st3_primary_submission.zip": digest(abc)}, "validate": {"pairs": 1}}))
    return out, {"OUTPUT": out, "MOUNT": tmp_path / "input", "TEMP": tmp_path / "temp", "STARTED": time.time(), "SESSION_HOURS": 6,
                 "json": json, "shutil": shutil, "hashlib": hashlib, "zipfile": zipfile, "os": os, "time": time, "Path": Path,
                 "subprocess": subprocess, "REHEARSAL": False, "NE_PACKAGE_INPUT": "", "NE_PACKAGE_SHA256": "a" * 64, "TEST_CSV": "",
                 "FRT_PACKAGE_INPUT": "", "FRT_PACKAGE_SHA256": "a" * 64, "IMAGES_ROOT": "", "base_root": tmp_path, "package": tmp_path}


def stand_in(out, name, value, fail):
    def run():
        if fail:
            (out / name).write_bytes(b"half a file")
            raise RuntimeError("forced failure")
        content = archive(value)
        (out / name).write_bytes(content)
        (out / "evaluation_filter.json").write_text(json.dumps({"evaluation_paintings": 242, "found_by_name": 195, "found_by_image": 230,
                                                                "found_by_image_at_the_earlier_limit": 196}))
        return {"state": "COMPLETE", "primary": name, "sha256": {name: digest(content)}}
    return run


@pytest.mark.parametrize("ne_fails,frt_fails,expected", [
    (False, False, "st3_primary_FRT_submission.zip"), (False, True, "st3_primary_NE_submission.zip"),
    (True, None, "st3_fallback_ABC_submission.zip")])
def test_the_last_line_names_the_best_valid_file(tmp_path, capsys, ne_fails, frt_fails, expected):
    out, names = scope(tmp_path)
    code = cells()
    exec(code[-4], names)
    names["stand_in_ne"] = stand_in(out, "st3_primary_NE_submission.zip", "0.600000", ne_fails)
    names["stand_in_frt"] = stand_in(out, "st3_primary_FRT_submission.zip", "0.700000", frt_fails)
    exec(code[-3].replace("ne = run_ne()", "ne = stand_in_ne()"), names)
    exec(code[-2] if ne_fails else code[-2].replace("frt = run_frt()", "frt = stand_in_frt()"), names)
    exec(code[-1], names)
    assert capsys.readouterr().out.strip().splitlines()[-1] == f"SUBMIT: {expected}"
    status = json.loads((out / "exp053_status.json").read_text())
    kept = {"ABC"} | (set() if ne_fails else {"NE"}) | (set() if ne_fails or frt_fails else {"FRT"})
    assert status["submit"] == expected and set(status["valid"]) == kept
    for entry in status["valid"].values():
        assert digest((out / entry["file"]).read_bytes()) == entry["sha256"]
        assert zipfile.ZipFile(out / entry["file"]).namelist() == ["predictions.csv"]
    assert (out / "st3_primary_FRT_submission.zip").exists() == ("FRT" in kept)
    assert (out / "st3_primary_NE_submission.zip").exists() == ("NE" in kept)


def test_a_missing_frt_package_leaves_ne(tmp_path, capsys):
    out, names = scope(tmp_path)
    code = cells()
    exec(code[-4], names)
    names["stand_in_ne"] = stand_in(out, "st3_primary_NE_submission.zip", "0.600000", False)
    exec(code[-3].replace("ne = run_ne()", "ne = stand_in_ne()"), names)
    for cell in code[-2:]:
        exec(cell, names)
    assert capsys.readouterr().out.strip().splitlines()[-1] == "SUBMIT: st3_primary_NE_submission.zip"
    assert "exp053_january.b64" in json.loads((out / "exp053_status.json").read_text())["frt_error"]


def test_the_abc_and_ne_cells_are_unchanged():
    old = ["".join(c["source"]) for c in nb51.build(HANDOFF, SHA, SHA)["cells"] if c["cell_type"] == "code"]
    new = cells()
    assert new[1:-2] == old[1:-1] and "SESSION_HOURS = 6" in new[0] and "AUTHORIZE_RUN = False" in new[0]
    assert new[0].replace("SESSION_HOURS = 6", "SESSION_HOURS = 4").startswith(old[0])
    assert "exp053" not in "".join(new[1:-2]).lower()
