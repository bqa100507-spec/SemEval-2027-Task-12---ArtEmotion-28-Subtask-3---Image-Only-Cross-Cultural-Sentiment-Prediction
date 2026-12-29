"""EXP-051 Evaluation-day path: the filter on a fake test list, the order of the fits, and the ABC ZIP under failures."""

import hashlib
import io
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import build_exp051_notebook as book  # noqa: E402
import deploy_exp051 as deploy  # noqa: E402
from st3 import exp051_external as external  # noqa: E402
from st3 import exp051_january as january  # noqa: E402

CONFIG = json.loads((ROOT / "configs/exp051.json").read_text(encoding="utf-8"))
LIMIT = CONFIG["january"]["evaluation_clip_cosine"]


def picture(rng, size=96):
    """A smooth random colour picture; its thumbnail stands in for the CLIP feature."""
    from PIL import Image

    small = Image.fromarray(rng.integers(0, 256, (6, 6, 3), dtype=np.uint8))
    return small.resize((size, size), Image.Resampling.BICUBIC)


def feature(image):
    from PIL import Image

    x = np.asarray(image.convert("RGB").resize((12, 12), Image.Resampling.BOX), dtype=np.float32).ravel()
    return x - x.mean()


def reencode(image):
    from PIL import Image

    buffer = io.BytesIO()
    image.resize([round(s * .75) for s in image.size], Image.Resampling.LANCZOS).save(buffer, "JPEG", quality=60)
    return Image.open(io.BytesIO(buffer.getvalue()))


@pytest.fixture(scope="module")
def fake():
    """600 external paintings; a test list with 200 of them (70 same name, 70 renamed, 60 renamed and re-encoded),
    10 shared names with other pictures, and 30 unrelated paintings."""
    rng = np.random.default_rng(5)
    pictures = [picture(rng) for _ in range(600)]
    names = [f"artist-{i:03d}_work-{i}" for i in range(600)]
    rows, clips = [], []
    for i in range(200):
        name = f"Artist-{i:03d}_Work-{i}" if i < 70 else f"unknown_{i}"
        rows.append((name, f"style/{name}.jpg", i))
        clips.append(feature(reencode(pictures[i]) if i >= 140 else pictures[i]))
    for i in range(200, 240):
        name = names[i] if i < 210 else f"new_{i}"
        rows.append((name, f"style/{name}.jpg", i))
        clips.append(feature(picture(rng)))
    inputs = pd.DataFrame([(p, l, im) for p, im, _ in rows for l in ("Korean", "Hindi")], columns=["painting", "language", "image"])
    return names, np.stack([feature(p) for p in pictures]), inputs, pd.DataFrame(np.stack(clips), index=[r[0] for r in rows])


def test_the_filter_finds_the_fake_test_list(fake):
    names, clip, inputs, test_clip = fake
    keep, removed, found, counts = january.evaluation_filter(names, clip, inputs, test_clip, LIMIT)
    assert (~keep).tolist() == [i < 210 for i in range(600)]
    assert counts["evaluation_paintings"] == 240 and counts["found_by_name"] == 80 and counts["found_by_image"] == 200
    assert counts["found_by_both"] == 70 and counts["found_by_name_or_image"] == 210
    assert counts["not_in_the_external_data"] == 30 and counts["checked_again"]["left"] == 0
    assert set(removed.painting) == set(names[:210]) and len(found) == 240
    assert not removed.nearest.str.startswith("evaluation picture").any()


def test_a_painting_that_stays_stops_the_run(fake, monkeypatch):
    names, clip, inputs, test_clip = fake
    real = external.exclude

    def leaky(*args):
        table = real(*args)
        table.loc[150, "reason"] = ""
        return table

    monkeypatch.setattr(external, "exclude", leaky)
    with pytest.raises(RuntimeError, match="STOP"):
        january.evaluation_filter(names, clip, inputs, test_clip, LIMIT)


def test_a_test_painting_without_a_picture_is_refused(fake):
    names, clip, inputs, test_clip = fake
    with pytest.raises(ValueError):
        january.evaluation_filter(names, clip, inputs, test_clip.iloc[1:], LIMIT)


def test_garbled_and_foreign_names():
    garbled = "Böcklin_Ruine".encode().decode("latin-1").lower()
    assert external.normalize_name(garbled) == external.normalize_name("arnold/Böcklin_Ruine.jpg") == "bocklin-ruine"
    assert external.normalize_name("joaquín-sorolla_x") == "joaquin-sorolla-x"
    rng = np.random.default_rng(1)
    clip = rng.normal(size=(5, 9)).astype(np.float32)
    inputs = pd.DataFrame({"painting": ["絵画"], "language": ["Korean"], "image": ["x/絵画.jpg"]})
    keep, _, _, counts = january.evaluation_filter(list("abcde"), clip, inputs, pd.DataFrame(clip[[2]], index=["絵画"]), LIMIT)
    assert keep.tolist() == [True, True, False, True, True] and counts["found_by_name"] == 0


def test_the_model_is_fitted_after_the_filter_and_on_the_kept_paintings(fake, tmp_path, monkeypatch):
    names, clip, inputs, test_clip = fake
    votes = pd.DataFrame({"painting": names, "language": "english", "emotion": "awe", "votes": 1})
    order = []
    monkeypatch.setattr(deploy, "load_external", lambda *a: (np.array(names), np.zeros((600, 4), np.float16), clip, votes))
    np.savez(tmp_path / "competition_clip.npz", names=np.array(["other"]), values=-clip[:1])

    def fit(features, used, *_):
        order.append((tmp_path / deploy.FILTER).is_file())
        assert set(features.index) == set(names[210:]) == set(used.painting)
        blank = np.zeros((3, 8, 4))
        return deploy.model.ExternalModel((), blank, blank[..., 0], np.zeros(24), np.ones(24)), {l: {"penalty": 1} for l in ("english", "arabic", "chinese")}

    monkeypatch.setattr(deploy.model, "fit_external", fit)
    cfg = json.loads((ROOT / "configs/exp051.json").read_text(encoding="utf-8"))
    fitted, receipt, _ = deploy.fit_after_filter(tmp_path, tmp_path, {}, cfg, inputs, test_clip, tmp_path, {}, True)
    assert fitted.weights.shape == (3, 8, 4) and (tmp_path / deploy.FITTED).is_file() and order == [True] and receipt["fitted_after_evaluation_filter"]
    assert json.loads((tmp_path / deploy.FILTER).read_text())["rehearsal"] is True


def test_a_copy_between_the_two_limits_is_removed_and_train_paintings_keep_the_earlier_limit(tmp_path, monkeypatch):
    """Rehearsal 1 missed a copy at cosine 0.8904. A training picture at that cosine must not stop NE."""
    basis = np.eye(8, dtype=np.float32)
    near = lambda i, j, c: c * basis[i] + (1 - c * c) ** .5 * basis[j]  # noqa: E731
    names, clip = ["a", "b", "c"], np.stack([near(0, 5, .8904), near(1, 6, .8904), basis[2]])
    votes = pd.DataFrame({"painting": names, "language": "english", "emotion": "awe", "votes": 1})
    inputs = pd.DataFrame({"painting": ["unknown"], "language": ["Korean"], "image": ["x/unknown.jpg"]})
    test_clip = pd.DataFrame(basis[:1], index=["unknown"])
    assert CONFIG["external"]["near_duplicate_clip_cosine"] == .9
    assert january.evaluation_filter(names, clip, inputs, test_clip, .9)[0].all()  # the miss
    monkeypatch.setattr(deploy, "load_external", lambda *a: (np.array(names), np.zeros((3, 4), np.float16), clip, votes))
    np.savez(tmp_path / "competition_clip.npz", names=np.array(["train"]), values=basis[1:2])
    used = []
    blank = np.zeros((3, 8, 4))
    monkeypatch.setattr(deploy.model, "fit_external", lambda features, *_: (used.extend(features.index), (
        deploy.model.ExternalModel((), blank, blank[..., 0], np.zeros(24), np.ones(24)),
        {l: {"penalty": 1} for l in ("english", "arabic", "chinese")}))[1])
    _, _, counts = deploy.fit_after_filter(tmp_path, tmp_path, {}, CONFIG, inputs, test_clip, tmp_path, {}, True)
    assert used == ["b", "c"] and counts["found_by_image"] == 1 and counts["found_by_image_at_the_earlier_limit"] == 0


@pytest.mark.parametrize("name", ["model_NOT_FOR_SUBMISSION.npz", "phi.npz", "model.npz"])
def test_a_package_with_a_fitted_model_is_refused(tmp_path, name):
    (tmp_path / name).write_bytes(b"x")
    meta = {"files": {name: hashlib.sha256(b"x").hexdigest()}, "contains_fitted_external_model": False}
    (tmp_path / deploy.META).write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="STOP"):
        deploy.verify_package(tmp_path)


# The notebook: ABC first, whatever happens to NE.

SHA = {"source": "s", "zip_sha256": "a" * 64}
HANDOFF = {"source": "s", "base_manifest_sha256": "b", "base_zip_sha256": "c", "manifest_sha256": "d", "archive_sha256": "e"}


def cells():
    return ["".join(c["source"]) for c in book.build(HANDOFF, SHA, SHA)["cells"] if c["cell_type"] == "code"]


def scope(tmp_path, monkeypatch):
    out = tmp_path / "working"
    out.mkdir()
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as z:
        z.writestr("predictions.csv", "painting,language,p_positive\na,Korean,0.500000\n")
    for name in ("st3_primary_submission.zip", "st3_fallback_submission.zip"):
        (out / name).write_bytes(content.getvalue())
    (out / "st3_fullgrid_predictions.csv").write_text("painting,language,p_primary,p_fallback\n")
    digest = hashlib.sha256(content.getvalue()).hexdigest()
    (out / "january_status.json").write_text(json.dumps({
        "state": "COMPLETE", "primary": "st3_primary_submission.zip", "fallback": "st3_fallback_submission.zip",
        "sha256": {"st3_primary_submission.zip": digest}, "validate": {"pairs": 1}}))
    import subprocess
    import time

    return out, digest, {"OUTPUT": out, "MOUNT": tmp_path / "input", "TEMP": tmp_path / "temp", "STARTED": time.time(),
                         "SESSION_HOURS": 4, "json": json, "shutil": shutil, "hashlib": hashlib, "zipfile": zipfile, "os": os,
                         "time": time, "Path": Path, "subprocess": subprocess, "REHEARSAL": False, "NE_PACKAGE_INPUT": "",
                         "NE_PACKAGE_SHA256": "a" * 64, "TEST_CSV": "", "package": tmp_path}


def test_abc_survives_every_ne_failure(tmp_path, monkeypatch):
    out, digest, names = scope(tmp_path, monkeypatch)
    code = cells()
    for cell in code[-3:]:  # no EXP-051 package is attached
        exec(cell, names)
    status = json.loads((out / "exp051_status.json").read_text())
    assert hashlib.sha256((out / "st3_fallback_ABC_submission.zip").read_bytes()).hexdigest() == digest
    assert status["state"] == "FAILED" and status["submit"] == "st3_fallback_ABC_submission.zip"
    assert (out / "st3_fullgrid_predictions.csv").is_file() and (out / "exp046/st3_primary_submission.zip").is_file()
    assert not (out / "st3_primary_NE_submission.zip").exists()


def test_an_incomplete_or_damaged_abc_run_stops_everything(tmp_path, monkeypatch):
    out, _, names = scope(tmp_path, monkeypatch)
    (out / "st3_primary_submission.zip").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        exec(cells()[-3], names)


def test_the_exp046_cells_are_unchanged():
    import build_exp046_notebook as nb46

    old = ["".join(c["source"]) for c in nb46.build(HANDOFF, "s")["cells"] if c["cell_type"] == "code"]
    new = cells()
    assert new[1:4] == old[1:4] and old[4].split("stream(")[0] == new[4].split("try:\n    stream(")[0]
    assert "exp051" not in "".join(new[1:6]).lower().replace("# the abc zip first: copy it under its own name and check "
                                                              "it before anything of exp-051 is opened.", "")
    assert "SESSION_HOURS = 4" in new[0] and "REHEARSAL = False" in new[0] and "AUTHORIZE_RUN = False" in new[0]


def test_the_notebook_unpacks_a_built_package(tmp_path):
    """The real ``unpack_package`` cell on the real ``seal``: a package without a member list never reaches NE."""
    import base64

    import package_exp051 as packager

    source = next(c for c in cells() if "def unpack_package" in c)
    source = source[source.index("def unpack_package"):source.index("if not AUTHORIZE_RUN")]
    names = {"base64": base64, "hashlib": hashlib, "shutil": shutil, "zipfile": zipfile, "json": json, "Path": Path}
    exec(source, names)
    files = {"exp051_january_package.json": b"{}\n", "runtime/scripts/a.py": b"pass\n"}
    packed = packager.seal(files)
    assert packed == packager.seal(dict(reversed(files.items())))
    (tmp_path / "p.b64").write_bytes(base64.encodebytes(packed))
    folder = names["unpack_package"](tmp_path / "p.b64", hashlib.sha256(packed).hexdigest(), tmp_path / "out/package")
    assert {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()} == files
