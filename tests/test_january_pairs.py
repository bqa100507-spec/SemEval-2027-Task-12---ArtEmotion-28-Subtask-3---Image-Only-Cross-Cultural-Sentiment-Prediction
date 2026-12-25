"""January pipeline requirement (organizer ruling 2026-12-07): any pair list, decoys included, deterministic output.

The Evaluation input lists every evaluation painting but may carry decoy pairs, and its order is not ours to
choose. The deployment path (``deploy_exp042.py infer`` for the K core, ``deploy_exp043.py compose`` for the B2
wrapper) must give the real pairs the same predictions whatever else is in the list and in whatever order, and the
same input must give the same output.
"""

import argparse
import io
import sys
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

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
from st3 import exp042 as plan42  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import write_submission  # noqa: E402


@pytest.fixture(autouse=True)
def class_keys(monkeypatch):
    from st3 import key_audit

    monkeypatch.setattr(key_audit, "qwen_class_keys", fx39.fake_class_keys)


@pytest.fixture(scope="module")
def deployed(tmp_path_factory):
    """One EXP-042 fixture run and its deployment bundle."""
    import deploy_exp042
    from st3 import key_audit

    tmp = tmp_path_factory.mktemp("january")
    built = fx.build(tmp / "built")
    ctx = fx.context(built, tmp)
    with mock.patch.object(key_audit, "qwen_class_keys", fx39.fake_class_keys),             mock.patch.object(plan42, "select", lambda decisions, tolerance: "K1"):  # as the real EXP-042 run
        worker.run_pipeline(ctx, fx.Backend(ctx, built["v2"]))
    deploy_exp042.prepare(argparse.Namespace(results=ctx.output / "exp042_results.zip", output=tmp / "bundle",
                                             identity=ctx.overlay_sha))
    dev = worker.r38.population(ctx)["dev"]
    features = worker.features_for(ctx)
    cscva, c6 = worker.r39.components(ctx)
    return {"ctx": ctx, "bundle": tmp / "bundle", "dev": dev, "features": features, "cscva": cscva, "c6": c6}


def with_decoys(dev, features, seed=4312):
    """The real pairs shuffled, plus decoy pairs: new paintings, and real paintings in a language they lack."""
    rng = np.random.default_rng(seed)
    languages = sorted(dev.language.unique())
    decoys = [{"painting": f"decoy_{i:03d}", "language": languages[i % len(languages)],
               "image": f"Decoy/decoy_{i:03d}.jpg"} for i in range(12)]
    for painting, part in dev.groupby("painting"):
        missing = sorted(set(languages) - set(part.language))
        if missing:
            decoys.append({"painting": painting, "language": missing[0], "image": part.image.iloc[0]})
        if len(decoys) >= 20:
            break
    frame = pd.concat([dev[["painting", "language", "image"]], pd.DataFrame(decoys)], ignore_index=True)
    frame = frame.sample(frac=1., random_state=seed).reset_index(drop=True)
    names = sorted(frame.painting.unique())
    extra = {}
    for arm, table in features.items():
        fake = pd.DataFrame(rng.normal(size=(12, table.shape[1])) * table.to_numpy().std(), columns=table.columns,
                            index=[f"decoy_{i:03d}" for i in range(12)])
        extra[arm] = pd.concat([table, fake]).loc[names]
    return frame, names, extra


def component_zip(frame, real, inputs, folder, name, seed):
    """A component's predictions on ``inputs``: the real values where they exist, seeded values for decoys."""
    merged = inputs[KEYS].merge(real, on=KEYS, how="left")
    rng = np.random.default_rng(seed)
    filler = pd.Series(np.round(rng.uniform(.05, .95, len(merged)), 6), index=merged.index)
    merged["p_positive"] = merged.p_positive.fillna(filler)
    return write_submission(science.canonical(merged, inputs), inputs, folder, name)


def infer(deployed, inputs, names, features, folder):
    import deploy_exp042

    saved = folder / "features.npz"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(saved, paintings=np.asarray(names, dtype=str), **{n: f.loc[names].to_numpy() for n, f in features.items()})
    dev = deployed["dev"]
    cs = component_zip(dev, science.canonical(deployed["cscva"], dev), inputs, folder / "components", "cscva", 1)
    c6 = component_zip(dev, science.canonical(deployed["c6"], dev), inputs, folder / "components", "c6", 2)
    args = argparse.Namespace(bundle=deployed["bundle"], input=folder / "input.csv", images=folder,
                              output=folder / "out", cscva=[cs], c6=c6, features=saved, selected_only=True,
                              interpreters=None)
    with mock.patch.object(deploy_exp042, "read_input", lambda path, languages: inputs), \
            mock.patch.object(deploy_exp042, "sha", lambda path: "0" * 64 if path == args.input else sha(path)):
        deploy_exp042.infer(args)
    selection = read(deployed["bundle"] / "selection.json")
    archive = args.output / "submissions" / f"exp042_{selection['selected_candidate']}_submission.zip"
    return {"k": archive, "best": args.output / "exp042_best_submission.zip", "cscva": cs, "c6": c6}


def predictions(path, keys):
    return keys[KEYS].merge(submission.validate_archive(path, keys), on=KEYS, validate="one_to_one")


def member(path):
    with ZipFile(path) as archive:
        return archive.read(submission.FILENAME)


def test_k_core_and_b2_ignore_decoys_and_order(deployed, tmp_path):
    dev, features = deployed["dev"], deployed["features"]
    real_names = sorted(dev.painting.unique())
    plain = infer(deployed, dev, real_names, features, tmp_path / "plain")
    noisy_inputs, noisy_names, noisy_features = with_decoys(dev, features)
    assert len(noisy_inputs) > len(dev) and not noisy_inputs[KEYS].equals(dev[KEYS])
    noisy = infer(deployed, noisy_inputs, noisy_names, noisy_features, tmp_path / "noisy")
    for name in ("k", "best"):
        a = predictions(plain[name], dev)
        b = noisy_inputs[KEYS].merge(submission.validate_archive(noisy[name], noisy_inputs), on=KEYS)
        b = dev[KEYS].merge(b, on=KEYS, validate="one_to_one")
        assert np.array_equal(a.p_positive.to_numpy(), b.p_positive.to_numpy()), name
    again = infer(deployed, noisy_inputs, noisy_names, noisy_features, tmp_path / "again")
    for name in ("k", "best"):
        assert member(again[name]) == member(noisy[name]), f"{name}: same input, different predictions"


def test_b2_compose_ignores_decoys_and_order_and_is_byte_deterministic(deployed, tmp_path):
    import deploy_exp043

    dev = deployed["dev"]
    real_names = sorted(dev.painting.unique())
    plain = infer(deployed, dev, real_names, deployed["features"], tmp_path / "plain")
    noisy_inputs, noisy_names, noisy_features = with_decoys(dev, deployed["features"])
    noisy = infer(deployed, noisy_inputs, noisy_names, noisy_features, tmp_path / "noisy")
    selection = {"selected_row": "W0", "decision": "NO_CHANGE", "core": "K1", "best_sha256": "0" * 64}
    write(tmp_path / "selection.json", selection)

    def compose(parts, inputs, folder):
        keys = folder.parent / f"{folder.name}_keys.csv"
        inputs[KEYS].to_csv(keys, index=False)
        return deploy_exp043.compose(argparse.Namespace(
            selection=tmp_path / "selection.json", config=ROOT / "configs/exp043.json", k=parts["k"],
            cscva=[parts["cscva"]], c6=parts["c6"], keys=keys, output=folder, selected_only=False))

    a = compose(plain, dev, tmp_path / "compose_plain")
    b = compose(noisy, noisy_inputs, tmp_path / "compose_noisy")
    c = compose(noisy, noisy_inputs, tmp_path / "compose_again")
    assert b["archives"] == c["archives"] and b["best_sha256"] == c["best_sha256"]  # byte-deterministic
    for row in a["archives"]:
        mine = predictions(tmp_path / "compose_plain/submissions" / f"exp043_{row}_submission.zip", dev)
        theirs = pd.read_csv(io.BytesIO(member(tmp_path / "compose_noisy/submissions" / f"exp043_{row}_submission.zip")),
                             dtype={"painting": str, "language": str})
        theirs = dev[KEYS].merge(theirs, on=KEYS, validate="one_to_one")
        assert np.array_equal(mine.p_positive.to_numpy(), theirs.p_positive.to_numpy()), row


def test_exp044_compose_ignores_decoys_and_order_and_is_byte_deterministic(deployed, tmp_path):
    """The EXP-044 rows (R0 nested, R1..R4 flat with C6-8B) on shuffled pairs with decoys."""
    import deploy_exp044

    dev = deployed["dev"]
    real_names = sorted(dev.painting.unique())
    rng = np.random.default_rng(4401)
    eight = dev[KEYS].assign(p_positive=np.round(rng.uniform(.05, .95, len(dev)), 6))

    def parts(inputs, names, features, folder):
        found = infer(deployed, inputs, names, features, folder)
        found["c6_8b"] = component_zip(dev, eight, inputs, folder / "components", "c6_8b", 3)
        return found

    plain = parts(dev, real_names, deployed["features"], tmp_path / "plain")
    noisy_inputs, noisy_names, noisy_features = with_decoys(dev, deployed["features"])
    noisy = parts(noisy_inputs, noisy_names, noisy_features, tmp_path / "noisy")
    selection = {"selected_row": "R3", "decision": "CHANGED", "best_sha256": "0" * 64}
    write(tmp_path / "selection.json", selection)

    def compose(found, inputs, folder, selected_only=False):
        keys = folder.parent / f"{folder.name}_keys.csv"
        inputs[KEYS].to_csv(keys, index=False)
        return deploy_exp044.compose(argparse.Namespace(
            selection=tmp_path / "selection.json", config=ROOT / "configs/exp044.json", k=found["k"],
            cscva=[found["cscva"]], c6=found["c6"], c6_8b=found["c6_8b"], keys=keys, output=folder,
            selected_only=selected_only))

    a = compose(plain, dev, tmp_path / "compose_plain")
    b = compose(noisy, noisy_inputs, tmp_path / "compose_noisy")
    c = compose(noisy, noisy_inputs, tmp_path / "compose_again")
    assert set(a["archives"]) == {"R0", "R1", "R2", "R3", "R4"}
    assert b["archives"] == c["archives"] and b["best_sha256"] == c["best_sha256"]  # byte-deterministic
    for row in a["archives"]:
        mine = predictions(tmp_path / "compose_plain/submissions" / f"exp044_{row}_submission.zip", dev)
        theirs = pd.read_csv(io.BytesIO(member(tmp_path / "compose_noisy/submissions" / f"exp044_{row}_submission.zip")),
                             dtype={"painting": str, "language": str})
        theirs = dev[KEYS].merge(theirs, on=KEYS, validate="one_to_one")
        assert np.array_equal(mine.p_positive.to_numpy(), theirs.p_positive.to_numpy()), row
    only = compose(noisy, noisy_inputs, tmp_path / "compose_selected", selected_only=True)
    assert list(only["archives"]) == ["R3"] and only["best_sha256"] == b["best_sha256"]
    with pytest.raises(ValueError, match="needs"):
        deploy_exp044.compose(argparse.Namespace(
            selection=tmp_path / "selection.json", config=ROOT / "configs/exp044.json", k=noisy["k"], cscva=None,
            c6=noisy["c6"], c6_8b=None, keys=None, output=tmp_path / "missing", selected_only=True))


def test_exp045_infer_ignores_decoys_and_order_and_is_byte_deterministic(tmp_path):
    """The whole EXP-045 ``infer`` path (both ZIPs) on image files: shuffled pairs and decoys change nothing."""
    import exp045_fixture as fx45
    import deploy_exp045 as deploy
    import run_exp045
    from st3 import exp045 as plan45
    from st3 import key_audit

    with mock.patch.object(key_audit, "qwen_class_keys", fx39.fake_class_keys):
        built = fx45.build(tmp_path / "built")
        ctx, backend, _ = fx45.run(built, tmp_path / "run")
    dev, package = run_exp045.dev_pairs(ctx), ctx.root / "tmp_january"
    folder, noisy, alias, counts = run_exp045.rehearsal_files(ctx)
    assert counts["decoy_pairs"] > 0
    plain = dev.assign(painting=dev.painting.map(alias))
    runs = {}
    for name, frame in (("plain", plain), ("noisy", noisy), ("again", noisy), ("sorted", noisy.sort_values(KEYS))):
        frame.to_csv(tmp_path / f"{name}.csv", index=False, lineterminator="\n")
        stages = deploy.Stages(backend, ctx.config, tmp_path / f"stages_{name}", tmp_path / "cache")
        with fx45.feature_workers(built, backend.settings):
            deploy.infer(package, tmp_path / f"{name}.csv", folder, tmp_path / f"out_{name}", stages, rehearsal=True,
                         log=lambda message: None)
        runs[name] = {z: submission.validate_archive(tmp_path / f"out_{name}" / z, frame)
                      for z in (deploy.PRIMARY_ZIP, deploy.FALLBACK_ZIP)}
    for archive in (deploy.PRIMARY_ZIP, deploy.FALLBACK_ZIP):
        assert (tmp_path / "out_noisy" / archive).read_bytes() == (tmp_path / "out_again" / archive).read_bytes()
        reference = plan45.rehearsal_frame(runs["plain"][archive], alias, dev)
        for other in ("noisy", "sorted"):
            assert plan45.rehearsal_frame(runs[other][archive], alias, dev).equals(reference)
        assert len(runs["noisy"][archive]) == len(noisy)
