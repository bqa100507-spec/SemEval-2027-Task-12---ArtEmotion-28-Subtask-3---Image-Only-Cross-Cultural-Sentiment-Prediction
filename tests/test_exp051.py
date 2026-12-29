"""EXP-051 config and arm N on small synthetic data."""

import io
import json
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import exp051_embed as embed  # noqa: E402
import exp051_exclude as exclusion  # noqa: E402
import exp051_prepare as prepare  # noqa: E402
import exp051_votes as votes_job  # noqa: E402
import fit_exp051_external as fit_job  # noqa: E402
import modal_exp051 as launcher  # noqa: E402
from st3 import exp050 as plan50  # noqa: E402
from st3 import exp051 as plan  # noqa: E402
from st3 import exp051_external as external  # noqa: E402
from st3 import exp051_model as model  # noqa: E402
from st3.exp046 import EMOTIONS  # noqa: E402
from st3.competition_stack import ENCODERS  # noqa: E402
from st3.data import KEYS  # noqa: E402

CONFIG = json.loads((ROOT / "configs/exp051.json").read_text(encoding="utf-8"))
ABC = json.loads((ROOT / "configs/competition_neighborhood_residual.json").read_text(encoding="utf-8"))
HEADS = [*ENCODERS, *plan50.block_columns(plan50.ORIGINAL, False)]


@pytest.fixture(scope="module")
def world():
    rng, languages = np.random.default_rng(5), ["Thai", "Hindi", "Korean"]
    names = [f"p{i:03d}" for i in range(180)]
    pairs = pd.DataFrame([(p, l) for p in names for l in languages], columns=KEYS)
    pairs = pairs.assign(n=6, k=rng.integers(0, 7, len(pairs)))
    x = rng.normal(size=(len(names), 8))
    visual = pd.DataFrame(x / np.linalg.norm(x, axis=1, keepdims=True), index=names)
    parts = pairs[KEYS].assign(**{h: rng.uniform(.2, .8, len(pairs)).round(6) for h in HEADS})
    held = pairs.painting.ge("p150")
    return (pairs[~held].reset_index(drop=True), parts[~held].reset_index(drop=True),
            parts[held].reset_index(drop=True), visual)


def by_hand(train, inner, outer, visual, k, temperature, pseudo):
    inner = inner.assign(q=plan50.k1_mix(inner, "ABC")).merge(train, on=KEYS)
    inner["e"] = inner.k - inner.n * inner.q
    inner["e"] -= inner.n * inner.groupby("painting").e.transform("sum") / inner.groupby("painting").n.transform("sum")
    names, out = sorted(inner.painting.unique()), []
    cells = inner.set_index(KEYS)
    for painting, language, q in outer.assign(q=plan50.k1_mix(outer, "ABC"))[[*KEYS, "q"]].itertuples(index=False):
        s = np.clip(visual.loc[names].to_numpy() @ visual.loc[painting].to_numpy(), -1, 1)
        near = np.argsort(-s, kind="stable")[:k]
        w = np.exp((s[near] - 1) / temperature)
        block = cells.loc[[(names[i], language) for i in near]]
        out.append(np.clip(q + (w @ block.e.to_numpy()) / (w @ block.n.to_numpy() + pseudo), 0, 1))
    return np.array(out)


def test_the_config_is_the_registered_one():
    assert CONFIG["N"] == {"neighbors": 128, "kernel_temperature": .05, "zero_residual_pseudovotes": 5}
    assert CONFIG["rows"] == ["N", "E", "M", "NE", "NM", "EM", "NEM"]
    assert CONFIG["decision"]["tie_order"] == ["N", "M", "E", "NM", "NE", "EM", "NEM"]
    assert (CONFIG["decision"]["minimum_fold_wins"], CONFIG["decision"]["bootstrap_draws"]) == (4, 20000)
    assert CONFIG["E"]["scales"] == [0, .5, 1, 2]


def test_only_rows_with_n_change_the_correction():
    for row in ("ABC", "E", "M", "EM"):
        assert plan.correction_rule(ABC, CONFIG, row) == ABC
    for row in ("N", "NE", "NM", "NEM"):
        rule = plan.correction_rule(ABC, CONFIG, row)
        assert {k for k in ABC if rule[k] != ABC[k]} == set(plan.SETTING) and set(rule) == set(ABC)
    with pytest.raises(ValueError):
        plan.correction_rule(ABC, CONFIG, "X")
    with pytest.raises(ValueError):
        plan.correction_rule(ABC | {"neighbors": 32}, CONFIG, "N")


def test_abc_is_unchanged_and_n_matches_plain_loops(world):
    train, inner, outer, visual = world
    base = plan.corrected(train, inner, outer, visual, ABC, CONFIG, "ABC")
    old = plan50.corrected(train, inner, outer, visual, ABC, "ABC")
    pd.testing.assert_frame_equal(base, old)
    new = plan.corrected(train, inner, outer, visual, ABC, CONFIG, "N")
    np.testing.assert_allclose(new.p_positive, by_hand(train, inner, outer, visual, 128, .05, 5), atol=1e-6)
    np.testing.assert_allclose(base.p_positive, by_hand(train, inner, outer, visual, 64, .1, 20), atol=1e-6)
    assert not np.allclose(new.p_positive, base.p_positive)


def test_external_rows_are_refused_without_the_external_model(world):
    with pytest.raises(ValueError):
        plan.corrected(*world, ABC, CONFIG, "NE")


# External data: preparation and the exclusion filter.

def pictures(count, seed=0, width=64):
    x = np.random.default_rng(seed).normal(size=(count, width)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_names_are_normalized():
    key = external.normalize_name("Color_Field_Painting/mark-rothko_no-17-1961(1).jpg")
    assert key == "mark-rothko-no-17-1961" == external.normalize_name("Mark-Rothko_No-17-1961")
    assert external.normalize_name("a_l-été.jpg") == external.normalize_name("a_l-ete")
    assert external.normalize_name("a_b-1901") != external.normalize_name("a_b-1902")


def fake_test_list():
    """200 external paintings on a published list: 70 as they are, 70 renamed, 60 renamed and re-encoded."""
    names, features = [f"Style/artist-{i}_title-{i}.jpg" for i in range(3000)], pictures(3000)
    rng = np.random.default_rng(3)
    picked = rng.choice(3000, 200, replace=False)
    listed, shown = [], []
    for j, i in enumerate(picked):
        listed.append(f"Artist-{i}_Title-{i}(1)" if j < 70 else f"unknown_{j}")
        noise = rng.normal(size=64) * (.012 if j >= 140 else 0)  # cosine about 0.995
        shown.append(features[i] + noise)
    return names, features, picked, listed, np.array(shown)


def test_the_evaluation_filter_finds_exact_renamed_and_reencoded_paintings():
    names, features, picked, listed, shown = fake_test_list()
    table = external.exclude(names, features, listed, shown, .97)
    assert set(np.flatnonzero(table.reason.ne(""))) == set(picked)
    assert external.counts(table) == {"external": 3000, "removed_by_name": 70, "removed_by_image": 130, "kept": 2800}
    keep = table.reason.eq("").to_numpy()
    done = external.require_clean([n for n, k in zip(names, keep) if k], features[keep], listed, shown, .97)
    assert done == {"checked": 200, "external_kept": 2800, "left": 0}


@pytest.mark.parametrize("position", [0, 100, 199])
def test_one_painting_left_over_stops_the_run(position):
    names, features, picked, listed, shown = fake_test_list()
    keep = external.exclude(names, features, listed, shown, .97).reason.eq("").to_numpy()
    keep[picked[position]] = True
    with pytest.raises(RuntimeError, match="STOP"):
        external.require_clean([n for n, k in zip(names, keep) if k], features[keep], listed, shown, .97)


def test_the_filter_needs_a_list_and_every_picture():
    with pytest.raises(ValueError):
        external.exclude(["a"], pictures(1), [], np.empty((0, 64)), .97)
    with pytest.raises(ValueError):
        external.exclude(["a", "b"], pictures(1), ["c"], pictures(1), .97)


def test_a_group_leaves_only_when_the_competition_sits_in_it():
    assert external.group_to_exclude(["test"] * 95 + ["train"] * 5, .9) == "test"
    assert external.group_to_exclude(["test"] * 60 + ["train"] * 40, .9) is None


def test_research_artifacts_are_refused():
    good = {"fitted_after_evaluation_filter": True, "label": "january"}
    assert external.refuse_research(good) == good
    for bad in ({}, {"label": external.RESEARCH}, good | {"label": external.RESEARCH}, {"label": "january"}):
        with pytest.raises(RuntimeError, match="STOP"):
            external.refuse_research(bad)


def test_preparation_stores_one_picture_per_painting_without_emotions(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    with zipfile.ZipFile(tmp_path / "wikiart.zip", "w") as z:
        for i, size in enumerate([(900, 600), (40, 50), (513, 512), (300, 2000)]):
            data = io.BytesIO()
            Image.fromarray(rng.integers(0, 255, (*size, 3), dtype=np.uint8)).save(data, "JPEG")
            z.writestr(f"wikiart/Realism/a_{i}.jpg", data.getvalue())
            if i == 0:
                z.writestr("wikiart/Baroque/a_0.jpg", data.getvalue())
            rows += [("Realism", e, l, f"a_{i}", s, "text") for e, l, s in (
                ("awe", "english", "train"), ("awe", "arabic", "train"), ("something else", "chinese", "train"))]
    rows += [("Baroque", "fear", "english", "a_0", "train", "x"), ("Realism", "fear", "english", "missing", "val", "x"),
             ("Realism", None, "english", "a_1", None, None), ("Realism", "awe", None, "a_1", "val", "x"),
             ("Realism", "awe", "english", None, "val", "x")]  # the real file has empty cells
    pd.DataFrame(rows, columns=["art_style", "emotion", "language", "painting", "split", "utterance"]).to_csv(
        tmp_path / "labels.csv", index=False)
    source = {k: {"name": n, "bytes": (tmp_path / n).stat().st_size} for k, n in (
        ("annotations", "labels.csv"), ("images", "wikiart.zip"))}
    fetched = []

    def fetch(part, target):
        fetched.append(part["name"])
        shutil.copyfile(tmp_path / part["name"], target)

    art, out = tmp_path / "art", tmp_path / "out"
    prepare.prepare({"external": {"source": source}}, art, out, tmp_path / "local", 1, lambda: None, fetch, ["a_2", "nowhere"])
    with tarfile.open(out / "competition_copies.tar") as tar:
        assert tar.getnames() == ["a-2.jpg"]
    fields = pd.read_csv(out / "fields.csv")
    assert fields.painting.tolist() == ["a_0", "a_1", "a_2", "a_3"] and "emotion" not in fields
    assert "emotion" not in pd.read_csv(out / "annotated.csv")
    assert not {"awe", "fear"} & set((out / "fields.csv").read_text().replace(",", "\n").split())
    assert fields.set_index("painting").splits.to_dict() == {
        "a_0": "train", "a_1": "none+train+val", "a_2": "train", "a_3": "train"}
    assert json.loads((out / "prepare.json").read_text())["empty_cells"] == {
        "art_style": 0, "emotion": 1, "language": 1, "painting": 1, "split": 1}
    assert pd.read_csv(out / "no_picture.csv").painting.tolist() == ["missing"]
    votes = pd.read_csv(art / "votes.csv.gz")
    assert votes.query("painting == 'a_0' and language == 'english'").votes.sum() == 2
    assert "something else" not in set(votes.emotion) and not (art / "raw/wikiart.zip").exists()
    with tarfile.open(art / "images/shard_000.tar") as tar:
        sizes = [Image.open(tar.extractfile(m)).size for m in tar.getmembers()]
    assert len(sizes) == 4 and all(w % 32 == h % 32 == 0 and 4096 <= w * h <= 262144 for w, h in sizes)
    for w, h in sizes:
        assert prepare.smart_size(h, w) == (h, w)  # V2 does not resize the stored picture again
    assert fetched == ["labels.csv", "wikiart.zip"]


# The external emotion model and the two arms.

LANGUAGES = ("english", "arabic", "chinese")


@pytest.fixture(scope="module")
def outside():
    """1,500 external paintings whose votes follow a known linear rule."""
    rng, x = np.random.default_rng(8), pictures(1500, 8, 16)
    names, true, rows = [f"e{i:04d}" for i in range(1500)], rng.normal(size=(3, 8, 16)) * 3, []
    for l, language in enumerate(LANGUAGES):
        p = np.exp(x @ true[l].T)
        for i, q in enumerate(p / p.sum(1, keepdims=True)):
            rows += [(names[i], language, e, n) for e, n in zip(EMOTIONS, rng.multinomial(5, q)) if n]
    votes = pd.DataFrame(rows, columns=["painting", "language", "emotion", "votes"])
    features = pd.DataFrame(x, index=names)
    fitted, receipt = model.fit_external(features, votes, CONFIG["external_model"], LANGUAGES)
    return features, votes, true, fitted, receipt


def test_the_external_model_learns_and_standardizes(outside):
    features, _, true, fitted, receipt = outside
    phi = fitted.phi(features.to_numpy())
    assert phi.shape == (1500, 24) and np.allclose(phi.mean(0), 0) and np.allclose(phi.std(0), 1)
    assert receipt["held_out"] == 300
    for i, language in enumerate(LANGUAGES):
        r = receipt[language]
        assert min(r["held_out_loss"].values()) < r["held_out_loss_of_the_vote_shares"] - .05
        assert r["penalty"] in CONFIG["external_model"]["penalties"]
        z = features.to_numpy() @ true[i].T
        got = phi[:, 8 * i:8 * i + 8]
        assert min(np.corrcoef(got[:, e], z[:, e] - z.mean(1))[0, 1] for e in range(8)) > .8
    assert np.array_equal(fitted.phi(features.to_numpy()[:1]), phi[:1]) or np.allclose(
        fitted.phi(features.to_numpy()[:1]), phi[:1], atol=1e-10)


def test_the_gradient_of_the_external_head_is_right():
    rng, x = np.random.default_rng(1), pictures(60, 1, 5).astype(np.float64)
    counts = rng.integers(0, 4, (60, 8)).astype(float)
    rule = {"ftol": 0, "gtol": 1e-9, "maxiter": 5000, "max_final_gradient": 1e-5}
    theta, _ = model.fit_language(x, counts, 1e-2, rule)

    def objective(t):
        return model.loss_of(x @ t[:, :-1].T + t[:, -1], counts) + .5 * 1e-2 * np.sum(t[:, :-1] ** 2)

    best = objective(theta)
    assert all(objective(theta + 1e-3 * rng.normal(size=theta.shape)) > best for _ in range(50))


def test_votes_must_belong_to_kept_paintings(outside):
    features, votes, *_ = outside
    with pytest.raises(ValueError):
        model.count_table(votes, features.index[:-1], LANGUAGES)
    with pytest.raises(ValueError):
        model.count_table(votes.assign(emotion="something else"), features.index, LANGUAGES)


def test_scale_zero_is_abc_and_other_scales_only_add_a_block():
    v2, phi = pd.DataFrame(pictures(6, 2, 10), index=list("abcdef")), pd.DataFrame(pictures(6, 3, 24) * 4, index=list("fedcba"))
    assert model.with_block(v2, phi, 0) is v2
    out = model.with_block(v2, phi, 2)
    assert np.array_equal(out.iloc[:, :10].to_numpy(), v2.to_numpy(dtype=np.float64))
    assert np.allclose(np.linalg.norm(out.iloc[:, 10:], axis=1), 2)
    assert np.allclose(out.loc["a"].iloc[10:], phi.loc["a"] / 4 * 2)


def test_the_five_block_similarity_is_the_mean_of_five_cosines():
    names = list("abcde")
    blocks = [pictures(5, s, 7).astype(np.float64) for s in range(4)]
    phi = pd.DataFrame(pictures(5, 9, 24) * 3, index=names)
    space = pd.DataFrame(np.hstack(blocks) / 2, index=names)
    got = model.five_block_space(space, phi).to_numpy()
    unit = phi.to_numpy() / np.linalg.norm(phi, axis=1, keepdims=True)
    assert np.allclose(got @ got.T, np.mean([b @ b.T for b in (*blocks, unit)], axis=0), atol=1e-6)


def test_the_smaller_scale_wins_a_tie():
    assert model.choose_scale({0: .4, .5: .4, 1: .39, 2: .4}) == 0
    assert model.choose_scale({0: .4, .5: .41, 1: .41, 2: .3}) == .5


# GPU job: chunks and picture access (the encoders are checked by the gate on the GPU).

def test_chunks_are_sealed_and_belong_to_their_ids(tmp_path):
    parts = embed.chunks([9, 3, 7, 1, 5], 2)
    assert parts == [[1, 3], [5, 7], [9]]
    values, identity = pictures(2, 4, 32), {"batch": 4}
    assert not embed.finished(tmp_path, parts[0], identity)
    embed.store(tmp_path, parts[0], values, identity)
    assert embed.finished(tmp_path, parts[0], identity)
    assert not embed.finished(tmp_path, [1, 4], identity) and not embed.finished(tmp_path, parts[0], {"batch": 8})
    path = tmp_path / f"{embed.chunk_name(parts[0])}.npy"
    assert np.abs(np.load(path).astype(np.float32) - values).max() < 1e-3
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    assert not embed.finished(tmp_path, parts[0], identity)
    with pytest.raises(ValueError):
        embed.store(tmp_path, parts[1], values * 2, identity)
    with pytest.raises(ValueError):
        embed.chunks([1, 1], 2)


def test_shards_return_the_picture_of_an_id(tmp_path):
    for number in (3, 1002):
        data = io.BytesIO()
        Image.new("RGB", (64, 32 * (number % 5 + 1)), (number % 255, 0, 0)).save(data, "JPEG")
        with tarfile.open(tmp_path / f"shard_{number // 1000:03d}.tar", "w") as tar:
            info = tarfile.TarInfo(f"{number:06d}.jpg")
            info.size = len(data.getvalue())
            tar.addfile(info, io.BytesIO(data.getvalue()))
    shards = embed.Shards(tmp_path)
    assert embed.rgb(shards[3]).size == (64, 128) and embed.rgb(shards[1002]).size == (64, 96)


# Rows with E and M.

def test_rows_use_their_own_heads_and_space(world):
    train, inner, outer, visual = world
    rng = np.random.default_rng(2)
    phi = pd.DataFrame(rng.normal(size=(len(visual), 24)), index=visual.index)
    space = model.five_block_space(visual, phi)
    same = [f.assign(**dict(zip(plan.E_COLUMNS, f[plan50.block_columns(plan50.ORIGINAL, False)].to_numpy().T)))
            for f in (inner, outer)]
    out = {r: plan.corrected(train, *same, visual, ABC, CONFIG, r, space).p_positive.to_numpy()
           for r in ("ABC", *CONFIG["rows"])}
    old = plan50.corrected(train, inner, outer, visual, ABC, "ABC").p_positive.to_numpy()
    assert np.array_equal(out["ABC"], old)
    for with_e, without in (("E", "ABC"), ("NE", "N"), ("EM", "M"), ("NEM", "NM")):
        assert np.array_equal(out[with_e], out[without])  # equal heads (scale 0) give the row without E
    assert len({tuple(out[r]) for r in ("ABC", "N", "M", "NM")}) == 4
    other = [f.assign(E_linear=.5) for f in same]
    assert not np.array_equal(plan.corrected(train, *other, visual, ABC, CONFIG, "E").p_positive.to_numpy(), old)
    assert np.array_equal(plan.corrected(train, *other, visual, ABC, CONFIG, "ABC").p_positive.to_numpy(), old)
    with pytest.raises(ValueError):
        plan.corrected(train, *same, visual, ABC, CONFIG, "M")


def test_the_pilot_gate_needs_a_gain_and_three_folds():
    assert plan.pilot_gate({"E": (-.001, 4), "M": (.0001, 3)}, CONFIG)["open"]
    assert not plan.pilot_gate({"E": (.001, 2), "M": (0, 5)}, CONFIG)["open"]


def test_only_votes_of_kept_paintings_are_exported(tmp_path):
    pd.DataFrame([(p, "english", "awe", 1) for p in "abc"], columns=["painting", "language", "emotion", "votes"]).to_csv(
        tmp_path / "v.csv", index=False)
    assert votes_job.export(tmp_path / "v.csv", {"a", "b"}, tmp_path / "o.csv") == {
        "paintings": 2, "rows": 2, "removed_rows": 1}
    assert pd.read_csv(tmp_path / "o.csv").painting.tolist() == ["a", "b"]


def test_the_pilot_sample_is_fixed():
    cfg = {"pilot_seed": 205101, "pilot_paintings": 10}
    ids = list(range(0, 300, 3))
    got = exclusion.pilot(ids, cfg)
    assert got == exclusion.pilot(ids[::-1], cfg) and len(set(got)) == 10 and set(got) <= set(ids)


def test_the_uploaded_bundle_runs_every_gpu_stage(tmp_path, monkeypatch):
    """The exact tar, unpacked elsewhere, with a fake encoder: every file the job reads must be in it."""
    pytest.importorskip("torch")
    repo, extra, job, art, out = (tmp_path / n for n in ("repo", "extra", "job", "art", "out"))
    for folder in (repo, extra / "gate", extra / "extra", job, art / "images", out):
        folder.mkdir(parents=True)

    def picture(number):
        data = io.BytesIO()
        Image.new("RGB", (64, 64), (number * 7 % 255, number % 251, 9)).save(data, "JPEG")
        return data.getvalue()

    def fake(images):
        x = np.array([[*i.getpixel((3, 3)), 1.] for i in images])
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    gate = [f"g{i}" for i in range(64)]
    for i, name in enumerate(gate):
        (extra / f"gate/{name}.jpg").write_bytes(picture(i))
    sealed = fake([Image.open(extra / f"gate/{n}.jpg") for n in gate])
    np.savez(extra / "gate.npz", keys=np.array(gate), v2=sealed, clip=sealed)
    (extra / "extra/p.jpg").write_bytes(picture(1))
    (extra / "batch.txt").write_text("8")
    (extra / "ids.txt").write_text(" ".join(map(str, range(0, 1300, 2))) + "\n1 3 5")
    with tarfile.open(extra / "competition_copies.tar", "w") as tar:
        info = tarfile.TarInfo("a.jpg")
        info.size = len(picture(2))
        tar.addfile(info, io.BytesIO(picture(2)))
    for shard, ids in ((0, range(1000)), (1, range(1000, 1300))):
        with tarfile.open(art / f"images/shard_{shard:03d}.tar", "w") as tar:
            for i in ids:
                info = tarfile.TarInfo(f"{i:06d}.jpg")
                info.size = len(picture(i))
                tar.addfile(info, io.BytesIO(picture(i)))
        (art / f"images/shard_{shard:03d}.json").write_text(json.dumps({"images": [[i, 64, 64] for i in ids]}))
    launcher.build("clip", repo, extra)
    with tarfile.open(repo / launcher.BUNDLE / "job.tar") as tar:
        tar.extractall(job, filter="data")

    class Fake:
        def __init__(self, spec, cache):
            assert spec["model"] and spec["revision"]

        def prepare(self, images):
            import torch
            return {"x": torch.tensor(fake(images))}

        def forward(self, inputs):
            return inputs["x"].numpy()

    monkeypatch.setattr(embed, "ROOT", job)
    monkeypatch.setattr(embed, "ClipL", Fake)
    monkeypatch.setattr(embed, "V2", Fake)
    monkeypatch.setattr(embed, "run_batches", lambda items, batch, shards, prepare, forward, workers: np.concatenate(
        [forward(b) for b in map(embed.Batches(items, batch, shards, prepare).__getitem__, range(-(-len(items) // batch)))]))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda: "none")
    monkeypatch.setattr("torch.cuda.max_memory_allocated", lambda: 0)
    cfg = embed.config()
    got = embed.stage_clip(cfg, art, out, job / "data", 0)
    assert (got["copies"], got["external"]) == (1, 1300) and got["lowest_gate_cosine"] > .9999
    assert np.load(out / "extra_clip.npz")["names"].tolist() == ["p"]
    assert set(embed.stage_bench(cfg, art, out, job / "data", 0)["batches"]) == {4, 8, 16, 32}
    for rank in (0, 1):
        embed.stage_v2(cfg, art, out, job / "data", 0, rank, 2, lambda: None)
    order, values, identity = fit_job.load_chunks(art / "v2", list(range(0, 1300, 2)), cfg)
    assert order == list(range(0, 1300, 2)) and identity["batch"] == 8
    assert fit_job.load_chunks(art / "v2", [1, 3, 5], cfg)[0] == [1, 3, 5]
    shards = embed.Shards(art / "images")
    assert np.abs(values - fake([embed.rgb(shards[i]) for i in order])).max() < 1e-3
    for value in embed.Shards(art / "images").open.values():
        value.close()
