"""EXP-045 fixture: the EXP-044 fixture overlay plus a val split drawn from the Development gold, a fake EXP-037 C6
bundle, the R1 ZIP, the real config generator, and an in-process Backend over the entrypoint dry run's fakes."""

import copy
import hashlib
import io
import json
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import exp040_fixture as fx40  # noqa: E402
import exp041_fixture as fx41  # noqa: E402
import exp044_fixture as fx44  # noqa: E402
from st3 import data  # noqa: E402
from st3.exp036_io import read  # noqa: E402
from st3.exp038_io import Clock, encode_members, restore_overlay, write_submission  # noqa: E402

POS, NEG = sorted(data.POSITIVE), sorted(data.NEGATIVE)


LANGUAGES = ("Arabic", "English", "Hausa", "Korean", "Thai")


def sha(content):
    return hashlib.sha256(content).hexdigest()


def val_annotations(base, caption="caption"):
    """Official-looking val rows whose binary votes aggregate exactly to the fixture's Development gold."""
    dev = data.read_dev_input(base)
    gold = pd.read_csv(base / "scoring/dev_gold.csv")
    image = dict(zip(dev.painting, dev.image))
    rows = []
    for r in gold.itertuples():
        for v in range(r.n):
            rows.append((r.painting, r.language, image[r.painting], "val", POS[v % 4] if v < r.k else NEG[v % 4],
                         caption))
        rows.append((r.painting, r.language, image[r.painting], "val", "other", caption))
    return pd.DataFrame(rows, columns=[*data.ANNOTATION_COLUMNS, "caption"])


def c6_bundle(folder):
    folder.mkdir(parents=True)
    (folder / "bundle.json").write_text(json.dumps({"stage": "C", "epoch": 6, "parent": "archived", "languages": {
        n: i for i, n in enumerate(LANGUAGES)}}), encoding="utf-8")
    (folder / "inference.pt").write_bytes(b"archived fake checkpoint")
    (folder / "seal.json").write_text(json.dumps({"identity": {"fixture": "exp037"}, "files": {
        n: sha((folder / n).read_bytes()) for n in ("bundle.json", "inference.pt")}}), encoding="utf-8")
    return folder


def r1_zip(built44, tmp):
    """R1 on Development from the fixture's archived K1 and C6, through the EXP-044 row code."""
    import run_exp038 as r38
    import run_exp039 as r39
    import run_exp043 as r43
    from st3 import exp044 as plan44

    ctx = fx44.context(built44, tmp / "r44")
    dev = r38.population(ctx)["dev"]
    frames = {"K": r43.development_k1(ctx), "C6": r39.components(ctx)[1]}
    r1 = plan44.compose("R1", plan44.row_weights(ctx.config)["R1"], frames, dev[data.KEYS], ctx.config)
    return write_submission(r1, dev, tmp / "r1", "exp044_R1_submission")


def aligned_captions(members, base, config):
    """The EXP-043 fixture's caption sums are a stand-in row; EXP-045 needs one row per training pair."""
    annotations = pd.read_csv(base / "training/annotations.csv", dtype=str, keep_default_na=False)
    pairs = data.training_pairs(annotations).sort_values(data.KEYS, ignore_index=True)
    buffer = io.BytesIO()
    np.savez(buffer, total=np.random.default_rng(45).normal(size=(len(pairs), 6)).astype(np.float32),
             counts=pairs.n.to_numpy(), painting=pairs.painting.to_numpy(dtype=str),
             language=pairs.language.to_numpy(dtype=str))
    name, seal = "exp043/captions/raw.npz", json.loads(members["exp043/captions/seal.json"])
    seal["files"]["raw.npz"] = sha(buffer.getvalue())
    members |= {name: buffer.getvalue(), "exp043/captions/seal.json": json.dumps(seal).encode()}
    pins = config["reuse"]["exp043"]["files_sha256"]
    pins |= {n: sha(members[n]) for n in (name, "exp043/captions/seal.json")}


def build(tmp):
    import make_exp045_config
    import package_exp045

    built44 = fx44.build(tmp / "x44")
    overlay44 = fx40.zip_dir(built44["mounted"], tmp / "upload44/exp044_inputs.zip", "exp044_inputs/")
    handoff44 = {"archive_sha256": sha(overlay44.read_bytes()), "manifest_sha256": built44["overlay_sha"]}
    val = val_annotations(built44["base"])
    val_csv = tmp / "val_annotations.csv"
    val_csv.write_bytes(val.to_csv(index=False, lineterminator="\n").encode())
    bundle, best = c6_bundle(tmp / "c6"), r1_zip(built44, tmp)
    config44 = copy.deepcopy(built44["config"])
    config44["forecast"]["calibration"] |= {"exp043_c6_real_seconds": [7366.]}
    config = make_exp045_config.build(config44, handoff44, overlay44, bundle, best, val_csv,
                                      make_exp045_config.populations(built44["base"], val))
    config["smoke"] |= {"steps": 2, "limit_seconds": 60, "images": 4, "inference_images": 4}
    config["rehearsal"] |= {"decoy_images": 3, "missing_language_pairs": 4}
    members = (package_exp045.carried_members(built44["overlay"])
               | package_exp045.new_members(bundle, best, val_csv, config) | {"runtime/scripts/run_exp045.py": b"#\n"})
    aligned_captions(members, built44["base"], config)
    stored, encoded = encode_members(members)
    mounted = tmp / "mounted45"
    for name, content in stored.items():
        (mounted / name).parent.mkdir(parents=True, exist_ok=True)
        (mounted / name).write_bytes(content)
    manifest = {"source": "fixture45", "base": {"manifest_sha256": built44["base_sha"]},
                "references": config["references"], "files": {n: sha(c) for n, c in sorted(stored.items())},
                "encoded": encoded, "population": {}}
    content = (json.dumps(manifest, indent=2) + "\n").encode()
    (mounted / "exp045_manifest.json").write_bytes(content)
    digest = sha(content)
    restored = restore_overlay(mounted, digest, built44["base_sha"], tmp / "overlay45",
                               manifest_name="exp045_manifest.json")
    return built44 | {"overlay": restored, "mounted": mounted, "overlay_sha": digest, "config": config,
                      "members": members, "val": val, "best44": best, "bundle37": bundle}


def context(built, tmp, hours=10., **extra):
    import run_exp045

    table = {"clip": {"python": sys.executable}, "siglip2_base": {"python": sys.executable}}
    return run_exp045.Context(base=built["base"], overlay=extra.pop("overlay", built["overlay"]),
                              root=tmp / "working/exp045_run", output=tmp / "working", base_sha=built["base_sha"],
                              overlay_sha=built["overlay_sha"], clock=Clock(time.time(), hours, 60),
                              config=copy.deepcopy(extra.pop("config", built["config"])),
                              track1=copy.deepcopy(built["track1"]), neighborhood=copy.deepcopy(built["neighborhood"]),
                              interpreters=extra.pop("interpreters", table), echo=False, **extra)


class Backend(fx41.Backend):
    """EXP-045 children in-process. ``settings`` go to the fakes (``fail`` by job, ``replay_shift``)."""

    def __init__(self, ctx, settings=None, **kwargs):
        import dry_run_exp045

        super().__init__(ctx, **kwargs)
        lookup = dry_run_exp045.lookup_settings(ctx, ctx.root.parent / "tmp_lookup")
        self.settings = {"calls": str(ctx.root.parent / "tmp_fake_calls")} | lookup | (settings or {})
        self.jobs = []
        self.snapshot_lock = threading.Lock()

    def fetch(self, name):
        self.step("fetch", name)
        folder = self.ctx.root.parent / "tmp_snapshots" / name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def job(self, command, body, gpu, deadline, label, limit=None):
        import entrypoint_dry_run as dry

        with self.lock:
            self.jobs.append((command, label, gpu))
        return json.loads(json.dumps(dry.fake_exp045_child(command, body, self.settings)))

    def extract(self, arm, items, folder, identity, deadline, gpus):
        import entrypoint_dry_run as dry
        from st3.exp038_io import save_features

        self.step("extract", arm, gpus)
        digests = [i[0] for i in items]
        rows = dry.lookup_rows(self.settings["lookup"], arm, digests)
        save_features(folder, digests, rows + self.settings.get("v2_shift", 0.), identity)


@contextmanager
def feature_workers(built, settings):
    """The Track 1 workers replaced by the dry run's fake, at the fixture's feature widths."""
    from unittest import mock

    import entrypoint_dry_run as dry
    from st3 import competition_challenger, e50_inference

    widths = {n: {"width": w, "batch_size": 2} for n, w in built["track1"]["feature_widths"].items()}
    with mock.patch.object(competition_challenger, "production_encoders", lambda: widths), \
            mock.patch.object(e50_inference.subprocess, "run",
                              lambda command, **kwargs: dry.fake_e50_worker(command, settings)):
        yield


def run(built, tmp, settings=None, smoke=False, hours=10., **extra):
    import run_exp045

    ctx = context(built, tmp, hours=hours, **extra)
    backend = Backend(ctx, settings)
    with feature_workers(built, backend.settings):
        result = run_exp045.run_pipeline(ctx, backend, smoke=smoke)
    return ctx, backend, result


__all__ = ["build", "context", "Backend", "feature_workers", "run", "read"]
