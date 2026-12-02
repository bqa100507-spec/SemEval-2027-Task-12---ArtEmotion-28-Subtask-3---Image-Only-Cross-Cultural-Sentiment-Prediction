"""EXP-042 fixture: the EXP-041 fixture overlay plus a synthetic EXP-041 results ZIP holding a sealed V2 cache and
EXP-041's V2 replay references, all going through the real config generator and packager checks."""

import copy
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import exp040_fixture as fx40  # noqa: E402
import exp041_fixture as fx41  # noqa: E402
from st3 import data  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3.exp038_io import Clock, encode_members, restore_overlay, save_features  # noqa: E402

WIDTH = 7


def sha(content):
    return hashlib.sha256(content).hexdigest()


def v2_values(count, seed=41):
    values = np.random.default_rng(seed).normal(size=(count, WIDTH)).astype(np.float32)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def results_zip(built41, tmp):
    """A stand-in for the EXP-041 results ZIP: the sealed V2 cache, and the V2 OOF/Development references computed
    with the real Track 1 recipe on the fixture population (as EXP-041 computed them)."""
    import run_exp038 as r38
    import run_exp041 as r41

    ctx = fx41.context(built41, tmp / "r41")
    ctx.identity = {"fixture": "exp041"}
    items = r38.image_items(ctx)
    values = v2_values(len(items))
    folder = tmp / "v2"
    save_features(folder, [i[0] for i in items], values, ctx.identity | {"arm": "V2"})
    features = r41.r39.features_for(ctx, ("E1", "E2", "E3")) | {"V2": r38.arm_frame(ctx, values, items)}
    pop = r38.population(ctx)
    gold, rule = pop["gold"], ctx.track1["ridge"]
    pieces = []
    for fold, held in gold.groupby("fold"):
        head, _ = science.fit_arm("V2", gold.loc[gold.fold.ne(fold)], features, None, rule)
        keys = held[data.KEYS].reset_index(drop=True)
        pieces.append(keys.assign(V2=science.arm_probabilities(head, keys, features, None, "V2"), fold=int(fold)))
    head, _ = science.fit_arm("V2", pop["train"], features, None, rule)
    dev = pop["dev"][data.KEYS].reset_index(drop=True)
    dev = dev.assign(V2=science.arm_probabilities(head, dev, features, None, "V2"))
    members = {"features/V2/features.npz": (folder / "features.npz").read_bytes(),
               "features/V2/seal.json": (folder / "seal.json").read_bytes(),
               "p2/oof.csv": pd.concat(pieces).to_csv(index=False, lineterminator="\n", float_format="%.6f").encode(),
               "development/predictions.csv": dev.to_csv(index=False, lineterminator="\n", float_format="%.6f").encode(),
               "run.json": json.dumps({"fixture": "exp041"}).encode()}
    path = tmp / "exp041_results.zip"
    with ZipFile(path, "w") as z:
        z.writestr("export_manifest.json", json.dumps({"identity": "x", "files": {n: sha(c) for n, c in members.items()}}))
        for name, content in members.items():
            z.writestr(name, content)
    audit = {"files": {"exp041_results.zip": {"sha256": sha(path.read_bytes())}},
             "v2_features": {"rows": len(items), "width": WIDTH, "features_npz_sha256": sha(members[
                 "features/V2/features.npz"]), "seal_sha256": sha(members["features/V2/seal.json"])}}
    state = "".join(f"`{audit['v2_features'][k][:8]}…`" for k in ("features_npz_sha256", "seal_sha256"))
    return path, audit, state, values


def build(tmp):
    import make_exp042_config
    import package_exp042

    built41 = fx41.build(tmp / "x41")
    overlay41 = fx40.zip_dir(built41["mounted"], tmp / "upload41/exp041_inputs.zip", "exp041_inputs/")
    handoff41 = {"archive_sha256": sha(overlay41.read_bytes()), "manifest_sha256": built41["overlay_sha"]}
    config41 = copy.deepcopy(built41["config"])
    config41["arms"]["V2"]["width"] = WIDTH
    results, audit, state, values = results_zip(built41, tmp)
    config = make_exp042_config.build(config41, overlay41, handoff41, results, audit, state)
    config["smoke"]["images"] = 4
    members = (package_exp042.carried_members(built41["overlay"]) | package_exp042.reused_members(results, config)
               | {"runtime/scripts/run_exp042.py": b"#\n"})
    stored, encoded = encode_members(members)
    mounted = tmp / "mounted42"
    for name, content in stored.items():
        (mounted / name).parent.mkdir(parents=True, exist_ok=True)
        (mounted / name).write_bytes(content)
    manifest = {"source": "fixture42", "base": {"manifest_sha256": built41["base_sha"]},
                "references": config["references"],
                "files": {n: sha(c) for n, c in sorted(stored.items())}, "encoded": encoded, "population": {}}
    content = (json.dumps(manifest, indent=2) + "\n").encode()
    (mounted / "exp042_manifest.json").write_bytes(content)
    digest = sha(content)
    restored = restore_overlay(mounted, digest, built41["base_sha"], tmp / "overlay42",
                               manifest_name="exp042_manifest.json")
    return built41 | {"overlay": restored, "mounted": mounted, "overlay_sha": digest, "config": config,
                      "members": members, "results41": results, "audit41": audit, "state": state, "v2": values}


def context(built, tmp, hours=10., **extra):
    import run_exp042

    return run_exp042.Context(base=built["base"], overlay=extra.pop("overlay", built["overlay"]),
                              root=tmp / "working/exp042_run", output=tmp / "working", base_sha=built["base_sha"],
                              overlay_sha=built["overlay_sha"], clock=Clock(time.time(), hours, 60),
                              config=copy.deepcopy(built["config"]), track1=copy.deepcopy(built["track1"]),
                              neighborhood=copy.deepcopy(built["neighborhood"]), echo=False, **extra)


class Backend(fx41.Backend):
    """Mock V2 child. ``live`` maps a live-check run ('original' or 'evaluation_day') to a perturbation size."""

    def __init__(self, ctx, values, live=None, **kwargs):
        super().__init__(ctx, **kwargs)
        self.values, self.live = values, live or {}

    @contextmanager
    def using(self, arm):
        import entrypoint_dry_run as dry

        self.step("fetch", arm)
        yield dry.fake_snapshot(self.ctx.root / "tmp_snapshots", self.ctx.config["arms"][arm], fx41.CHECKPOINTS[arm])

    def extract(self, arm, items, folder, identity, deadline, gpus):
        import run_exp038 as r38

        self.step("extract", arm, gpus)
        row = {item[0]: i for i, item in enumerate(r38.image_items(self.ctx))}
        values = self.values[[row[i[0]] for i in items]].copy()
        kind = "evaluation_day" if Path(folder).name == "evaluation_day_batches" else "original"
        values += self.live.get(kind, 0.)
        save_features(folder, [i[0] for i in items], values, identity)


__all__ = ["build", "context", "Backend", "results_zip", "WIDTH"]
