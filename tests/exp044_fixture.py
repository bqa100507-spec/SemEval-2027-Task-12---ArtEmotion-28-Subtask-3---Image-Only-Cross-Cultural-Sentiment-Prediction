"""EXP-044 fixture: the EXP-043 fixture overlay, a real EXP-043 fixture run (its results ZIP: the sealed P2 folder,
caption sums and run.json), the real config generator and packager, and an in-process Backend whose GPU children are
the entrypoint dry run's EXP-044 fakes (real fold split and leakage assertions, fake probabilities)."""

import copy
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import exp040_fixture as fx40  # noqa: E402
import exp041_fixture as fx41  # noqa: E402
import exp043_fixture as fx43  # noqa: E402
from st3.exp036_io import read  # noqa: E402
from st3.exp038_io import Clock, encode_members, restore_overlay  # noqa: E402

FAKE_QWEN8B_CONFIG = json.dumps({"text_config": {"hidden_size": 4096, "num_hidden_layers": 36}}).encode()


def sha(content):
    return hashlib.sha256(content).hexdigest()


def exp043_run(built43, tmp):
    """The EXP-043 pipeline on its fixture: the results ZIP EXP-044 reuses."""
    import run_exp043

    ctx = fx43.context(built43, tmp / "r43")
    run_exp043.run_pipeline(ctx, fx43.Backend(ctx))
    return ctx.output / "exp043_results.zip"


def build(tmp):
    import make_exp044_config
    import package_exp044

    built43 = fx43.build(tmp / "x43")
    results = exp043_run(built43, tmp)
    overlay43 = fx40.zip_dir(built43["mounted"], tmp / "upload43/exp043_inputs.zip", "exp043_inputs/")
    handoff43 = {"archive_sha256": sha(overlay43.read_bytes()), "manifest_sha256": built43["overlay_sha"]}
    audit = {"files": {"exp043_results.zip": {"sha256": sha(results.read_bytes())}}}
    base43 = copy.deepcopy(built43["config"])
    base43["snapshots"]["QWEN8B"]["metadata_git_blobs"]["config.json"] = make_exp044_config.git_blob(FAKE_QWEN8B_CONFIG)
    config = make_exp044_config.build(base43, read(ROOT / "configs/exp037.json"), FAKE_QWEN8B_CONFIG, handoff43,
                                      overlay43, results, audit)
    config["smoke"] |= {"steps": 2, "limit_seconds": 60}
    config["plausibility"]["minimum_full_contrast"] = 0.0
    config["forecast"]["calibration"]["real_over_forecast"] = 1.0  # the fixture EXP-043 run has no real timings
    members = (package_exp044.carried_members(built43["overlay"]) | package_exp044.reused_members(results, config)
               | {"runtime/scripts/run_exp044.py": b"#\n"})
    stored, encoded = encode_members(members)
    mounted = tmp / "mounted44"
    for name, content in stored.items():
        (mounted / name).parent.mkdir(parents=True, exist_ok=True)
        (mounted / name).write_bytes(content)
    manifest = {"source": "fixture44", "base": {"manifest_sha256": built43["base_sha"]},
                "references": config["references"], "files": {n: sha(c) for n, c in sorted(stored.items())},
                "encoded": encoded, "population": {}}
    content = (json.dumps(manifest, indent=2) + "\n").encode()
    (mounted / "exp044_manifest.json").write_bytes(content)
    digest = sha(content)
    restored = restore_overlay(mounted, digest, built43["base_sha"], tmp / "overlay44",
                               manifest_name="exp044_manifest.json")
    return built43 | {"overlay": restored, "mounted": mounted, "overlay_sha": digest, "config": config,
                      "members": members, "results43": results, "audit43": audit, "overlay43": overlay43,
                      "handoff43": handoff43, "config43": built43["config"]}


def context(built, tmp, hours=10., **extra):
    import run_exp044

    return run_exp044.Context(base=built["base"], overlay=extra.pop("overlay", built["overlay"]),
                              root=tmp / "working/exp044_run", output=tmp / "working", base_sha=built["base_sha"],
                              overlay_sha=built["overlay_sha"], clock=Clock(time.time(), hours, 60),
                              config=copy.deepcopy(extra.pop("config", built["config"])),
                              track1=copy.deepcopy(built["track1"]), neighborhood=copy.deepcopy(built["neighborhood"]),
                              echo=False, **extra)


class Backend(fx41.Backend):
    """EXP-044 children in-process through ``entrypoint_dry_run.fake_exp044_child``.

    ``settings`` go to the fake (rates, quality, fits_8b, fail by command); ``job_fail`` maps a job label to an
    exception raised instead of running it.
    """

    def __init__(self, ctx, settings=None, job_fail=None, **kwargs):
        super().__init__(ctx, **kwargs)
        self.settings = {"calls": str(ctx.root.parent / "tmp_fake_calls")} | (settings or {})
        self.job_fail = job_fail or {}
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
        if label in self.job_fail:
            raise self.job_fail[label]
        return json.loads(json.dumps(dry.fake_exp044_child(command, body, self.settings)))


__all__ = ["build", "context", "Backend", "mock"]
