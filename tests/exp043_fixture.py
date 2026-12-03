"""EXP-043 fixture: the EXP-042 fixture overlay, a real EXP-042 fixture run (its results ZIP and its deterministic
B2_K1 ZIP), the real config generator and packager, and an in-process Backend whose GPU children are the
entrypoint dry run's EXP-043 fakes (real fold split and leakage assertion, fake probabilities)."""

import copy
import hashlib
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import exp039_fixture as fx39  # noqa: E402
import exp040_fixture as fx40  # noqa: E402
import exp041_fixture as fx41  # noqa: E402
import exp042_fixture as fx42  # noqa: E402
from st3 import submission  # noqa: E402
from st3.exp036_io import read  # noqa: E402
from st3.exp038_io import Clock, encode_members, restore_overlay  # noqa: E402

FIXED_LEGACY = {"date_time": list(submission.FIXED_DATE_TIME), "mode": format(submission.FIXED_MODE, "o")}


def sha(content):
    return hashlib.sha256(content).hexdigest()


def exp042_run(built42, tmp):
    """The EXP-042 pipeline on its fixture, ACCEPTED with K1: the results ZIP and the B2_K1 best ZIP."""
    import run_exp042
    from st3 import exp042 as plan42
    from st3 import key_audit

    ctx = fx42.context(built42, tmp / "r42")
    backend = fx42.Backend(ctx, built42["v2"])
    with mock.patch.object(plan42, "select", lambda decisions, tolerance: "K1"), \
            mock.patch.object(key_audit, "qwen_class_keys", fx39.fake_class_keys):
        run_exp042.run_pipeline(ctx, backend)
    return ctx.output / "exp042_results.zip", ctx.output / "exp042_best_submission.zip"


def build(tmp):
    import make_exp043_config
    import package_exp043

    built42 = fx42.build(tmp / "x42")
    results, best = exp042_run(built42, tmp)
    overlay42 = fx40.zip_dir(built42["mounted"], tmp / "upload42/exp042_inputs.zip", "exp042_inputs/")
    handoff42 = {"archive_sha256": sha(overlay42.read_bytes()), "manifest_sha256": built42["overlay_sha"]}
    audit = {"files": {"exp042_results.zip": {"sha256": sha(results.read_bytes())},
                       "exp042_best_submission.zip": {"sha256": sha(best.read_bytes())}}}
    runtime = built42["base"] / "runtime"
    for rel in make_exp043_config.WORKER_FILES:  # The base dataset's copy of the pinned worker code.
        (runtime / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, runtime / rel)
    config = make_exp043_config.build(copy.deepcopy(built42["config"]), read(ROOT / "configs/exp036.json"),
                                      read(ROOT / "configs/competition_semantic_vlm.json"),
                                      lambda rel: (runtime / rel).read_bytes(), handoff42, overlay42, results, audit,
                                      best_sha=sha(best.read_bytes()), legacy=FIXED_LEGACY)
    config["smoke"] |= {"steps": 2, "limit_seconds": 60}
    config["plausibility"]["minimum_full_contrast"] = 0.0
    members = (package_exp043.carried_members(built42["overlay"]) | package_exp043.reused_members(results, config)
               | {"runtime/scripts/run_exp043.py": b"#\n"})
    stored, encoded = encode_members(members)
    mounted = tmp / "mounted43"
    for name, content in stored.items():
        (mounted / name).parent.mkdir(parents=True, exist_ok=True)
        (mounted / name).write_bytes(content)
    manifest = {"source": "fixture43", "base": {"manifest_sha256": built42["base_sha"]},
                "references": config["references"], "files": {n: sha(c) for n, c in sorted(stored.items())},
                "encoded": encoded, "population": {}}
    content = (json.dumps(manifest, indent=2) + "\n").encode()
    (mounted / "exp043_manifest.json").write_bytes(content)
    digest = sha(content)
    restored = restore_overlay(mounted, digest, built42["base_sha"], tmp / "overlay43",
                               manifest_name="exp043_manifest.json")
    return built42 | {"overlay": restored, "mounted": mounted, "overlay_sha": digest, "config": config,
                      "members": members, "results42": results, "best42": best, "audit42": audit,
                      "overlay42": overlay42, "handoff42": handoff42}


def context(built, tmp, hours=10., **extra):
    import run_exp043

    return run_exp043.Context(base=built["base"], overlay=extra.pop("overlay", built["overlay"]),
                              root=tmp / "working/exp043_run", output=tmp / "working", base_sha=built["base_sha"],
                              overlay_sha=built["overlay_sha"], clock=Clock(time.time(), hours, 60),
                              config=copy.deepcopy(extra.pop("config", built["config"])),
                              track1=copy.deepcopy(built["track1"]), neighborhood=copy.deepcopy(built["neighborhood"]),
                              echo=False, **extra)


class Backend(fx41.Backend):
    """EXP-043 children in-process through ``entrypoint_dry_run.fake_exp043_child``.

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
        return json.loads(json.dumps(dry.fake_exp043_child(command, body, self.settings)))


__all__ = ["build", "context", "Backend", "FIXED_LEGACY"]
