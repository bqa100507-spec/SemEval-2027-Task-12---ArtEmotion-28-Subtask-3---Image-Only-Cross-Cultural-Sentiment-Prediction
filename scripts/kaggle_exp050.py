#!/usr/bin/env python3
"""EXP-050 on Kaggle (two T4): build the private inputs and the notebook, push, watch, download and verify.

    build | upload | push | poll

The base images come from the existing private EXP-037 dataset. The CLI signs in by itself; this script never reads or
prints credentials. State: ``runs/exp050/kaggle_state.json``. A failed run is reported and never pushed again by itself.
"""

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import package_exp042  # noqa: E402
from build_exp038_notebook import cell  # noqa: E402
from build_exp039_notebook import DEFS  # noqa: E402
from build_exp045_notebook import notebook  # noqa: E402
from kaggle_exp048 import ACCELERATOR, CliError, authorized, kaggle, log, pushed_version, run_state, username  # noqa: E402
from package_exp048 import SOURCES  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import check_config_pins, restore_overlay, unpack_overlay  # noqa: E402

PREFIX, MANIFEST, ARCHIVE = "exp050_inputs/", "exp050_manifest.json", "exp050_inputs.zip"
DATASET, KERNEL, BOOK = "exp050-inputs", "exp050-views", "EXP050_Kaggle.ipynb"
V2 = "exp041/features/V2/features.npz"

HEADER = """# EXP-050 · Views and looks of the sealed V2-8B encoder

Inputs: the private `exp037-inputs` and `exp050-inputs` datasets. Settings: **GPU T4 ×2**, **Internet on**. Set
`AUTHORIZE_RUN = True`, then **Run All**. Expected time: 1 to 1.5 hours.

It embeds 1,656 pictures in seven looks. The first 64 originals must reproduce the sealed V2 features within 1e-3 or
the run stops. `exp050_status.json` ends with `COMPLETE`, or with `RESUMABLE_STOP`: add this version's output as an
input of a new run and select Run All again. Nothing here is a submission. Keep it private.
"""
CONFIG = "AUTHORIZE_RUN = False\nSESSION_HOURS = 4\n"
LOCATE = '''STARTED = time.time()
MOUNT, OUTPUT, TEMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/kaggle/temp")
BASE_SHA, OVERLAY_SHA = "{base_manifest}", "{manifest}"
if not AUTHORIZE_RUN:
    raise RuntimeError("Attach both private inputs, enable GPU T4 x2 and Internet, set AUTHORIZE_RUN = True.")
probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
if probe.returncode != 0 or "GPU 1" not in probe.stdout:
    raise RuntimeError("Select GPU T4 x2 in Kaggle Settings, then Run All again.")
print(probe.stdout.strip())
base_root, base_manifest = locate(MOUNT, TEMP / "exp050_base", "exp037_manifest.json", BASE_SHA,
                                  "exp037_inputs.zip", "{base_archive}", "exp037_inputs")
overlay_root, overlay_manifest = locate(MOUNT, TEMP / "exp050_overlay_zip", "exp050_manifest.json", OVERLAY_SHA,
                                        "exp050_inputs.zip", "{archive}", "exp050_inputs")
if overlay_manifest["source"] != "{source}" or overlay_manifest["base"]["manifest_sha256"] != BASE_SHA:
    raise ValueError("The overlay was prepared for a different worker or base dataset")
print("Verified", len(base_manifest["files"]), "base files and", len(overlay_manifest["files"]), "overlay files")
RESUME = sorted(p for p in MOUNT.rglob("exp050_views") if p.is_dir())
print("Earlier output to resume:", RESUME or "none")
'''
LAUNCH = '''command = [sys.executable, "-u", str(overlay_root / "runtime/scripts/exp050_kaggle.py"), "--base", str(base_root),
           "--overlay", str(overlay_root), "--base-sha", BASE_SHA, "--overlay-sha", OVERLAY_SHA,
           "--started", str(STARTED), "--hours", str(SESSION_HOURS)]
if RESUME:
    command.extend(("--resume", *map(str, RESUME)))
stream(command, env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"})
'''
SUMMARY = 'print((OUTPUT / "exp050_status.json").read_text())\n'


def make_notebook(handoff):
    return notebook([cell("markdown", HEADER), cell("code", CONFIG), cell("code", DEFS),
                     cell("code", LOCATE.format(**handoff)), cell("code", LAUNCH), cell("code", SUMMARY)])


def build(folder, source, features):
    """exp050_inputs.zip (one commit and the sealed V2 features), its handoff receipt and the pinned notebook."""
    config = read(ROOT / "configs/exp050.json")
    check_config_pins(config)
    if sha(features) != config["inputs"]["v2_features_sha256"]:
        raise ValueError("The V2 features differ from their pin")
    commit = subprocess.check_output(["git", "rev-parse", f"{source}^{{commit}}"], cwd=ROOT, text=True).strip()
    tree = subprocess.check_output(["git", "archive", "--format=zip", commit, *SOURCES], cwd=ROOT)
    with ZipFile(io.BytesIO(tree)) as runtime:
        if json.loads(runtime.read("configs/exp050.json")) != config:
            raise ValueError("The committed EXP-050 config differs from the working copy")
        members = {f"runtime/{n}": runtime.read(n) for n in runtime.namelist() if not n.endswith("/")}
    members[V2] = features.read_bytes()
    names = [PREFIX + n for n in members]
    if any(not re.fullmatch(r"[A-Za-z0-9._/-]+", n) for n in names) or len({n.lower() for n in names}) != len(names):
        raise ValueError("A file name is not safe for Kaggle")
    base = read(folder.parent / "exp048/handoff/exp048_handoff.json")
    target = folder / "handoff"
    target.mkdir(parents=True)  # a finished handoff is never overwritten
    archive = target / ARCHIVE
    manifest = {"experiment": "EXP-050", "source": commit, "evaluation_data": "none",
                "packaging": "archive-like members as .b64",
                "base": {"zip_sha256": base["base_zip_sha256"], "manifest_sha256": base["base_manifest_sha256"]}}
    with mock.patch.multiple(package_exp042, PREFIX=PREFIX, MANIFEST=MANIFEST):
        manifest_sha, _ = package_exp042.write_overlay(members, archive, manifest)
    with tempfile.TemporaryDirectory() as scratch:
        mounted = unpack_overlay(archive, Path(scratch) / "m", manifest_sha, sha(archive), manifest_name=MANIFEST,
                                 prefix=PREFIX)
        restored = restore_overlay(mounted, manifest_sha, base["base_manifest_sha256"], Path(scratch) / "r",
                                   manifest_name=MANIFEST)
        if sha(restored / V2) != config["inputs"]["v2_features_sha256"]:
            raise ValueError("The restored V2 features differ from their pin")
    handoff = {"archive": sha(archive), "manifest": manifest_sha, "source": commit, "files": len(members),
               "base_archive": base["base_zip_sha256"], "base_manifest": base["base_manifest_sha256"]}
    write(target / "exp050_handoff.json", handoff)
    (ROOT / "notebooks" / BOOK).write_text(json.dumps(make_notebook(handoff), indent=1, ensure_ascii=False) + "\n",
                                           encoding="utf-8", newline="\n")
    log(f"built {archive} ({archive.stat().st_size / 1e6:.1f} MB) from {commit[:7]}")


class Run:
    def __init__(self, folder, cli=kaggle):
        self.folder, self.cli, self.path = folder, cli, folder / "kaggle_state.json"
        self.state = read(self.path) if self.path.is_file() else {}
        if "user" not in self.state:
            self.state["user"] = username(cli("config", "view"))
        self.user = self.state["user"]

    def save(self, **values):
        self.state |= values
        write(self.path, self.state)

    def upload(self):
        handoff, folder = read(self.folder / "handoff/exp050_handoff.json"), self.folder / "kaggle_push/dataset"
        if self.state.get("dataset"):
            raise SystemExit("The dataset was already created")
        if sha(self.folder / "handoff" / ARCHIVE) != handoff["archive"]:
            raise SystemExit("The ZIP differs from its handoff receipt; nothing was uploaded")
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        shutil.copy2(self.folder / "handoff" / ARCHIVE, folder)
        ref = f"{self.user}/{DATASET}"
        write(folder / "dataset-metadata.json", {"title": DATASET, "id": ref, "licenses": [{"name": "other"}]})
        answer = self.cli("datasets", "create", "-p", folder, timeout=3600)  # private unless --public is given
        if re.search(r"error|public dataset is being created", answer, re.I):
            raise CliError(answer[-800:])
        self.save(dataset={"ref": ref, "zip_sha256": handoff["archive"]})
        for _ in range(60):
            time.sleep(10)
            try:
                if "ready" in self.cli("datasets", "status", ref).lower():
                    return log(f"{ref} is ready")
            except CliError:  # a new dataset answers 403 for some seconds
                pass
        raise CliError(f"{ref} is not ready")

    def push(self):
        if self.state.get("kernel"):
            raise SystemExit("The notebook was already pushed; a new run needs a new approval")
        folder, ref = self.folder / "kaggle_push/notebook", f"{self.user}/{KERNEL}"
        folder.mkdir(parents=True, exist_ok=True)
        text = (ROOT / "notebooks" / BOOK).read_text(encoding="utf-8")
        if read(self.folder / "handoff/exp050_handoff.json")["archive"] not in text:
            raise SystemExit("The notebook is not pinned to this handoff")
        (folder / BOOK).write_text(authorized(text), encoding="utf-8", newline="\n")
        base = read(self.folder.parent / "exp048/kaggle_state.json")["base"]
        write(folder / "kernel-metadata.json", {
            "id": ref, "title": KERNEL.replace("-", " "), "code_file": BOOK, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": ACCELERATOR,
            "dataset_sources": [f"{self.user}/{DATASET}", base], "competition_sources": [], "kernel_sources": [],
            "model_sources": []})
        version = pushed_version(self.cli("kernels", "push", "-p", folder, "--accelerator", ACCELERATOR))
        self.save(kernel={"ref": ref, "version": version, "pushed": time.time(), "state": "PUSHED"})
        log(f"{ref} version {version} pushed")

    def poll(self, minutes):
        record = self.state["kernel"]
        while True:
            try:
                now = run_state(self.cli("kernels", "status", record["ref"]))
                if now != record["state"]:
                    record["state"] = now
                    self.save(kernel=record)
                    log(f"{now} after {(time.time() - record['pushed']) / 60:.0f} min")
                if now not in ("QUEUED", "RUNNING"):
                    break
            except (CliError, subprocess.TimeoutExpired) as error:
                log(f"status failed, tried again later: {str(error)[-200:]}")
            time.sleep(minutes * 60)
        target = self.folder / "kaggle_outputs" / f"v{record['version']}"
        target.mkdir(parents=True, exist_ok=True)
        self.cli("kernels", "output", record["ref"], "-p", target, "-o", "--file-pattern",
                 r".*(exp050_status\.json|exp050_launcher\.log|exp050_views\.zip(\.sha256)?|\.log)$", timeout=7200)
        status = next(iter(sorted(target.rglob("exp050_status.json"))), None)
        if status is None or read(status)["state"] != "COMPLETE":
            log(f"FAILED: {read(status) if status else 'no status file'}; see {target}")
            raise SystemExit(2)
        archive = status.parent / "exp050_views.zip"
        if sha(archive) != read(status)["export"]["sha256"]:
            raise CliError("The downloaded ZIP does not match its SHA-256")
        with ZipFile(archive) as z:
            z.extractall(self.folder / "views")
        log(f"COMPLETE and verified: {archive}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("build", "upload", "push", "poll"))
    p.add_argument("--folder", type=Path, default=ROOT.parents[1] / "exp050")
    p.add_argument("--source", default="HEAD")
    p.add_argument("--features", type=Path, help="The sealed V2 features.npz (build)")
    p.add_argument("--minutes", type=float, default=10)
    args = p.parse_args()
    if args.command == "build":
        build(args.folder, args.source, args.features)
    elif args.command == "poll":
        Run(args.folder).poll(args.minutes)
    else:
        getattr(Run(args.folder), args.command)()
