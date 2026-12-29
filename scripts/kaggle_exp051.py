#!/usr/bin/env python3
"""EXP-051 January package on Kaggle: private datasets and the rehearsal run.

    upload | upload-test | update-package | update-test | push | poll

Everything is private. The committed notebook stays unchanged: only the pushed copy gets ``AUTHORIZE_RUN = True`` and
``REHEARSAL = True``. The CLI signs in by itself; no credential is read or printed. State:
``runs/exp051/january/kaggle_state.json``. A failed run is reported and never pushed again by itself. Nothing here
submits to Codabench, and the EXP-046 dataset is only attached.
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_exp051_notebook import NAME  # noqa: E402
from kaggle_exp048 import ACCELERATOR, CliError, authorized, kaggle, log, pushed_version, run_state, username  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

DATASET, TEST, KERNEL = "exp051-january", "st3-rehearsal-exp051", "exp051-january-rehearsal"
BASE, ABC = "exp037-inputs", "exp046-january"
CONFIG = ROOT / "configs/exp051.json"


def rehearsal_folder():
    run = read(CONFIG)["january"]["rehearsal"]["run"]
    return "rehearsal" if run == 1 else f"rehearsal_{run}"


def served(folder, member):
    """SHA-256 of a downloaded file; the CLI may wrap a single file in a ZIP that holds only this member."""
    path = next(f for f in folder.rglob("*") if f.is_file())
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            if z.namelist() == [member]:
                return hashlib.sha256(z.read(member)).hexdigest()
    return sha(path)


class Run:
    def __init__(self, folder):
        self.folder, self.path = folder, folder / "january/kaggle_state.json"
        self.state = read(self.path) if self.path.is_file() else {"user": username(kaggle("config", "view"))}
        self.user = self.state["user"]

    def save(self, **values):
        self.state |= values
        write(self.path, self.state)

    def create(self, name, folder, key):
        if self.state.get(key):
            raise SystemExit(f"{name} was already created")
        ref = f"{self.user}/{name}"
        write(folder / "dataset-metadata.json", {"title": name, "id": ref, "licenses": [{"name": "other"}]})
        answer = kaggle("datasets", "create", "-p", folder, timeout=7200)  # private unless --public is given
        if re.search(r"error|public dataset is being created", answer, re.I):
            raise CliError(answer[-800:])
        self.save(**{key: {"ref": ref, "files": {f.name: sha(f) for f in sorted(folder.iterdir())
                                                 if f.name != "dataset-metadata.json"}}})
        self.wait(ref)

    def update(self, folder, key, member):
        """A new version of an existing private dataset; done when Kaggle serves the new ``member``.
        Kaggle unpacks an uploaded ZIP, so ``member`` can be a file inside the only ZIP of the folder."""
        record = self.state[key]
        files = {f.name: sha(f) for f in sorted(folder.iterdir()) if f.name != "dataset-metadata.json"}
        if files == record["files"]:
            raise SystemExit(f"{record['ref']} already holds these files")
        write(folder / "dataset-metadata.json", {"title": record["ref"].split("/")[1], "id": record["ref"],
                                                 "licenses": [{"name": "other"}]})
        answer = kaggle("datasets", "version", "-p", folder, "-m", f"rehearsal {read(CONFIG)['january']['rehearsal']['run']}",
                        timeout=7200)
        if re.search(r"error", answer, re.I):
            raise CliError(answer[-800:])
        self.save(**{key: {"ref": record["ref"], "files": files,
                           "history": [*record.get("history", []), {"files": record["files"], "note": "replaced"}]}})
        self.wait(record["ref"])
        self.confirm(folder, key, member)

    def confirm(self, folder, key, member):
        record = self.state[key]
        if member in record["files"]:
            wanted = record["files"][member]
        else:
            with zipfile.ZipFile(next(folder.glob("*.zip"))) as z:
                wanted = hashlib.sha256(z.read(member)).hexdigest()
        for _ in range(60):
            target = self.folder / f"january/served_{key}"
            shutil.rmtree(target, ignore_errors=True)
            kaggle("datasets", "download", record["ref"], "-f", member, "-p", target, timeout=1800)
            if served(target, member) == wanted:
                return log(f"{record['ref']} serves the new {member}")
            time.sleep(30)
        raise CliError(f"{record['ref']} still serves another {member}")

    @staticmethod
    def wait(ref):
        for _ in range(180):
            time.sleep(10)
            try:
                if "ready" in kaggle("datasets", "status", ref).lower():
                    return log(f"{ref} is ready")
            except CliError:  # a new dataset answers 403 for some seconds
                pass
        raise CliError(f"{ref} is not ready")

    def checked_package(self):
        folder, receipt = self.folder / "january/exp051_january", read(self.folder / "january/exp051_january.json")
        for name, digest in (receipt["external_files"] | {"exp051_january.b64": receipt["b64_sha256"]}).items():
            if sha(folder / name) != digest:
                raise SystemExit(f"{name} differs from its receipt; nothing was uploaded")
        return folder

    def upload(self):
        self.create(DATASET, self.checked_package(), "dataset")

    def update_package(self):
        self.update(self.checked_package(), "dataset", "exp051_january.b64")

    def upload_test(self):
        self.create(TEST, self.test_folder(), "test")

    def update_test(self):
        self.update(self.test_folder(), "test", "january_inputs.json")

    def test_folder(self):
        folder = self.folder / "january/test_dataset"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        shutil.copy2(self.folder / f"{rehearsal_folder()}/january_inputs.zip", folder)
        return folder

    def push(self):
        done = [*self.state.get("earlier_kernels", []), *([self.state["kernel"]] if self.state.get("kernel") else [])]
        if len(done) != read(CONFIG)["january"]["rehearsal"]["run"] - 1 or any(k["state"] in ("PUSHED", "QUEUED", "RUNNING") for k in done):
            raise SystemExit("This rehearsal was already pushed; a new run needs a new approval")
        folder, ref = self.folder / "january/kernel", f"{self.user}/{KERNEL}"
        folder.mkdir(exist_ok=True)
        text = authorized((ROOT / "notebooks" / NAME).read_text(encoding="utf-8"))
        receipt = read(self.folder / "january/exp051_january.json")
        if receipt["zip_sha256"] not in text or text.count("REHEARSAL = False") != 1:
            raise SystemExit("The notebook is not pinned to this package")
        (folder / NAME).write_text(text.replace("REHEARSAL = False", "REHEARSAL = True"), encoding="utf-8", newline="\n")
        write(folder / "kernel-metadata.json", {
            "id": ref, "title": KERNEL.replace("-", " "), "code_file": NAME, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": ACCELERATOR,
            "dataset_sources": [f"{self.user}/{n}" for n in (BASE, ABC, DATASET, TEST)], "competition_sources": [],
            "kernel_sources": [], "model_sources": []})
        version = pushed_version(kaggle("kernels", "push", "-p", folder, "--accelerator", ACCELERATOR))
        self.save(earlier_kernels=done, kernel={"ref": ref, "version": version, "pushed": time.time(), "state": "PUSHED"})
        log(f"{ref} version {version} pushed")

    def poll(self, minutes):
        record = self.state["kernel"]
        while True:
            try:
                now = run_state(kaggle("kernels", "status", record["ref"]))
                if now != record["state"]:
                    record["state"] = now
                    self.save(kernel=record)
                    log(f"{now} after {(time.time() - record['pushed']) / 60:.0f} min")
                if now not in ("QUEUED", "RUNNING"):
                    break
            except (CliError, subprocess.TimeoutExpired) as error:
                log(f"status failed, tried again later: {str(error)[-200:]}")
            time.sleep(minutes * 60)
        target = self.folder / f"january/kaggle_v{record['version']}"
        target.mkdir(exist_ok=True)
        kaggle("kernels", "output", record["ref"], "-p", target, "-o", timeout=7200)
        status = target / "exp051_status.json"
        if not status.is_file() or read(status)["state"] != "COMPLETE":
            log(f"FAILED: {read(status) if status.is_file() else 'no status file'}; see {target}")
            raise SystemExit(2)
        log(f"COMPLETE after {read(status)['notebook_hours']:.2f} h of notebook time: {target}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("upload", "upload-test", "update-package", "update-test", "push", "poll"))
    p.add_argument("--folder", type=Path, default=ROOT.parents[1] / "exp051")
    p.add_argument("--minutes", type=float, default=5)
    args = p.parse_args()
    run = Run(args.folder)
    run.poll(args.minutes) if args.command == "poll" else getattr(run, args.command.replace("-", "_"))()
