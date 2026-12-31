#!/usr/bin/env python3
"""EXP-053 on Kaggle: the private dataset ``exp053-january``, a private rehearsal input and the rehearsal run.

    upload | upload-test | update-package | push | poll

Same behaviour as ``kaggle_exp051.py``: everything is private, the committed notebook stays unchanged, a failed run is
reported and never pushed again by itself. The EXP-046 and EXP-051 datasets are only attached. No Codabench upload.
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import kaggle_exp051 as k51  # noqa: E402
from build_exp053_notebook import NAME  # noqa: E402
from kaggle_exp048 import ACCELERATOR, CliError, authorized, kaggle, log, pushed_version, run_state  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

DATASET, TEST, KERNEL = "exp053-january", "st3-rehearsal-exp053", "exp053-january-rehearsal"
CONFIG = ROOT / "configs/exp053.json"


class Run(k51.Run):
    def checked_package(self):
        folder, receipt = self.folder / "january/exp053_january", read(self.folder / "january/exp053_january.json")
        for name, digest in (receipt["data_files"] | {"exp053_january.b64": receipt["b64_sha256"]}).items():
            if sha(folder / name) != digest:
                raise SystemExit(f"{name} differs from its receipt; nothing was uploaded")
        return folder

    def upload(self):
        self.create(DATASET, self.checked_package(), "dataset")

    def update_package(self):
        self.update(self.checked_package(), "dataset", "exp053_january.b64")

    def upload_test(self):
        folder = self.folder / "january/test_dataset"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        shutil.copy2(self.folder / "rehearsal/january_inputs.zip", folder)
        self.create(TEST, folder, "test")

    def push(self):
        done = [*self.state.get("earlier_kernels", []), *([self.state["kernel"]] if self.state.get("kernel") else [])]
        if len(done) != read(CONFIG)["rehearsal"]["run"] - 1 or any(k["state"] in ("PUSHED", "QUEUED", "RUNNING") for k in done):
            raise SystemExit("This rehearsal was already pushed; only one repair and one repeat are allowed")
        folder, ref = self.folder / "january/kernel", f"{self.user}/{KERNEL}"
        folder.mkdir(exist_ok=True)
        text = authorized((ROOT / "notebooks" / NAME).read_text(encoding="utf-8"))
        receipt = read(self.folder / "january/exp053_january.json")
        if any(receipt[k] not in text for k in ("zip_sha256", "ne_zip_sha256", "abc_zip_sha256")) or text.count("REHEARSAL = False") != 1:
            raise SystemExit("The notebook is not pinned to these packages")
        (folder / NAME).write_text(text.replace("REHEARSAL = False", "REHEARSAL = True"), encoding="utf-8", newline="\n")
        write(folder / "kernel-metadata.json", {
            "id": ref, "title": KERNEL.replace("-", " "), "code_file": NAME, "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": ACCELERATOR,
            "dataset_sources": [f"{self.user}/{n}" for n in (k51.BASE, k51.ABC, k51.DATASET, DATASET, TEST)],
            "competition_sources": [], "kernel_sources": [], "model_sources": []})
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
        status = target / "exp053_status.json"
        if not status.is_file() or read(status)["state"] != "COMPLETE":
            log(f"FAILED: {read(status) if status.is_file() else 'no status file'}; see {target}")
            raise SystemExit(2)
        log(f"COMPLETE after {read(status)['notebook_hours']:.2f} h of notebook time: {target}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("upload", "upload-test", "update-package", "push", "poll"))
    p.add_argument("--folder", type=Path, default=ROOT.parents[1] / "exp053")
    p.add_argument("--minutes", type=float, default=5)
    args = p.parse_args()
    run = Run(args.folder)
    run.poll(args.minutes) if args.command == "poll" else getattr(run, args.command.replace("-", "_"))()
