#!/usr/bin/env python3
"""EXP-049 V_VW on Kaggle (two T4): build the private code dataset and notebook, push, watch, download and verify.

    build | upload | push | poll

Uses the CLI helpers of EXP-048; the CLI signs in by itself. State: ``runs/exp049/kaggle_state.json``.
"""

import argparse
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_exp038_notebook import cell  # noqa: E402
from build_exp039_notebook import DEFS  # noqa: E402
from build_exp045_notebook import notebook  # noqa: E402
from colab_exp049 import verify  # noqa: E402
from kaggle_exp048 import ACCELERATOR, CliError, kaggle, log, pushed_version, run_state, username  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

JOB, PREFIX, MANIFEST = "V_VW", "exp049_code", "exp049_vw_manifest.json"
DATASET, KERNEL, BOOK = "exp049-code", "exp049-vw", "EXP049_VW_Kaggle.ipynb"
IMAGE = "/content/exp049/data/base/"

RUN = '''STARTED = time.time()
MOUNT, TEMP = Path("/kaggle/input"), Path("/kaggle/temp")
base_root, base_manifest = locate(MOUNT, TEMP / "base", "exp037_manifest.json", "{base_manifest}",
                                  "exp037_inputs.zip", "{base_archive}", "exp037_inputs")
code_root, code_manifest = locate(MOUNT, TEMP / "code", "{manifest}", "{code_manifest}",
                                  "exp049_code.zip", "{code_archive}", "{prefix}")
print("Verified", len(base_manifest["files"]), "base files and", len(code_manifest["files"]), "code files")
stream([sys.executable, "-u", str(code_root / "runtime/scripts/exp049_vw_kaggle.py"), "--base", str(base_root),
        "--overlay", str(code_root)], env=os.environ | {{"PYTHONDONTWRITEBYTECODE": "1"}})
print(f"Finished in {{(time.time() - STARTED) / 60:.0f}} min")
'''


def template(handoff):
    """The V_VW request of the Colab handoff for two T4, and the images as paths inside the base dataset."""
    request = {k: v for k, v in read(handoff / "requests.json")[JOB].items() if k not in ("archives", "small_gpu")}
    request["kaggle"] = True
    request["body"]["spec"]["placement"] = "two_gpus"
    with tarfile.open(handoff / "data.tar") as tar:
        items = json.load(tar.extractfile("data/exp049/items.json"))
    if any(not p.startswith(IMAGE) for _, p in items):
        raise ValueError("Unexpected image path")
    return {"request": request, "images": [[k, p.removeprefix(IMAGE)] for k, p in items], "count": len(items)}


def build(folder, source):
    """exp049_code.zip (the code of one commit and the request) and the notebook pinned to it."""
    commit = subprocess.check_output(["git", "rev-parse", f"{source}^{{commit}}"], cwd=ROOT, text=True).strip()
    archive = subprocess.check_output(["git", "archive", "--format=tar", commit, "src/st3", "scripts", "configs"], cwd=ROOT)
    plan = template(folder / "handoff2")
    plan["request"]["identity"]["source"] = commit
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        files = {f"runtime/{m.name}": tar.extractfile(m).read() for m in tar if m.isfile()}
    files["request.json"] = json.dumps(plan).encode()
    if any(not re.fullmatch(r"[A-Za-z0-9._/-]+", n) for n in files) or len({n.lower() for n in files}) != len(files):
        raise ValueError("A file name is not safe for Kaggle")
    manifest = json.dumps({"source": commit, "files": {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}}).encode()
    target = folder / "kaggle_push"
    shutil.rmtree(target, ignore_errors=True)
    (target / "dataset").mkdir(parents=True)
    (target / "notebook").mkdir()
    path = target / "dataset/exp049_code.zip"
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for name, data in (files | {MANIFEST: manifest}).items():
            z.writestr(f"{PREFIX}/{name}", data)
    base = read(folder.parent / "exp048/handoff/exp048_handoff.json")
    code = RUN.format(base_manifest=base["base_manifest_sha256"], base_archive=base["base_zip_sha256"], manifest=MANIFEST,
                      code_manifest=hashlib.sha256(manifest).hexdigest(), code_archive=sha(path), prefix=PREFIX)
    write(target / "notebook" / BOOK, notebook([
        cell("markdown", "# EXP-049 · WeMM-Embedding-9B features on two T4\n\nPrivate. Nothing here is a submission."),
        cell("code", DEFS), cell("code", code)]))
    write(target / "build.json", {"source": commit, "zip_sha256": sha(path), "files": len(files)})
    log(f"built {path} ({path.stat().st_size / 1e6:.1f} MB) from {commit[:7]}")


def unpack(folder, results, job=JOB):
    """The downloaded parts, checked against the manifest and the seal, as results/<job>."""
    manifest = read(folder / "manifest.json")
    data = b""
    for part in manifest["parts"]:
        piece = (folder / part["name"]).read_bytes()
        if hashlib.sha256(piece).hexdigest() != part["sha256"]:
            raise ValueError(f"{part['name']} is damaged")
        data += piece
    if hashlib.sha256(data).hexdigest() != manifest["sha256"]:
        raise ValueError("The result is damaged")
    if (results / job).exists():
        raise ValueError(f"{results / job} exists already")
    results.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=results) as scratch, tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(scratch, filter="data")
        verify(Path(scratch) / job, job)
        shutil.move(Path(scratch) / job, results / job)


class Run:
    def __init__(self, folder, cli=kaggle):
        self.folder, self.cli, self.path = folder, cli, folder / "kaggle_state.json"
        self.state = read(self.path) if self.path.is_file() else {}
        self.user = self.state.setdefault("user", username(cli("config", "view")))

    def save(self, **values):
        self.state |= values
        write(self.path, self.state)

    def upload(self):
        folder, ref = self.folder / "kaggle_push/dataset", f"{self.user}/{DATASET}"
        write(folder / "dataset-metadata.json", {"title": DATASET, "id": ref, "licenses": [{"name": "other"}]})
        if self.state.get("dataset"):
            answer = self.cli("datasets", "version", "-p", folder, "-m", read(folder.parent / "build.json")["source"][:7])
        else:
            answer = self.cli("datasets", "create", "-p", folder)  # private unless --public is given
        if re.search(r"error|public dataset is being created", answer, re.I):
            raise CliError(answer[-800:])
        self.save(dataset={"ref": ref, "zip_sha256": sha(folder / "exp049_code.zip")})
        log("dataset sent")
        for _ in range(40):
            time.sleep(10)
            try:
                if "ready" in self.cli("datasets", "status", ref).lower():
                    return log(f"{ref} is ready")
            except CliError:
                pass
        raise CliError(f"{ref} is not ready")

    def push(self):
        folder, ref = self.folder / "kaggle_push/notebook", f"{self.user}/{KERNEL}"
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
        self.cli("kernels", "output", record["ref"], "-p", target, "-o", timeout=3600)
        found = [p.parent for p in target.rglob("manifest.json") if p.parent.name == JOB]
        if len(found) != 1:
            log(f"FAILED: no result; see {target}")
            raise SystemExit(2)
        unpack(found[0], self.folder / "gpu")
        log(f"{JOB} finished and verified on Kaggle")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("build", "upload", "push", "poll"))
    p.add_argument("--folder", type=Path, default=ROOT.parents[1] / "exp049")
    p.add_argument("--source", default="HEAD")
    p.add_argument("--minutes", type=float, default=5)
    args = p.parse_args()
    if args.command == "build":
        build(args.folder, args.source)
    elif args.command == "poll":
        Run(args.folder).poll(args.minutes)
    else:
        getattr(Run(args.folder), args.command)()
