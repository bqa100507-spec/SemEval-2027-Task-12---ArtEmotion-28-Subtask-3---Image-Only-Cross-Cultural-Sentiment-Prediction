#!/usr/bin/env python3
"""Push, watch, resume and download the three EXP-048 notebooks with the official Kaggle CLI.

    upload | find-base | push ARM | queue ARM... | resume ARM | poll      (--dry-run builds the folders only)

Everything is private. The committed notebooks stay unchanged: only the pushed copy gets ``AUTHORIZE_RUN = True``.
The CLI signs in by itself; this script never reads, prints or stores credentials. State lives in
``runs/exp048/kaggle_state.json`` and ``poll`` continues from it after a restart. An arm that fails, or ends without
output, is reported and never pushed again by itself.
"""

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from st3.exp036_io import read, sha, write  # noqa: E402

ARMS = {"H1": ("EXP048_H1_Kaggle.ipynb", "exp048_H1"),
        "H2_204811": ("EXP048_H2_seed204811_Kaggle.ipynb", "exp048_H2_seed204811"),
        "H2_204812": ("EXP048_H2_seed204812_Kaggle.ipynb", "exp048_H2_seed204812")}
DATASET, ACCELERATOR = "exp048-inputs", "NvidiaTeslaT4"  # Kaggle's name for GPU T4 x2
OFF, ON = "AUTHORIZE_RUN = False", "AUTHORIZE_RUN = True"
MAX_RESUMES = 3
ACTIVE, FINAL = {"PUSHED", "QUEUED", "RUNNING"}, {"DONE", "FAILED"}
WANTED = r".*(exp048_status\.json|exp048_launcher\.log|exp048_H[^/\\]*\.zip(\.sha256)?)$"


class CliError(RuntimeError):
    pass


class SessionLimit(CliError):
    """Kaggle has no free GPU session now: the arm waits."""


def log(text):
    print(f"[{time.strftime('%d %b %H:%M:%S')}] {text}", flush=True)


def executable():
    found = os.environ.get("KAGGLE_CLI") or shutil.which("kaggle")
    local = Path.home() / "kaggle-cli/Scripts/kaggle.exe"
    if not found and not local.is_file():
        raise SystemExit("The Kaggle CLI is not installed. See step 0 of the task.")
    return found or str(local)


def kaggle(*args, timeout=600):
    run = subprocess.run([executable(), *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout, env=os.environ | {"PYTHONIOENCODING": "utf-8"})
    text = (run.stdout + "\n" + run.stderr).strip()
    if run.returncode:
        if session_limit(text):
            raise SessionLimit(text[-500:])
        raise CliError(f"kaggle {' '.join(map(str, args[:2]))}: {text[-1500:]}")
    return text


# Pure parts.

def slug(arm):
    return f"exp048-{arm.lower().replace('_', '-')}"


def authorized(text):
    if text.count(OFF) != 1:
        raise ValueError(f"Expected exactly one {OFF!r} in the notebook, found {text.count(OFF)}")
    return text.replace(OFF, ON)


def metadata(user, arm, base, resume=False):
    name = slug(arm)
    return {"id": f"{user}/{name}", "title": name.replace("-", " "), "code_file": ARMS[arm][0], "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": ACCELERATOR, "dataset_sources": [f"{user}/{DATASET}", base], "competition_sources": [],
            "kernel_sources": [f"{user}/{name}"] if resume else [], "model_sources": []}


def username(text):
    found = re.search(r"username\s*[:=]\s*([A-Za-z0-9_-]+)", text)
    if not found or found.group(1) == "None":
        raise SystemExit("Not signed in: `kaggle config view` shows no username.")
    return found.group(1)


def run_state(text):
    found = re.search(r'status\s+"?(?:\w+\.)?([A-Za-z_]+)"?', text)
    if not found:
        raise CliError(f"Unreadable kernel status: {text[-300:]}")
    return found.group(1).upper()


def session_limit(text):
    return re.search(r"session count|concurrent|maximum .*session", text, re.I) is not None


def pushed_version(text):
    """The version of an accepted push. The CLI may report a refusal with exit code 0."""
    if session_limit(text):
        raise SessionLimit(text[-500:])
    version = re.search(r"version (\d+) successfully pushed", text, re.I)
    if not version or re.search(r"not valid (dataset|kernel) sources", text, re.I):
        raise CliError(f"The push was not accepted as sent: {text[-1000:]}")
    return int(version.group(1))


def rows_of(text):
    """The CSV table in a CLI answer, skipping any notice above it."""
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if re.match(r"(ref|name),", line)), None)
    return [] if start is None else list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))


def next_step(status):
    """What ``poll`` does with a downloaded exp048_status.json."""
    if status.get("state") == "COMPLETE" and not status.get("missing"):
        return "done"
    return "resume" if status.get("state") == "RESUMABLE_STOP" and not status.get("errors") else "stop"


# State and commands.

class Runs:
    def __init__(self, folder, dry_run=False, cli=kaggle):
        self.folder, self.dry, self.cli = Path(folder), dry_run, cli
        self.path = self.folder / ("kaggle_state_dry_run.json" if dry_run else "kaggle_state.json")
        self.state = read(self.path) if self.path.is_file() else {"arms": {}}

    def save(self):
        write(self.path, self.state)

    @property
    def user(self):
        if not self.state.get("user"):
            self.state["user"] = "dry-run-user" if self.dry else username(self.cli("config", "view"))
            self.save()
        return self.state["user"]

    @property
    def base(self):
        if self.dry:
            return "dry-run-user/exp037-inputs"
        if not self.state.get("base"):
            raise SystemExit("Run find-base first")
        return self.state["base"]

    def mine(self):
        out = []
        for page in range(1, 11):
            rows = rows_of(self.cli("datasets", "list", "--mine", "--csv", "-p", page))
            out += [r["ref"] for r in rows if r["ref"] not in out]
            if not rows:
                break
        return out

    def upload(self):
        handoff = read(self.folder / "handoff/exp048_handoff.json")
        source, folder = self.folder / "handoff/exp048_inputs.zip", self.folder / "kaggle_push/dataset"
        if sha(source) != handoff["archive_sha256"]:
            raise SystemExit("exp048_inputs.zip differs from exp048_handoff.json; nothing was uploaded")
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        os.link(source, folder / source.name)
        ref = f"{self.user}/{DATASET}"
        write(folder / "dataset-metadata.json", {"title": DATASET, "id": ref, "licenses": [{"name": "other"}]})
        if self.dry:
            return log(f"DRY RUN: dataset folder ready at {folder}")
        if self.state.get("dataset", {}).get("ref") == ref:
            log(f"{ref} was already created")
        elif ref in self.mine():
            raise SystemExit(f"{ref} exists but was not uploaded by this script. Ask the owner.")
        else:
            log(f"Creating the private dataset {ref}")
            answer = self.cli("datasets", "create", "-p", folder, timeout=3600)
            if re.search(r"error|public dataset is being created", answer, re.I):
                raise CliError(answer[-1000:])
            self.state["dataset"] = {"ref": ref, "zip_sha256": handoff["archive_sha256"], "created": time.time()}
            self.save()
        for _ in range(60):
            try:
                answer = self.cli("datasets", "status", ref)
            except CliError as error:  # a new dataset answers 403 for some seconds
                answer = "not visible yet" if "403" in str(error) else str(error)
            if "ready" in answer.lower():
                return log(f"{ref} is ready")
            if "error" in answer.lower():
                raise CliError(answer)
            time.sleep(30)
        raise CliError(f"{ref} is not ready after 30 minutes: {answer}")

    def find_base(self, chosen=None):
        refs = self.mine()
        named = [chosen] if chosen else [r for r in refs if "exp037" in r.lower().replace("-", "").replace("_", "")]
        found = [r for r in named if r in refs and "exp037_inputs" in self.cli("datasets", "files", r, "--page-size", 200)
                 .replace("exp037-inputs", "")]
        if len(found) != 1:
            raise SystemExit(f"Expected one EXP-037 base dataset, found {found} among {named or refs}. Ask the owner.")
        self.state["base"] = found[0]
        self.save()
        log(f"Base dataset: {found[0]}")

    def push(self, arm, resume=False):
        record, ref = self.state["arms"].get(arm, {}), f"{self.user}/{slug(arm)}"
        if record.get("versions") and not resume:
            raise SystemExit(f"{arm} was already pushed ({record['state']}); use resume or poll")
        folder = self.folder / "kaggle_push" / arm
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        original = (ROOT / "notebooks" / ARMS[arm][0]).read_text(encoding="utf-8")
        (folder / ARMS[arm][0]).write_text(authorized(original), encoding="utf-8", newline="\n")
        write(folder / "kernel-metadata.json", metadata(self.user, arm, self.base, resume))
        if self.dry:
            return log(f"DRY RUN: {arm} ready at {folder}")
        if not record.get("versions") and self.exists(ref):
            raise SystemExit(f"{ref} exists on Kaggle but not in the state file. Ask the owner before pushing.")
        version = pushed_version(self.cli("kernels", "push", "-p", folder, "--accelerator", ACCELERATOR))
        record = record | {"ref": ref, "state": "PUSHED", "resumes": record.get("resumes", 0) + resume, "versions": [
            *record.get("versions", []), {"version": version, "pushed": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                          "resume": resume}], "started": time.time()}
        self.state["arms"][arm] = record
        self.save()
        log(f"{arm}: version {version} pushed to {ref}. Next: poll")

    def exists(self, ref):
        try:
            self.cli("kernels", "status", ref)
            return True
        except CliError as error:
            # Kaggle answers 403 as well as 404 for a kernel that does not exist.
            if re.search(r"404|403|not found|forbidden|permission", str(error), re.I):
                return False
            raise

    def queue(self, arms):
        for arm in arms:
            self.state["arms"].setdefault(arm, {"state": "WAITING"})
        self.save()

    def resume(self, arm):
        record = self.state["arms"][arm]
        if record["state"] != "RESUMABLE" or record.get("resumes", 0) >= MAX_RESUMES:
            raise SystemExit(f"{arm} cannot be resumed: {record['state']}, {record.get('resumes', 0)} resumes")
        self.push(arm, resume=True)

    def change(self, arm, state, step, **extra):
        record = self.state["arms"][arm]
        if record["state"] != state or extra:
            hours = (time.time() - record.get("started", time.time())) / 3600
            self.state["arms"][arm] = record | {"state": state} | extra
            self.save()
            log(f"{arm}: {state} after {hours:.1f} h. Next: {step}")

    def collect(self, arm, kaggle_state):
        """Download a finished session and decide what follows."""
        record = self.state["arms"][arm]
        folder = self.folder / "kaggle_outputs" / arm / f"v{record['versions'][-1]['version']}"
        folder.mkdir(parents=True, exist_ok=True)
        self.cli("kernels", "output", record["ref"], "-p", folder, "-o", "--file-pattern", WANTED, timeout=7200)
        found = sorted(folder.rglob("exp048_status.json"))
        if len(found) != 1:
            return self.change(arm, "FAILED", "report", error=f"{kaggle_state}: no exp048_status.json in the output")
        status = read(found[0])
        step = next_step(status)
        if step == "stop":
            return self.change(arm, "FAILED", "report", error=f"{kaggle_state}: {json.dumps(status)[:1500]}")
        if step == "resume":
            before = record.get("missing")
            if before is not None and len(status["missing"]) >= len(before):
                return self.change(arm, "FAILED", "report", error="The resumed session finished nothing new")
            return self.change(arm, "RESUMABLE", "resume", missing=status["missing"])
        archive = found[0].parent / f"{ARMS[arm][1]}.zip"
        digest = sha(archive)
        recorded = Path(f"{archive}.sha256").read_text(encoding="ascii").split()[0]
        if digest != recorded or digest != status["export"]["sha256"]:
            raise CliError(f"{arm}: the downloaded ZIP does not match its SHA-256; it is downloaded again")
        self.change(arm, "DONE", "score when all arms are done", zip=archive.relative_to(self.folder).as_posix(),
                    zip_sha256=digest, missing=[])

    def step(self):
        """One round over all arms. A CLI or network error leaves an arm for the next round."""
        for arm in [a for a in ARMS if a in self.state["arms"]]:
            record = self.state["arms"][arm]
            try:
                if record["state"] in ACTIVE:
                    now = run_state(self.cli("kernels", "status", record["ref"]))
                    if now in ("QUEUED", "RUNNING"):
                        self.change(arm, now, "wait")
                    else:
                        self.collect(arm, now)
                if self.state["arms"][arm]["state"] == "RESUMABLE":
                    if record.get("resumes", 0) >= MAX_RESUMES:
                        self.change(arm, "FAILED", "report", error="Too many resumes")
                    else:
                        self.resume(arm)
                elif self.state["arms"][arm]["state"] == "WAITING":
                    self.push(arm)
            except SessionLimit:
                log(f"{arm}: waiting for a free GPU session")
            except (CliError, OSError, subprocess.TimeoutExpired) as error:
                errors = self.state["arms"][arm].get("push_errors", 0) + 1
                log(f"{arm}: {type(error).__name__}: {error}")
                if self.state["arms"][arm]["state"] in ("WAITING", "RESUMABLE"):  # an unclear push is never repeated
                    self.change(arm, "FAILED", "report", error=f"push: {error}", push_errors=errors)
        return all(r["state"] in FINAL for r in self.state["arms"].values())

    def events(self):
        return {a: (r["state"] in FINAL, len(r.get("versions", []))) for a, r in self.state["arms"].items()}

    def poll(self, minutes, once=False):
        """Watch until every arm ended; with ``once``, return after the first push, resume, success or failure."""
        before = self.events()
        while not self.step():
            if once and self.events() != before:
                return log("An arm changed; start poll again to go on")
            time.sleep(minutes * 60)
        log("All arms ended: " + ", ".join(f"{a} {r['state']}" for a, r in self.state["arms"].items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", type=Path, default=ROOT.parents[1] / "exp048")
    p.add_argument("--dry-run", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("upload")
    sub.add_parser("find-base").add_argument("--ref", help="The dataset the owner named")
    for name in ("push", "resume"):
        sub.add_parser(name).add_argument("arm", choices=ARMS)
    sub.add_parser("queue").add_argument("arms", nargs="+", choices=ARMS)
    watch = sub.add_parser("poll")
    watch.add_argument("--minutes", type=float, default=10)
    watch.add_argument("--until-change", action="store_true", help="Exit after the first change of an arm")
    args = p.parse_args()
    runs = Runs(args.folder, args.dry_run)
    if args.dry_run and args.command not in ("upload", "push"):
        p.error("--dry-run applies to upload and push")
    if args.command == "find-base":
        runs.find_base(args.ref)
    elif args.command in ("push", "resume"):
        getattr(runs, args.command)(args.arm)
    elif args.command == "queue":
        runs.queue(args.arms)
    elif args.command == "poll":
        runs.poll(args.minutes, args.until_change)
    else:
        runs.upload()


if __name__ == "__main__":
    main()
