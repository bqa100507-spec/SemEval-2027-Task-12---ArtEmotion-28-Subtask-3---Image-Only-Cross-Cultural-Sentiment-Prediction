#!/usr/bin/env python3
"""Linux preflight of the exact EXP-048 upload ZIP (workflow-standard pre-upload checklist, items 3 to 11).

It runs the real notebook cells with ``/kaggle`` moved to a scratch folder, once with the ZIP mounted intact and once
with Kaggle's recursive expansion, then the real launcher and worker from the runtime inside the ZIP. Stand-ins:
``nvidia-smi``, the environment build and the GPU children (``exp048_fake.py``). Nothing is trained or embedded.
"""

import argparse
import contextlib
import importlib.util
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import linux_preflight  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

NAMES = {"zip": "exp048_inputs.zip", "prefix": "exp048_inputs"}


def notebook_command(path, mount, kaggle):
    """Run every code cell except the final launch, and return the launch command."""
    import subprocess

    cells = ["".join(c["source"]) for c in read(path)["cells"] if c["cell_type"] == "code"]
    scope, launched = {"__name__": "notebook"}, []
    smi = SimpleNamespace(returncode=0, stdout="GPU 0: Tesla T4\nGPU 1: Tesla T4\n")
    code = [c.replace('"/kaggle/input"', f'"{mount.as_posix()}"').replace('"/kaggle/', f'"{kaggle.as_posix()}/')
            .replace("AUTHORIZE_RUN = False", "AUTHORIZE_RUN = True") for c in cells[:4]]
    with mock.patch.object(subprocess, "run", return_value=smi):
        for text in code[:3]:
            exec(compile(text, path.name, "exec"), scope)
    scope["stream"] = lambda command, **_: launched.append(command)
    exec(compile(code[3], path.name, "exec"), scope)
    return launched[0]


def launch(command, kaggle, limit):
    """The launcher of the packed runtime with its ``main``; only environment steps are skipped."""
    script = Path(command[2])
    spec = importlib.util.spec_from_file_location("packed_launcher", script)
    module = importlib.util.module_from_spec(spec)
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(sys, "path", list(sys.path)))
        spec.loader.exec_module(module)
        real, calls = module.launcher.command, []

        def run(args, deadline, log, env):
            calls.append([str(a) for a in args])
            if any(str(a).endswith("exp048_worker.py") for a in args):
                real(args, deadline, log, env | {"EXP048_FAKE": "1", "EXP048_FAKE_IMAGES": str(limit)})

        stack.enter_context(mock.patch.object(module.launcher, "command", run))
        stack.enter_context(mock.patch.object(module.launcher, "build_environment", lambda *a, **k: sys.executable))
        output, scratch = kaggle / "working", kaggle / "temp/exp048"
        scratch.mkdir(parents=True, exist_ok=True)
        module.main(module.arguments(command[3:]), output, scratch)
    return calls


def one(notebook, mount, kaggle, limit):
    (kaggle / "working").mkdir(parents=True)
    (kaggle / "temp").mkdir()
    tick = time.time()
    command = notebook_command(notebook, mount, kaggle)
    calls = launch(command, kaggle, limit)
    status = read(kaggle / "working/exp048_status.json")
    archive = kaggle / "working" / status["export"]["zip"]
    if status["state"] != "COMPLETE" or status["missing"] or sha(archive) != status["export"]["sha256"]:
        raise ValueError(f"Unexpected end state: {status}")
    return {"status": "PASS", "state": status["state"], "members": status["export"]["members"],
            "environment_steps": len(calls) - 1, "seconds": round(time.time() - tick, 1)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("handoff", "base", "work", "notebooks", "receipt"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--images", type=int, default=8, help="Images per language in the fake H1 run")
    args = p.parse_args()
    if platform.system() != "Linux":
        p.error("Run the preflight on Linux")
    if args.work.exists():
        p.error("--work must be absent")
    handoff = read(args.handoff / "exp048_handoff.json")
    archive = args.handoff / NAMES["zip"]
    if sha(archive) != handoff["archive_sha256"]:
        raise SystemExit("The ZIP is not the archive recorded in the handoff")
    linux_preflight.EXPERIMENTS["exp048"] = NAMES
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    out = {"archive_sha256": handoff["archive_sha256"], "manifest_sha256": handoff["manifest_sha256"],
           "source": handoff["source"], "os": platform.platform(), "stand_ins": "nvidia-smi, environment, GPU children",
           "runs": {}}
    books = sorted(args.notebooks.glob("EXP048_*_Kaggle.ipynb"))
    if len(books) != 3:
        raise SystemExit("Expected three EXP-048 notebooks")
    for layout, mount in linux_preflight.layouts(archive, args.work, "exp048").items():
        # Hard links: ``rglob`` does not follow directory links, and Kaggle mounts are real folders.
        shutil.copytree(args.base, mount / "exp037-inputs/exp037_inputs", copy_function=os.link)
        for book in books:
            name = f"{layout}/{book.stem}"
            try:
                out["runs"][name] = one(book, mount, args.work / "kaggle" / layout / book.stem, args.images)
            except BaseException as error:  # noqa: BLE001 - every combination is reported
                out["runs"][name] = {"status": "FAILED", "error": f"{type(error).__name__}: {error}"}
            print(name, json.dumps(out["runs"][name]), flush=True)
    out["status"] = "PASS" if all(r["status"] == "PASS" for r in out["runs"].values()) else "FAILED"
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    write(args.receipt, out)
    print(out["status"])
    return out["status"] != "PASS"


if __name__ == "__main__":
    sys.exit(main())
