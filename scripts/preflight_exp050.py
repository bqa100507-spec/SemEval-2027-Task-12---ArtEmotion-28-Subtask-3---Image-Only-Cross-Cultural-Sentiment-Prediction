#!/usr/bin/env python3
"""Linux preflight of the exact EXP-050 upload ZIP: the notebook cells, launcher and worker with a stand-in encoder.

Both mount layouts are run (intact ZIP, Kaggle's recursive expansion), the second one as a resume of the first.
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
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import linux_preflight  # noqa: E402
from preflight_exp048 import notebook_command  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402


def launch(command, kaggle):
    spec = importlib.util.spec_from_file_location("packed_launcher", Path(command[2]))
    module, calls = importlib.util.module_from_spec(spec), []
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(sys, "path", list(sys.path)))
        spec.loader.exec_module(module)
        real = module.launcher.command

        def run(args, deadline, log, env):
            calls.append(args)
            if any(str(a).endswith("exp050_worker.py") for a in args):
                real(args, deadline, log, env | {"EXP050_FAKE": "1"})

        stack.enter_context(mock.patch.object(module.launcher, "command", run))
        stack.enter_context(mock.patch.object(module.launcher, "build_environment", lambda *a, **k: sys.executable))
        scratch = kaggle / "temp/exp050"
        scratch.mkdir(parents=True, exist_ok=True)
        module.main(module.arguments(command[3:]), kaggle / "working", scratch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("handoff", "base", "work", "notebook", "receipt"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    if platform.system() != "Linux" or args.work.exists():
        p.error("Run on Linux with an absent --work")
    handoff, archive = read(args.handoff / "exp050_handoff.json"), args.handoff / "exp050_inputs.zip"
    if sha(archive) != handoff["archive"]:
        raise SystemExit("The ZIP is not the archive recorded in the handoff")
    linux_preflight.EXPERIMENTS["exp050"] = {"zip": archive.name, "prefix": "exp050_inputs"}
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    out, earlier = {"archive_sha256": handoff["archive"], "source": handoff["source"], "os": platform.platform(),
                    "stand_ins": "nvidia-smi, environment, encoder", "runs": {}}, None
    for layout, mount in linux_preflight.layouts(archive, args.work, "exp050").items():
        shutil.copytree(args.base, mount / "exp037-inputs/exp037_inputs", copy_function=os.link)
        kaggle, tick = args.work / "kaggle" / layout, time.time()
        (kaggle / "working").mkdir(parents=True)
        (kaggle / "temp").mkdir()
        if earlier:  # resume from half of the first run
            shutil.copytree(earlier, mount / "earlier/exp050_views")
            for path in sorted((mount / "earlier/exp050_views").glob("*_0*.npy"))[::2]:
                path.unlink()
        launch(notebook_command(args.notebook, mount, kaggle), kaggle)
        status = read(kaggle / "working/exp050_status.json")
        if status["state"] != "COMPLETE" or sha(kaggle / "working" / status["export"]["zip"]) != status["export"]["sha256"]:
            raise ValueError(f"Unexpected end state: {status}")
        earlier = kaggle / "working/exp050_views"
        out["runs"][layout] = {"status": "PASS", "gate": status["gate"], "members": status["export"]["members"],
                               "seconds": round(time.time() - tick, 1)}
        print(layout, json.dumps(out["runs"][layout]), flush=True)
    out["status"] = "PASS"
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    write(args.receipt, out)
    print("PASS")


if __name__ == "__main__":
    main()
