#!/usr/bin/env python3
"""Linux CPU preflight of an exact Kaggle upload ZIP before handoff (workflow-standard pre-upload checklist).

Mounts the overlay ZIP twice, as an intact archive and as a simulated recursive Kaggle expansion, locates
each with the notebook's own ``locate`` cell, and runs ``cpu-validate`` from the runtime inside the ZIP. For
workers that support it (EXP-040 onward) it also runs the entrypoint dry run (checklist item 11): the real
``run --smoke`` entrypoint with the real Backend and only the process boundary stubbed.
Writes one receipt with the platform, the tolerance checks and both layouts. Run it on Linux, normally via
``scripts/linux_preflight.sh`` (pinned ``python:3.12.10`` image and the CPU lock).
"""

import argparse
import hashlib
import io
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SUFFIXES = (".zip", ".tar", ".gz", ".tgz", ".7z", ".bz2", ".xz", ".whl")
EXPERIMENTS = {"exp038": {"manifest": "exp038_manifest.json", "zip": "exp038_inputs.zip", "prefix": "exp038_inputs",
                          "worker": "run_exp038.py", "notebook": "build_exp038_notebook"},
               "exp039": {"manifest": "exp039_manifest.json", "zip": "exp039_inputs.zip", "prefix": "exp039_inputs",
                          "worker": "run_exp039.py", "notebook": "build_exp039_notebook"},
               "exp040": {"manifest": "exp040_manifest.json", "zip": "exp040_inputs.zip", "prefix": "exp040_inputs",
                          "worker": "run_exp040.py", "notebook": "build_exp040_notebook", "dry_run": True},
               "exp041": {"manifest": "exp041_manifest.json", "zip": "exp041_inputs.zip", "prefix": "exp041_inputs",
                          "worker": "run_exp041.py", "notebook": "build_exp041_notebook", "dry_run": True},
               "exp042": {"manifest": "exp042_manifest.json", "zip": "exp042_inputs.zip", "prefix": "exp042_inputs",
                          "worker": "run_exp042.py", "notebook": "build_exp042_notebook", "dry_run": True},
               "exp043": {"manifest": "exp043_manifest.json", "zip": "exp043_inputs.zip", "prefix": "exp043_inputs",
                          "worker": "run_exp043.py", "notebook": "build_exp043_notebook", "dry_run": True},
               "exp044": {"manifest": "exp044_manifest.json", "zip": "exp044_inputs.zip", "prefix": "exp044_inputs",
                          "worker": "run_exp044.py", "notebook": "build_exp044_notebook", "dry_run": True},
               "exp045": {"manifest": "exp045_manifest.json", "zip": "exp045_inputs.zip", "prefix": "exp045_inputs",
                          "worker": "run_exp045.py", "notebook": "build_exp045_notebook", "dry_run": True}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay-zip", type=Path, required=True, help="The exact overlay ZIP that will be uploaded")
    parser.add_argument("--handoff", type=Path, required=True, help="exp038_handoff.json written by the packager")
    parser.add_argument("--base", type=Path, required=True, help="Base dataset: exp037_inputs.zip or its extracted root")
    parser.add_argument("--work", type=Path, required=True, help="Fresh scratch directory")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--allow-non-linux", action="store_true", help="Only for tests; the receipt says so")
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="exp038")
    parser.add_argument("--interpreters", type=Path,
                        help="EXP-041: interpreter table; cpu-validate then also rebuilds the remote classes live")
    args = parser.parse_args(argv)
    for name in ("overlay_zip", "handoff", "base"):
        if not getattr(args, name).exists():
            parser.error(f"--{name.replace('_', '-')} does not exist: {getattr(args, name)}")
    handoff = json.loads(args.handoff.read_text(encoding="utf-8"))
    if sha(args.overlay_zip) != handoff["archive_sha256"]:
        parser.error("The overlay ZIP is not the archive recorded in the handoff")
    if args.work.exists() and any(args.work.iterdir()):
        parser.error("--work must be empty or absent")
    if platform.system() != "Linux" and not args.allow_non_linux:
        parser.error("Run the preflight on Linux (use scripts/linux_preflight.sh)")
    return args, handoff


def expand_recursively(target):
    """Replace every archive-like member by a directory of its contents until none is left."""
    while True:
        nested = [p for p in target.rglob("*") if p.is_file() and p.name.lower().endswith(ARCHIVE_SUFFIXES)
                  and zipfile.is_zipfile(p)]
        if not nested:
            return
        for path in nested:
            payload = path.read_bytes()
            path.unlink()
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                archive.extractall(path)


def layouts(overlay_zip, work, experiment="exp038"):
    names = EXPERIMENTS[experiment]
    intact = work / "intact" / "input" / names["prefix"].replace("_", "-")
    intact.mkdir(parents=True)
    shutil.copyfile(overlay_zip, intact / names["zip"])
    expanded = work / "recursive" / "input" / names["prefix"].replace("_", "-")
    with zipfile.ZipFile(overlay_zip) as archive:
        archive.extractall(expanded)
    expand_recursively(expanded)
    return {"intact": work / "intact" / "input", "recursive": work / "recursive" / "input"}


def base_root(base, work):
    if base.is_dir():
        return base
    target = work / "base"
    with zipfile.ZipFile(base) as archive:
        archive.extractall(target)
    return target / "exp037_inputs"


def notebook_locate(experiment="exp038"):
    import importlib

    sys.path.insert(0, str(ROOT / "scripts"))
    scope = {}
    exec(importlib.import_module(EXPERIMENTS[experiment]["notebook"]).DEFS, scope)
    return scope["locate"]


def validate(root, base, handoff, output, experiment="exp038", interpreters=None):
    worker = EXPERIMENTS[experiment]["worker"]
    command = [sys.executable, str(root / "runtime/scripts" / worker), "cpu-validate", "--base", str(base),
               "--overlay", str(root), "--output", str(output), "--base-sha", handoff["base_manifest_sha256"],
               "--overlay-sha", handoff["manifest_sha256"]]
    if interpreters is not None:
        command += ["--interpreters", str(interpreters.resolve())]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        return {"status": "FAILED", "error": (result.stdout + result.stderr)[-6000:]}
    receipt = json.loads((output / "cpu_validate.json").read_text(encoding="utf-8"))
    if "summary" in receipt:
        return {"status": receipt["summary"]["status"]} | receipt["summary"]
    checks = receipt["r0_p2"]["checks"] + receipt["r0_development"]["checks"]
    return {"status": "PASS", "exact": receipt["exact"], "checks": len(checks),
            "exact_checks": sum(c["exact"] for c in checks),
            "max_ratio_to_threshold": max(c["max_abs_difference"] / c["threshold"] for c in checks),
            "platform": receipt["platform"], "pooled": receipt["r0_p2"]["pooled"]}


def dry_run(root, base, handoff, output, experiment):
    """Checklist item 11 from the runtime inside the ZIP: ``run --smoke --entrypoint-dry-run``."""
    import time

    worker = EXPERIMENTS[experiment]["worker"]
    command = [sys.executable, str(root / "runtime/scripts" / worker), "run", "--entrypoint-dry-run", "--base",
               str(base), "--overlay", str(root), "--output", str(output), "--base-sha",
               handoff["base_manifest_sha256"], "--overlay-sha", handoff["manifest_sha256"], "--started",
               str(time.time())]
    result = subprocess.run(command, capture_output=True, text=True)
    receipt = output / "entrypoint_dry_run.json"
    if result.returncode or not receipt.is_file():
        return {"status": "FAILED", "error": (result.stdout + result.stderr)[-6000:]}
    found = json.loads(receipt.read_text(encoding="utf-8"))
    return {k: found[k] for k in ("status", "problems", "backend_class", "stages_completed", "gpus", "stubs",
                                  "child_calls", "forecast")}


def main(argv=None, run_validate=validate, run_dry=dry_run):
    args, handoff = parse(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    base = base_root(args.base, args.work)
    names = EXPERIMENTS[args.experiment]
    locate = notebook_locate(args.experiment)
    out = {"overlay_zip_sha256": handoff["archive_sha256"], "overlay_manifest_sha256": handoff["manifest_sha256"],
           "source": handoff["source"], "os": platform.platform(), "linux": platform.system() == "Linux",
           "layouts": {}}
    for name, mount in layouts(args.overlay_zip, args.work, args.experiment).items():
        try:
            root, _ = locate(mount, args.work / f"{name}_zip", names["manifest"], handoff["manifest_sha256"],
                             names["zip"], handoff["archive_sha256"], names["prefix"])
        except Exception as error:
            out["layouts"][name] = {"status": "FAILED", "error": f"locate: {type(error).__name__}: {error}"}
            continue
        output = args.work / f"{name}_validate"
        extra = {"interpreters": args.interpreters} if args.interpreters else {}
        out["layouts"][name] = (run_validate(root, base, handoff, output) if args.experiment == "exp038"
                                else run_validate(root, base, handoff, output, args.experiment, **extra))
        if names.get("dry_run"):
            dry = run_dry(root, base, handoff, args.work / f"{name}_dry_run", args.experiment)
            out["layouts"][name]["entrypoint_dry_run"] = dry
            if dry["status"] != "PASS":
                out["layouts"][name]["status"] = "FAILED"
    out["status"] = "PASS" if all(v["status"] == "PASS" for v in out["layouts"].values()) else "FAILED"
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("status", "os")} | {n: v["status"] for n, v in out["layouts"].items()}))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
