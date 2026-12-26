"""Launch the EXP-048 worker in the pinned Kaggle environment (the EXP-045 main environment, no overlays)."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp045_kaggle as launcher  # noqa: E402
from st3.exp036_io import read  # noqa: E402
from st3.exp037_io import verify_inputs  # noqa: E402
from st3.exp038_io import restore_overlay  # noqa: E402

MANIFEST = "exp048_manifest.json"


def worker_command(python, runtime, args, output, scratch):
    command = [str(python), "-u", str(runtime / "scripts/exp048_worker.py"), "--base", str(args.base), "--overlay",
               str(args.overlay), "--overlay-sha", args.overlay_sha, "--output", str(output), "--scratch", str(scratch),
               "--arm", args.arm, "--started", str(args.started), "--hours", str(args.hours)]
    if args.seed is not None:
        command += ["--seed", str(args.seed)]
    if args.smoke_only:
        command.append("--smoke-only")
    return command + (["--resume", *map(str, args.resume)] if args.resume else [])


def main(args, output, scratch):
    verify_inputs(args.base, args.base_sha)
    args.overlay = restore_overlay(args.overlay, args.overlay_sha, args.base_sha, scratch / "overlay",
                                   manifest_name=MANIFEST)
    print(f"Restored and verified the overlay at {args.overlay}", flush=True)
    runtime, log = args.overlay / "runtime", output / "exp048_launcher.log"
    env, deadline = launcher.environment(scratch), args.started + args.hours * 3600
    launcher.command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], deadline, log, env)
    bootstrap = scratch / "bootstrap"
    launcher.command([sys.executable, "-m", "pip", "install", "--target", str(bootstrap), "--index-url",
                      "https://pypi.org/simple", "uv==0.9.11"], deadline, log, env)
    locks = [runtime / f for f in read(runtime / "configs/exp045.json")["environments"]["main"]["locks"]]
    python = launcher.build_environment(bootstrap / "bin/uv", scratch / "venv", locks, deadline, log, env)
    launcher.command(worker_command(python, runtime, args, output, scratch / "work"), deadline, log, env)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "overlay"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in ("base-sha", "overlay-sha"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--arm", choices=("H1", "H2"), required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--started", type=float, default=time.time())
    p.add_argument("--hours", type=float, default=11.)
    p.add_argument("--resume", type=Path, nargs="*", default=[])
    p.add_argument("--smoke-only", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    parsed = arguments()
    if not Path("/kaggle/input").is_dir() or not .1 <= parsed.hours <= 11.5:
        raise SystemExit("Run inside Kaggle with a session allowance from 0.1 to 11.5 hours")
    work = Path("/kaggle/temp/exp048")
    work.mkdir(parents=True, exist_ok=True)
    main(parsed, Path("/kaggle/working"), work)
