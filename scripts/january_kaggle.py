"""Launch the January inference on Kaggle: pinned environments, then ``deploy_exp045.py january``.

Runs from a copy of the January package's runtime (the notebook applies its pinned file updates to that copy; the
package itself stays as exported). The environments are the EXP-045 ones (same launcher code).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp045_kaggle import command, environment, environments
from st3.exp036_io import read


def main(args, output):
    package = args.package.resolve()
    runtime = Path(__file__).resolve().parents[1]
    scratch = Path("/kaggle/temp/st3_january")
    scratch.mkdir(parents=True, exist_ok=True)
    env = environment(scratch)
    deadline = args.started + args.hours * 3600
    log = output / f"january_launcher_{time.time_ns()}.log"
    python, interpreters = environments(read(runtime / "configs/exp045.json"), runtime, scratch, deadline - 3600, log,
                                        env)
    worker = [str(python), "-u", str(runtime / "scripts/deploy_exp045.py"), "january", "--package", str(package),
              "--base", str(args.base), "--base-sha", args.base_sha, "--output", str(output),
              "--work", str(scratch / f"work_{time.time_ns()}"), "--interpreters", str(interpreters),
              "--cache-dir", str(scratch / "encoder_cache"), "--hours", str(max(.1, (deadline - time.time()) / 3600))]
    if args.input:
        worker.extend(("--input", str(args.input)))
    if args.images:
        worker.extend(("--images", str(args.images)))
    command(worker, deadline, log, env)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "base"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--base-sha", required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--started", type=float, required=True)
    p.add_argument("--hours", type=float, default=8.)
    args = p.parse_args()
    if not Path("/kaggle/input").is_dir():
        p.error("Run inside Kaggle")
    main(args, Path("/kaggle/working"))
