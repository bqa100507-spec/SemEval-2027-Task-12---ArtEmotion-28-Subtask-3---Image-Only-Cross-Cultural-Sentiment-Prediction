"""``january_kaggle.py`` for the EXP-046 package: same environments and arguments, worker ``deploy_exp046.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import january_kaggle

_command = january_kaggle.command


def command(worker, *args):
    if Path(worker[2]).name != "deploy_exp045.py":
        raise ValueError(f"Unexpected January worker: {worker[2]}")
    return _command([*worker[:2], str(Path(worker[2]).with_name("deploy_exp046.py")), *worker[3:]], *args)


def arguments():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "base"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--base-sha", required=True)
    p.add_argument("--input", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--started", type=float, required=True)
    p.add_argument("--hours", type=float, default=8.)
    return p.parse_args()


if __name__ == "__main__":
    if not Path("/kaggle/input").is_dir():
        raise SystemExit("Run inside Kaggle")
    january_kaggle.command = command
    january_kaggle.main(arguments(), Path("/kaggle/working"))
