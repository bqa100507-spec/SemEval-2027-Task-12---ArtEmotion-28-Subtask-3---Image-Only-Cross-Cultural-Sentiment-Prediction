#!/usr/bin/env python3
"""EXP-049 V_VW on Kaggle's two T4 (standard library only): the unchanged worker, with its sealed result in /kaggle/working."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1]


def request_for(template, base, root):
    """The worker's request with this machine's image paths."""
    items = [[key, str(Path(base) / path)] for key, path in template["images"]]
    missing = [p for _, p in items if not Path(p).is_file()]
    if missing or len(items) != template["count"]:
        raise ValueError(f"{len(items)} images, {len(missing)} missing")
    root.mkdir(parents=True, exist_ok=True)
    (root / "items.json").write_text(json.dumps(items), encoding="utf-8")
    request = json.loads(json.dumps(template["request"]))
    request["body"]["items"] = str(root / "items.json")
    return request


def main(base, overlay, root, output):
    template = json.loads((overlay / "request.json").read_text(encoding="utf-8"))
    request = request_for(template, base, root)
    (root / "request.json").write_text(json.dumps(request), encoding="utf-8")
    code = subprocess.run([sys.executable, "-u", str(RUNTIME / "scripts/exp049_worker.py"), "--root", str(root),
                           "--request", str(root / "request.json")]).returncode
    job = request["job"]
    for source, target in ((root / "status" / f"{job}.json", output / "exp049_status.json"),):
        if source.is_file():
            shutil.copyfile(source, target)
    if code:
        raise SystemExit(code)
    shutil.copytree(root / "outbox" / job, output / job)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--overlay", type=Path, required=True)
    args = p.parse_args()
    main(args.base, args.overlay, Path("/kaggle/temp/exp049"), Path("/kaggle/working"))
