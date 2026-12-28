#!/usr/bin/env python3
"""EXP-049 jobs inside one Modal container (standard library only); started by the hub through ``mgpux.toml``.

The GPU gate comes first. Then the bundle is unpacked where the Colab requests expect it, the unchanged worker runs each
job, and every sealed result is copied to the run's output volume before the next job starts.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
ROOT = Path("/content/exp049")
VOLUME = "m-gpux-exp049-outputs"


def commit():
    """Store the output volume now; otherwise Modal stores it in the background and at the end."""
    try:
        import modal

        modal.Volume.from_name(VOLUME).commit()
        return "stored"
    except Exception as error:  # noqa: BLE001 - the background save still follows
        return f"stored at the end ({type(error).__name__})"


def unpack(bundle, root):
    root.mkdir(parents=True, exist_ok=True)
    for name in ("code.tar", "data.tar"):
        with tarfile.open(bundle / name) as tar:
            tar.extractall(root, filter="data")


def main(jobs, bundle, root, output, save=commit):
    plan, done = json.loads((bundle / "requests.json").read_text(encoding="utf-8")), {}
    unpack(bundle, root)
    sys.path.insert(0, str(root / "code/src/st3"))
    import exp049_gate as gate

    checked = gate.probe()
    print(f"GPU: {checked}", flush=True)
    if not checked["accepted"]:
        raise SystemExit(3)
    for job in jobs:
        target = output / job
        if (target / "manifest.json").is_file():  # Modal started the container again
            print(f"{job} is already stored", flush=True)
            continue
        tick, request = time.time(), root / "requests" / f"{job}.json"
        request.parent.mkdir(parents=True, exist_ok=True)
        request.write_text(json.dumps({k: v for k, v in plan[job].items() if k != "archives"}), encoding="utf-8")
        code = subprocess.run([sys.executable, "-u", str(root / "code/scripts/exp049_worker.py"), "--root", str(root),
                               "--request", str(request)]).returncode
        output.mkdir(parents=True, exist_ok=True)
        status = root / "status" / f"{job}.json"
        if status.is_file():
            shutil.copyfile(status, output / f"{job}_status.json")
        if code:
            print(f"{job} failed: {save()}", flush=True)
            raise SystemExit(code)
        scratch = output / f".{job}"
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.copytree(root / "outbox" / job, scratch)
        os.replace(scratch, target)
        done[f"{job}_minutes"] = round((time.time() - tick) / 60, 1)
        print(f"{job} finished in {done[f'{job}_minutes']} min, {save()}", flush=True)
    print("MGPUX_RESULT " + json.dumps(done), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", nargs="+")
    main(p.parse_args().jobs, BUNDLE, ROOT, Path(os.environ["MGPUX_OUTPUT_DIR"]))
