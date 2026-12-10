#!/usr/bin/env python3
"""EXP-043 GPU child: one request, one GPU (``CUDA_VISIBLE_DEVICES`` names exactly one), one JSON result.

Commands: ``captions`` (EXP-036 text-teacher raw vectors), ``cscva_fold`` and ``c6_fold`` (one fold fit and its
held-out predictions), ``smoke_cscva``/``smoke_c6`` (real steps twice from one state) and ``probe_c6_8b``.
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

EXIT_TIMEOUT = 76  # Matches run_exp038.EXIT_TIMEOUT.
COMMANDS = ("captions", "cscva_fold", "c6_fold", "smoke_cscva", "smoke_c6", "probe_c6_8b")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    body = json.loads(args.request.read_text(encoding="utf-8"))
    import entrypoint_dry_run as dry

    settings = dry.child_settings()
    try:
        if settings is not None:  # Set only by the entrypoint dry run (checklist item 11); never by the launcher.
            result = dry.fake_exp043_child(args.command, body, settings)
        else:
            from st3 import exp043_gpu

            result = exp043_gpu.run(args.command, body)
    except TimeoutError as error:
        print(f"TIMEOUT: {error}", flush=True)
        sys.exit(EXIT_TIMEOUT)
    out = Path(body["out"])
    scratch = out.with_name(out.name + ".tmp")
    scratch.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
    scratch.replace(out)


if __name__ == "__main__":
    main()
