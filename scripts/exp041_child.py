#!/usr/bin/env python3
"""EXP-041 child process: runs in one arm's own pinned interpreter and imports no worker code.

Commands: ``probe`` (installed versions), ``audit`` (class names on the meta device), ``bench`` (two passes over
real images) and ``extract`` (sealed, resumable features). Each reads one JSON request and, except ``extract``,
writes one JSON result.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

EXIT_TIMEOUT = 76  # Matches run_exp038.EXIT_TIMEOUT.


def probe(body):
    import platform
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for name in body["packages"]:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return {"python": platform.python_version(), "executable": sys.executable, "packages": found}


def audit(body):
    from importlib.metadata import version

    from st3 import exp041_gpu as gpu

    return gpu.class_keys(body["kind"], body["directory"]) | {"transformers": version("transformers")}


def load(body):
    import torch

    from st3 import exp041_gpu as gpu
    from st3.exp038_gpu import deterministic_cuda

    count = torch.cuda.device_count()
    if count != body["gpus"]:
        raise RuntimeError(f"{body['arm']} needs exactly {body['gpus']} visible GPU(s), found {count}")
    deterministic_cuda()
    torch.manual_seed(0)
    tick = time.time()
    embed = gpu.encoder(body["arm"], body["spec"], body["snapshot"], torch.device("cuda:0"))
    return embed, time.time() - tick


def bench(body):
    from st3 import exp041_gpu as gpu

    embed, seconds = load(body)
    return gpu.bench(body["arm"], body["spec"], embed, [tuple(i) for i in body["items"]]) | {
        "load_seconds": seconds, "placement": body["spec"].get("placement"), "gpus": body["gpus"]}


def extract(body):
    from st3 import exp038_gpu

    embed, _ = load(body)

    def on_chunk(arm, done, total, seconds):
        print(f"Feature extraction {arm}: {done}/{total} images, {seconds:.0f}s elapsed", flush=True)

    try:
        exp038_gpu.extract(body["arm"], body["spec"], embed, [tuple(i) for i in body["items"]],
                           Path(body["folder"]), body["identity"], body["chunk_items"], body["deadline"], on_chunk)
    except TimeoutError as error:
        print(f"TIMEOUT: {error}", flush=True)
        sys.exit(EXIT_TIMEOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("probe", "audit", "bench", "extract"))
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    body = json.loads(args.request.read_text(encoding="utf-8"))
    import entrypoint_dry_run as dry

    settings = dry.child_settings()
    if settings is not None:  # Set only by the entrypoint dry run (checklist item 11); never by the launcher.
        result = dry.fake_exp041_child(args.command, body, settings)
    else:
        result = {"probe": probe, "audit": audit, "bench": bench, "extract": extract}[args.command](body)
    if result is not None:
        out = Path(body["out"])
        scratch = out.with_name(out.name + ".tmp")
        scratch.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
        scratch.replace(out)


if __name__ == "__main__":
    main()
