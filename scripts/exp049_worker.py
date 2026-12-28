#!/usr/bin/env python3
"""EXP-049 worker on the Colab VM (standard library only). One call runs one job.

The first action is the GPU gate; a refusal ends with WRONG_GPU before any environment or model is downloaded. Then:
environment -> input check -> the job in ``st3.exp049_gpu`` -> seal -> one tar in small parts with their hashes.
Progress goes to ``<root>/status/<job>.json`` and the log.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "src/st3"))  # the gate module alone; the package itself needs torch and pandas

import exp049_gate as gate  # noqa: E402

PART = 12 * 1024 * 1024
INDEX = "https://download.pytorch.org/whl/cu128"
TORCH = ("torch==2.7.1+cu128", "torchvision==0.22.1+cu128")
SHARED = ("numpy==2.2.6", "pandas==2.2.3", "scipy==1.15.3", "scikit-learn==1.6.1", "Pillow==11.2.1",
          "qwen-vl-utils==0.0.14", "safetensors==0.8.0", "threadpoolctl==3.6.0", "joblib==1.4.2")
ENVIRONMENTS = {
    "old": ("transformers==4.57.6", "accelerate==1.6.0", "bitsandbytes==0.48.2", "tokenizers==0.22.2",
            "huggingface-hub==0.36.0", "sentencepiece==0.2.1", "hf-xet"),
    "wemm": ("transformers==5.2.0", "accelerate==1.12.0", "tokenizers==0.22.2", "hf-xet"),
    "new": ("transformers==5.27.1", "accelerate==1.16.0", "hf-xet"),
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(value, indent=1), encoding="utf-8")
    scratch.replace(path)


def environment(root, name):
    """The job's own interpreter; built once per VM."""
    folder, marker = root / f"env_{name}", root / f"env_{name}.ok"
    python = folder / "bin/python"
    if not marker.is_file():
        run = lambda *c: subprocess.run(c, check=True)  # noqa: E731
        shutil.rmtree(folder, ignore_errors=True)
        run(sys.executable, "-m", "pip", "install", "-q", "uv")
        run(sys.executable, "-m", "uv", "venv", "-q", "--python", "3.12", str(folder))
        run(sys.executable, "-m", "uv", "pip", "install", "-q", "--python", str(python), "--index-strategy",
            "unsafe-best-match", "--extra-index-url", INDEX, *TORCH, *SHARED, *ENVIRONMENTS[name])
        marker.write_text("ok")
    return python


def seal(folder, job, identity):
    files = {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    write(folder / "seal.json", {"job": job, "identity": identity, "files": files})


def pack(folder, outbox, part=PART):
    """One tar of the sealed job folder, cut into parts; the manifest lists every hash."""
    shutil.rmtree(outbox, ignore_errors=True)
    outbox.mkdir(parents=True)
    archive = outbox / "job.tar"
    with tarfile.open(archive, "w") as tar:
        tar.add(folder, arcname=folder.name)
    parts = []
    with archive.open("rb") as stream:
        while chunk := stream.read(part):
            name = f"part{len(parts):04d}"
            (outbox / name).write_bytes(chunk)
            parts.append({"name": name, "sha256": hashlib.sha256(chunk).hexdigest(), "bytes": len(chunk)})
    manifest = {"sha256": sha(archive), "bytes": archive.stat().st_size, "parts": parts}
    archive.unlink()
    write(outbox / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True, help="JSON: job, command, environment, identity, body")
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding="utf-8"))
    job, status, tick = request["job"], args.root / "status" / f"{request['job']}.json", time.time()
    timing = {}

    def report(state, **more):
        write(status, {"job": job, "state": state, "started": tick, "updated": time.time(), "timing": timing} | more)

    allowed = {"small": request.get("small_gpu", False), "kaggle": request.get("kaggle", False)}
    checked = gate.probe(**allowed)
    if not checked["accepted"]:
        report(gate.WRONG_GPU, gate=checked)
        print(f"{gate.WRONG_GPU}: {checked['reason']}", flush=True)
        raise SystemExit(3)
    try:
        report("ENVIRONMENT", gate=checked)
        python = environment(args.root, request["environment"])
        timing["environment"] = time.time() - tick
        folder = args.root / "jobs" / job
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        out = args.root / "status" / f"{job}_result.json"
        out.unlink(missing_ok=True)
        body = args.root / "status" / f"{job}_body.json"
        write(body, request["body"] | {"folder": str(folder), "out": str(out), "cache": str(args.root / "models"),
                                       "gate": allowed})
        env = os.environ | {"PYTHONPATH": str(CODE / "src"), "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                            "HF_HOME": str(args.root / "hf"), "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                            "TOKENIZERS_PARALLELISM": "false",
                            # transformers 5 otherwise downloads unpinned layer code while it loads a model
                            "USE_HUB_KERNELS": "NO"}
        env.pop("HF_TOKEN", None)
        report("RUNNING", gate=checked)
        start = time.time()
        subprocess.run([str(python), "-u", "-m", "st3.exp049_gpu", request["command"], str(body)], env=env, check=True)
        timing["job"] = time.time() - start
        result = json.loads(out.read_text(encoding="utf-8"))
        packages = subprocess.run([sys.executable, "-m", "uv", "pip", "freeze", "--python", str(python)],
                                  capture_output=True, text=True, check=True).stdout.split()
        write(folder / "result.json", result | {"timing": timing, "gate": checked, "packages": packages})
        seal(folder, job, request["identity"])
        manifest = pack(folder, args.root / "outbox" / job)
        if request.get("drop_weights"):  # the disk cannot hold every model
            shutil.rmtree(args.root / "hf", ignore_errors=True)
            shutil.rmtree(args.root / "models", ignore_errors=True)
        timing["total"] = time.time() - tick
        report("DONE", gate=checked, manifest=manifest)
        print(f"DONE {job} in {timing['total']:.0f}s", flush=True)
    except BaseException as error:
        report("FAILED", gate=checked, error=f"{type(error).__name__}: {str(error)[:500]}")
        raise


if __name__ == "__main__":
    main()
