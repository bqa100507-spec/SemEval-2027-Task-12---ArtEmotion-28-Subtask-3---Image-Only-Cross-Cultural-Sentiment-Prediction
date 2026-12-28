#!/usr/bin/env python3
"""Build the EXP-049 Colab handoff: the code of one commit, the inputs, and one request per GPU job.

The inputs are the train and Development images, the training annotations and pairs, the caption sums and the P2 folds.
The Development gold (``scoring``) and every Evaluation file stay out.
"""

import argparse
import base64
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from st3.exp036_io import read, sha, write  # noqa: E402

REMOTE = "/content/exp049"
DATA = f"{REMOTE}/data"
SOURCES = ("src/st3", "scripts", "configs")
FOLDERS = ("artwork", "training", "phase_inputs")
FORBIDDEN = ("scoring", "dev_gold", "st3_eval", "phase_inputs/test")
ORDER = ("VW", "V27", "VG", "V32")  # V32's weights stay on the disk for C32


def requests(config, pins, config45, vlm, source, deadline):
    """{job: request} without the archive names."""
    out, v = {}, config["V"]
    for name in ORDER:
        spec = {k: v[k] for k in ("instruction", "min_pixels", "max_pixels", "depths")} | v["models"][name] | pins[name]
        out[f"V_{name}"] = {"command": "features", "environment": spec["environment"], "drop_weights": name != "V32",
                            "small_gpu": name == "VW",
                            "body": {"spec": spec, "items": f"{DATA}/exp049/items.json",
                                     "replay_images": v["replay_images"]}}
    c = config["C"]
    runtime = vlm["runtime"] | {n: vlm["runtime"][n].replace("+cu126", "+cu128") for n in ("torch", "torchvision")}
    body = {"base": f"{DATA}/base", "images": f"{DATA}/exp049/images.json", "gold": f"{DATA}/exp049/p2_gold.csv",
            "raw": f"{DATA}/exp049/raw.npz", "spec": pins["V32"], "siglip_spec": config45["snapshots"]["SIGLIP2"],
            "shape": c["shape"], "runtime": runtime, "stops": c["stops"], "deadline": deadline}
    out["C32_smoke"] = {"command": "c32_smoke", "environment": "old", "body": body | {
        "fold": 1, "steps": c["smoke_steps"], "stage": "C", "passes": 2}}
    for fold in c["folds"]:
        out[f"C32_fold{fold}"] = {"command": "c32_fold", "environment": "old", "body": body | {"fold": fold}}
    return {job: r | {"job": job, "identity": {"experiment": "EXP-049", "source": source}} for job, r in out.items()}


def add(tar, name, data):
    if any(f in name for f in FORBIDDEN):
        raise ValueError(f"{name} must not leave this computer")
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="HEAD")
    p.add_argument("--base", type=Path, required=True, help="The restored EXP-037 base inputs")
    p.add_argument("--exp048-inputs", type=Path, required=True, help="exp048_inputs.zip (caption sums, P2 folds)")
    p.add_argument("--output", type=Path, required=True, help="A new folder")
    args = p.parse_args()
    config, pins = read(ROOT / "configs/exp049.json"), read(ROOT / "configs/exp049_pins.json")
    config45, vlm = read(ROOT / "configs/exp045.json"), read(ROOT / "configs/competition_semantic_vlm.json")
    git = lambda *a: subprocess.check_output(["git", *a], cwd=ROOT)  # noqa: E731
    source = git("rev-parse", f"{args.source}^{{commit}}").decode().strip()
    for name in ("configs/exp049.json", "configs/exp049_pins.json"):
        if json.loads(git("show", f"{source}:{name}")) != read(ROOT / name):
            raise ValueError(f"{name} is not committed")
    args.output.mkdir(parents=True)
    (args.output / "code.tar").write_bytes(git("archive", "--format=tar", "--prefix=code/", source, *SOURCES))
    manifest = read(args.base / "exp037_manifest.json")
    if sha(args.base / "exp037_manifest.json") != config45["references"]["base_manifest_sha256"]:
        raise ValueError("The base inputs differ from their pin")
    files = [f for folder in FOLDERS for f in sorted((args.base / folder).rglob("*")) if f.is_file()]
    images = sorted({(Path(path).stem, f"{DATA}/base/{path}") for path in manifest["images"].values()})
    if len(images) != config["V"]["images"]:
        raise ValueError("Unexpected image count")
    with tarfile.open(args.output / "data.tar", "w") as tar, ZipFile(args.exp048_inputs) as z:
        for file in files:
            data, name = file.read_bytes(), file.relative_to(args.base).as_posix()
            if hashlib.sha256(data).hexdigest() != manifest["files"][name]:
                raise ValueError(f"{name} differs from the base manifest")
            add(tar, f"data/base/{name}", data)
        add(tar, "data/exp049/items.json", json.dumps(images).encode())
        add(tar, "data/exp049/images.json", json.dumps(manifest["images"]).encode())
        add(tar, "data/exp049/p2_gold.csv", z.read("exp048_inputs/exp048/p2_gold.csv"))
        add(tar, "data/exp049/raw.npz", base64.b64decode(z.read("exp048_inputs/exp043/captions/raw.npz.b64")))
    deadline = datetime.fromisoformat(config["deadlines"]["arm_C"] + "T23:59:00+07:00").timestamp()
    plan = {j: r | {"archives": ["code.tar", "data.tar"]} for j, r in
            requests(config, pins, config45, vlm, source, deadline).items()}
    write(args.output / "requests.json", plan)
    write(args.output / "handoff.json", {"source": source, "jobs": list(plan), "files": {
        f.name: {"sha256": sha(f), "bytes": f.stat().st_size} for f in sorted(args.output.iterdir())}})
    print((args.output / "handoff.json").read_text())


if __name__ == "__main__":
    main()
