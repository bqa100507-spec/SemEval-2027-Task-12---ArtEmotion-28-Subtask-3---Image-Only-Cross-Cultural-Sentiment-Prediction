#!/usr/bin/env python3
"""EXP-051 picture features on Modal GPUs. No label is read here.

``clip``: CLIP-L of every stored external picture and of the archive's copies of the competition pictures.
``bench``: the V2 gate on 64 competition originals and the speed on 300 external pictures, per batch size.
``v2``: V2 features of the ids in ``data/ids.txt`` as sealed FP16 chunks in the private volume, one process per GPU.

The outer call builds the pinned environment and starts itself inside it (``--rank``).
"""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

SHARD = 1000


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    scratch = Path(path).with_suffix(".tmp")
    scratch.write_text(json.dumps(value, indent=1))
    scratch.replace(path)


# Sealed chunks.

def chunks(ids, size):
    ids = sorted(ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated picture ids")
    return [ids[s:s + size] for s in range(0, len(ids), size)]


def selections(path, size):
    """One selection per line (the pilot first, then the rest), each cut into its own chunks."""
    return [part for line in path.read_text().splitlines() if line.strip() for part in chunks(map(int, line.split()), size)]


def chunk_name(ids):
    """The name depends on the ids, so another selection never reads a wrong chunk."""
    return f"{ids[0]:06d}_{hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:12]}"


def finished(folder, ids, identity):
    receipt = folder / f"{chunk_name(ids)}.json"
    if not receipt.is_file():
        return False
    seal = json.loads(receipt.read_text())
    return seal["ids"] == ids and seal["identity"] == identity and sha(folder / f"{chunk_name(ids)}.npy") == seal["sha256"]


def store(folder, ids, values, identity):
    values = np.asarray(values, dtype=np.float32)
    if len(values) != len(ids) or not np.isfinite(values).all() or np.abs(np.linalg.norm(values, axis=1) - 1).max() > 1e-3:
        raise ValueError("Invalid features")
    path = folder / f"{chunk_name(ids)}.npy"
    scratch = path.with_suffix(".part")
    with scratch.open("wb") as stream:
        np.save(stream, values.astype(np.float16))
    scratch.replace(path)
    write(folder / f"{chunk_name(ids)}.json", {"ids": ids, "identity": identity, "sha256": sha(path)})


# Pictures, decoded and prepared in worker processes.

class Shards:
    """Picture bytes by external id from the stored tar shards."""

    def __init__(self, folder):
        self.folder, self.open = Path(folder), {}

    def __getitem__(self, number):
        shard = number // SHARD
        if shard not in self.open:
            self.open[shard] = tarfile.open(self.folder / f"shard_{shard:03d}.tar")
            self.open[shard].getmembers()
        return self.open[shard].extractfile(f"{number:06d}.jpg").read()


def rgb(data):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


class Batches:
    """A torch dataset of prepared batches. ``items`` are ids of ``Shards`` or picture files."""

    def __init__(self, items, batch, shards, prepare):
        self.parts = [items[s:s + batch] for s in range(0, len(items), batch)]
        self.shards, self.prepare = shards, prepare

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, i):
        import torch

        torch.set_num_threads(1)
        return self.prepare([rgb(self.shards[x] if isinstance(x, int) else Path(x).read_bytes()) for x in self.parts[i]])


def run_batches(items, batch, shards, prepare, forward, workers):
    from torch.utils.data import DataLoader

    loader = DataLoader(Batches(items, batch, shards, prepare), batch_size=None, num_workers=workers, prefetch_factor=4,
                        pin_memory=True)
    return np.concatenate([forward(inputs) for inputs in loader])


# Encoders.

class V2:
    """``QwenEmbedder`` cut in two: the processor runs in the workers, the forward pass here. The gate checks it."""

    def __init__(self, spec, cache):
        from st3 import exp038_gpu as gpu

        gpu.deterministic_cuda()
        spec = spec | {"placement": "single"}
        os.environ["HF_HOME"] = str(cache)
        directory, _ = gpu.fetch_snapshot(spec)
        inner = gpu.QwenEmbedder(spec, directory, "cuda")
        self.model, self.processor, self.spec = inner.model, inner.processor, spec

    def prepare(self, images):
        from qwen_vl_utils.vision_process import process_vision_info
        from st3.exp038_gpu import qwen_conversation

        talks = [qwen_conversation(i, self.spec["instruction"], self.spec) for i in images]
        text = self.processor.apply_chat_template(talks, add_generation_prompt=True, tokenize=False)
        pictures, _, options = process_vision_info(talks, image_patch_size=16, return_video_metadata=True,
                                                   return_video_kwargs=True)
        return dict(self.processor(text=text, images=pictures, videos=None, video_metadata=None, truncation=True,
                                   max_length=self.spec["max_length"], padding=True, do_resize=False,
                                   return_tensors="pt", **options))

    def forward(self, inputs):
        import torch
        from st3.exp038_gpu import last_token, normalized

        inputs = {k: v.to("cuda", non_blocking=True) for k, v in inputs.items()}
        with torch.inference_mode():
            hidden = self.model.model(**inputs).last_hidden_state
        return normalized(last_token(hidden, inputs["attention_mask"]))


class ClipL:
    def __init__(self, spec, cache):
        from huggingface_hub import hf_hub_download
        from st3.clip_large import load_vision
        from transformers import AutoImageProcessor

        files = {n: Path(hf_hub_download(spec["model"], n, revision=spec["revision"], cache_dir=str(cache)))
                 for n in spec["assets_sha256"]}
        if any(sha(p) != spec["assets_sha256"][n] for n, p in files.items()):
            raise ValueError("CLIP-L differs from its pin")
        folder = files["config.json"].parent
        self.model = load_vision(folder).eval().requires_grad_(False).to("cuda")
        self.processor = AutoImageProcessor.from_pretrained(folder, use_fast=False)

    def prepare(self, images):
        return {"pixel_values": self.processor(images=images, return_tensors="pt")["pixel_values"]}

    def forward(self, inputs):
        import torch
        from st3.frozen_features import normalize_rows

        with torch.inference_mode():
            return normalize_rows(self.model(pixel_values=inputs["pixel_values"].to("cuda")).image_embeds.cpu().numpy())


# Stages.

def reference(data):
    """The 64 competition originals with their sealed features."""
    with np.load(data / "gate.npz") as z:
        return [str(data / f"gate/{k}.jpg") for k in z["keys"]], z["v2"], z["clip"]


def external_ids(art):
    ids = [i[0] for p in sorted((art / "images").glob("shard_*.json")) for i in json.loads(p.read_text())["images"]]
    if not ids:
        raise ValueError("The volume holds no pictures")
    return ids


def stage_clip(cfg, art, out, data, workers):
    encoder = ClipL(json.loads((ROOT / "configs/exp010.json").read_text())["encoder"], "/tmp/hf")
    paths, _, sealed = reference(data)
    live = run_batches(paths, 16, None, encoder.prepare, encoder.forward, workers)
    gate = float(np.sum(live * sealed, 1).min())
    if gate < .9999:
        raise ValueError(f"CLIP-L differs from the sealed features: lowest cosine {gate}")
    copies = data / "copies"
    copies.mkdir()
    with tarfile.open(data / "competition_copies.tar") as tar:
        tar.extractall(copies, filter="data")
    names = sorted(p.name for p in copies.iterdir())
    np.savez(out / "copies_clip.npz", names=np.array(names), values=run_batches(
        [str(copies / n) for n in names], 64, None, encoder.prepare, encoder.forward, workers))
    extra = sorted((data / "extra").glob("*.jpg"))  # competition paintings without a sealed feature
    np.savez(out / "extra_clip.npz", names=np.array([p.stem for p in extra]), values=run_batches(
        [str(p) for p in extra], 16, None, encoder.prepare, encoder.forward, workers))
    ids, tick = external_ids(art), time.time()
    values = run_batches(ids, 64, Shards(art / "images"), encoder.prepare, encoder.forward, workers)
    np.savez(out / "external_clip.npz", ids=np.array(ids), values=values.astype(np.float32))
    return {"lowest_gate_cosine": gate, "copies": len(names), "external": len(ids), "seconds": time.time() - tick}


def gate_v2(encoder, data, batch, workers):
    paths, sealed, _ = reference(data)
    live = run_batches(paths, batch, None, encoder.prepare, encoder.forward, workers)
    return float(np.abs(live - sealed).max())


def stage_bench(cfg, art, out, data, workers):
    import torch

    encoder = V2(cfg["v2"], "/tmp/hf")
    ids = external_ids(art)
    ids = sorted(int(i) for i in np.random.default_rng(1).choice(ids, 300, replace=False))
    shards, result = Shards(art / "images"), {"gpu": torch.cuda.get_device_name(), "batches": {}}
    for batch in (4, 8, 16, 32):
        gap = gate_v2(encoder, data, batch, workers)
        run_batches(ids[:64], batch, shards, encoder.prepare, encoder.forward, workers)  # warm-up
        tick = time.time()
        run_batches(ids, batch, shards, encoder.prepare, encoder.forward, workers)
        result["batches"][batch] = {"max_gate_difference": gap, "images_per_second": 300 / (time.time() - tick)}
        print(batch, result["batches"][batch], flush=True)
    result["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    return result


def stage_v2(cfg, art, out, data, workers, rank, ranks, commit):
    batch = int((data / "batch.txt").read_text())
    encoder, folder = V2(cfg["v2"], "/tmp/hf"), art / "v2"
    folder.mkdir(exist_ok=True)
    gap = gate_v2(encoder, data, batch, workers)
    if gap > cfg["external"]["gate"]["tolerance"]:
        raise ValueError(f"The live V2 features differ from the sealed ones by {gap}")
    identity = {"model": cfg["v2"]["model"], "revision": cfg["v2"]["revision"], "batch": batch}
    parts = selections(data / "ids.txt", cfg["external"]["chunk_images"])
    shards, tick, done = Shards(art / "images"), time.time(), 0
    for number, ids in enumerate(parts[rank::ranks], 1):
        if not finished(folder, ids, identity):
            store(folder, ids, run_batches(ids, batch, shards, encoder.prepare, encoder.forward, workers), identity)
            done += len(ids)
        if number % 4 == 0 or number == len(parts[rank::ranks]):
            commit()
            print(f"GPU {rank}: {number}/{len(parts[rank::ranks])} chunks, {done / (time.time() - tick):.1f} images/s", flush=True)
    return {"rank": rank, "max_gate_difference": gap, "images": done, "seconds": time.time() - tick, "batch": batch}


def outer(args):
    """Environment, one inner process per GPU, then the outputs."""
    from exp049_worker import environment

    tick, python = time.time(), environment(Path("/tmp/exp051"), "old")
    out = Path(os.environ["MGPUX_OUTPUT_DIR"])
    print(f"environment: {time.time() - tick:.0f} s", flush=True)
    gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout.splitlines()
    ranks = len(gpus) if args.stage == "v2" else 1
    env = os.environ | {"PYTHONPATH": str(ROOT / "src"), "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                        "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"}
    if ranks > 1:  # one download for all processes
        subprocess.run([str(python), "-c", "import json, sys; from st3.exp038_gpu import fetch_snapshot; "
                        "fetch_snapshot(json.loads(sys.argv[1]))", json.dumps(config()["v2"])],
                       env=env | {"HF_HOME": "/tmp/hf"}, check=True)
        print(f"weights: {time.time() - tick:.0f} s", flush=True)
    calls = [subprocess.Popen([str(python), "-u", __file__, args.stage, "--art", str(args.art), "--rank", str(r), "--ranks",
                               str(ranks), "--out", str(out)], env=env | {"CUDA_VISIBLE_DEVICES": str(r)}) for r in range(ranks)]
    while any(c.poll() is None for c in calls):
        if any(c.poll() for c in calls):  # one failed: do not pay for the others
            for c in calls:
                c.kill()
            break
        time.sleep(2)
    if any(c.wait() for c in calls):
        raise SystemExit(1)
    if args.stage == "v2":
        volume_commit()
        cfg = config()
        folder = out / "v2"
        folder.mkdir()
        for ids in selections(ROOT / "data/ids.txt", cfg["external"]["chunk_images"]):
            for end in ("npy", "json"):
                name = f"{chunk_name(ids)}.{end}"
                (folder / name).write_bytes((args.art / "v2" / name).read_bytes())
    print(f"total: {time.time() - tick:.0f} s on {gpus}", flush=True)


def volume_commit():
    """The inner environment has no modal package; ``sync`` flushes a mounted volume there."""
    try:
        import modal
    except ImportError:
        return subprocess.run(["sync", "/art"], check=False)
    modal.Volume.from_name("exp051-art").commit()


def config():
    return json.loads((ROOT / "configs/exp051.json").read_text(encoding="utf-8")) | {
        "v2": json.loads((ROOT / "configs/exp045.json").read_text(encoding="utf-8"))["arms"]["V2"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("clip", "bench", "v2"))
    p.add_argument("--art", type=Path, default=Path("/art"))
    p.add_argument("--rank", type=int)
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.rank is None:
        outer(a)
    else:
        count = max(2, (os.cpu_count() or 4) // a.ranks - 1)
        extra = (a.rank, a.ranks, volume_commit) if a.stage == "v2" else ()
        got = {"clip": stage_clip, "bench": stage_bench, "v2": stage_v2}[a.stage](
            config(), a.art, a.out, ROOT / "data", min(count, 8), *extra)
        write(a.out / f"{a.stage}_{a.rank}.json", got)
        print(json.dumps(got), flush=True)
