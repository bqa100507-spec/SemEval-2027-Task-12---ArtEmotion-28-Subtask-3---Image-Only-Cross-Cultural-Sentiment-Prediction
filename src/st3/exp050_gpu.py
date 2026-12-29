"""EXP-050 GPU body: six hidden-state views of V2-8B for the original pictures and the V2 embedding of six more looks.

The model, prompt, processor, FP16 and batches of four are those of the sealed V2 features. Hooks only read the outputs
of two decoder layers. Every finished chunk of 64 pictures of one look is published with a receipt and never repeated.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

from .exp036_io import read, sha, write
from .exp050 import LOOK_NAMES, look_at

POOLS = ("last", "image")


def view_names(depths):
    return [f"{d}_{p}" for d in depths for p in POOLS]


def pool_views(hiddens, attention, image):
    """[(images, width) FP32 unit rows] of every depth: the last real token, then the mean over the image tokens."""
    import torch.nn.functional as F

    from .exp038_gpu import last_token

    out = []
    for hidden in hiddens:
        mask = image.to(hidden.device).unsqueeze(-1)
        if not mask.any(1).all():
            raise ValueError("A picture has no image tokens")
        values = hidden.float()
        mean = (values * mask).sum(1) / mask.sum(1)
        out += [F.normalize(last_token(hidden, attention).float(), dim=-1), F.normalize(mean, dim=-1)]
    return out


def reader(spec, directory, depths):
    """The V2 encoder; a call returns (images, views, width) FP32 rows, ``100_last`` being the V2 embedding itself."""
    import torch

    from .exp038_gpu import QwenEmbedder

    class Views(QwenEmbedder):
        def __init__(self):
            super().__init__(spec, directory, torch.device("cuda:0"))
            layers = self.model.model.language_model.layers
            if depths[-1] != 100 or any(len(layers) * d % 100 for d in depths):
                raise ValueError(f"{len(layers)} layers do not split at {depths}%")
            self.kept, self.batch = {}, None
            for depth in depths[:-1]:
                layers[len(layers) * depth // 100 - 1].register_forward_hook(self.keep(depth))
            self.model.model.register_forward_hook(self.keep(100), with_kwargs=True)

        def keep(self, depth):
            def layer_hook(module, args, output):
                self.kept[depth] = output[0] if isinstance(output, tuple) else output

            def model_hook(module, args, kwargs, output):
                self.kept[depth] = output.last_hidden_state
                self.batch = kwargs["attention_mask"], kwargs["input_ids"].eq(self.model.config.image_token_id)
            return model_hook if depth == 100 else layer_hook

        def __call__(self, images, instructions):
            self.kept.clear()
            v2 = super().__call__(images, instructions)  # the unchanged V2 pooling and normalization
            rows = pool_views([self.kept[d] for d in depths], *self.batch)
            values = np.stack([r.cpu().numpy().astype(np.float32) for r in rows], axis=1)
            values[:, -2] = v2
            return values

    return Views()


def embed(encoder, items, look, share, spec):
    """Rows of ``items`` in batches of the V2 size, always starting at a multiple of it."""
    from .exp038_gpu import load_rgb

    rows = []
    for start in range(0, len(items), spec["batch"]):
        part = items[start:start + spec["batch"]]
        rows.append(encoder([look_at(load_rgb(p), look, share) for _, p in part], [spec["instruction"]] * len(part)))
    values = np.concatenate(rows)
    if not np.isfinite(values).all() or not np.allclose(np.linalg.norm(values, axis=-1), 1, atol=1e-3):
        raise FloatingPointError(f"{look}: invalid embeddings")
    return values


def pieces(count, chunk):
    """[(look, first image)] in the order of the work: the original pictures come first."""
    return [(look, start) for look in LOOK_NAMES for start in range(0, count, chunk)]


def piece_name(look, start):
    return f"{look}_{start:05d}"


def finished(folder, name, identity):
    receipt = folder / f"{name}.json"
    if not receipt.is_file():
        return False
    meta = read(receipt)
    if meta["identity"] != identity or sha(folder / f"{name}.npy") != meta["sha256"]:
        raise ValueError(f"Stale or damaged piece: {name}")
    return True


def gate(values, sealed, tolerance):
    """The V2 embedding of the first images against the sealed V2 features."""
    gap = float(np.abs(values - sealed).max())
    result = {"images": len(values), "bitwise": bool(np.array_equal(values, sealed)), "max_abs_difference": gap}
    print(f"V2 gate: {result}", flush=True)
    if not gap <= tolerance:
        raise ValueError(f"The encoder does not reproduce the sealed V2 features: {result}")
    return result


def run(body, encoder):
    folder, items, spec = Path(body["folder"]), [tuple(i) for i in body["items"]], body["spec"]
    folder.mkdir(parents=True, exist_ok=True)
    chunk, share = body["chunk"], body["crop_share"]
    if chunk % spec["batch"] or body["gate_images"] % spec["batch"]:
        raise ValueError("Chunks and the gate must be whole V2 batches")
    with np.load(body["v2_features"], allow_pickle=False) as saved:
        if saved["keys"].tolist() != [k for k, _ in items]:
            raise ValueError("The images are not in the V2 order")
        sealed = saved["values"]
    first = items[:body["gate_images"]]
    checked = gate(embed(encoder, first, "original", share, spec)[:, -2], sealed[:len(first)], body["gate_tolerance"])
    done, seconds, tick, largest = [], [], time.time(), 0.
    todo = pieces(len(items), chunk)
    for look, start in todo:
        name = piece_name(look, start)
        if not finished(folder, name, body["identity"]):
            if time.time() + (max(seconds) if seconds else body["first_estimate"]) * 1.2 > body["deadline"]:
                print(f"Stopping before {name}: the session allowance is nearly used", flush=True)
                break
            began = time.time()
            values = embed(encoder, items[start:start + chunk], look, share, spec)
            values = values if look == "original" else values[:, -2]
            scratch = folder / f"{name}.tmp.npy"
            np.save(scratch, values)
            scratch.replace(folder / f"{name}.npy")
            seconds.append(time.time() - began)
            write(folder / f"{name}.json", {"identity": body["identity"], "look": look, "start": start,
                                            "shape": list(values.shape), "seconds": seconds[-1],
                                            "sha256": sha(folder / f"{name}.npy")})
        if look == "original":
            rows = np.load(folder / f"{name}.npy")[:, -2]
            largest = max(largest, float(np.abs(rows - sealed[start:start + len(rows)]).max()))
        done.append(name)
        if start + chunk >= len(items):
            print(f"{look}: done, {len(done)}/{len(todo)} pieces, {time.time() - tick:.0f} s", flush=True)
    names = [piece_name(*p) for p in todo]
    return {"gate": checked, "original_max_difference_from_v2": largest, "done": len(done), "seconds": time.time() - tick,
            "missing": [n for n in names if n not in done]}


def main():
    body = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    import torch

    from .exp038_gpu import deterministic_cuda

    if torch.cuda.device_count() != 2:
        raise RuntimeError("The 8B encoder needs exactly two visible GPUs")
    deterministic_cuda()
    torch.manual_seed(0)
    result = run(body, reader(body["spec"], body["snapshot"], body["depths"]))
    result["peak_reserved"] = [torch.cuda.max_memory_reserved(i) for i in range(2)]
    Path(body["out"]).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
