"""EXP-048 GPU bodies.

- ``c6_job``: the EXP-037/043/045 C6-4B training code, unchanged, with another ``seed`` in the EXP-037 config: one P2
  fold, the train+val fit or the train-only fit;
- ``c6_smoke``: a few real stage-C steps on fold 1 with that seed, twice from one state;
- ``language``: the V2 encoder of EXP-041 with the language instructions, one sealed file per language.

The C6 bodies see one GPU. ``language`` sees both, because the 8B encoder is split across them.
"""

import contextlib
import sys
import time
from pathlib import Path

import numpy as np

from . import exp043_gpu as g43
from . import exp045 as plan45
from . import exp048 as plan
from .exp036_io import check, read, sha, write


@contextlib.contextmanager
def seeded(seed):
    """Every ``run_exp037.load_configs()`` inside returns the EXP-037 config with this seed and nothing else changed."""
    g43.scripts_path()
    import run_exp037

    original = run_exp037.load_configs

    def load():
        config, visual, qwen = original()
        return config | {"seed": int(seed)}, visual, qwen

    run_exp037.load_configs = load
    try:
        yield
    finally:
        run_exp037.load_configs = original


def seal(folder, identity):
    files = {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    write(folder / "seal.json", {"identity": identity, "files": files})


def sealed(folder, identity):
    """True for a complete job of this identity; a damaged or foreign one stops the run."""
    if not (folder / "seal.json").is_file():
        return False
    meta = read(folder / "seal.json")
    if meta["identity"] != identity:
        raise ValueError(f"{folder} belongs to another run: {meta['identity']}")
    check(folder, meta["files"])
    return True


def c6_job(body):
    from . import exp045_gpu as g45

    with seeded(body["seed"]):
        if body["job"].startswith("fold"):
            if body["job"] != f"fold{body['fold']}":
                raise ValueError("The job name and the fold differ")
            train = g43.train_c6_fold(body)
        else:
            name = {"trainval": plan45.TRAINVAL, "trainonly": plan45.REPLAY}[body["job"]]
            train = g45.full(body | {"job": name})
            if read(Path(body["folder"]) / "bundle/bundle.json")["model"]["seed"] != body["seed"]:
                raise ValueError("The saved bundle carries another seed")
    write(Path(body["folder"]) / "train.json", train | {"seed": body["seed"], "job": body["job"]})
    return {"seconds": sum(h.get("seconds", 0) for h in train["history"]), "job": body["job"]}


def c6_smoke(body):
    with seeded(body["seed"]):
        return g43.smoke_c6(body | {"fold": 1}, label=f"C6_seed{body['seed']}")


# H1.

def embed_all(embed, items, text, batch):
    from .exp038_gpu import embed_items

    return embed_items("V2", {"instruction": text, "width": embed.spec["width"]}, embed, items, batch)


def language(body):
    """One ``<name>.npy`` (images in the V2 order) and its receipt per instruction; finished ones are kept."""
    import torch

    from .exp038_gpu import QwenEmbedder, deterministic_cuda

    if torch.cuda.device_count() != 2:
        raise RuntimeError("The 8B encoder needs exactly two visible GPUs")
    deterministic_cuda()
    torch.manual_seed(0)
    folder, items, spec = Path(body["folder"]), [tuple(i) for i in body["items"]], body["spec"]
    folder.mkdir(parents=True, exist_ok=True)
    tick = time.time()
    embed = QwenEmbedder(spec, body["snapshot"], torch.device("cuda:0"))
    load = time.time() - tick
    replay = v2_replay(embed, items[:body["replay_images"]], body, spec["batch"])
    print(f"V2 replay on {body['replay_images']} images: {replay}", flush=True)
    if replay["max_abs_difference"] > body["replay_tolerance"]:
        raise ValueError(f"The encoder does not reproduce the sealed V2 features: {replay}")
    done, seconds = [], []
    for name, text in body["instructions"].items():
        if finished(folder, name, text, body["identity"]):
            done.append(name)
            continue
        if time.time() + (max(seconds) if seconds else body["first_estimate"]) * 1.1 > body["deadline"]:
            print(f"Stopping before {name}: the session allowance is nearly used", flush=True)
            break
        tick, rows = time.time(), []
        for start in range(0, len(items), body["chunk"]):  # chunks are multiples of the batch: same batches as V2
            rows.append(embed_all(embed, items[start:start + body["chunk"]], text, spec["batch"]))
        values = np.concatenate(rows)
        scratch = folder / f"{name}.tmp.npy"
        np.save(scratch, values)
        scratch.replace(folder / f"{name}.npy")
        seconds.append(time.time() - tick)
        write(folder / f"{name}.json", {"name": name, "instruction": text, "identity": body["identity"],
                                        "sha256": sha(folder / f"{name}.npy"), "rows": len(values),
                                        "seconds": seconds[-1]})
        done.append(name)
        print(f"{name}: {len(values)} images in {seconds[-1]:.0f}s ({len(done)}/{len(body['instructions'])})", flush=True)
    return {"done": done, "missing": [n for n in body["instructions"] if n not in done], "v2_replay": replay,
            "load_seconds": load, "seconds": seconds}


def v2_replay(embed, items, body, batch):
    with np.load(body["v2_features"], allow_pickle=False) as saved:
        old = saved["values"][:len(items)]
    new = embed_all(embed, items, body["v2_instruction"], batch)
    return {"images": len(items), "bitwise": bool(np.array_equal(new, old)),
            "max_abs_difference": float(np.abs(new - old).max())}


def finished(folder, name, text, identity):
    receipt = folder / f"{name}.json"
    if not receipt.is_file():
        return False
    meta = read(receipt)
    if (meta["instruction"], meta["identity"]) != (text, identity) or sha(folder / f"{name}.npy") != meta["sha256"]:
        raise ValueError(f"Stale or damaged language features: {name}")
    return True


def instructions(cfg):
    """{file name: instruction}: the 25 languages, then the neutral text."""
    return {l: plan.instruction(cfg["template"], l) for l in cfg["languages"]} | {"neutral": cfg["neutral_template"]}


COMMANDS = {"c6_job": c6_job, "c6_smoke": c6_smoke, "language": language}


def main(argv=None):
    import json
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    command, request = argv or sys.argv[1:]
    body = json.loads(Path(request).read_text(encoding="utf-8"))
    result = COMMANDS[command](body)
    Path(body["out"]).write_text(json.dumps(result, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                 encoding="utf-8")


if __name__ == "__main__":
    main()
