"""Entrypoint dry run (pre-upload checklist item 11).

Runs a worker's real ``run`` entrypoint with its real ``Backend`` class and stubs only the process boundary:

- ``nvidia-smi`` (``subprocess.run``): recorded output for two Tesla T4s;
- the pinned-snapshot fetch (``st3.exp038_gpu.fetch_snapshot``): a local stand-in directory whose shard index
  lists the audited checkpoint names, so the key-audit cross-check still runs;
- the installed-package probe (``importlib.metadata.version``): the versions pinned in the Kaggle locks that the
  launcher installs, since the preflight host's packages are not Kaggle's (anything not pinned is real);
- GPU children. EXP-040's child is still launched as a real subprocess through the worker's own ``run_child``
  and relay; only its body is replaced by recorded fake outputs (``fake_e3l_child``). The EXP-038/039 children
  are not faked: the dry run stops with ``DryRunStop`` at their first GPU child, after Setup and every CPU step
  before it.

Everything else (Context, Setup, Validate, Benchmark, forecast, sealing, the smoke report) is the real code.
"""

import contextlib
import importlib.metadata
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

LOCKS = ("requirements-exp035-kaggle.lock.txt", "requirements-exp036-kaggle.txt", "requirements-exp038-kaggle.txt")
CHILD_ENV = "ST3_ENTRYPOINT_DRY_RUN_CHILD"
GPUS = [("Tesla T4", "GPU-dryrun-0000"), ("Tesla T4", "GPU-dryrun-0001")]


class DryRunStop(BaseException):
    """The first GPU child of a worker whose children are not faked; carries the child arguments."""


def normalized(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pinned_packages(root=ROOT):
    pins = {}
    for lock in LOCKS:
        path = Path(root) / lock
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s;#\\]+)", line)
            if match:
                pins[normalized(match.group(1))] = match.group(2)
    return pins


def nvidia_smi(command):
    """Recorded nvidia-smi answers for the queries the workers make."""
    args = " ".join(map(str, command[1:]))
    if args == "-L":
        out = "".join(f"GPU {i}: {name} (UUID: {uuid})\n" for i, (name, uuid) in enumerate(GPUS))
    elif "--query-gpu=index" in args:
        out = "".join(f"{i}\n" for i in range(len(GPUS)))
    elif "--query-gpu=name,memory.total" in args:
        out = "name, memory.total [MiB], driver_version\n" + "".join(f"{n}, 15360 MiB, 580.178.04\n" for n, _ in GPUS)
    elif "--query-gpu=name" in args:
        out = "".join(f"{name}\n" for name, _ in GPUS)
    else:
        raise ValueError(f"Unrecorded nvidia-smi query: {args}")
    return subprocess.CompletedProcess(list(command), 0, stdout=out, stderr="")


def audited_keys(overlay, arms, kind="checkpoint"):
    """Model id -> audited checkpoint (or adapter) names, for every arm whose audit file the overlay carries."""
    out = {}
    for arm, spec in arms.items():
        path = Path(overlay) / "keys" / f"{arm}_{kind}_keys.json"
        if path.is_file():
            out[spec["model"]] = json.loads(path.read_text(encoding="utf-8"))
    return out


def header_only_safetensors(path, names):
    """A safetensors file whose header lists ``names``; enough to read tensor names, with no real tensors."""
    header = json.dumps({n: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]} for n in names}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header)


def fake_snapshot(work, spec, keys):
    """A stand-in snapshot directory whose shard index lists the audited names (empty when none are audited)."""
    folder = Path(work) / "dry_run_snapshots" / re.sub(r"\W+", "_", spec["model"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"dry_run": True}, "weight_map": {k: "model.safetensors" for k in keys}}),
        encoding="utf-8")
    return folder


@contextlib.contextmanager
def process_boundary(work, keys, record, child=None, stop_at_child=None, adapters=None):
    """Patch the process boundary for the duration of the dry run; ``record`` collects every stubbed call.

    ``keys`` maps model id -> audited names (``audited_keys``). ``child`` is a dict written to the environment of real GPU children (EXP-040); ``stop_at_child`` is a worker
    module whose ``run_child`` raises ``DryRunStop`` instead of launching (EXP-038/039).
    """
    from unittest import mock

    from st3 import exp038_gpu

    real_run, real_version = subprocess.run, importlib.metadata.version
    pins = pinned_packages()

    def run(command, *args, **kwargs):
        if isinstance(command, (list, tuple)) and command and Path(str(command[0])).name == "nvidia-smi":
            record.append({"stub": "nvidia-smi", "args": list(map(str, command[1:]))})
            return nvidia_smi(command)
        return real_run(command, *args, **kwargs)

    def version(name):
        key = normalized(name)
        if key in pins:
            record.append({"stub": "package_version", "package": name, "version": pins[key]})
            return pins[key]
        return real_version(name)

    def fetch(spec, local=None):
        record.append({"stub": "fetch_snapshot", "model": spec["model"], "revision": spec["revision"]})
        folder = fake_snapshot(work, spec, keys.get(spec["model"], []))
        if spec["model"] in (adapters or {}):
            header_only_safetensors(folder / "adapters/adapter_model.safetensors", adapters[spec["model"]])
        return folder, {"model": spec["model"], "revision": spec["revision"],
                                                    "files": {}, "dry_run": True}

    def stop(arguments, *args, **kwargs):
        record.append({"stub": "gpu_child_stop", "args": list(map(str, arguments))})
        raise DryRunStop(list(map(str, arguments)))

    patches = [mock.patch.object(subprocess, "run", run), mock.patch.object(importlib.metadata, "version", version),
               mock.patch.object(exp038_gpu, "fetch_snapshot", fetch)]
    if stop_at_child is not None:
        patches.append(mock.patch.object(stop_at_child, "run_child", stop))
    previous = os.environ.get(CHILD_ENV)
    if child is not None:
        os.environ[CHILD_ENV] = json.dumps(child)
    try:
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            yield record
    finally:
        if child is not None:
            if previous is None:
                os.environ.pop(CHILD_ENV, None)
            else:
                os.environ[CHILD_ENV] = previous


# EXP-040's GPU child body: recorded fake outputs written exactly where the real child writes them.

RECORDED_SMOKE = {  # RTX 4060 patch-1 receipt (runs/exp040/local_smoke_v2/receipt.json), recorded as fake output
    "load_seconds": 26.9, "warm_seconds_per_optimizer_step": 21.81, "seconds_per_optimizer_step": 21.9,
    "revisit_seconds_per_optimizer_step": 18.62, "inner_paintings_per_second": 2.52,
    "revisit_inner_paintings_per_second": 4.02, "peak_memory": {"allocated_bytes": 4516754432,
                                                               "reserved_bytes": 4573888512,
                                                               "total_bytes": 15828320256}}


def fake_e3l_child(body, settings):
    import numpy as np
    import pandas as pd

    from st3 import exp040 as plan
    from st3.competition_ridge import Head
    from st3.exp036_io import write

    folder = Path(body["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    print(f"[dry-run child] mode {body['mode']} on CUDA_VISIBLE_DEVICES={visible}", flush=True)
    calls = Path(settings["calls"])  # one file per child: concurrent appends to one file can be lost on Windows
    calls.mkdir(parents=True, exist_ok=True)
    (calls / f"{os.getpid()}_{time.time_ns()}.json").write_text(json.dumps(
        {"mode": body["mode"], "visible_devices": visible, "fold": body["identity"].get("fold"),
         "pid": os.getpid()}), encoding="utf-8")
    if visible is None or "," in visible:
        raise RuntimeError("E3L child must see exactly one GPU")
    fields = dict(np.load(body["head"], allow_pickle=False))
    head = Head(float(fields["intercept"]), fields["language_intercepts"], fields["shared"], fields["deviations"],
                tuple(fields["languages"].tolist()))
    pairs = pd.read_csv(body["pairs"])
    gpu = {"name": "Tesla T4", "visible_devices": visible, "uuid": GPUS[int(visible)][1], "pci_bus_id": None,
           "total_memory": 15828320256}
    if body["mode"] == "step0":
        with np.load(settings["e3"], allow_pickle=False) as saved:
            e3 = pd.DataFrame(saved["values"], index=saved["paintings"].tolist())
        x = e3.loc[sorted(body["held"])]
        keys = pairs[pairs.painting.isin(set(body["held"]))][["painting", "language"]].sort_values(
            ["painting", "language"], ignore_index=True)
        x.to_csv(folder / "step0_embeddings.csv", float_format="%.9g")
        keys.assign(p_positive=plan.ridge_probabilities(head, x, keys)).to_csv(
            folder / "step0_probabilities.csv", index=False, float_format="%.12g")
        receipt = {"paintings": len(x), "paintings_per_second": 2.4, "lora_right_zero": True, "placement": ["cuda:0"],
                   "load_seconds": 26.9, "gpu": gpu, "loader_missing_keys": [], "ignored_missing_keys": [],
                   "dry_run": True}
        cache = body.get("vision_cache") or {}
        if cache.get("check"):
            passes = {n: {"paintings_per_second": r, "max_abs_probability_difference": 0.,
                          "max_abs_embedding_difference": 0., "bitwise": True} for n, r in (("fill", 2.47), ("hit", 3.61))}
            receipt["vision_cache"] = {"passes": passes, "max_abs_probability_difference": 0.,
                                       "tolerance": cache["tolerance"], "passed": True,
                                       "cache": {"entries": len(x), "bytes_per_entry": 3845627.,
                                                 "max_entry_bytes": 4198872, "max_bytes": cache["max_bytes"]}}
        write(folder / "step0.json", receipt)
        return
    if body["mode"] == "smoke":
        steps = body["smoke_steps"]
        write(folder / "smoke.json", RECORDED_SMOKE | {
            "mode": "SMOKE_ONLY", "gpu": gpu, "optimizer_steps": steps, "paintings_per_step": 16,
            "train_paintings_per_second": 16 / RECORDED_SMOKE["warm_seconds_per_optimizer_step"],
            "inner_paintings": len(body["inner"]), "inner_pairs_scored": int(pairs.painting.isin(set(body["inner"])).sum()),
            "devices": {"inputs": ["cuda:0"], "hidden": "cuda:0", "output": "cuda:0", "parameters": ["cuda:0"]},
            "losses": [0.48] * steps, "finite_losses": True, "grad_norms": [0.5] * steps,
            "eval_forward_bitwise_repeatable": True,
            "vision_cache": {"entries": 0, "bytes": 0} if (body.get("vision_cache") or {}).get("enabled") else None,
            "two_pass_training": {"steps": 2 if body.get("determinism", True) else 0, "max_loss_difference": 0.,
                                  "max_weight_difference": 0., "bitwise": bool(body.get("determinism", True))},
            "dry_run": True})
        return
    raise RuntimeError(f"The entrypoint dry run stops before training; unexpected child mode {body['mode']}")


# EXP-041: each child reports the interpreter it was routed to, through the environment marker.

def fake_exp041_child(command, body, settings):
    import platform

    arm, visible = body["arm"], os.environ.get("CUDA_VISIBLE_DEVICES")
    environment = os.environ.get("EXP041_DRY_RUN_ENVIRONMENT")
    print(f"[dry-run child] {command} {arm} in {environment} on CUDA_VISIBLE_DEVICES={visible}", flush=True)
    calls = Path(settings["calls"])
    calls.mkdir(parents=True, exist_ok=True)
    (calls / f"{os.getpid()}_{time.time_ns()}.json").write_text(json.dumps(
        {"command": command, "arm": arm, "environment": environment, "visible_devices": visible,
         "offline": os.environ.get("HF_HUB_OFFLINE"), "pid": os.getpid()}), encoding="utf-8")
    if command == "probe":
        pins = settings["environments"][environment]["packages"]
        return {"python": platform.python_version(), "executable": sys.executable,
                "packages": {name: pins.get(name) for name in body["packages"]}}
    if command == "audit":
        return json.loads((Path(settings["keys"]) / f"{arm}_class_keys.json").read_text(encoding="utf-8"))
    if command != "bench":
        raise RuntimeError(f"The entrypoint dry run stops before extraction; unexpected command {command}")
    devices = [d for d in (visible or "").split(",") if d]
    if len(devices) != body["gpus"]:
        raise RuntimeError(f"{arm} expected {body['gpus']} visible GPU(s), got {visible!r}")
    memory = {str(i): {"allocated_bytes": 4_500_000_000, "reserved_bytes": 4_600_000_000,
                       "total_bytes": 15_828_320_256} for i in range(len(devices))}
    last = f"cuda:{len(devices) - 1}"
    return {"arm": arm, "items": len(body["items"]), "first_pass_seconds": 16., "second_pass_seconds": 16.,
            "items_per_second": 2., "bitwise_deterministic": True, "max_abs_difference": 0.,
            "deterministic_within_1e-3": True, "width": body["spec"]["width"], "load_seconds": 60.,
            "devices": {"inputs": ["cuda:0"], "hidden": [last], "output": [last]}, "peak_memory": memory,
            "gpu": ["Tesla T4"] * len(devices), "gpus": body["gpus"], "dry_run": True}


# EXP-043's GPU child body: fake outputs in the real child's layout, built with the real fold and leakage code.

EXP043_RATES = {"CSCVA": 6.0, "C6": 2.11, "C6_8B": 1.1}  # paintings/s; fakes (C6 from the EXP-037 measured rate)


def _fake_fold_frame(gold, fold, component, seed):
    """Held-out probabilities for one fold: shrunken observed rates plus seeded noise (a fake, never scored)."""
    from st3 import exp043 as plan
    from st3.data import KEYS

    keys = gold.loc[gold.fold.eq(fold), [*KEYS, "k", "n"]].sort_values(KEYS, ignore_index=True)
    import numpy as np

    rng = np.random.default_rng([int(fold), int(seed or 0), len(component)])
    noise = rng.normal(scale=.08, size=len(keys))
    p = (.6 * keys.k / keys.n + .2 + noise).clip(.01, .99).round(6)
    train = gold.loc[gold.fold.ne(fold), [*KEYS, "k", "n"]].sort_values(KEYS, ignore_index=True)
    leakage = plan.assert_fold_clean(fold, gold, train, train, train.painting.unique(), train.painting.unique())
    return keys[KEYS].assign(p_positive=p.to_numpy()), leakage, train


def fake_exp043_child(command, body, settings):
    """Recorded-shape fake for ``scripts/exp043_child.py``: fold jobs write heldout.csv/train.json exactly where the
    real child writes them, after the real fold split and leakage assertion; smokes return measured-shape rates."""
    import numpy as np
    import pandas as pd

    from st3.exp036_io import write

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    calls = Path(settings["calls"])
    calls.mkdir(parents=True, exist_ok=True)
    (calls / f"{os.getpid()}_{time.time_ns()}.json").write_text(json.dumps(
        {"command": command, "fold": body.get("fold"), "seed": body.get("seed"), "visible_devices": visible,
         "offline": os.environ.get("HF_HUB_OFFLINE"), "pid": os.getpid()}), encoding="utf-8")
    failure = (settings.get("fail") or {}).get(command)
    if failure:
        raise RuntimeError(failure)
    rates = EXP043_RATES | (settings.get("rates") or {})
    gold = pd.read_csv(body["gold"], dtype={"painting": str, "language": str})
    if command == "captions":
        folder = Path(body["folder"])
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "raw.npz", total=np.zeros((1, 2), np.float32), counts=np.ones(1),
                 painting=np.asarray(["x"]), language=np.asarray(["x"]))
        receipt = {"reproduction": {"bitwise": True, "mask_equal": True, "max_abs_difference": 0., "min_cosine": 1.,
                                    "target_pairs": 1, "sealed_target_pairs": 1}, "dry_run": True}
        write(folder / "captions.json", receipt)
        return receipt
    if command in ("cscva_fold", "c6_fold"):
        component = "CSCVA" if command == "cscva_fold" else "C6"
        frame, leakage, train = _fake_fold_frame(gold, int(body["fold"]), component, body.get("seed"))
        quality = (settings.get("quality") or {}).get(component)
        if quality is not None:  # Tests: a deliberately implausible component.
            frame = frame.assign(p_positive=np.full(len(frame), quality))
        folder = Path(body["folder"])
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_csv(folder / "heldout.csv", index=False, lineterminator="\n", float_format="%.6f")
        receipt = {"component": component, "fold": int(body["fold"]), "seed": body.get("seed"),
                   "training_paintings": int(train.painting.nunique()), "held_out_pairs": len(frame),
                   "leakage": leakage, "dry_run": True}
        write(folder / "train.json", receipt)
        return receipt
    fold = int(body["fold"])
    paintings = int(gold.loc[gold.fold.ne(fold), "painting"].nunique())
    label = {"smoke_cscva": "CSCVA", "smoke_c6": "C6", "probe_c6_8b": "C6_8B"}[command]
    if label == "C6_8B" and settings.get("fits_8b") is False:
        return {"component": label, "fold": fold, "fits_one_gpu": False, "microbatch": None,
                "failure": "CUDA OOM while loading (fake)", "dry_run": True}
    passes = int(body.get("passes", 2))
    width = 8
    return {"component": label, "fold": fold, "steps": int(body["steps"]), "microbatch": 4,
            "effective_paintings": width, "seconds_per_step": width / rates[label],
            "paintings_per_second": rates[label], "training_paintings": paintings, "fits_one_gpu": True,
            "max_loss_difference": 0. if passes == 2 else None, "max_weight_difference": 0. if passes == 2 else None,
            "bitwise": True if passes == 2 else None, "passes": passes, "finite": True,
            "peak_allocated_bytes": 4_200_000_000, "peak_reserved_bytes": 4_600_000_000,
            "total_memory_bytes": 15_828_320_256, "dry_run": True}

# EXP-044's GPU child body (C6-8B): fake outputs in the real child's layout, real fold split and leakage code.

EXP044_RATES = {"C6_8B": 1.27, "inference_images_per_second": 1.1}  # fakes (about 0.6x the EXP-037 4B rate)


def fake_exp044_child(command, body, settings):
    """Recorded-shape fake for ``scripts/exp044_child.py``. Fold jobs write heldout.csv/train.json after the real
    fold split and leakage assertion; the full job writes Development predictions for the request's Development keys
    and a sealed fake bundle; smokes return measured-shape rates."""
    import numpy as np
    import pandas as pd

    from st3 import exp044 as plan
    from st3.data import KEYS
    from st3.exp036_io import sha, write

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    calls = Path(settings["calls"])
    calls.mkdir(parents=True, exist_ok=True)
    (calls / f"{os.getpid()}_{time.time_ns()}.json").write_text(json.dumps(
        {"command": command, "fold": body.get("fold"), "visible_devices": visible,
         "offline": os.environ.get("HF_HUB_OFFLINE"), "pid": os.getpid()}), encoding="utf-8")
    failure = (settings.get("fail") or {}).get(command)
    if failure:
        raise RuntimeError(failure)
    rates = EXP044_RATES | (settings.get("rates") or {})
    gold = pd.read_csv(body["gold"], dtype={"painting": str, "language": str})
    folder = Path(body["folder"])
    if command == "c6_8b_fold":
        frame, leakage, train = _fake_fold_frame(gold, int(body["fold"]), "C6_8B", None)
        quality = settings.get("quality")
        if quality is not None:  # Tests: a deliberately implausible C6-8B.
            frame = frame.assign(p_positive=np.full(len(frame), quality))
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_csv(folder / "heldout.csv", index=False, lineterminator="\n", float_format="%.6f")
        receipt = {"component": "C6_8B", "fold": int(body["fold"]), "training_paintings": int(train.painting.nunique()),
                   "held_out_pairs": len(frame), "leakage": leakage, "dry_run": True}
        write(folder / "train.json", receipt)
        return receipt
    if command == "c6_8b_full":
        dev = pd.read_csv(body["development"], dtype={"painting": str, "language": str})[KEYS]
        train = gold[[*KEYS]].drop_duplicates()
        leakage = plan.assert_full_clean(train, dev, train, train.painting.unique())
        rng = np.random.default_rng(4400 + len(dev))
        frame = dev.sort_values(KEYS, ignore_index=True).assign(
            p_positive=rng.uniform(.2, .8, len(dev)).round(6))
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_csv(folder / "heldout.csv", index=False, lineterminator="\n", float_format="%.6f")
        bundle = folder / "bundle"
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / "inference.pt").write_bytes(b"fake checkpoint")
        write(bundle / "bundle.json", {"stage": "C", "epoch": 6, "dry_run": True})
        write(bundle / "seal.json", {"identity": {"job": plan.FULL_JOB}, "files": {
            n: sha(bundle / n) for n in ("bundle.json", "inference.pt")}})
        receipt = {"component": plan.FULL_JOB, "fold": 0, "training_paintings": int(train.painting.nunique()),
                   "held_out_pairs": len(frame), "development_pairs": len(frame), "leakage": leakage | {"fold": 0},
                   "load_seconds": 300.0, "prediction_seconds": len(frame) / 3.0, "dry_run": True}
        write(folder / "train.json", receipt)
        return receipt
    fold = int(body["fold"])
    paintings = int(gold.loc[gold.fold.ne(fold), "painting"].nunique())
    if settings.get("fits_8b") is False:
        return {"component": "C6_8B", "fold": fold, "fits_one_gpu": False, "microbatch": None,
                "failure": "CUDA OOM while loading (fake)", "dry_run": True}
    passes = int(body.get("passes", 2)) if command == "smoke_c6_8b" else 1
    result = {"component": "C6_8B", "fold": fold, "steps": int(body["steps"]), "microbatch": 4,
              "effective_paintings": 8, "seconds_per_step": 8 / rates["C6_8B"],
              "paintings_per_second": rates["C6_8B"], "training_paintings": paintings, "fits_one_gpu": True,
              "load_seconds": 240.0, "finite": True, "passes": passes,
              "peak_allocated_bytes": 6_730_000_000, "peak_reserved_bytes": 8_620_000_000,
              "total_memory_bytes": 15_828_320_256, "dry_run": True}
    if passes == 2:
        result |= {"max_loss_difference": 0., "max_weight_difference": 0., "bitwise": True}
    images = int(body.get("inference_images") or 0)
    if command == "smoke_c6_8b" and images:
        result["inference"] = {"images": images, "pairs": images * 10,
                               "seconds": images / rates["inference_images_per_second"],
                               "images_per_second": rates["inference_images_per_second"], "microbatch": 1}
    return result



def child_settings():
    value = os.environ.get(CHILD_ENV)
    return json.loads(value) if value else None


__all__ = ["DryRunStop", "audited_keys", "process_boundary", "fake_e3l_child", "fake_exp043_child", "fake_exp044_child", "child_settings", "pinned_packages", "nvidia_smi"]
