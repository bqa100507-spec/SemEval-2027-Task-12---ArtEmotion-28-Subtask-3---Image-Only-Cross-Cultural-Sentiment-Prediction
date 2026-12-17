"""EXP-044 GPU bodies: C6 on Qwen3-VL-8B-Instruct. Each runs in a child process that sees exactly one GPU.

The training code is the EXP-043 fold trainer (``st3.exp043_gpu``), which calls the pinned EXP-036/037 code
unchanged. The only change is the backbone: every setup loads the pinned 8B snapshot with the 8B shape keys
(decoder width and depth), which are derived from the snapshot's own config.json and must equal the config. Nothing
else in the recipe changes; no epoch is selected on any data.

Commands:
- ``c6_8b_fold``: one P2 fold (the EXP-043 ``train_c6_fold``), held-out predictions;
- ``c6_8b_full``: all official training pairs with the sealed TRAIN-only caption targets, exactly like the deployed
  C6-4B; predicts Development and keeps the checkpoint in the EXP-037 bundle layout (``run_exp037.py infer``);
- ``smoke_c6_8b``: ``steps`` real stage-C steps on fold 1 twice from one state, then an inference timing;
- ``benchmark_c6_8b``: the same steps once (the full run's rate measurement).
"""

import contextlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import exp043_gpu as g43
from . import exp044 as plan
from .data import KEYS
from .exp036_io import read, sha, write


def derived_shape(snapshot):
    """Decoder width and depth of the downloaded snapshot (its config.json)."""
    text = json.loads((Path(snapshot) / "config.json").read_text(encoding="utf-8"))["text_config"]
    return {"qwen_width": int(text["hidden_size"]), "qwen_layers": int(text["num_hidden_layers"])}


def backbone(body):
    """The pinned 8B snapshot config (for ``pinned_model``) and the shape override, checked against the snapshot."""
    shape = {"qwen_width": int(body["qwen_width"]), "qwen_layers": int(body["qwen_layers"])}
    found = derived_shape(body["qwen"])
    if found != shape:
        raise ValueError(f"The 8B snapshot's shape {found} differs from the config {shape}")
    return read(Path(body["qwen_8b_config"])), shape


@contextlib.contextmanager
def setup_with(replacement):
    """Every ``g43.c6_setup`` call inside goes to ``replacement`` (the EXP-043 trainers look it up at call time)."""
    original = g43.c6_setup
    g43.c6_setup = replacement
    try:
        yield
    finally:
        g43.c6_setup = original


def eight_b(body, captured):
    """``c6_setup`` with the 8B backbone; the setup dict is kept in ``captured`` (the trained model lives there)."""
    qwen_cfg, shape = backbone(body)
    original = g43.c6_setup

    def setup(b, device, qwen=None, config_override=None):
        s = original(b, device, qwen=qwen_cfg, config_override=shape | (config_override or {}))
        captured.update(s)
        return s

    return setup


def fold(body):
    """One C6-8B fold: the EXP-043 fold trainer with the 8B backbone."""
    captured = {}
    setup = eight_b(body, captured)
    with setup_with(setup):
        g43.train_c6_fold(body)
    folder = Path(body["folder"])
    train = read(folder / "train.json") | {"component": plan.NEW, "backbone": backbone_receipt(body)}
    write(folder / "train.json", train)
    return train


def backbone_receipt(body):
    return {"qwen_8b_config": read(Path(body["qwen_8b_config"]))["model"],
            "revision": read(Path(body["qwen_8b_config"]))["revision"], **derived_shape(body["qwen"])}


def full_setup(body, device, qwen, shape):
    """``g43.c6_setup`` for the full-data job: every official training pair, the sealed TRAIN-only EXP-036 caption
    targets (as ``run_exp037.run``), Development as the predicted panel."""
    import torch

    g43.scripts_path()
    import run_exp037
    from .exp036_train import Paintings, panels
    from .exp037 import counts_for
    from .exp037_runtime import TrainingPaintings, pinned_model

    config, visual, _ = run_exp037.load_configs()
    config = config | shape
    base = Path(body["base"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    pairs, dev, _ = panels(base, visual)
    annotations = pd.read_csv(base / "training/annotations.csv", dtype=str, keep_default_na=False)
    emotions = counts_for(annotations, pairs)
    del annotations
    with np.load(base / "training/targets.npz", allow_pickle=False) as arrays:
        values, mask = arrays["values"], arrays["mask"]
    if values.shape != (len(pairs), visual["hidden_size"]) or mask.shape != (len(pairs),) or not np.isfinite(values).all():
        raise ValueError("The sealed TRAIN-only EXP-036 caption targets differ")
    languages = {lang: i for i, lang in enumerate(sorted(pairs.language.unique()))}
    train = TrainingPaintings(pairs, languages, emotions, values, mask)
    development = Paintings(dev, languages)
    leakage = plan.assert_full_clean(pairs, dev, pairs[KEYS], g43.members_paintings(train))
    tick = time.time()
    model, processor, hardware = pinned_model(visual, qwen, config, Path(body["siglip"]), Path(body["qwen"]),
                                              languages, auxiliary=True, root=base, images=read(Path(body["images"])))
    return {"config": config, "train": train, "heldout": development, "model": model, "processor": processor,
            "hardware": hardware, "leakage": leakage | {"fold": 0},
            "targets": {"source": "training/targets.npz (sealed TRAIN-only EXP-036 targets)",
                        "sha256": sha(base / "training/targets.npz"), "target_pairs": int(mask.sum())},
            "run_exp037": run_exp037, "load_seconds": time.time() - tick, "languages": languages, "visual": visual,
            "qwen": qwen}


def full(body):
    """C6-8B on all training paintings: A4 -> B6 -> C6 (the fold trainer's loop), Development predictions and the
    EXP-037-layout inference bundle."""
    import torch

    qwen_cfg, shape = backbone(body)
    captured = {}

    def setup(b, device, qwen=None, config_override=None):
        s = full_setup(b, device, qwen_cfg, shape)
        captured.update(s)
        return s

    with setup_with(setup):
        result = g43.train_c6_fold(body | {"fold": 0})
    folder = Path(body["folder"])
    prediction = pd.read_csv(folder / "heldout.csv", dtype={"painting": str, "language": str})
    if len(prediction) != len(captured["heldout"].pairs):
        raise ValueError("The full job did not predict every Development pair")
    bundle = folder / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    torch.save(captured["model"].snapshot(inference=True), bundle / "inference.pt")
    run37 = captured["run_exp037"]
    write(bundle / "bundle.json", {"stage": "C", "epoch": 6, "languages": captured["languages"], "microbatch": 1,
                                   "model": captured["config"], "visual": captured["visual"], "qwen": qwen_cfg,
                                   "blend_alpha": None, "parent": "EXP-044 C6_8B_full (fixed stops A4/B6/C6)",
                                   "runtime": result.get("runtime"), "identity": {"job": plan.FULL_JOB}})
    run37.seal(bundle, {"job": plan.FULL_JOB})
    train = read(folder / "train.json") | {"component": plan.FULL_JOB, "backbone": backbone_receipt(body),
                                           "development_pairs": len(prediction),
                                           "bundle_files": read(bundle / "seal.json")["files"]}
    write(folder / "train.json", train)
    return train


def inference_timing(s, images, deadline):
    """Seconds to predict ``images`` held-out paintings (all their pairs) with the EXP-037 predictor, microbatch 1."""
    import torch

    from .exp036_train import Paintings

    held = s["heldout"].pairs
    chosen = sorted(held.painting.unique())[:images]
    subset = Paintings(held.loc[held.painting.isin(chosen)].reset_index(drop=True), s["languages"])
    torch.cuda.synchronize()
    tick = time.monotonic()
    s["run_exp037"].predict(s["model"], subset, s["processor"], 1, deadline)
    torch.cuda.synchronize()
    seconds = time.monotonic() - tick
    return {"images": len(chosen), "pairs": len(subset.pairs), "seconds": seconds,
            "images_per_second": len(chosen) / seconds, "microbatch": 1}


def smoke(body):
    """``steps`` real stage-C steps twice from one state (determinism), then a 32-image inference timing."""
    captured = {}
    setup = eight_b(body, captured)
    with setup_with(setup):
        result = g43.smoke_c6(body, label=plan.NEW)
    out = result | {"backbone": backbone_receipt(body)}
    if result.get("fits_one_gpu") and body.get("inference_images"):
        captured["languages"] = {k: i for i, k in enumerate(sorted(captured["train"].pairs.language.unique()))}
        # The model holds 16 smoke steps; the timing measures throughput, not quality.
        out["inference"] = inference_timing(captured, int(body["inference_images"]), body["deadline"])
    return out


def benchmark(body):
    return smoke(body | {"passes": 1, "inference_images": 0})


COMMANDS = {"c6_8b_fold": fold, "c6_8b_full": full, "smoke_c6_8b": smoke, "benchmark_c6_8b": benchmark}


def run(command, body):
    result = COMMANDS[command](body)
    return json.loads(json.dumps(result, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
