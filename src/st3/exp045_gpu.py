"""EXP-045 GPU bodies. Each runs in a child process that sees exactly one GPU.

The training code is the EXP-043 trainer (``st3.exp043_gpu.train_c6_fold``: the EXP-037 stages with their fixed stops
A4 -> B6 -> C6), which calls the pinned EXP-036/037 code unchanged, on Qwen3-VL-4B-Instruct. Only the population
differs between the two fits:
- ``c6_replay``: the 1,571 official training paintings and the sealed TRAIN-only caption targets (the deployed C6-4B
  recipe, replayed to prove this code path);
- ``c6_trainval``: those plus the 85 official validation paintings, with the caption targets that ``captions``
  recomputed on that population through the unchanged EXP-036 builder.
Other commands: ``smoke`` (real stage-C steps on the train+val population twice from one state, and an inference
timing) and ``c6_infer`` (``run_exp037.py infer`` on one saved bundle, as in January).
"""

import json
import random
import shutil
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import exp043_gpu as g43
from . import exp044_gpu as g44
from . import exp045 as plan
from .data import KEYS
from .exp036_io import read, sha, write


def trainval_population(body):
    """The train+val population from the base training annotations and the overlay's official val rows."""
    base = Path(body["base"])
    train = pd.read_csv(base / "training/annotations.csv", dtype=str, keep_default_na=False)
    val = pd.read_csv(body["val_annotations"], dtype=str, keep_default_na=False)
    images = read(Path(body["images"]))
    return plan.population(train, data.read_dev_input(base), val, pd.read_csv(base / "scoring/dev_gold.csv"),
                           {name: Path(path).stem for name, path in images.items()}, body["expected"])


def captions(body):
    """EXP-036's ``text_targets``, unchanged, on the train+val population.

    The raw per-pair sums of the training rows are compared with the sealed EXP-043 sums (the same captions through
    the same teacher); they must agree to the configured cosine.
    """
    import torch

    from . import exp036_train

    device = g43.one_gpu()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = Path(body["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    cfg = read(g43.ROOT / "configs/exp036.json")
    pop = trainval_population(body)
    rows = plan.caption_rows(pop.annotations, pop.pairs)
    directory = exp036_train.model_assets(cfg, body["siglip"], text_assets=True)
    captured = {}
    real = exp036_train.centered_targets

    def capture(vectors, counts, groups, languages, epsilon):
        captured.update(total=np.array(vectors, dtype=np.float32), counts=np.array(counts))
        return real(vectors, counts, groups, languages, epsilon)

    exp036_train.centered_targets = capture
    (folder / "teacher").mkdir(exist_ok=True)
    tick = time.time()
    try:
        values, mask = exp036_train.text_targets(folder / "teacher", directory, pop.pairs, rows, cfg, device,
                                                 body["deadline"])
    finally:
        exp036_train.centered_targets = real
    receipt = caption_receipt(pop, captured, values, mask, body["raw"], body["minimum_cosine"])
    np.savez(folder / "targets.npz", values=values, mask=mask, painting=pop.pairs.painting.to_numpy(dtype=str),
             language=pop.pairs.language.to_numpy(dtype=str))
    shutil.rmtree(folder / "teacher", ignore_errors=True)
    receipt |= {"seconds": time.time() - tick, "targets_sha256": sha(folder / "targets.npz"),
                "gpu": g43.gpu_receipt(torch, device)}
    write(folder / "captions.json", receipt)
    return receipt


def caption_receipt(pop, captured, values, mask, sealed, minimum):
    train = pop.pairs.origin.eq("train").to_numpy()
    old, counts = g43.load_raw(sealed, pop.pairs.loc[train, KEYS].reset_index(drop=True))
    new = captured["total"][train]
    if not np.array_equal(captured["counts"][train], counts):
        raise ValueError("The training rows' caption counts differ from the sealed EXP-043 counts")
    norms = np.linalg.norm(new, axis=1) * np.linalg.norm(old, axis=1)
    keep = norms > 0
    cosine = float(((new * old).sum(1)[keep] / norms[keep]).min())
    if cosine < minimum:
        raise ValueError(f"The training rows' caption sums differ from the sealed ones: minimum cosine {cosine}")
    if values.shape != (len(pop.pairs), old.shape[1]) or not np.isfinite(values).all():
        raise ValueError("The EXP-036 target builder returned invalid targets")
    val = ~train
    return {"builder": "st3.exp036_train.text_targets, unchanged", "pairs": len(pop.pairs),
            "target_pairs": int(mask.sum()), "val_pairs": int(val.sum()),
            "val_target_pairs": int(mask[val].sum()), "val_pairs_masked": int((~mask[val]).sum()),
            "training_rows_vs_sealed": {"bitwise": bool(np.array_equal(new, old)), "minimum_cosine": cosine,
                                        "max_abs_difference": float(np.abs(new - old).max())},
            "population": pop.summary}


def load_targets(path, pairs):
    with np.load(path, allow_pickle=False) as saved:
        keys = list(zip(saved["painting"].tolist(), saved["language"].tolist()))
        values, mask = saved["values"], saved["mask"]
    if keys != list(zip(pairs.painting, pairs.language)) or values.shape[0] != len(pairs) or mask.shape != (len(pairs),):
        raise ValueError("The train+val caption targets are not aligned with the training population")
    return values, mask


def trainval_setup(body, device, qwen=None, config_override=None):
    """``exp044_gpu.full_setup`` on the train+val population (same seeds, same order of random draws)."""
    import torch

    g43.scripts_path()
    import run_exp037
    from .exp036_train import Paintings
    from .exp037 import counts_for
    from .exp037_runtime import TrainingPaintings, pinned_model

    config, visual, qwen_default = run_exp037.load_configs()
    base = Path(body["base"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    pop = trainval_population(body)
    emotions = counts_for(pop.annotations, pop.pairs)
    values, mask = load_targets(body["targets"], pop.pairs)
    if values.shape[1] != visual["hidden_size"]:
        raise ValueError("The train+val caption targets have the wrong width")
    languages = {lang: i for i, lang in enumerate(sorted(pop.pairs.language.unique()))}
    train = TrainingPaintings(pop.pairs.drop(columns="origin"), languages, emotions, values, mask)
    development = Paintings(data.read_dev_input(base), languages)
    leakage = plan.population_leakage(pop, g43.members_paintings(train), len(values))
    tick = time.time()
    model, processor, hardware = pinned_model(visual, qwen_default, config, Path(body["siglip"]), Path(body["qwen"]),
                                              languages, auxiliary=True, root=base, images=read(Path(body["images"])))
    return {"config": config, "train": train, "heldout": development, "model": model, "processor": processor,
            "hardware": hardware, "leakage": leakage,
            "targets": {"source": "captions job (EXP-036 builder on the train+val population)",
                        "sha256": sha(Path(body["targets"])), "target_pairs": int(mask.sum())},
            "run_exp037": run_exp037, "load_seconds": time.time() - tick, "languages": languages, "visual": visual,
            "qwen": qwen_default}


def replay_setup(body, device, qwen=None, config_override=None):
    """The EXP-044 full-data setup with the original 4B backbone: the deployed C6-4B recipe."""
    g43.scripts_path()
    import run_exp037

    return g44.full_setup(body, device, run_exp037.load_configs()[2], {})


SETUPS = {plan.REPLAY: replay_setup, plan.TRAINVAL: trainval_setup}


def capturing(setup, captured):
    def run(body, device, qwen=None, config_override=None):
        s = setup(body, device)
        captured.update(s)
        return s

    return run


def full(body):
    """A4 -> B6 -> C6 on one population; Development predictions and the EXP-037-layout inference bundle."""
    import torch

    name, captured = body["job"], {}
    with g44.setup_with(capturing(SETUPS[name], captured)):
        result = g43.train_c6_fold(body | {"fold": 0})
    folder = Path(body["folder"])
    prediction = pd.read_csv(folder / "heldout.csv", dtype={"painting": str, "language": str})
    if len(prediction) != len(captured["heldout"].pairs):
        raise ValueError(f"{name} did not predict every Development pair")
    bundle = folder / "bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    torch.save(captured["model"].snapshot(inference=True), bundle / "inference.pt")
    write(bundle / "bundle.json", {"stage": "C", "epoch": 6, "languages": captured["languages"], "microbatch": 1,
                                   "model": captured["config"], "visual": captured["visual"],
                                   "qwen": captured["qwen"], "blend_alpha": None,
                                   "parent": f"EXP-045 {name} (fixed stops A4/B6/C6)",
                                   "runtime": result.get("runtime"), "identity": {"job": name}})
    captured["run_exp037"].seal(bundle, {"job": name})
    train = read(folder / "train.json") | {"component": name, "development_pairs": len(prediction),
                                           "bundle_files": read(bundle / "seal.json")["files"]}
    write(folder / "train.json", train)
    return train


def smoke(body):
    """``steps`` real stage-C steps on the train+val population, twice from one state, then an inference timing."""
    captured = {}
    with g44.setup_with(capturing(trainval_setup, captured)):
        result = g43.smoke_c6(body | {"fold": 0}, label=plan.TRAINVAL)
    if result.get("fits_one_gpu") and body.get("inference_images"):
        result["inference"] = g44.inference_timing(captured, int(body["inference_images"]), body["deadline"])
    return result


def infer(body):
    """``run_exp037.py infer`` on one sealed bundle; the model load is timed apart from the predictions."""
    import torch

    g43.one_gpu()
    g43.scripts_path()
    import run_exp037

    real, seconds = run_exp037.pinned_model, {}

    def timed(*args, **kwargs):
        tick = time.time()
        out = real(*args, **kwargs)
        seconds["load"] = time.time() - tick
        return out

    run_exp037.pinned_model = timed
    tick = time.time()
    try:
        run_exp037.infer(Namespace(bundle=Path(body["bundle"]), input=Path(body["input"]), images=Path(body["images"]),
                                   output=Path(body["folder"]), incumbent=None, siglip=Path(body["siglip"]),
                                   qwen=Path(body["qwen"])))
    finally:
        run_exp037.pinned_model = real
    return {"seconds": time.time() - tick, "load_seconds": seconds["load"],
            "bundle_seal_sha256": sha(Path(body["bundle"]) / "seal.json"),
            "gpu": g43.gpu_receipt(torch, torch.device("cuda:0"))}


COMMANDS = {"captions": captions, "c6_full": full, "smoke": smoke, "c6_infer": infer}


def run(command, body):
    result = COMMANDS[command](body)
    return json.loads(json.dumps(result, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
