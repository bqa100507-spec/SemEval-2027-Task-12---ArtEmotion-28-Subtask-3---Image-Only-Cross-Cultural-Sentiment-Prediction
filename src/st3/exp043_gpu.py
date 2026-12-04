"""EXP-043 GPU bodies. Each runs in a child process that sees exactly one GPU.

The training code is the pinned EXP-036 (CS-CVA) and EXP-037 (C6) code, imported unchanged and hash-checked at
Validate against the copies in the EXP-037 base dataset (``runtime/``). These wrappers change only:
- the training painting list: the P2 fold's training paintings (rows of the official training panel);
- the caption targets: EXP-036's centered targets recomputed on those rows only (same code, same raw vectors);
- what is predicted: the fold's held-out P2 pairs instead of Development;
- the output location.
Schedules, learning rates, seeds, losses, microbatches and stopping epochs are the recorded ones; no epoch is
selected on any data.
"""

import importlib.metadata
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import exp043 as plan
from .data import KEYS
from .exp036_io import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ("torch", "torchvision", "transformers", "numpy", "pandas", "safetensors", "Pillow", "bitsandbytes",
           "accelerate")


def scripts_path():
    path = str(ROOT / "scripts")
    if path not in sys.path:
        sys.path.insert(0, path)


def one_gpu():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("An EXP-043 GPU body needs exactly one visible CUDA GPU")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.zeros(1, device=device)  # Initialize the context: memory-stat calls before any allocation are invalid.
    return device


def gpu_receipt(torch, device):
    props = torch.cuda.get_device_properties(device)
    return {"name": torch.cuda.get_device_name(device), "total_memory": props.total_memory,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def peak(torch, device):
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def stage_inputs(base, images, destination):
    """EXP-036's loader layout (``exp038_cscva.stage_inputs``) with ``images/<logical>`` linked."""
    from .exp038_cscva import stage_inputs as staged

    return staged(Path(base), {"images": images}, destination)


def load_raw(path, pairs):
    """Per-pair caption-embedding sums and caption counts, aligned with the official training panel."""
    with np.load(path, allow_pickle=False) as saved:
        keys = list(zip(saved["painting"].tolist(), saved["language"].tolist()))
        total, counts = saved["total"], saved["counts"]
    if keys != list(zip(pairs.painting, pairs.language)) or total.shape[0] != len(pairs) or counts.shape != (len(pairs),):
        raise ValueError("Raw caption vectors are not aligned with the training panel")
    return total, counts


def fold_inputs(pairs, gold, fold, raw_path, epsilon):
    """The fold's training rows, fold-only caption targets, held-out keys and the leakage receipt."""
    index, train_pairs, held_keys = plan.fold_pairs(pairs, gold, fold)
    total, counts = load_raw(raw_path, pairs)
    values, mask, summary = plan.fold_targets(total, counts, pairs, index, epsilon)
    languages = {lang: i for i, lang in enumerate(sorted(pairs.language.unique()))}
    if sorted(train_pairs.language.unique()) != sorted(languages):
        raise ValueError(f"Fold {fold} training rows miss a language; the head layout would change")
    held = held_keys.merge(pairs[[*KEYS, "image", "k", "n"]], on=KEYS, validate="one_to_one")
    return index, train_pairs, held, values, mask, summary, languages


def members_paintings(panel):
    return [panel.pairs.painting.iloc[ix[0]] for ix in panel.members]


# The raw caption vectors (EXP-036's text teacher, unchanged).

def caption_raw(body):
    """Run EXP-036's ``text_targets`` exactly, capturing the raw sums it passes to ``centered_targets``.

    Its own all-training targets are compared with the sealed EXP-036 targets: the arrays must match (bitwise on
    the same platform). The raw sums then give every fold its own centered targets.
    """
    import torch

    from . import exp036_train
    from .exp036_train import model_assets, panels

    device = one_gpu()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = Path(body["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    cfg = read(ROOT / "configs/exp036.json")
    staged = stage_inputs(body["base"], read(Path(body["images"])), folder / "tmp_inputs")
    directory = model_assets(cfg, body["snapshot"], text_assets=True)
    pairs, _, grouped = panels(staged, cfg)
    captured = {}
    real = exp036_train.centered_targets

    def capture(vectors, captions, groups, languages, epsilon):
        captured.update(total=np.array(vectors, dtype=np.float32), counts=np.array(captions))
        return real(vectors, captions, groups, languages, epsilon)

    exp036_train.centered_targets = capture
    (folder / "teacher").mkdir(exist_ok=True)
    tick = time.time()
    try:
        values, mask = exp036_train.text_targets(folder / "teacher", directory, pairs, grouped, cfg, device,
                                                 body["deadline"])
    finally:
        exp036_train.centered_targets = real
    with np.load(Path(body["base"]) / "training/targets.npz", allow_pickle=False) as sealed:
        old_values, old_mask = sealed["values"], sealed["mask"]
    valid = old_mask & mask
    cosine = (values[valid] * old_values[valid]).sum(1) / np.maximum(
        np.linalg.norm(values[valid], axis=1) * np.linalg.norm(old_values[valid], axis=1), 1e-12)
    reproduction = {"bitwise": bool(np.array_equal(values, old_values) and np.array_equal(mask, old_mask)),
                    "mask_equal": bool(np.array_equal(mask, old_mask)),
                    "max_abs_difference": float(np.abs(values.astype(np.float64) - old_values).max()),
                    "min_cosine": float(cosine.min()) if len(cosine) else 1.,
                    "target_pairs": int(mask.sum()), "sealed_target_pairs": int(old_mask.sum())}
    np.savez(folder / "raw.npz", total=captured["total"], counts=captured["counts"],
             painting=pairs.painting.to_numpy(dtype=str), language=pairs.language.to_numpy(dtype=str))
    shutil.rmtree(folder / "tmp_inputs", ignore_errors=True)
    shutil.rmtree(folder / "teacher", ignore_errors=True)
    receipt = {"reproduction": reproduction, "seconds": time.time() - tick, "pairs": len(pairs),
               "raw_sha256": sha(folder / "raw.npz"), "gpu": gpu_receipt(torch, device)}
    write(folder / "captions.json", receipt)
    return receipt


# CS-CVA (EXP-036 recipe; EXP-038 seeds).

def cscva_setup(body, device):
    """Everything ``exp038_cscva.train_seed`` builds before its optimizer, on the fold's training rows."""
    import torch
    from transformers import AutoImageProcessor

    scripts_path()
    import run_exp036
    from .exp036 import Candidate
    from .exp036_train import Paintings, amp, backbone, model_assets, panels

    cfg = read(ROOT / "configs/exp036.json") | {"seed": int(body["seed"])}
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = Path(body["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    staged = stage_inputs(body["base"], read(Path(body["images"])), folder.parent / f"tmp_inputs_{folder.name}")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    directory = model_assets(cfg, body["snapshot"], text_assets=False)
    pairs, _, _ = panels(staged, cfg)
    gold = pd.read_csv(body["gold"], dtype={"painting": str, "language": str})
    fold = int(body["fold"])
    index, train_pairs, held, values, mask, summary, langs = fold_inputs(pairs, gold, fold, body["raw"],
                                                                        cfg["caption_epsilon"])
    train = Paintings(train_pairs, langs, values=values, mask=mask)
    heldout = Paintings(held, langs)
    leakage = plan.assert_fold_clean(fold, gold, train_pairs, train_pairs[KEYS], members_paintings(train),
                                     train_pairs.painting)
    processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True, use_fast=False)
    vision = backbone(directory, cfg, text=False)
    vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pixels = train.pixels([0], staged, processor, device)
    vision.to(device)
    with torch.no_grad(), amp(device):
        reference = torch.nn.functional.normalize(vision.vision_model(pixels).pooler_output.float(), dim=-1)
    model = Candidate(vision.vision_model, len(langs), cfg).to(device)
    model.eval()
    with torch.no_grad(), amp(device):
        frozen = model.features(pixels)
    torch.testing.assert_close(reference, frozen, atol=2e-5, rtol=2e-4)
    del pixels, reference, frozen
    return {"cfg": cfg, "staged": staged, "train": train, "heldout": heldout, "model": model, "processor": processor,
            "leakage": leakage, "targets": summary, "langs": langs, "run_exp036": run_exp036, "folder": folder}


def cscva_optimizer(model, cfg, members):
    import torch

    adapters = [p for n, p in model.named_parameters() if n.startswith("vision.") and p.requires_grad]
    heads = [p for n, p in model.named_parameters() if not n.startswith("vision.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": adapters, "lr": cfg["adapter_lr"]}, {"params": heads, "lr": cfg["head_lr"]}],
                            weight_decay=cfg["weight_decay"], foreach=False)
    steps = math.ceil(members / cfg["batch_paintings"])
    full_steps = steps * cfg["epochs"]
    warmup = max(1, int(full_steps * cfg["warmup_fraction"]))
    # The schedule spans the full six-epoch horizon (exp038_cscva.train_seed), whatever the stopping epoch.
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warmup if i < warmup else
                                                  0.1 + 0.9 * (1 + math.cos(math.pi * (i - warmup) / (full_steps - warmup))) / 2)
    return opt, scheduler, adapters + heads, steps


def cscva_step(s, opt, params, scaler, group, micro, device):
    import torch

    cfg = s["cfg"]
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        losses = s["run_exp036"].optimize(s["model"], s["train"], group, micro, s["staged"], s["processor"], cfg,
                                          device, scaler)
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, cfg["gradient_clip"])
        if torch.isfinite(norm):
            scaler.step(opt)
            scaler.update()
            return losses
        scaler.update(new_scale=scaler.get_scale() / 2)
    raise FloatingPointError("Repeated nonfinite gradient in the same optimizer step")


def train_cscva_fold(body):
    """One CS-CVA seed on one P2 fold: epoch 5 of the six-epoch schedule, then the held-out predictions."""
    import torch

    from .exp036_train import budget

    device = one_gpu()
    s = cscva_setup(body, device)
    cfg, model, train, deadline = s["cfg"], s["model"], s["train"], body["deadline"]
    freeze = int(body["freeze_epoch"])
    if freeze != 5 or cfg["epochs"] != 6:
        raise ValueError("CS-CVA stops at epoch 5 of the six-epoch schedule (no selection)")
    started = time.monotonic()
    micro, trials, throughput = s["run_exp036"].benchmark(model, train, s["processor"], s["staged"], cfg, device,
                                                          deadline)
    preflight = {"microbatch": micro, "attempts": trials, "paintings_per_second": throughput,
                 "benchmark_seconds": time.monotonic() - started}
    opt, scheduler, params, steps = cscva_optimizer(model, cfg, len(train.members))
    scaler = torch.amp.GradScaler("cuda", init_scale=128.)
    window = cfg["batch_paintings"]
    history = []
    for epoch in range(1, freeze + 1):
        model.train()
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(len(train.members))
        sums, began = np.zeros(2), time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        for batch in range(steps):
            budget(deadline)
            sums += cscva_step(s, opt, params, scaler, order[batch * window:(batch + 1) * window], micro, device)
            scheduler.step()
        history.append({"epoch": epoch, "bce": sums[0] / steps, "caption_cosine": sums[1] / steps,
                        "seconds": time.monotonic() - began, **peak(torch, device)})
        print(f"CS-CVA fold {body['fold']} seed {cfg['seed']}: epoch {epoch}/{freeze} in {history[-1]['seconds']:.0f}s",
              flush=True)
    tick = time.monotonic()
    prediction = s["run_exp036"].predictions(model, s["heldout"], s["staged"], s["processor"], micro, device, deadline)
    folder = s["folder"]
    prediction = prediction[[*KEYS, "p_positive"]].sort_values(KEYS, ignore_index=True)
    prediction.to_csv(folder / "heldout.csv", index=False, lineterminator="\n", float_format="%.6f")
    write(folder / "train.json", {"component": "CSCVA", "fold": int(body["fold"]), "seed": cfg["seed"],
                                  "freeze_epoch": freeze, "schedule_epochs": cfg["epochs"], "steps_per_epoch": steps,
                                  "training_paintings": len(train.members), "held_out_pairs": len(prediction),
                                  "history": history, "preflight": preflight, "leakage": s["leakage"],
                                  "fold_targets": s["targets"], "gpu": gpu_receipt(torch, device),
                                  "prediction_seconds": time.monotonic() - tick,
                                  "runtime": {n: importlib.metadata.version(n) for n in RUNTIME[:7]}})
    shutil.rmtree(s["staged"], ignore_errors=True)
    return read(folder / "train.json")


def smoke_cscva(body):
    """``steps`` real optimizer steps on fold 1, twice from the same seed and initial state."""
    import torch

    device = one_gpu()
    s = cscva_setup(body, device)
    cfg, model, train = s["cfg"], s["model"], s["train"]
    run36 = s["run_exp036"]
    micro = int(body.get("microbatch", 4))
    start = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    rng = run36.rng_state(device)
    order = np.random.default_rng(cfg["seed"] + 1).permutation(len(train.members))
    window = cfg["batch_paintings"]
    passes = []
    for _ in range(int(body.get("passes", 2))):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(start[n])
        run36.restore_rng(rng, device)
        opt, scheduler, params, _ = cscva_optimizer(model, cfg, len(train.members))
        scaler = torch.amp.GradScaler("cuda", init_scale=128.)
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        losses, times = [], []
        for step in range(int(body["steps"])):
            torch.cuda.synchronize(device)
            tick = time.monotonic()
            losses.append(cscva_step(s, opt, params, scaler, order[step * window:(step + 1) * window], micro,
                                     device).tolist())
            scheduler.step()
            torch.cuda.synchronize(device)
            times.append(time.monotonic() - tick)
        final = {n: p.detach().float().cpu() for n, p in model.named_parameters() if p.requires_grad}
        passes.append({"losses": losses, "times": times, "final": final, **peak(torch, device)})
    a, b = passes[0], passes[-1]
    weight_difference = max(float((a["final"][n] - b["final"][n]).abs().max()) for n in a["final"])
    warm = a["times"][1:] or a["times"]
    result = {"component": "CSCVA", "fold": int(body["fold"]), "seed": cfg["seed"], "steps": int(body["steps"]),
              "microbatch": micro, "effective_paintings": window, "seconds_per_step": float(np.mean(warm)),
              "paintings_per_second": window / float(np.mean(warm)),
              "losses_first": a["losses"], "losses_second": b["losses"],
              "max_loss_difference": float(np.max(np.abs(np.subtract(a["losses"], b["losses"])))),
              "max_weight_difference": weight_difference,
              "bitwise": (weight_difference == 0 and a["losses"] == b["losses"]) if len(passes) == 2 else None,
              "passes": len(passes),
              "finite": bool(np.isfinite(a["losses"]).all()), "training_paintings": len(train.members),
              "peak_allocated_bytes": max(a["peak_allocated_bytes"], b["peak_allocated_bytes"]),
              "peak_reserved_bytes": max(a["peak_reserved_bytes"], b["peak_reserved_bytes"]),
              "leakage": s["leakage"], "fold_targets": s["targets"], "gpu": gpu_receipt(torch, device)}
    shutil.rmtree(s["staged"], ignore_errors=True)
    return result


# C6 (EXP-037 progressive A -> B -> C on Qwen3-VL-4B).

def c6_setup(body, device, qwen=None, config_override=None):
    """``run_exp037.run`` up to the trained stages, on the fold's training rows (same seeds, same order)."""
    import torch

    scripts_path()
    import run_exp037
    from .exp036_train import Paintings, panels
    from .exp037 import counts_for
    from .exp037_runtime import TrainingPaintings, pinned_model

    config, visual, qwen_default = run_exp037.load_configs()
    config = config | (config_override or {})
    qwen = qwen or qwen_default
    base = Path(body["base"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    pairs, _, _ = panels(base, visual)
    annotations = pd.read_csv(base / "training/annotations.csv", dtype=str, keep_default_na=False)
    emotions = counts_for(annotations, pairs)
    del annotations
    gold = pd.read_csv(body["gold"], dtype={"painting": str, "language": str})
    fold = int(body["fold"])
    index, train_pairs, held, values, mask, summary, languages = fold_inputs(pairs, gold, fold, body["raw"],
                                                                            visual["caption_epsilon"])
    train = TrainingPaintings(train_pairs, languages, emotions[index], values, mask)
    heldout = Paintings(held, languages)
    leakage = plan.assert_fold_clean(fold, gold, train_pairs, train_pairs[KEYS], members_paintings(train),
                                     train_pairs.painting)
    tick = time.time()
    model, processor, hardware = pinned_model(visual, qwen, config, Path(body["siglip"]), Path(body["qwen"]),
                                              languages, auxiliary=True, root=base, images=read(Path(body["images"])))
    return {"config": config, "train": train, "heldout": heldout, "model": model, "processor": processor,
            "hardware": hardware, "leakage": leakage, "targets": summary, "run_exp037": run_exp037,
            "load_seconds": time.time() - tick}


def c6_epoch(s, stage, epoch, opt, schedule, scaler, state, steps, device, deadline):
    """One EXP-037 epoch (``run_exp037.train_stage``'s loop without its Development predictions)."""
    import torch

    from .exp036_train import budget
    from .exp037 import STAGES
    from .exp037_runtime import BatchMemoryError, train_step

    run37, config, model, train = s["run_exp037"], s["config"], s["model"], s["train"]
    order = np.random.default_rng(config["seed"] + 100 * STAGES.index(stage) + epoch).permutation(len(train.members))
    width = config["effective_paintings"]
    model.train()
    sums = None
    for i in range(steps):
        budget(deadline)
        ids = order[i * width:(i + 1) * width]
        random_state = run37.rng_state(device)
        while True:
            micro = state["micro"]
            try:
                terms = train_step(model, train, ids, s["processor"], micro, config, opt, scaler, device)
                break
            except BatchMemoryError:
                remaining = [m for m in config["microbatches"] if m < micro]
                if not remaining:
                    raise
            opt.zero_grad(set_to_none=True)
            scaler = torch.amp.GradScaler("cuda", init_scale=scaler.get_scale())
            run37.restore_rng(random_state, device)
            torch.cuda.empty_cache()
            state["micro"] = remaining[0]
            state["retries"] = state.get("retries", 0) + 1
            print(f"C6 stage {stage}: CUDA OOM; retrying the batch at microbatch {state['micro']}", flush=True)
        schedule.step()
        sums = terms if sums is None else [a + b for a, b in zip(sums, terms, strict=True)]
    return [x / steps for x in sums], scaler


def train_c6_fold(body):
    """One progressive C6 run on one P2 fold: A to 4, B to 6, C to epoch 6 of its 8-epoch schedule."""
    import torch

    from .exp037 import STAGES

    device = one_gpu()
    s = c6_setup(body, device)
    run37, config, model, train = s["run_exp037"], s["config"], s["model"], s["train"]
    stops = {k: int(v) for k, v in body["stops"].items()}
    if stops != {"A": 4, "B": 6, "C": 6} or [config["stages"][k]["epochs"] for k in STAGES] != [4, 6, 8]:
        raise ValueError("C6 stops at A4, B6 and C6 of the EXP-037 schedules (no selection)")
    steps = math.ceil(len(train.members) / config["effective_paintings"])
    history, saved = [], {}
    for stage in STAGES:
        if stage != "A":
            model.restore(saved[STAGES[STAGES.index(stage) - 1]])  # EXP-037 restores A4, then B6
        model.stage(stage)
        torch.manual_seed(config["seed"] + 100 * STAGES.index(stage))
        probe = run37.stage_preflight(model, train, s["processor"], config, stage, steps, body["deadline"])
        if probe["microbatch"] is None:
            raise RuntimeError(f"C6 stage {stage} did not fit microbatch 1")
        opt, schedule = run37.optimizer(model, config, stage, steps)
        scaler = torch.amp.GradScaler("cuda", init_scale=128.)
        state = {"micro": probe["microbatch"]}
        for epoch in range(1, stops[stage] + 1):
            torch.cuda.reset_peak_memory_stats(device)
            tick = time.monotonic()
            terms, scaler = c6_epoch(s, stage, epoch, opt, schedule, scaler, state, steps, device, body["deadline"])
            history.append({"stage": stage, "epoch": epoch, "train": dict(zip(run37.FIELDS, terms)),
                            "seconds": time.monotonic() - tick, "microbatch": state["micro"], **peak(torch, device)})
            print(f"C6 fold {body['fold']} stage {stage} epoch {epoch}/{stops[stage]} in {history[-1]['seconds']:.0f}s",
                  flush=True)
        saved[stage] = model.snapshot()
        history.append({"stage": stage, "preflight": probe, "oom_retries": state.get("retries", 0)})
        del opt, schedule, scaler
    tick = time.monotonic()
    prediction = run37.predict(model, s["heldout"], s["processor"], 1, body["deadline"])
    folder = Path(body["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    prediction = prediction[[*KEYS, "p_positive"]].sort_values(KEYS, ignore_index=True)
    prediction.to_csv(folder / "heldout.csv", index=False, lineterminator="\n", float_format="%.6f")
    write(folder / "train.json", {"component": "C6", "fold": int(body["fold"]), "stops": stops,
                                  "schedule_epochs": {k: config["stages"][k]["epochs"] for k in STAGES},
                                  "steps_per_epoch": steps, "training_paintings": len(train.members),
                                  "held_out_pairs": len(prediction), "history": history, "leakage": s["leakage"],
                                  "fold_targets": s["targets"], "hardware": s["hardware"],
                                  "load_seconds": s["load_seconds"], "gpu": gpu_receipt(torch, device),
                                  "prediction_seconds": time.monotonic() - tick, "prediction_microbatch": 1,
                                  "runtime": {n: importlib.metadata.version(n) for n in RUNTIME}})
    return read(folder / "train.json")


def smoke_c6(body, qwen=None, config_override=None, label="C6"):
    """``steps`` real stage-C optimizer steps on fold 1 (all three groups trainable), twice from one state.
    With ``passes`` 1 it is the 8B feasibility measurement."""
    import torch

    from .exp037_runtime import BatchMemoryError, train_step

    device = one_gpu()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        s = c6_setup(body, device, qwen=qwen, config_override=config_override)
    except torch.cuda.OutOfMemoryError as error:  # Loading alone does not fit one GPU in this recipe.
        return {"component": label, "fold": int(body["fold"]), "fits_one_gpu": False, "microbatch": None,
                "failure": f"CUDA OOM while loading: {str(error)[:200]}", "gpu": gpu_receipt(torch, device),
                **peak(torch, device)}
    run37, config, model, train = s["run_exp037"], s["config"], s["model"], s["train"]
    stage = body.get("stage", "C")
    model.stage(stage)
    torch.manual_seed(config["seed"] + 100 * 2)
    start, rng = model.snapshot(), run37.rng_state(device)
    order = np.random.default_rng(config["seed"] + 201).permutation(len(train.members))
    width = config["effective_paintings"]
    steps = math.ceil(len(train.members) / width)
    passes, failure, micro = [], None, None
    for micro in config["microbatches"]:
        passes, failure = [], None
        try:
            for _ in range(int(body.get("passes", 2))):
                model.restore(start)
                run37.restore_rng(rng, device)
                opt, schedule = run37.optimizer(model, config, stage, steps)
                scaler = torch.amp.GradScaler("cuda", init_scale=128.)
                torch.cuda.reset_peak_memory_stats(device)
                losses, times = [], []
                for step in range(int(body["steps"])):
                    torch.cuda.synchronize(device)
                    tick = time.monotonic()
                    terms = train_step(model, train, order[step * width:(step + 1) * width], s["processor"], micro,
                                       config, opt, scaler, device)
                    schedule.step()
                    torch.cuda.synchronize(device)
                    times.append(time.monotonic() - tick)
                    losses.append(terms[:4])
                passes.append({"losses": losses, "times": times, "final": model.snapshot(), **peak(torch, device)})
                del opt, schedule, scaler
            break
        except (BatchMemoryError, torch.cuda.OutOfMemoryError) as error:
            failure = f"CUDA OOM at microbatch {micro}: {str(error)[:200]}"
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"{label} smoke: {failure}", flush=True)
    total = torch.cuda.get_device_properties(device).total_memory
    result = {"component": label, "fold": int(body["fold"]), "stage": stage, "steps": int(body["steps"]),
              "load_seconds": s["load_seconds"], "hardware": s["hardware"], "gpu": gpu_receipt(torch, device),
              "training_paintings": len(train.members), "steps_per_epoch": steps, "effective_paintings": width,
              "total_memory_bytes": total, "leakage": s["leakage"], "fold_targets": s["targets"]}
    if not passes:
        return result | {"fits_one_gpu": False, "failure": failure, "microbatch": None}
    a = passes[0]
    warm = a["times"][1:] or a["times"]
    result |= {"fits_one_gpu": True, "microbatch": micro, "seconds_per_step": float(np.mean(warm)),
               "paintings_per_second": width / float(np.mean(warm)), "losses_first": a["losses"],
               "finite": bool(np.isfinite(np.asarray(a["losses"], dtype=float)).all()),
               "peak_allocated_bytes": max(p["peak_allocated_bytes"] for p in passes),
               "peak_reserved_bytes": max(p["peak_reserved_bytes"] for p in passes),
               "headroom_bytes": total - max(p["peak_reserved_bytes"] for p in passes)}
    if len(passes) == 2:
        b = passes[1]
        weight = max(float((a["final"][n].float() - b["final"][n].float()).abs().max()) for n in a["final"])
        result |= {"losses_second": b["losses"], "max_weight_difference": weight,
                   "max_loss_difference": float(np.max(np.abs(np.subtract(a["losses"], b["losses"])))),
                   "bitwise": weight == 0 and a["losses"] == b["losses"]}
    return result


def probe_c6_8b(body):
    """C6's recipe with the Qwen3-VL-8B-Instruct backbone: same QLoRA load, same adapter placement (the last
    ``qwen_tail`` layers' q/v), only the decoder width differs. One pass of ``steps`` real steps; no training run."""
    qwen = read(Path(body["qwen_8b_config"]))
    return smoke_c6(body | {"passes": 1}, qwen=qwen, config_override={"qwen_width": body["qwen_width"],
                                                                      "qwen_layers": body["qwen_layers"]}, label="C6_8B")


COMMANDS = {"captions": caption_raw, "cscva_fold": train_cscva_fold, "c6_fold": train_c6_fold,
            "smoke_cscva": smoke_cscva, "smoke_c6": smoke_c6, "probe_c6_8b": probe_c6_8b}


def run(command, body):
    result = COMMANDS[command](body)
    return json.loads(json.dumps(result, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
