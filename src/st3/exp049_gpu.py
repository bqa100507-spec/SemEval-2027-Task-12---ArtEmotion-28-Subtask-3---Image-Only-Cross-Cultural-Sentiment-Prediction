"""EXP-049 GPU bodies (one big GPU, checked by ``exp049_gate`` before anything is downloaded).

- ``features``: frozen bf16 features of one large model for every train and val image (arm V), batch 1;
- ``c32_smoke`` / ``c32_fold``: the EXP-037 C6 recipe with Qwen3-VL-32B-Instruct (arm C).

Arm V: the picture is resized with V2's pixel limits, then goes through the model's own chat template and processor.
Hidden states are taken after 50% and 75% of the decoder layers and after the final norm (100%, the V2 choice), pooled
at the last prompt token and as the mean over the image tokens, and L2-normalized in FP32. WeMM uses its official
embedding. Arm C calls the EXP-043/045 trainers; only the backbone, the LoRA tail and the compute dtype differ.
"""

import contextlib
import importlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import exp043_gpu as g43
from .exp036_io import read, sha, write
from .exp049_gate import WRONG_GPU, probe

ROOT = Path(__file__).resolve().parents[2]
POOLS = ("last", "image")


def view_names(depths):
    return [f"{d}_{p}" for d in depths for p in POOLS]


def depth_layers(count, depths):
    """{percent: number of decoder layers passed}; 100 is the output after the final norm."""
    layers = {d: count * d // 100 for d in depths}
    if any(layers[d] * 100 != count * d for d in depths):
        raise ValueError(f"{count} layers do not split at {depths}%")
    return layers


def v2_picture(path, spec):
    """The artwork as V2 sees it: RGB, V2's resize to its pixel limits."""
    from qwen_vl_utils import process_vision_info

    from .exp038_gpu import load_rgb

    content = {"type": "image", "image": load_rgb(path), "min_pixels": spec["min_pixels"], "max_pixels": spec["max_pixels"]}
    pictures, _ = process_vision_info([{"role": "user", "content": [content]}], image_patch_size=16)
    return pictures[0]


def unit(rows):
    """FP32 L2 normalization of a (views, width) tensor."""
    import torch.nn.functional as F

    values = F.normalize(rows.float(), dim=-1).cpu().numpy().astype(np.float32)
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite features")
    return values


class ChatReader:
    """The hidden-state views of a chat model (Qwen3-VL, Qwen3.8, Gemma 4)."""

    def __init__(self, model, processor, spec):
        self.model, self.processor, self.spec = model.eval(), processor, spec
        config = model.config
        layers = model.model.language_model.layers
        if (config.text_config.hidden_size, len(layers)) != (spec["width"], spec["layers"]):
            raise ValueError("Unexpected decoder shape")
        if spec.get("max_soft_tokens"):
            processor.image_processor.max_soft_tokens = spec["max_soft_tokens"]
        self.depths, self.views, self.kept = depth_layers(len(layers), spec["depths"]), view_names(spec["depths"]), {}
        for percent, passed in self.depths.items():
            if percent != 100:
                layers[passed - 1].register_forward_hook(self._keep(percent))

    def _keep(self, percent):
        def hook(module, args, output):
            self.kept[percent] = output[0] if isinstance(output, tuple) else output
        return hook

    def inputs(self, path):
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.spec["instruction"]}]}]
        text = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True,
                                                  **self.spec.get("template_options", {}))
        options = {"do_resize": False} if self.spec["family"] == "qwen" else {}
        if self.spec["family"] == "gemma":
            text = text.removeprefix(self.processor.tokenizer.bos_token)  # the tokenizer adds it
        return text, self.processor(text=[text], images=[v2_picture(path, self.spec)], return_tensors="pt", **options)

    def __call__(self, path):
        import torch

        _, inputs = self.inputs(path)
        device = self.model.get_input_embeddings().weight.device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        if any(v.is_floating_point() for v in inputs.values()):
            inputs = {k: v.to(self.model.dtype) if k == "pixel_values" else v for k, v in inputs.items()}
        self.kept.clear()
        with torch.inference_mode():
            final = self.model.model(**inputs, use_cache=False).last_hidden_state
        image = inputs["input_ids"][0].eq(self.model.config.image_token_id)
        if not image.any() or not inputs["attention_mask"].all():
            raise ValueError("The prompt has no image tokens or is padded")
        rows = []
        for percent in self.spec["depths"]:
            hidden = (final if percent == 100 else self.kept[percent])[0].float()
            rows += [hidden[-1], hidden[image.to(hidden.device)].mean(0)]
        self.tokens = {"prompt": int(image.numel()), "image": int(image.sum())}
        return unit(torch.stack(rows))


class WemmReader:
    """The official WeMM embedding (documented image-only message, ``model.embedding``)."""

    def __init__(self, model, processor, spec):
        self.model, self.processor, self.spec, self.views = model.eval(), processor, spec, ["embedding"]
        if model.config.text_config.hidden_size != spec["width"]:
            raise ValueError("Unexpected WeMM width")

    def inputs(self, path):
        from .exp038_gpu import load_rgb
        from qwen_vl_utils import process_vision_info

        content = {"type": "image", "image": load_rgb(path), "min_pixels": self.spec["min_pixels"],
                   "max_pixels": self.spec["max_pixels"]}
        message = [{"role": "user", "content": [content]}]
        text = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=False)
        images, videos, options = process_vision_info(message, image_patch_size=16, return_video_kwargs=True,
                                                      return_video_metadata=True)
        inputs = self.processor(text=text, images=images, videos=None, return_tensors="pt", **options)
        # The 9B tokenizer appends the pooled token itself; the chat template does not contain it.
        if videos is not None or self.processor.tokenizer.decode(inputs["input_ids"][0, -1:]) != "<embedding>":
            raise ValueError("Unexpected WeMM prompt")
        return text, inputs

    def __call__(self, path):
        import torch

        _, inputs = self.inputs(path)
        device = self.model.get_input_embeddings().weight.device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        # The body of the official ``embedding`` with batch 1; its normalization moves to FP32.
        self.model.model.rope_deltas = None
        with torch.inference_mode():
            hidden = self.model.model(**inputs).last_hidden_state
        self.tokens = {"prompt": hidden.shape[1]}
        return unit(hidden[:, -1])


def two_gpu_map(layers, devices=(0, 1)):
    """WeMM over two GPUs: vision, embeddings and the first half of the decoder, then the rest."""
    text, first, second = "model.language_model", *devices
    return {"model.visual": first, f"{text}.embed_tokens": first, f"{text}.rotary_emb": first,
            **{f"{text}.layers.{i}": first if i < layers // 2 else second for i in range(layers)},
            f"{text}.norm": second, "lm_head": second}


def bf16_convolutions():
    """The T4 has no native bf16: when cuDNN cannot run such a convolution, PyTorch's own kernels do."""
    import torch
    import torch.nn.functional as F

    try:
        ones = lambda *shape: torch.ones(shape, dtype=torch.bfloat16, device="cuda")  # noqa: E731
        F.conv3d(ones(1, 3, 2, 16, 16), ones(8, 3, 2, 16, 16))
        F.conv1d(ones(1, 8, 16), ones(8, 1, 4), groups=8)
        return "cudnn"
    except RuntimeError as error:
        torch.backends.cudnn.enabled = False
        print(f"cuDNN is off: {str(error)[:200]}", flush=True)
        return "native"


def load_reader(spec, directory, device=0):
    """The reader of one pinned snapshot: bf16 weights on one GPU, no quantization, every weight accounted for."""
    import torch
    from transformers import AutoProcessor

    options = {"dtype": torch.bfloat16, "attn_implementation": "sdpa", "local_files_only": True,
               "output_loading_info": True, "device_map": {"": device}}
    if spec.get("placement") == "two_gpus":
        options["device_map"] = two_gpu_map(spec["layers"])
    if spec["family"] == "wemm":
        from .exp041_gpu import remote_class

        cls, reader = remote_class(directory, "modeling_wemm_embedding.WeMMEmbedding"), WemmReader
    else:
        from transformers import AutoModelForImageTextToText as cls

        reader = ChatReader
    model, info = cls.from_pretrained(directory, **options)
    problems = {k: sorted(map(str, info.get(k) or ()))[:5] for k in ("missing_keys", "unexpected_keys", "mismatched_keys",
                                                                     "error_msgs")}
    if any(problems.values()):
        raise ValueError(f"Model loading is not clean: {problems}")
    if {p.dtype for p in model.parameters()} != {torch.bfloat16}:
        raise ValueError("A weight is not bf16")
    return reader(model, AutoProcessor.from_pretrained(directory, local_files_only=True), spec)


def replay(reader, paths):
    """The first images in their own order and again in reverse order."""
    first = np.stack([reader(p) for p in paths])
    again = np.stack([reader(p) for p in reversed(paths)])[::-1]
    return first, {"images": len(paths), "bitwise": bool(np.array_equal(first, again)),
                   "max_abs_difference": float(np.abs(first - again).max()),
                   "min_cosine": float((first * again).sum(-1).min())}, again


def extract(reader, items, folder, replay_images, log_every=200):
    """Every image once: one ``<view>.npy`` (images, width) per view, the replayed rows and the receipt."""
    folder.mkdir(parents=True, exist_ok=True)
    paths, tick = [p for _, p in items], time.time()
    first, receipt, again = replay(reader, paths[:replay_images])
    print(f"replay: {receipt}", flush=True)
    rows = list(first)
    for i in range(len(rows), len(paths)):
        rows.append(reader(paths[i]))
        if (i + 1) % log_every == 0:
            print(f"{i + 1}/{len(paths)} images, {time.time() - tick:.0f}s", flush=True)
    values = np.stack(rows)
    if values.shape[:2] != (len(items), len(reader.views)):
        raise ValueError("Unexpected feature shape")
    for i, name in enumerate(reader.views):
        np.save(folder / f"{name}.npy", values[:, i])
        np.save(folder / f"replay_{name}.npy", again[:, i])
    write(folder / "keys.json", [k for k, _ in items])
    return {"replay": receipt, "views": reader.views, "seconds": time.time() - tick, "tokens_last_image": reader.tokens}


def machine():
    import torch

    return {"gpu": torch.cuda.get_device_name(0), "total_memory": torch.cuda.get_device_properties(0).total_memory,
            "peak_reserved": torch.cuda.max_memory_reserved(0),
            "peak_reserved_all": [torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())],
            "versions": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "accelerate", "numpy")}}


def snapshot(spec, cache):
    """The pinned files, downloaded and hash-checked once per VM."""
    from .exp038_gpu import fetch_snapshot

    marker = Path(cache) / f"{spec['model'].replace('/', '__')}.json"
    if marker.is_file():
        return Path(read(marker)["path"])
    tick = time.time()
    print(f"fetching {spec['model']}", flush=True)
    for attempt in range(6):  # a shared cloud address can be over the Hub's 5-minute request limit
        try:
            directory, receipt = fetch_snapshot(spec)
            break
        except Exception as error:
            if getattr(getattr(error, "response", None), "status_code", None) != 429 or attempt == 5:
                raise
            print("the Hub refused for now (429); next try in 60 s", flush=True)
            time.sleep(60)
    marker.parent.mkdir(parents=True, exist_ok=True)
    write(marker, receipt)
    print(f"fetched and verified in {time.time() - tick:.0f}s", flush=True)
    return directory


def features(body):
    import torch

    spec = body["spec"]
    convolutions = bf16_convolutions()
    directory = snapshot(spec, body["cache"])
    tick = time.time()
    reader = load_reader(spec, directory)
    print(f"loaded in {time.time() - tick:.0f}s", flush=True)
    items = [tuple(i) for i in read(Path(body["items"]))]
    text, inputs = reader.inputs(items[0][1])
    torch.cuda.reset_peak_memory_stats()
    result = extract(reader, items, Path(body["folder"]), body["replay_images"])
    return result | {"prompt": text, "first_inputs": {k: list(v.shape) for k, v in inputs.items()}, "machine": machine(), "convolutions": convolutions}


# Arm C.

def qwen_config(spec, runtime):
    """The C6 Qwen config (vision limits, prompt fields) with the 32B pins and this environment's versions."""
    base = read(ROOT / "configs/competition_semantic_vlm.json")
    return base | {"model": spec["model"], "revision": spec["revision"], "weight_sha256": spec["weights_sha256"],
                   "git_blobs": spec["metadata_git_blobs"], "runtime": runtime}


def load_4bit(checkpoint, base, dtype):
    """``competition_semantic_recovery.load_model`` with another compute dtype."""
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    versions = {key: importlib.metadata.version(key) for key in base["runtime"]}
    if versions != base["runtime"]:
        raise ValueError(f"Pinned runtime does not match installed packages: {versions}")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    tick = time.perf_counter()
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    processor.image_processor.size = {"shortest_edge": base["vision"]["min_pixels"],
                                      "longest_edge": base["vision"]["max_pixels"]}
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=dtype)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, quantization_config=quant, device_map={"": 0}, dtype=dtype,
        attn_implementation=base["attention"], use_safetensors=True).eval().requires_grad_(False)
    if any(t.device.type != "cuda" for t in [*model.parameters(), *model.buffers()]):
        raise ValueError("Unexpected offload")
    return torch, model, processor, {"gpu": torch.cuda.get_device_name(), "runtime": versions,
                                     "load_seconds": time.perf_counter() - tick,
                                     "quantization": f"NF4 double quantization, {dtype} compute"}


@contextlib.contextmanager
def bf16():
    """The C6 code with bf16 instead of FP16: the 4-bit compute dtype and both autocast call sites."""
    import torch

    g43.scripts_path()
    import run_exp037

    from . import exp037_runtime

    def amp(device):
        return torch.autocast("cuda", dtype=torch.bfloat16)

    def load(checkpoint, base):
        return load_4bit(checkpoint, base, torch.bfloat16)

    old = exp037_runtime.load_model, exp037_runtime.amp, run_exp037.amp
    exp037_runtime.load_model, exp037_runtime.amp, run_exp037.amp = load, amp, amp
    try:
        yield
    finally:
        exp037_runtime.load_model, exp037_runtime.amp, run_exp037.amp = old


@contextlib.contextmanager
def backbone(body):
    """Every C6 setup inside uses the pinned backbone, its decoder shape and the scaled LoRA tail, in bf16."""
    from . import exp044_gpu as g44

    shape, pinned = body["shape"], qwen_config(body["spec"], body["runtime"])
    found = g44.derived_shape(body["qwen"])
    if found != {k: shape[k] for k in found}:
        raise ValueError(f"The snapshot's decoder {found} differs from the config {shape}")
    original = g43.c6_setup

    def setup(b, device, qwen=None, config_override=None):  # called with ``c6_setup``'s own argument names
        return original(b, device, qwen=pinned, config_override=shape | (config_override or {}))

    with bf16(), g44.setup_with(setup):
        yield


def c32_paths(body):
    """Download the two pinned backbones after the gate; ``siglip`` and ``qwen`` become local folders."""
    return body | {"siglip": str(snapshot(body["siglip_spec"], body["cache"])),
                   "qwen": str(snapshot(body["spec"], body["cache"]))}


def c32_smoke(body):
    body = c32_paths(body)
    with backbone(body):
        return g43.smoke_c6(body, label="C32")


def c32_fold(body):
    body = c32_paths(body)
    with backbone(body):
        train = g43.train_c6_fold(body)
    train |= {"component": "C32", "backbone": {k: body["spec"][k] for k in ("model", "revision")} | body["shape"]}
    write(Path(body["folder"]) / "train.json", train)
    return {"seconds": sum(h.get("seconds", 0) for h in train["history"]), "leakage": train["leakage"]}


COMMANDS = {"features": features, "c32_smoke": c32_smoke, "c32_fold": c32_fold}


def main(argv=None):
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    command, request = argv or sys.argv[1:]
    body = json.loads(Path(request).read_text(encoding="utf-8"))
    checked = probe(**body.get("gate", {}))  # the same exception as the worker
    if not checked["accepted"]:
        raise SystemExit(f"{WRONG_GPU}: {checked['reason']}")
    for name in ("transformers", "accelerate", "qwen_vl_utils", *(("bitsandbytes",) if command != "features" else ())):
        importlib.import_module(name)  # a broken environment stops here, before the weights are downloaded
    result = COMMANDS[command](body)
    Path(body["out"]).write_text(json.dumps(result, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                 encoding="utf-8")


if __name__ == "__main__":
    main()
