"""EXP-041 frozen image encoders. Each family runs in its own pinned interpreter through scripts/exp041_child.py.

Every encoder follows its model's documented image formatting. One deliberate numerical difference applies to
all of them: the forward pass runs in FP16, but pooling and L2 normalization run in FP32. (Summing or squaring
FP16 hidden states can overflow; the T4 has no native BF16.) The three remote-code families use batch 1, so
padding never enters their pooling.

Remote code runs only from a local snapshot whose files match their pinned hashes, with the Hub offline.
Heavy imports stay inside functions so CPU tests can import this module.
"""

import json
import re
import struct
import time
from pathlib import Path

import numpy as np

from .exp038_gpu import QwenEmbedder, embed_items, last_token, normalized

REMOTE_KINDS = ("wemm", "jina_v4", "gme")


def devices_of(values):
    """Sorted device names of the tensors in a tensor, dict or iterable."""
    if hasattr(values, "device"):
        return [str(values.device)]
    values = values.values() if isinstance(values, dict) else values
    return sorted({str(v.device) for v in values if hasattr(v, "device")})


def input_device(model):
    """Where token ids must go: the device that runs the input embedding (it can differ from the output's)."""
    embedding = model.get_input_embeddings()
    hook = getattr(embedding, "_hf_hook", None)
    device = getattr(hook, "execution_device", None)
    return device if device is not None else embedding.weight.device


def to_device(inputs, device):
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}


def require_clean_load(info, label, allowed_missing=()):
    missing = set(info.get("missing_keys") or ()) - set(allowed_missing)
    problems = {k: sorted(map(str, info.get(k) or ())) for k in ("unexpected_keys", "mismatched_keys", "error_msgs")}
    if missing or any(problems.values()):
        raise ValueError(f"{label} loading failed: missing {sorted(missing)[:5]}, {problems}")


def remote_class(directory, reference):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(reference, str(directory))


def load_options(spec):
    """FP16 on one GPU. ``nf4`` exists only for the 8 GB local path test and is never in the Kaggle config."""
    import torch

    placement = spec.get("placement", "single")
    if placement == "single":
        return {"device_map": {"": 0}}
    if placement == "nf4":
        from transformers import BitsAndBytesConfig

        return {"device_map": {"": 0}, "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=["visual", "lm_head", "multi_vector_projector"])}
    raise ValueError(f"Unknown placement {placement}")


class WemmEncoder:
    """V1 WeMM-Embedding-4B: an image-only user message and the ``<embedding>`` token the chat template appends."""

    def __init__(self, spec, directory, device):
        import torch
        from transformers import AutoProcessor

        cls = remote_class(directory, "modeling_wemm_embedding.WeMMEmbedding")
        self.model, info = cls.from_pretrained(directory, dtype=torch.float16, attn_implementation=spec["attention"],
                                               local_files_only=True, output_loading_info=True, **load_options(spec))
        require_clean_load(info, "WeMM")
        self.model.eval()
        if self.model.config.text_config.hidden_size != spec["width"]:
            raise ValueError("Unexpected WeMM width")
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        self.spec, self.device, self.trace = spec, input_device(self.model), {}

    def inputs(self, images):
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": [{"type": "image", "image": images[0],
                                                  "min_pixels": self.spec["min_pixels"],
                                                  "max_pixels": self.spec["max_pixels"]}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        pictures, videos, video_kwargs = process_vision_info(messages, image_patch_size=16, return_video_kwargs=True,
                                                             return_video_metadata=True)
        if videos is not None:
            raise ValueError("Unexpected video input")
        return self.processor(text=text, images=pictures, videos=None, return_tensors="pt", **video_kwargs)

    def __call__(self, images, instructions=None):
        import torch

        if len(images) != 1:
            raise ValueError("WeMM runs with batch 1")
        inputs = to_device(self.inputs(images), self.device)
        self.model.model.rope_deltas = None  # As in the official ``embedding`` method.
        with torch.inference_mode():
            hidden = self.model.model(**inputs).last_hidden_state
        pooled = last_token(hidden, inputs["attention_mask"])
        self.trace = {"inputs": devices_of(inputs), "hidden": devices_of(hidden), "output": devices_of(pooled)}
        return normalized(pooled)


class JinaEncoder:
    """V3 jina-embeddings-v4: the single-vector image embedding with the retrieval adapter (2,048 dimensions)."""

    def __init__(self, spec, directory, device):
        import torch

        cls = remote_class(directory, "modeling_jina_embeddings_v4.JinaEmbeddingsV4Model")
        # As in the documented AutoModel route, the config is loaded first and passed as an object. The pinned
        # config.json asks for flash_attention_2; if the class loads it itself, that value wins over the code's
        # own SDPA fallback and loading fails without flash-attn.
        config = cls.config_class.from_pretrained(str(directory), local_files_only=True)
        wrapped = cls.from_pretrained(str(directory), config=config, torch_dtype=torch.float16,
                                      attn_implementation=spec["attention"], local_files_only=True,
                                      **load_options(spec))
        self.adapter = adapter_receipt(wrapped, directory, spec["task"])
        self.model = wrapped.get_base_model().eval()
        used = {self.model.config._attn_implementation, self.model.config.text_config._attn_implementation,
                self.model.config.vision_config._attn_implementation}
        if used != {spec["attention"]}:
            raise ValueError(f"Jina uses attention {sorted(map(str, used))}, expected {spec['attention']}")
        if self.model.config.text_config.hidden_size != spec["width"] or spec["task"] not in self.model.config.task_names:
            raise ValueError("Unexpected Jina width or task")
        processor = self.model.processor.image_processor
        limits = (processor.min_pixels, processor.max_pixels)
        if limits != (spec["min_pixels"], spec["max_pixels"]):
            raise ValueError(f"Jina processor pixel limits {limits} differ from the pinned ones")
        self.spec, self.device, self.trace = spec, input_device(self.model), {}

    def __call__(self, images, instructions=None):
        import torch

        if len(images) != 1:
            raise ValueError("Jina runs with batch 1")
        batch = to_device(dict(self.model.processor.process_images(images)), self.device)
        ids, attention = batch["input_ids"], batch["attention_mask"]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            hidden = self.model.get_last_hidden_states(task_label=self.spec["task"], **batch)
        with torch.inference_mode():  # The official image-span mean pooling, in FP32.
            pooled = self.model.get_single_vector_embeddings(hidden.float(), attention.to(hidden.device),
                                                             ids.to(hidden.device))
        self.trace = {"inputs": devices_of(batch), "hidden": devices_of(hidden), "output": devices_of(pooled)}
        return normalized(pooled)


def adapter_name(key):
    """A saved Jina adapter key as named in the loaded PEFT module (the adapter is called ``default``)."""
    return re.sub(r"\.(lora_[AB])\.", r".\1.default.", key, count=1)


def adapter_receipt(wrapped, directory, task):
    """Every saved adapter tensor must be loaded, and the active task's adapter must be nonzero."""
    import torch
    from safetensors import safe_open

    loaded = dict(wrapped.named_parameters())
    path = Path(directory) / "adapters/adapter_model.safetensors"
    checked = nonzero = 0
    with safe_open(path, framework="pt") as saved:
        keys = list(saved.keys())
        missing = [k for k in keys if adapter_name(k) not in loaded]
        extra = sorted({k for k in loaded if ".lora_" in k} - {adapter_name(k) for k in keys})
        if missing or extra:
            raise ValueError(f"Jina adapter mismatch: not loaded {missing[:3]}, not saved {extra[:3]}")
        for key in keys:
            if f".lora_B.{task}." not in key:
                continue
            mine = loaded[adapter_name(key)].detach().float().cpu()
            if not torch.allclose(mine, saved.get_tensor(key).float(), atol=1e-3, rtol=1e-3):
                raise ValueError(f"Jina adapter tensor differs after loading: {key}")
            checked += 1
            nonzero += int(mine.abs().max() > 0)
    if not checked or nonzero != checked:
        raise ValueError("The active Jina adapter is empty")
    return {"adapter_tensors": len(keys), "active_task": task, "active_task_tensors_verified": checked}


class GmeEncoder:
    """V4 gme-Qwen2-VL-2B: the official document-side image embedding (default system prompt, last token)."""

    def __init__(self, spec, directory, device):
        import torch

        cls = remote_class(directory, "modeling_gme_qwen2vl.GmeQwen2VL")
        self.model, info = cls.from_pretrained(str(directory), torch_dtype=torch.float16, local_files_only=True,
                                               attn_implementation=spec["attention"], output_loading_info=True,
                                               **load_options(spec))
        require_clean_load(info, "GME")
        self.model.eval()
        if self.model.config.hidden_size != spec["width"] or self.model.default_instruction != spec["instruction"]:
            raise ValueError("Unexpected GME width or default instruction")
        config = self.model.config
        limits = (config.min_image_tokens * 28 * 28, config.max_image_tokens * 28 * 28)
        if limits != (spec["min_pixels"], spec["max_pixels"]):
            raise ValueError(f"GME pixel limits {limits} differ from the pinned ones")
        self.model.normalize = False  # ``normalized`` does it in FP32.
        self.spec, self.device, self.trace = spec, input_device(self.model), {}
        self.model.model.register_forward_hook(self._record)

    def _record(self, module, args, output):
        self.trace["hidden"] = devices_of(output.last_hidden_state)

    def __call__(self, images, instructions=None):
        if len(images) != 1:
            raise ValueError("GME runs with batch 1")
        pooled = self.model.embed(texts=[None], images=list(images), is_query=False)
        self.trace |= {"inputs": [str(self.device)], "output": devices_of(pooled)}
        return normalized(pooled)


class QwenSplitEmbedder(QwenEmbedder):
    """V2 Qwen3-VL-Embedding-8B: E3's exact formatting, with the layers split over two GPUs.

    Two things must hold when the output lives on another device than the inputs: inputs go to the device that
    runs the input embedding, and pooling builds its indices on the hidden state's device (``last_token``).
    """

    def __init__(self, spec, directory, device):
        super().__init__(spec, directory, device)
        self.device, self.trace = input_device(self.model), {}
        self.model.model.register_forward_hook(self._record, with_kwargs=True)

    def _record(self, module, args, kwargs, output):
        self.trace = {"inputs": devices_of(kwargs), "hidden": devices_of(output.last_hidden_state)}

    def __call__(self, images, instructions):
        return super().__call__(images, instructions)


ENCODERS = {"wemm": WemmEncoder, "jina_v4": JinaEncoder, "gme": GmeEncoder, "qwen3_vl_embedding": QwenSplitEmbedder}


def encoder(arm, spec, directory, device):
    if spec["kind"] not in ENCODERS:
        raise ValueError(f"Unknown encoder kind for {arm}: {spec['kind']}")
    return ENCODERS[spec["kind"]](spec, Path(directory), device)


def bench(arm, spec, embed, items):
    """Two passes over the same real images: determinism, warm throughput, per-GPU peak memory and devices."""
    import torch

    gpus = range(torch.cuda.device_count())
    for i in gpus:
        torch.cuda.synchronize(i)
        torch.cuda.reset_peak_memory_stats(i)
    tick = time.monotonic()
    first = embed_items(arm, spec, embed, items, spec["batch"])
    middle = time.monotonic()
    second = embed_items(arm, spec, embed, items, spec["batch"])
    end = time.monotonic()
    difference = float(np.abs(first - second).max()) if len(items) else 0.
    trace = dict(getattr(embed, "trace", {}))
    trace.setdefault("output", trace.get("hidden"))  # ``last_token`` indexes on the hidden state's device.
    return {"arm": arm, "items": len(items), "first_pass_seconds": middle - tick,
            "second_pass_seconds": end - middle, "items_per_second": len(items) / max(end - middle, 1e-9),
            "bitwise_deterministic": bool(np.array_equal(first, second)), "max_abs_difference": difference,
            "deterministic_within_1e-3": difference <= 1e-3, "width": int(first.shape[1]), "devices": trace,
            "peak_memory": {str(i): {"allocated_bytes": torch.cuda.max_memory_allocated(i),
                                     "reserved_bytes": torch.cuda.max_memory_reserved(i),
                                     "total_bytes": torch.cuda.get_device_properties(i).total_memory} for i in gpus},
            "gpu": [torch.cuda.get_device_name(i) for i in gpus],
            "loader_missing_keys": getattr(embed, "loader_missing_keys", None),
            "ignored_missing_keys": getattr(embed, "ignored_missing_keys", None),
            "adapter": getattr(embed, "adapter", None)}


# Key audit (checklist item 8) in the arm's own interpreter: class names on the meta device, no weights.

def safetensors_keys(path):
    with Path(path).open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        return sorted(k for k in json.loads(stream.read(size)) if k != "__metadata__")


def convert_keys(keys, mapping):
    """Apply a class's documented ``_checkpoint_conversion_mapping`` as ``from_pretrained`` does."""
    out = []
    for key in keys:
        for pattern, replacement in (mapping or {}).items():
            renamed, count = re.subn(pattern, replacement, key)
            if count:
                key = renamed
                break
        out.append(key)
    return sorted(out)


def class_keys(kind, directory):
    """State-dict names of the exact class the worker loads, built on the meta device from pinned files.

    The remote constructors also load a processor, which has no weights; it is stubbed here, so this audit
    needs only the config and the code files. Returns names, tied names and the conversion mapping.
    """
    import sys
    from unittest import mock

    import torch

    directory = Path(directory)
    if kind == "wemm":
        from transformers import AutoConfig

        cls = remote_class(directory, "modeling_wemm_embedding.WeMMEmbedding")
        config = AutoConfig.from_pretrained(directory, local_files_only=True)
        patch, mapping = mock.patch.dict({}, {}), {}
    elif kind == "jina_v4":
        cls = remote_class(directory, "modeling_jina_embeddings_v4.JinaEmbeddingsV4Model")
        config = cls.config_class.from_pretrained(directory, local_files_only=True)
        module = sys.modules[cls.__module__]
        patch = mock.patch.object(module.JinaEmbeddingsV4Processor, "from_pretrained",
                                  classmethod(lambda c, *a, **k: None))
        mapping = dict(cls.__mro__[1]._checkpoint_conversion_mapping)
    elif kind == "gme":
        cls = remote_class(directory, "modeling_gme_qwen2vl.GmeQwen2VL")
        config = cls.config_class.from_pretrained(directory, local_files_only=True)
        patch = mock.patch.object(sys.modules[cls.__module__].AutoProcessor, "from_pretrained",
                                  lambda *a, **k: mock.MagicMock())
        mapping = {}
    else:
        raise ValueError(f"No remote class for kind {kind}")
    with patch, torch.device("meta"):
        model = cls._from_config(config, attn_implementation="sdpa")
    tied = getattr(model, "all_tied_weights_keys", None) or getattr(model, "_tied_weights_keys", None) or ()
    out = {"class": f"{cls.__module__.split('.')[-1]}.{cls.__name__}", "class_keys": sorted(model.state_dict()),
           "tied_keys": sorted(tied), "conversion_mapping": mapping}
    if kind == "jina_v4":
        out["adapter_keys"] = jina_adapter_keys(model, directory, cls)
    return out


def jina_adapter_keys(model, directory, cls):
    """Adapter tensor names the pinned PEFT config and custom LoRA module create on the meta model."""
    import sys
    from functools import partial

    import torch
    from peft import LoraConfig, get_peft_model

    module = sys.modules[cls.__module__]
    config = LoraConfig.from_pretrained(str(Path(directory) / "adapters"))
    config._custom_modules = {torch.nn.modules.linear.Linear: partial(module.MultiAdapterLinear,
                                                                     task_names=model.config.task_names)}
    with torch.device("meta"):
        wrapped = get_peft_model(model, config)
    return sorted(re.sub(r"\.(lora_[AB])\.default\.", r".\1.", name) for name, _ in wrapped.named_parameters()
                  if ".lora_" in name)
