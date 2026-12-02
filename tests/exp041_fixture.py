"""EXP-041 fixture: the EXP-040 fixture overlay becomes the carried input of a synthetic EXP-041 overlay.

The Hub pins are synthetic but go through the real config generator and packager checks. The mock backend stands
in only for the arm children and the snapshot store.
"""

import copy
import hashlib
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import exp039_fixture as fx39  # noqa: E402
import exp040_fixture as fx40  # noqa: E402
from st3 import exp041 as plan  # noqa: E402
from st3.exp038_io import Clock, encode_members, restore_overlay, save_features  # noqa: E402

WIDTHS = {"V1": 6, "V2": 7, "V3": 5, "V4": 4}
LICENSES = {
    "V1": "Intro.\nWeMM-Embedding-4B is licensed under Apache-2.0, except for third parties.\nTerms of Apache-2.0:\n",
    "V3": "Qwen RESEARCH LICENSE AGREEMENT\nFOR NON-COMMERCIAL PURPOSES ONLY.\n"}
READMES = {
    "V1": "# card\n", "V2": "# card\n",
    "V3": "## License\n\nThis model was initially released under X. The correct license is Y.\n\n## Contact\n",
    "V4": "## Redistribution and Use\n\nBuilt with GME.\n\n## Cloud API Services\n"}
REMOTE_CODE = {"V1": "modeling_wemm_embedding.py", "V3": "modeling_jina_embeddings_v4.py",
               "V4": "modeling_gme_qwen2vl.py"}
ADAPTERS = ["base_model.model.model.layers.0.q_proj.lora_A.retrieval.weight",
            "base_model.model.model.layers.0.q_proj.lora_B.retrieval.weight"]
# What each class calls its tensors. V3's checkpoint uses other names (converted) and omits the tied lm_head.
CLASSES = {
    "V1": {"class_keys": ["lm_head.weight", "model.a"], "tied_keys": ["lm_head.weight"], "conversion_mapping": {}},
    "V3": {"class_keys": ["lm_head.weight", "model.language_model.a", "model.visual.b"],
           "tied_keys": ["lm_head.weight"], "adapter_keys": ADAPTERS,
           "conversion_mapping": {"^visual": "model.visual",
                                  r"^model(?!\.(language_model|visual))": "model.language_model"}},
    "V4": {"class_keys": ["model.a", "visual.b"], "tied_keys": [], "conversion_mapping": {}}}
CHECKPOINTS = {"V1": ["lm_head.weight", "model.a"], "V2": fx39.CHECKPOINT["E5"], "V3": ["model.a", "visual.b"],
               "V4": ["model.a", "visual.b"]}


def write_pins(folder, e5, transformers):
    for arm in plan.NEW:
        files = {"config.json": json.dumps(fx39.CONFIGS["E5"] if arm == "V2" else {"arm": arm}).encode()}
        if arm in REMOTE_CODE:
            files[REMOTE_CODE[arm]] = f"# {arm}\n".encode()
        if arm == "V3":
            files["adapters/adapter_config.json"] = b"{}"
        if arm in LICENSES:
            files["LICENSE"] = LICENSES[arm].encode()
        for name, content in (files | {"README.md": READMES[arm].encode()}).items():
            path = folder / arm / "files" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        pins = {"model": f"org/{arm}", "revision": "d" * 40, "weights_sha256": {"model.safetensors": "e" * 64},
                "metadata_git_blobs": {n: fx39.git_blob(c) for n, c in files.items()}}
        if arm == "V2":
            pins = {k: e5[k] for k in pins}
        (folder / arm / "pins.json").write_text(json.dumps(pins | {
            "card_license": "x", "download_bytes": 1000, "readme_git_blob": "f" * 40}), encoding="utf-8")
        (folder / arm / "checkpoint_keys.json").write_text(json.dumps(CHECKPOINTS[arm]), encoding="utf-8")
        if arm in CLASSES:
            (folder / arm / "class_keys.json").write_text(json.dumps(CLASSES[arm] | {
                "class": f"m.{arm}", "transformers": transformers[arm]}), encoding="utf-8")
    (folder / "V3/adapter_keys.json").write_text(json.dumps(ADAPTERS), encoding="utf-8")
    return folder


def build(tmp):
    import make_exp041_config
    import package_exp041

    built40 = fx40.build(tmp / "x40")
    overlay40 = fx40.zip_dir(built40["mounted"], tmp / "upload40/exp040_inputs.zip", "exp040_inputs/")
    handoff40 = {"archive_sha256": hashlib.sha256(overlay40.read_bytes()).hexdigest(),
                 "manifest_sha256": built40["overlay_sha"]}
    environments = make_exp041_config.environments()
    transformers = {arm: environments[arm.lower()]["packages"]["transformers"] for arm in REMOTE_CODE}
    e5 = {k: v for k, v in json.loads((ROOT / "configs/exp039.json").read_text(encoding="utf-8"))["arms"]["E5"].items()}
    e5 |= fx39.fake_e5_pins() | {"metadata_git_blobs": {
        "config.json": fx39.git_blob(json.dumps(fx39.CONFIGS["E5"]).encode())}}
    pins = write_pins(tmp / "pins", e5, transformers)
    config = make_exp041_config.build(built40["config"], {"arms": {"E5": e5}}, pins, overlay40, handoff40)
    for arm, width in WIDTHS.items():
        config["arms"][arm]["width"] = width
    config["smoke"]["images"] = 4
    members = (package_exp041.carried_members(built40["overlay"]) | package_exp041.audit_members(pins, config)
               | {"runtime/scripts/run_exp041.py": b"#\n"})
    stored, encoded = encode_members(members)
    mounted = tmp / "mounted41"
    for name, content in stored.items():
        (mounted / name).parent.mkdir(parents=True, exist_ok=True)
        (mounted / name).write_bytes(content)
    manifest = {"source": "fixture41", "base": {"manifest_sha256": built40["base_sha"]},
                "references": config["references"],
                "files": {n: hashlib.sha256(c).hexdigest() for n, c in sorted(stored.items())}, "encoded": encoded,
                "population": {}}
    content = (json.dumps(manifest, indent=2) + "\n").encode()
    (mounted / "exp041_manifest.json").write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    restored = restore_overlay(mounted, digest, built40["base_sha"], tmp / "overlay41",
                               manifest_name="exp041_manifest.json")
    return built40 | {"overlay": restored, "mounted": mounted, "overlay_sha": digest, "config": config,
                      "members": members, "pins": pins}


def context(built, tmp, hours=10., **extra):
    import run_exp041

    return run_exp041.Context(base=built["base"], overlay=extra.pop("overlay", built["overlay"]),
                              root=tmp / "working/exp041_run", output=tmp / "working", base_sha=built["base_sha"],
                              overlay_sha=built["overlay_sha"], clock=Clock(time.time(), hours, 60),
                              config=copy.deepcopy(built["config"]), track1=copy.deepcopy(built["track1"]),
                              neighborhood=copy.deepcopy(built["neighborhood"]), echo=False, **extra)


def arm_values(ctx, arm, count):
    rng = np.random.default_rng(sum(map(ord, arm)))
    values = rng.normal(size=(count, ctx.config["arms"][arm]["width"])).astype(np.float32)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


class Backend:
    """Mock arm children. ``fail`` maps (step, arm) to an exception raised at that step."""

    def __init__(self, ctx, fail=None, rate=50., gpu_count=2, bench=None):
        import threading

        self.ctx, self.fail, self.rate, self.gpu_count = ctx, fail or {}, rate, gpu_count
        self.overrides = bench or {}
        self.calls, self.cancels, self.lock = [], 0, threading.Lock()

    def step(self, step, arm, gpus=()):
        with self.lock:
            self.calls.append((step, arm, tuple(gpus)))
        if (step, arm) in self.fail:
            raise self.fail[(step, arm)]

    def runtime(self):
        expected = self.ctx.config["runtime"]
        return {"python": expected["python"], "gpu": "Mock T4", "gpu_count": self.gpu_count,
                "packages": {"torch": expected["torch"], "transformers": expected["transformers"],
                             "qwen-vl-utils": expected["qwen_vl_utils"]}}

    def gpus(self):
        return list(range(self.gpu_count))

    def cancel(self):
        self.cancels += 1

    def probe(self, arm, packages):
        self.step("probe", arm)
        pins = self.ctx.config["environments"][self.ctx.config["arms"][arm]["environment"]]["packages"]
        return {"python": self.ctx.config["runtime"]["python"], "packages": {p: pins[p] for p in packages}}

    def audit(self, arm, directory):
        self.step("audit", arm)
        return json.loads((self.ctx.overlay / f"keys/{arm}_class_keys.json").read_text(encoding="utf-8"))

    @contextmanager
    def using(self, arm):
        import entrypoint_dry_run as dry

        self.step("fetch", arm)
        folder = dry.fake_snapshot(self.ctx.root / "tmp_snapshots", self.ctx.config["arms"][arm], CHECKPOINTS[arm])
        if arm == "V3":
            dry.header_only_safetensors(folder / "adapters/adapter_model.safetensors", ADAPTERS)
        yield folder

    def bench(self, arm, items, gpus):
        self.step("bench", arm, gpus)
        memory = {str(i): {"allocated_bytes": 4e9, "reserved_bytes": 4e9, "total_bytes": 16e9}
                  for i in range(len(gpus))}
        return {"arm": arm, "items": len(items), "items_per_second": self.rate, "load_seconds": 1.,
                "max_abs_difference": 0., "bitwise_deterministic": True, "peak_memory": memory,
                "width": self.ctx.config["arms"][arm]["width"], "devices": {"inputs": ["cuda:0"]},
                } | self.overrides.get(arm, {})

    def extract(self, arm, items, folder, identity, deadline, gpus):
        self.step("extract", arm, gpus)
        save_features(folder, [i[0] for i in items], arm_values(self.ctx, arm, len(items)), identity)


__all__ = ["build", "context", "Backend", "arm_values"]
