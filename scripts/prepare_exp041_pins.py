#!/usr/bin/env python3
"""Collect every EXP-041 model pin by code (pre-upload checklist items 2 and 8).

``fetch`` reads the Hub at each pinned revision: file hashes and sizes, small files (code, configs, licenses) and
checkpoint tensor names (the shard index or the safetensors header; no weights). It verifies each small file
against its git blob hash. ``classes`` builds each remote-code class on the meta device in that arm's own
environment and records its tensor names. ``make_exp041_config.py`` and ``package_exp041.py`` read the result.
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"V1": ("tencent/WeMM-Embedding-4B", "41a4fafdd26252ddff05c025413af7e61e26f08e"),
          "V2": ("Qwen/Qwen3-VL-Embedding-8B", "2c4565515e0f265c6511776e7193b22c0968ddc7"),
          "V3": ("jinaai/jina-embeddings-v4", "853c867b65b749f3c3c72a06868140d842e04f06"),
          "V4": ("Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "9cfa6413f704a7c1cf5064d240748e10c876b286")}
# Files the loaders never read: documentation, benchmark results and other serving or sentence-transformers entry points.
UNUSED = {".gitattributes", ".gitignore", "README.md", "results.json", "modules.json", "custom_st.py",
          "config_sentence_transformers.json", "sentence_bert_config.json", "gme_inference.py", "modeling_st_wemm.py",
          "patch_sglang_video.py", "embedding_chat_template.jinja", "generation_config.json",
          "scripts/qwen3_vl_embedding.py"}
UNUSED_PREFIXES = ("images/", "1_Pooling/", "additional_chat_templates/")
# What the meta-device audit needs: the config and the remote code, never a tokenizer or a weight.
AUDIT_SUFFIXES = (".py",)
AUDIT_NAMES = {"config.json", "adapters/adapter_config.json"}
REMOTE = {"V1": "wemm", "V3": "jina_v4", "V4": "gme"}


def get(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120) as response:
        return response.read()


def git_blob(content):
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content, usedforsecurity=False).hexdigest()


def header_keys(base, name):
    size = struct.unpack("<Q", get(base + name, {"Range": "bytes=0-7"}))[0]
    return sorted(k for k in json.loads(get(base + name, {"Range": f"bytes=8-{7 + size}"})) if k != "__metadata__")


def used(name):
    return name not in UNUSED and not name.startswith(UNUSED_PREFIXES)


def fetch(output):
    output.mkdir(parents=True)  # A fresh directory: pins are never patched in place.
    for arm, (model, revision) in MODELS.items():
        info = json.loads(get(f"https://huggingface.co/api/models/{model}/revision/{revision}?blobs=true"))
        if info["sha"] != revision or info.get("gated") or info.get("private"):
            raise ValueError(f"{arm} revision or access differs")
        base = f"https://huggingface.co/{model}/resolve/{revision}/"
        folder = output / arm
        folder.mkdir()
        weights, blobs, sizes = {}, {}, {}
        for item in info["siblings"]:
            name = item["rfilename"]
            if not used(name) and name != "README.md":
                continue
            if item.get("lfs"):
                weights[name], sizes[name] = item["lfs"]["sha256"], item["lfs"]["size"]
                continue
            content = get(base + urllib.parse.quote(name))
            if git_blob(content) != item["blobId"] or len(content) != item["size"]:
                raise ValueError(f"{arm} {name} differs from its Hub blob")
            target = folder / "files" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            if name != "README.md":  # Kept only as the source of verbatim license statements.
                blobs[name], sizes[name] = item["blobId"], item["size"]
        index = folder / "files/model.safetensors.index.json"
        keys = sorted(json.loads(index.read_text(encoding="utf-8"))["weight_map"]) if index.is_file() \
            else header_keys(base, "model.safetensors")
        (folder / "checkpoint_keys.json").write_text(json.dumps(keys), encoding="utf-8")
        if "adapters/adapter_model.safetensors" in weights:
            (folder / "adapter_keys.json").write_text(
                json.dumps(header_keys(base, "adapters/adapter_model.safetensors")), encoding="utf-8")
        readme = (folder / "files/README.md").read_bytes()
        (folder / "pins.json").write_text(json.dumps({
            "model": model, "revision": revision, "card_license": (info.get("cardData") or {}).get("license"),
            "card_license_name": (info.get("cardData") or {}).get("license_name"), "weights_sha256": weights,
            "metadata_git_blobs": blobs, "sizes": sizes, "download_bytes": sum(sizes.values()),
            "readme_git_blob": git_blob(readme), "checkpoint_keys": len(keys)}, indent=1), encoding="utf-8")
        print(arm, model, len(weights), "LFS files,", len(blobs), "git files,", f"{sum(sizes.values()) / 1e9:.2f} GB,",
              len(keys), "tensors", flush=True)


def audit_files(folder):
    """name -> bytes of the pinned files the meta-device audit loads."""
    root = folder / "files"
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
            and (p.suffix in AUDIT_SUFFIXES or p.relative_to(root).as_posix() in AUDIT_NAMES)}


def classes(output, interpreters):
    import tempfile

    table = json.loads(interpreters.read_text(encoding="utf-8"))
    for arm, kind in REMOTE.items():
        entry = table[arm.lower()]
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            for name, content in audit_files(output / arm).items():
                target = scratch / "files" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            request = scratch / "request.json"
            request.write_text(json.dumps({"kind": kind, "directory": str(scratch / "files"),
                                           "out": str(scratch / "out.json")}), encoding="utf-8")
            env = os.environ | entry.get("env", {}) | {"HF_HUB_OFFLINE": "1",
                                                       "HF_MODULES_CACHE": str(scratch / "modules")}
            subprocess.run([entry["python"], str(ROOT / "scripts/exp041_child.py"), "audit", "--request",
                            str(request)], env=env, check=True)
            recorded = json.loads((scratch / "out.json").read_text(encoding="utf-8"))
        (output / arm / "class_keys.json").write_text(json.dumps(recorded, indent=1), encoding="utf-8")
        print(arm, recorded["class"], len(recorded["class_keys"]), "class names, transformers",
              recorded["transformers"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f, c = sub.add_parser("fetch"), sub.add_parser("classes")
    for command in (f, c):
        command.add_argument("--output", type=Path, required=True)
    c.add_argument("--interpreters", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.output)
    else:
        classes(args.output, args.interpreters)


if __name__ == "__main__":
    sys.exit(main())
