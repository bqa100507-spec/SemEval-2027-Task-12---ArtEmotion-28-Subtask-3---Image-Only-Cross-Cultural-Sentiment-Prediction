#!/usr/bin/env python3
"""Write the EXP-049 model pins (revision, licence, every loaded file's hash) from the Hub into configs/exp049_pins.json."""

import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"V32": ("Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb"),
          "V27": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"),
          "VG": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
          "VW": ("tencent/WeMM-Embedding-9B", "00c52839de57a6d4fd5b78cf5522ccf0ac8ea482")}
UNUSED = {".gitattributes", "README.md", "LICENSE", "crc32.txt", "modules.json", "config_sentence_transformers.json",
          "sentence_bert_config.json", "modeling_st_wemm.py", "patch_sglang_video.py", "embedding_chat_template.jinja"}


def pins(model, revision):
    url = f"https://huggingface.co/api/models/{model}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as stream:
        info = json.load(stream)
    if info["sha"] != revision:
        raise ValueError(f"{model} answered with another revision")
    files = [f for f in info["siblings"] if "/" not in f["rfilename"] and f["rfilename"] not in UNUSED]
    large = {f["rfilename"]: f["lfs"]["sha256"] for f in files if f.get("lfs")}
    small = {f["rfilename"]: f["blobId"] for f in files if not f.get("lfs")}
    card = info.get("cardData") or {}
    return {"model": model, "revision": revision, "licence": card.get("license_name") or card.get("license"),
            "card_license": card.get("license"), "gated": info["gated"], "architecture": info["config"]["architectures"][0],
            "download_bytes": sum(f["size"] for f in files), "weights_sha256": large, "metadata_git_blobs": small}


if __name__ == "__main__":
    out = {name: pins(*spec) for name, spec in MODELS.items()}
    (ROOT / "configs/exp049_pins.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name, spec in out.items():
        print(name, spec["model"], spec["licence"], round(spec["download_bytes"] / 1e9, 1), "GB",
              len(spec["weights_sha256"]), "hashed,", sorted(spec["metadata_git_blobs"]))
