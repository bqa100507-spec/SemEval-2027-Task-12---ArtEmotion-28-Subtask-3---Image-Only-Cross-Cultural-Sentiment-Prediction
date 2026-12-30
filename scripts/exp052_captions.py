#!/usr/bin/env python3
"""EXP-052 captions on Modal.

``export`` (CPU): the captions of the kept external paintings only (``data/kept.txt``, the EXP-051 exclusion). Captions
of removed paintings are dropped before anything is embedded. ``embed`` (one GPU): one FP16 row per caption from the
pinned multilingual sentence encoder. No label is read.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ("english", "arabic", "chinese")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def config():
    return json.loads((ROOT / "configs/exp052.json").read_text(encoding="utf-8"))["caption_encoder"]


def kept_captions(table, names):
    """painting, language, caption of the kept paintings, in a fixed order; empty captions are left out."""
    text = table.utterance.fillna("").astype(str).str.split().str.join(" ")
    out = table.assign(caption=text)[["painting", "language", "caption"]]
    out = out[out.painting.isin(names) & out.language.isin(LANGUAGES) & out.caption.ne("")]
    return out.sort_values(["painting", "language", "caption"], kind="stable", ignore_index=True)


def export(source, names, folder):
    import pandas as pd

    header = pd.read_csv(source, nrows=0).columns.tolist()
    print("columns:", header, flush=True)
    table = pd.read_csv(source, usecols=["painting", "language", "utterance"], dtype=str)
    kept = kept_captions(table, names)
    if kept.painting.nunique() < .95 * len(names):
        raise ValueError(f"Only {kept.painting.nunique()} of {len(names)} kept paintings have captions")
    kept.to_parquet(folder / "captions.parquet", index=False)
    return {"rows": len(kept), "paintings": int(kept.painting.nunique()), "all_rows": len(table),
            "per_language": kept.language.value_counts().to_dict(),
            "words": kept.caption.str.split().str.len().describe().round(2).to_dict()}


def embed(source, folder, spec):
    import numpy as np
    import pandas as pd
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    captions = pd.read_parquet(source)
    where = Path(snapshot_download(spec["model"], revision=spec["revision"], allow_patterns=list(spec["files"])))
    if sha(where / "model.safetensors") != spec["weights_sha256"]:
        raise ValueError("The sentence encoder differs from its pin")
    tokenizer = AutoTokenizer.from_pretrained(where)
    model = AutoModel.from_pretrained(where, torch_dtype=torch.float16, add_pooling_layer=False).eval().to("cuda")
    texts = [spec["prefix"] + c for c in captions.caption]
    order = np.argsort([len(t) for t in texts], kind="stable")[::-1]
    values = np.lib.format.open_memmap(folder / "values.npy", "w+", np.float16, (len(texts), spec["width"]))
    tick = time.time()
    with torch.inference_mode():
        for number, start in enumerate(range(0, len(order), spec["batch"])):
            rows = order[start:start + spec["batch"]]
            inputs = tokenizer([texts[i] for i in rows], padding=True, truncation=True, max_length=spec["max_length"],
                               return_tensors="pt").to("cuda")
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"][..., None].float()
            pooled = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)
            if not torch.isfinite(pooled).all():
                raise ValueError("Nonfinite caption embedding")
            values[rows] = pooled.half().cpu().numpy()
            if number % 500 == 0:
                print(f"{start + len(rows)}/{len(order)}, {(start + len(rows)) / (time.time() - tick):.0f} captions/s", flush=True)
    values.flush()
    captions[["painting", "language"]].to_parquet(folder / "index.parquet", index=False)
    return {"rows": len(texts), "seconds": time.time() - tick, "gpu": torch.cuda.get_device_name(),
            "captions_sha256": sha(source), "files": {n: sha(folder / n) for n in ("values.npy", "index.parquet")}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("export", "embed"))
    stage, out = p.parse_args().stage, Path(os.environ["MGPUX_OUTPUT_DIR"])
    store = Path("/art/captions")
    store.mkdir(exist_ok=True)
    if stage == "export":
        names = set((ROOT / "data/kept.txt").read_text(encoding="utf-8").split("\n")) - {""}
        result = export("/art/raw/artelingo_release_lite.csv", names, store)
        result["captions_sha256"] = sha(store / "captions.parquet")
    else:
        result = embed(store / "captions.parquet", out, config())
    (out / f"{stage}.json").write_text(json.dumps(result, indent=1))
    print("MGPUX_RESULT " + json.dumps(result), flush=True)
    if stage == "export":
        import modal

        modal.Volume.from_name("exp051-art").commit()


if __name__ == "__main__":
    main()
