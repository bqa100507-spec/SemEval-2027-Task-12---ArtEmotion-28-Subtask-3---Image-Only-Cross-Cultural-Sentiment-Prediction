#!/usr/bin/env python3
"""Turn the official test release into an upload-safe private Kaggle dataset ZIP (run on 10 January).

Input: the official ``st3_test.csv`` and the folder that holds ``images/``. Output: ``january_inputs.zip`` with
``st3_test.csv``, ``artwork/<sha256>.<ext>`` and ``january_inputs.json`` (official image name -> stored file, all
hashes). Official artwork names can hold characters or cases that Kaggle rejects; the notebook restores the official
names from the mapping. Only images listed in the CSV are packed. Nothing is uploaded.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from st3.e50_inference import read_input, safe_image_path  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def package(test_csv, images_root, output):
    output = Path(output)
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    inputs = read_input(Path(test_csv), read(ROOT / "configs/e50_inference.json")["official_languages"])
    images, files, sources = {}, {}, {}
    for name in sorted(inputs.image.unique()):
        path = safe_image_path(Path(images_root), name)
        digest = sha(path)
        suffix = path.suffix.lower() if path.suffix.lower() in SUFFIXES else ".img"
        stored = next((f for f, d in files.items() if d == digest), f"artwork/{digest}{suffix}")
        images[name], files[stored], sources[stored] = stored, digest, path
    content = Path(test_csv).read_bytes()
    meta = {"test_sha256": hashlib.sha256(content).hexdigest(), "pairs": len(inputs),
            "paintings": int(inputs.painting.nunique()), "images": images, "files": files}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_STORED) as archive:
        archive.writestr("st3_test.csv", content)
        archive.writestr("january_inputs.json", json.dumps(meta, indent=1, ensure_ascii=True))
        for stored, path in sorted(sources.items()):
            archive.write(path, stored)
    return {"zip": str(output), "zip_sha256": sha(output), "test_sha256": meta["test_sha256"],
            "pairs": meta["pairs"], "paintings": meta["paintings"], "image_files": len(files)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--images-root", type=Path, required=True, help="The folder that holds images/")
    parser.add_argument("--output", type=Path, required=True, help="january_inputs.zip")
    args = parser.parse_args()
    print(json.dumps(package(args.test_csv, args.images_root, args.output), indent=1))
