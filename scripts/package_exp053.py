#!/usr/bin/env python3
"""EXP-053 January package: the private dataset folder with ``exp053_january.b64`` (code, config, training votes), one
mean caption embedding per external painting and language, and the sealed seven-look features of the train and
validation pictures. Nothing fitted across paintings is written. The same inputs give the same bytes.
"""

import argparse
import base64
import io
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import package_exp046 as p46  # noqa: E402
from deploy_exp053 import CAPTIONS, COUNTS, LOOKS, META, VOTES, allowed_member  # noqa: E402
from package_exp051 import seal  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

CONFIGS = [f"configs/{n}.json" for n in ("competition_track1", "e50_inference", "exp045", "exp046", "exp051", "exp052", "exp053")]
SOURCES = ("src/st3", "scripts/deploy_exp053.py")


def save_npz(path, **arrays):
    """An uncompressed npz with fixed dates."""
    from zipfile import ZipFile, ZipInfo

    with ZipFile(path, "w") as z:
        for name, value in arrays.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asanyarray(value), allow_pickle=False)
            z.writestr(ZipInfo(f"{name}.npy", (1980, 1, 1, 0, 0, 0)), buffer.getvalue())


def caption_file(args, names, languages):
    """One FP32 mean per painting and language, in the order of ``names``; a missing language is a zero row, count 0."""
    from st3.exp052_model import caption_means

    index = pd.read_parquet(args.captions / "index.parquet")
    means = caption_means(np.load(args.captions / "values.npy", mmap_mode="r"), index, names, languages)
    counts = index.groupby(["painting", "language"]).size().unstack(fill_value=0).reindex(index=names, columns=languages, fill_value=0)
    out = np.zeros((len(languages), len(names), next(iter(means.values()))[1].shape[1]), dtype=np.float32)
    for i, language in enumerate(languages):
        seen, values = means[language]
        if not np.array_equal(seen, np.flatnonzero(counts[language].to_numpy())):
            raise ValueError("The caption counts and means disagree")
        out[i, seen] = values
    np.save(args.output / CAPTIONS, out)
    counts.astype(int).rename_axis("painting").reset_index().to_csv(args.output / COUNTS, index=False, lineterminator="\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name, text in (("exp051", "the built EXP-051 dataset folder"), ("inner", "the EXP-051 inner folder with the votes"),
                       ("captions", "values.npy, index.parquet"), ("looks", "looks.npy"), ("v2-features", "the sealed V2 npz"),
                       ("exp046", "the unpacked EXP-046 package"), ("output", "new dataset folder")):
        p.add_argument(f"--{name}", type=Path, required=True, help=text)
    p.add_argument("--revision", default="HEAD")
    args = p.parse_args()
    cfg, cfg51, receipt51 = read(ROOT / "configs/exp053.json"), read(ROOT / "configs/exp051.json"), read(args.exp051.with_suffix(".json"))
    pins = cfg["inputs"]
    for path, digest in ((args.captions / "values.npy", pins["caption_values_sha256"]), (args.looks, pins["looks_sha256"]),
                         (args.captions / "index.parquet", pins["caption_index_sha256"]),
                         (args.v2_features, pins["v2_features_sha256"])):
        if sha(path) != digest:
            raise ValueError(f"{path} differs from its pin")
    source = subprocess.check_output(["git", "rev-parse", args.revision], cwd=ROOT, text=True).strip()
    names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", source, *SOURCES, *CONFIGS], cwd=ROOT, text=True).split()
    files = {f"runtime/{n}": p46.git_bytes(source, n) for n in names if n.endswith((".py", ".json"))}
    if not {f"runtime/{n}" for n in CONFIGS} <= set(files):
        raise ValueError("A config is not committed")
    for name in VOTES:
        files[name] = (args.inner / name).read_bytes()
        if p46.digest(files[name]) != read(args.inner / "inner.json")["files"][name]:
            raise ValueError(f"{name} differs from its receipt")
    refused = [n for n in files if not allowed_member(n)]
    if refused:
        raise ValueError(f"Not allowed in the package: {refused}")
    args.output.mkdir(parents=True)
    paintings = pd.read_csv(args.exp051 / "exp051_paintings.csv", dtype=str, keep_default_na=False).painting
    caption_file(args, pd.Index(paintings), cfg51["external"]["languages"])
    with np.load(args.v2_features, allow_pickle=False) as z:
        keys = z["keys"]
    looks = np.load(args.looks)
    if len(looks) != len(keys) or looks.dtype != np.float32:
        raise ValueError("The seven-look features do not match the sealed V2 order")
    save_npz(args.output / LOOKS, image_sha256=keys.astype(str), looks=looks)
    data = {n: sha(args.output / n) for n in (CAPTIONS, COUNTS, LOOKS)}
    meta = {"experiment": "EXP-053", "source": source, "row": "FRT", "contains_fitted_external_object": False,
            "config_sha256": p46.digest(files["runtime/configs/exp053.json"]), "ne_zip_sha256": receipt51["zip_sha256"],
            "abc_package_json_sha256": sha(args.exp046 / "january_package.json"), "external_files": receipt51["external_files"],
            "data_files": data, "files": {n: p46.digest(files[n]) for n in sorted(files)}}
    files[META] = p46.as_json(meta)
    packed, target = seal(files), args.output / "exp053_january.b64"
    target.write_bytes(base64.encodebytes(packed))
    receipt = {"zip_sha256": p46.digest(packed), "b64_sha256": sha(target), "zip_bytes": len(packed), "source": source,
               "package_json_sha256": p46.digest(files[META]), "members": len(files), "data_files": data,
               "ne_zip_sha256": receipt51["zip_sha256"], "abc_zip_sha256": receipt51["abc_zip_sha256"]}
    write(args.output.with_suffix(".json"), receipt)
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
