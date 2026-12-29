#!/usr/bin/env python3
"""EXP-051 data preparation in one CPU-only Modal container.

Downloads the two official files once into the private volume, resizes every annotated painting once, stores the
pictures in tar shards, checks them and deletes the ZIP. ``fields.csv`` leaves the machine; it has no emotion column.
The vote counts stay in the volume until the exclusion lists exist.
"""

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src/st3")]
from exp051_external import normalize_name  # noqa: E402

EMOTIONS = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"]
SHARD = 1000
_ZIP = {}


def smart_size(height, width, factor=32, low=4096, high=262144):
    """``qwen_vl_utils.smart_resize`` for the V2 settings."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio over 200")
    h, w = max(factor, round(height / factor) * factor), max(factor, round(width / factor) * factor)
    if h * w > high:
        beta = math.sqrt(height * width / high)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < low:
        beta = math.sqrt(low / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


def shrink(stream):
    """(JPEG bytes, stored size) of one picture."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(stream) as image:
        image = image.convert("RGB")
    h, w = smart_size(image.height, image.width)
    out = io.BytesIO()
    image.resize((w, h)).save(out, "JPEG", quality=95, subsampling=0)
    return out.getvalue(), (w, h)


def download(source, target):
    if target.is_file() and target.stat().st_size == source["bytes"]:
        return
    part = target.with_suffix(".part")
    subprocess.run(["curl", "-sSL", "--fail", "-C", "-", "--retry", "8", "--retry-all-errors", "--retry-delay", "20",
                    "-o", str(part), source["url"]], check=True)
    if part.stat().st_size != source["bytes"]:
        raise RuntimeError(f"{source['name']}: got {part.stat().st_size} bytes instead of {source['bytes']}; "
                           f"it starts with {part.open('rb').read(80)!r}")
    part.replace(target)


def members(archive):
    """{(style, file stem): member} of the pictures."""
    out = {}
    for name in archive.namelist():
        parts = name.split("/")
        if len(parts) >= 2 and name.lower().endswith((".jpg", ".jpeg", ".png")):
            out[parts[-2], parts[-1].rsplit(".", 1)[0]] = name
    return out


def read_annotations(path):
    """The label table. Some rows have empty cells: an empty split becomes ``none``; a row needs a painting and a style."""
    table = pd.read_csv(path, usecols=["art_style", "emotion", "language", "painting", "split"], dtype=str)
    empty = {c: int(n) for c, n in table.isna().sum().items()}
    table = table.dropna(subset=["painting", "art_style"])
    return table.assign(split=table.split.fillna("none"), language=table.language.fillna("none")), empty


def fields_of(annotations):
    """One row per painting and style: its original splits and annotation counts. No emotion is used."""
    return annotations.groupby(["painting", "art_style"]).agg(
        splits=("split", lambda s: "+".join(sorted(set(s)))),
        **{f"n_{l}": ("language", lambda s, l=l: int(s.eq(l).sum())) for l in ("english", "arabic", "chinese")}
    ).reset_index()


def catalogue(annotations, pictures):
    """``fields_of`` with a picture for every painting name (its first style that has one)."""
    rows = fields_of(annotations)
    loose = {(s, normalize_name(n)): m for (s, n), m in pictures.items()}
    rows["member"] = [pictures.get((s, p)) or loose.get((s, normalize_name(p))) for s, p in zip(rows.art_style, rows.painting)]
    found = rows.dropna(subset=["member"]).drop_duplicates("painting").sort_values("painting", ignore_index=True)
    return found.assign(id=range(len(found))), rows


def _open(path):
    _ZIP["zip"] = zipfile.ZipFile(path)


def _shard(job):
    target, rows = Path(job[0]), job[1]
    if target.with_suffix(".json").is_file():
        return json.loads(target.with_suffix(".json").read_text())
    good, bad, scratch = [], [], target.with_suffix(".tmp")
    with tarfile.open(scratch, "w") as tar:
        for number, member in rows:
            try:
                data, size = shrink(io.BytesIO(_ZIP["zip"].read(member)))
            except Exception as error:  # noqa: BLE001 - a broken picture is listed, not hidden
                bad.append([number, f"{type(error).__name__}: {str(error)[:80]}"])
                continue
            info = tarfile.TarInfo(f"{number:06d}.jpg")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            good.append([number, *size])
    scratch.replace(target)
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {"shard": target.name, "sha256": digest, "images": good, "failed": bad}
    target.with_suffix(".json").write_text(json.dumps(receipt))
    return receipt


def prepare(config, art, output, local, workers, commit, fetch=download, competition=()):
    source, tick = config["external"]["source"], time.time()
    for folder in (art / "raw", art / "images", output, local):
        folder.mkdir(parents=True, exist_ok=True)
    say = lambda text: print(f"[{time.time() - tick:6.0f} s] {text}", flush=True)  # noqa: E731
    say(f"free disk: {shutil.disk_usage(local).free / 1e9:.0f} GB")
    files = {}
    for kind in ("annotations", "images"):
        kept, copy = art / "raw" / source[kind]["name"], local / source[kind]["name"]
        if kept.is_file():
            shutil.copyfile(kept, copy)
        else:
            if shutil.disk_usage(local).free < 2 * source[kind]["bytes"]:
                raise RuntimeError("Not enough disk")
            fetch(source[kind], copy)
            shutil.copyfile(copy, kept)
            commit()
        if copy.stat().st_size != source[kind]["bytes"]:
            raise RuntimeError(f"{copy.name} is incomplete")
        files[kind] = copy
        say(f"{copy.name}: {copy.stat().st_size / 1e9:.2f} GB")
        if kind == "annotations":  # the split check does not wait for the pictures
            annotations, empty = read_annotations(copy)
            say(f"empty cells: {empty}")
            fields_of(annotations).to_csv(output / "annotated.csv", index=False)
            say(f"annotated.csv: {annotations.painting.nunique()} paintings")
    with zipfile.ZipFile(files["images"]) as archive:
        found, rows = catalogue(annotations, members(archive))
        copies = save_competition_copies(archive, competition, output / "competition_copies.tar")
    say(f"{copies} of {len(competition)} competition paintings are in the archive")
    say(f"{rows.painting.nunique()} annotated paintings, {len(found)} with a picture")
    jobs = [(str(art / f"images/shard_{s // SHARD:03d}.tar"), list(zip(part.id, part.member)))
            for s in range(0, len(found), SHARD) for part in [found.iloc[s:s + SHARD]]]
    receipts = []
    with ProcessPoolExecutor(workers, initializer=_open, initargs=(files["images"],)) as pool:
        for i, receipt in enumerate(pool.map(_shard, jobs), 1):
            receipts.append(receipt)
            if i % 10 == 0 or i == len(jobs):
                commit()
                say(f"shard {i}/{len(jobs)}")
    failed = [f for r in receipts for f in r["failed"]]
    stored = sum(len(r["images"]) for r in receipts)
    if stored + len(failed) != len(found) or len(failed) > .01 * len(found):
        raise RuntimeError(f"{stored} stored and {len(failed)} failed of {len(found)} pictures")
    found = found[~found.id.isin([f[0] for f in failed])]
    votes = annotations[annotations.emotion.isin(EMOTIONS) & annotations.painting.isin(set(found.painting))]
    votes.groupby(["painting", "language", "emotion"]).size().rename("votes").reset_index().to_csv(
        art / "votes.csv.gz", index=False)
    found.drop(columns="member").to_csv(output / "fields.csv", index=False)
    rows.loc[~rows.painting.isin(set(found.painting)), ["painting", "art_style"]].to_csv(output / "no_picture.csv", index=False)
    summary = {"annotated_paintings": int(rows.painting.nunique()), "stored": stored, "failed": failed,
               "shards": [{k: r[k] for k in ("shard", "sha256")} for r in receipts], "seconds": time.time() - tick,
               "annotation_rows": len(annotations), "competition_copies": copies, "empty_cells": empty, "rows_per_split": annotations.split.value_counts().to_dict()}
    (output / "prepare.json").write_text(json.dumps(summary, indent=1))
    shutil.copyfile(output / "fields.csv", art / "fields.csv")
    commit()
    (art / "raw" / source["images"]["name"]).unlink(missing_ok=True)  # every shard is stored
    commit()
    say("done; the ZIP is deleted")
    print("MGPUX_RESULT " + json.dumps({"stored": stored, "failed": len(failed)}), flush=True)


def save_competition_copies(archive, names, target):
    """The archive's own pictures of the given competition paintings, resized like the others, to check the copy."""
    wanted, saved = {normalize_name(n) for n in names}, set()
    with tarfile.open(target, "w") as tar:
        for (_, stem), member in sorted(members(archive).items()):
            key = normalize_name(stem)
            if key in wanted and key not in saved:
                data, _ = shrink(io.BytesIO(archive.read(member)))
                info = tarfile.TarInfo(f"{key}.jpg")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
                saved.add(key)
    return len(saved)


def volume_commit(names):
    def commit():
        import modal

        for name in names:
            modal.Volume.from_name(name).commit()
    return commit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--art", type=Path, default=Path("/art"))
    p.add_argument("--workers", type=int, default=os.cpu_count())
    a = p.parse_args()
    listed = Path(__file__).resolve().parents[1] / "data/competition_names.txt"
    prepare(json.loads((Path(__file__).resolve().parents[1] / "configs/exp051.json").read_text(encoding="utf-8")), a.art,
            Path(os.environ["MGPUX_OUTPUT_DIR"]), Path("/tmp/exp051"), a.workers, volume_commit(["exp051-art"]),
            competition=listed.read_text(encoding="utf-8").split("\n"))
