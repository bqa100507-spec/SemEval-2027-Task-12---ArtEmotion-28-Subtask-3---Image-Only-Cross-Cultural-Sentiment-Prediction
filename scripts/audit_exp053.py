#!/usr/bin/env python3
"""Separate CPU audit of EXP-053 (own formulas; Linux with pyarrow for ``package``).

``package``: the member list, every runtime file against Git, the training votes counted again from the annotations, the
caption means of a sample computed again from single captions, the seven-look feature from the raw EXP-050 looks, and
the frozen EXP-046 and EXP-051 artefacts. ``run``: the output of a Kaggle run: psi and phi were fitted on exactly the
paintings that the filter kept (their centres and the caption ridge prove it), the filter list, the ZIPs and the grid.
"""

import argparse
import base64
import hashlib
import io
import json
import math
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ZIPS = {"exp046/handoff/exp046_january.b64": "c21ccbb59395f178f2f48942b2534013214203140bfedadca0beaf7bd9400733",
        "exp051/january/exp051_january/exp051_january.b64": "b0f39171f068600df42b18221fe68642b49962aa6725376800d77201399d1dca"}
LANGUAGES, KEYS = ("english", "arabic", "chinese"), ["painting", "language"]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Audit:
    def __init__(self):
        self.checks = {}

    def require(self, name, value, note=None):
        self.checks[name] = {"passed": bool(value)} | ({"value": note} if note is not None else {})
        print("PASS" if value else "FAIL", name, note if note is not None else "", flush=True)

    def finish(self, path):
        verdict = "PASS" if all(c["passed"] for c in self.checks.values()) else "FAIL"
        path.write_text(json.dumps({"verdict": verdict, "checks": self.checks}, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(verdict)
        return 0 if verdict == "PASS" else 1


def unpacked(path):
    content = base64.b64decode(b"".join(Path(path).read_bytes().split()), validate=True)
    return hashlib.sha256(content).hexdigest(), zipfile.ZipFile(io.BytesIO(content))


def package(a, audit):
    folder = a.runs / "exp053/january/exp053_january"
    digest, z = unpacked(folder / "exp053_january.b64")
    receipt = json.loads(folder.with_suffix(".json").read_text())
    notebook = (ROOT / "notebooks/ST3_January_EXP053_Kaggle.ipynb").read_text(encoding="utf-8")
    audit.require("package hash in receipt and notebook", digest == receipt["zip_sha256"] and digest in notebook, digest)
    meta = json.loads(z.read("exp053_january_package.json"))
    names = set(z.namelist()) - {"exp053_january_package.json", "export_manifest.json"}
    audit.require("members are the listed ones", names == set(meta["files"]) and
                  all(hashlib.sha256(z.read(n)).hexdigest() == d for n, d in meta["files"].items()), len(names))
    other = sorted(n for n in names if not n.startswith("runtime/"))
    audit.require("besides code and config only the training votes", other == ["trainonly_votes.csv", "trainval_votes.csv"], other)
    audit.require("code and JSON config only in the runtime", all(n.endswith((".py", ".json")) for n in names - set(other)))
    big = [n for n in names if n.endswith(".json") and len(z.read(n)) > 40000]
    audit.require("no large JSON that could hold fitted numbers", not big, big)
    git = json.loads(a.git.read_text())  # {runtime name: SHA-256 of the blob at the package's revision}, written on Windows
    audit.require("runtime equals Git at the package revision", git["revision"] == meta["source"] and
                  {n: d for n, d in meta["files"].items() if n.startswith("runtime/")} == {f"runtime/{n}": d for n, d in git["files"].items()})
    audit.require("dataset folder holds nothing else", {p.name for p in folder.iterdir()} - {"dataset-metadata.json"}
                  == {"exp053_january.b64", *meta["data_files"]} and all(sha(folder / n) == d for n, d in meta["data_files"].items()))
    for name, want in ZIPS.items():
        audit.require(f"frozen: {name}", unpacked(a.runs / name)[0] == want and want in notebook)
    with np.load(folder / "exp053_looks.npz") as f:
        arrays = {n: f[n] for n in f.files}
    audit.require("looks file: keys and unit rows only", sorted(arrays) == ["image_sha256", "looks"] and arrays["looks"].shape == (1656, 4096)
                  and np.abs(np.linalg.norm(arrays["looks"], axis=1) - 1).max() < 1e-5)
    known = pd.read_csv(io.BytesIO(unpacked(a.runs / "exp046/handoff/exp046_january.b64")[1].read("training_population.csv")), dtype=str,
                        keep_default_na=False)
    audit.require("looks belong to the 1,656 train and validation pictures", set(known.image_sha256) == set(arrays["image_sha256"].tolist()))
    if a.views:
        parts, order = [], json.loads(next(a.views.rglob("keys.json")).read_text())
        where = next(a.views.rglob("flip_00000.npy")).parent
        for look in ("original", "flip", "top_left", "top_right", "bottom_left", "bottom_right", "centre"):
            block = np.concatenate([np.load(f)[:, -2] if look == "original" else np.load(f) for f in sorted(where.glob(f"{look}_0*.npy"))])
            parts.append(block.astype(np.float64))
        mean = sum(parts) / 7
        mean /= np.sqrt((mean ** 2).sum(1, keepdims=True))
        mine = mean[pd.Index(order).get_indexer(arrays["image_sha256"])]
        gap = float(np.abs(mine - arrays["looks"]).max())
        audit.require("seven-look feature from the raw looks", order and gap < 1e-6, gap)
    counts = pd.read_csv(folder / "exp053_captions.csv", keep_default_na=False)
    paintings = pd.read_csv(a.runs / "exp051/january/exp051_january/exp051_paintings.csv", keep_default_na=False).painting
    means = np.load(folder / "exp053_captions.npy", mmap_mode="r")
    audit.require("one caption row per external painting and language", counts.painting.tolist() == paintings.tolist()
                  and means.shape == (3, 69514, 768) and means.dtype == np.float32)
    index = pd.read_parquet(a.runs / "exp052/modal/embed/0/index.parquet")
    values = np.load(a.runs / "exp052/modal/embed/0/values.npy", mmap_mode="r")
    tally = index.groupby(KEYS).size()
    listed = counts.melt("painting", var_name="language", value_name="n").set_index(KEYS).n
    listed = listed[listed.gt(0)]
    audit.require("caption counts", len(tally) == len(listed) and listed.reindex(tally.index).eq(tally).all(), int(tally.sum()))
    audit.require("no caption row for a missing language", all(not means[i][counts[l].eq(0).to_numpy()].any() for i, l in enumerate(LANGUAGES)))
    some, gap = np.random.default_rng(1).choice(len(counts), 400, replace=False), 0.
    rows = index.assign(at=np.arange(len(index)))
    rows = rows[rows.painting.isin(set(counts.painting.iloc[some]))].groupby(KEYS)["at"].apply(list)
    for p in some:
        for i, language in enumerate(LANGUAGES):
            at = rows.get((counts.painting[p], language))
            if at is not None:
                gap = max(gap, float(np.abs(np.asarray(values[at], dtype=np.float64).mean(0) - means[i, p]).max()))
    audit.require("caption means of 400 paintings", gap < 1e-6, gap)
    inner = json.loads((a.runs / "exp051/january/inner/inner.json").read_text())["files"]
    audit.require("training votes are those of the EXP-051 package", all(
        meta["files"][n] == inner[n] == hashlib.sha256(unpacked(a.runs / "exp051/january/exp051_january/exp051_january.b64")[1].read(n)).hexdigest()
        for n in other))


def simple(name):
    try:
        name = name.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    name = re.sub(r"(?i)\.(jpe?g|png|webp)$", "", name.split("/")[-1])
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", re.sub(r"\(\d+\)\s*$", "", name))


def table_of(path):
    with zipfile.ZipFile(path) as z:
        return pd.read_csv(io.BytesIO(z.read("predictions.csv")), dtype={k: str for k in KEYS}, keep_default_na=False)


def run(a, audit):
    from audit_exp052 import text_again

    k, folder51, folder53 = a.kaggle, a.runs / "exp051/january/exp051_january", a.runs / "exp053/january/exp053_january"
    receipt, status = (json.loads((k / f"exp053_{n}.json").read_text()) for n in ("receipt", "status"))
    names = pd.read_csv(folder51 / "exp051_paintings.csv", dtype=str, keep_default_na=False).painting.to_numpy(dtype=str)
    removed = set(pd.read_csv(k / "removed_external_paintings.csv", dtype=str, keep_default_na=False).painting)
    pairs = pd.read_csv(k / "audit/st3_test.csv", dtype=str, keep_default_na=False)
    keep = np.array([n not in removed for n in names])
    blocked = {simple(x) for x in (*pairs.painting, *pairs.image)} - {""}
    audit.require("no kept external painting has a test name", not blocked & {simple(n) for n in names[keep]}, int(keep.sum()))
    clip = np.load(folder51 / "exp051_clip.npy").astype(np.float64)
    clip /= np.linalg.norm(clip, axis=1, keepdims=True)
    with np.load(k / "audit/features.npz") as z:
        features = {n: z[n] for n in z.files}
    test = features["clip_large"].astype(np.float64)
    test /= np.linalg.norm(test, axis=1, keepdims=True)
    top = float((clip[keep] @ test.T).max())
    audit.require("no kept external painting is within 0.85 of a test picture", top < .85, top)
    audit.require("psi was fitted on the kept number of paintings", receipt["psi_model"]["fit"]["paintings"] == int(keep.sum()))
    audit.require("labels", receipt["psi_model"]["label"] == "EVALUATION_DAY" and receipt["psi_model"]["fitted_after_evaluation_filter"]
                  and sha(k / "psi_model_after_filter.npz") == receipt["psi_model"]["model_sha256"]
                  and sha(k / "external_model_after_filter.npz") == receipt["phi_model_sha256"])
    rows = np.flatnonzero(keep)
    rows = rows[np.argsort(names[rows], kind="stable")]
    x = np.load(folder51 / "exp051_v2.npy", mmap_mode="r")
    everything = np.asarray(x, dtype=np.float32)
    kept = everything[rows]
    with np.load(k / "psi_model_after_filter.npz") as z:
        m = {n: z[n].astype(np.float64) for n in z.files}
    with np.load(k / "external_model_after_filter.npz") as z:
        phi = {n: z[n] for n in z.files}

    def mean_of(function, values):
        total = 0.
        for s in range(0, len(values), 4096):
            total = total + function(values[s:s + 4096].astype(np.float64)).sum(0)
        return total / len(values)

    def hidden(v):
        from scipy.special import erf

        parts = [v @ (64 * m[f"net{i}_w1"].T) + m[f"net{i}_b1"] for i in range(3)]
        return np.hstack([t * .5 * (1 + erf(t / math.sqrt(2))) for t in parts])

    dropped = everything[~keep]
    for label, function, centre in (
            ("psi-text", lambda v: v @ m["text_weights"].T + m["text_intercept"], 0.),
            ("psi-mlp", hidden, m["pca_mean"]),
            ("phi", lambda v: np.hstack([v @ w.T + b for w, b in zip(phi["weights"], phi["intercepts"])]), phi["mean"])):
        mine = mean_of(function, kept)
        gap = float(np.abs(mine - centre).max())
        every = (mine * len(kept) + mean_of(function, dropped) * len(dropped)) / len(everything)
        other = float(np.abs(every - centre).max())
        audit.require(f"{label} is centred on the kept paintings and not on all", gap < 1e-5 and other > 5 * gap, [gap, other])
    del dropped, everything
    held = np.zeros(len(kept), bool)
    held[np.random.default_rng(205104).permutation(len(kept))[:round(.2 * len(kept))]] = True
    counts = pd.read_csv(folder53 / "exp053_captions.csv", keep_default_na=False)
    captions, language = np.load(folder53 / "exp053_captions.npy", mmap_mode="r"), "english"
    seen = np.flatnonzero(counts[language].to_numpy()[rows] > 0)
    fit = receipt["psi_model"]["fit"]["text"][language]
    w, b, r2 = text_again(kept, seen, np.asarray(captions[0][rows[seen]], dtype=np.float64), fit["penalty"], 32, held)
    probe = kept[::97].astype(np.float64)
    mine, theirs = probe @ w, probe @ m["text_weights"][:32].T
    gap = float(np.abs((mine - mine.mean(0)) - (theirs - theirs.mean(0))).max())
    audit.require("psi-text (English) fitted again on the kept captions", gap < 1e-4 and abs(r2 - fit["held_out_r2"][f"{fit['penalty']:g}"]) < 1e-6, [gap, r2])
    test_rows = pairs[KEYS].sort_values(KEYS, ignore_index=True)
    frames = {n: table_of(k / f) for n, f in (("FRT", "rehearsal_st3_primary_FRT_submission.zip" if receipt["rehearsal"] else "st3_primary_FRT_submission.zip"),
              ("NE", ("rehearsal_" if receipt["rehearsal"] else "") + "st3_primary_NE_submission.zip"), ("ABC", "st3_fallback_ABC_submission.zip"))}
    grid = pd.read_csv(k / "st3_fullgrid_predictions.csv", dtype={c: str for c in KEYS}, keep_default_na=False)
    official = set(grid.language)
    votes = pd.read_csv(io.BytesIO(unpacked(folder53 / "exp053_january.b64")[1].read("trainval_votes.csv")), keep_default_na=False)
    enough = votes[votes.drop(columns=KEYS).sum(axis=1).ge(5)]
    audit.require("grid: the languages with a pair of five or more votes", official == set(enough.language), len(official))
    for name, frame in frames.items():
        frame = frame.sort_values(KEYS, ignore_index=True)
        same = frame.merge(grid, on=KEYS, how="left", validate="one_to_one")
        outside = ~same.language.isin(official)  # decoy pairs of the rehearsal: the grid holds the 25 trained languages
        audit.require(f"{name}: one valid value per requested pair, equal to the grid", frame[KEYS].equals(test_rows)
                      and frame.p_positive.between(0, 1, inclusive="neither").all()
                      and same[f"p_{name}"].isna().equals(outside)
                      and np.array_equal(same.p_positive[~outside], same[f"p_{name}"][~outside]), [len(frame), int(outside.sum())])
    audit.require("grid: p_primary is NE, p_fallback is ABC, complete", grid.p_primary.equals(grid.p_NE) and grid.p_fallback.equals(grid.p_ABC)
                  and len(grid) == 25 * pairs.painting.nunique() and not grid.duplicated(KEYS).any() and not grid.isna().any().any(), len(grid))
    audit.require("receipt hashes of the three ZIPs", all(sha(k / f["file"]) == f["sha256"] for f in receipt["archives"].values())
                  and all(sha(k / f["file"]) == f["sha256"] for f in status["valid"].values()) and len(status["valid"]) == 3)
    with np.load(k / "exp053_test_looks.npz") as z:
        cosine = (z["looks"].astype(np.float64) * features["V2"].astype(np.float64)).sum(1)
        audit.require("seven-look features belong to the test pictures", z["image_sha256"].tolist() == features["image_sha256"].tolist()
                      and cosine.min() > .8, float(cosine.min()))
    audit.require("live gates", all(g["max_abs_difference"] <= .001 for g in receipt["gates"].values()), receipt["gates"])


def git_files(a, _):
    """Windows only: SHA-256 of the runtime blobs at the package revision."""
    import subprocess

    revision = json.loads((a.runs / "exp053/january/exp053_january.json").read_text())["source"]
    listed = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", revision, "src/st3", "scripts/deploy_exp053.py", *[
        f"configs/{n}.json" for n in ("competition_track1", "e50_inference", "exp045", "exp046", "exp051", "exp052", "exp053")]], cwd=ROOT, text=True).split()
    a.git.write_text(json.dumps({"revision": revision, "files": {n: hashlib.sha256(subprocess.check_output(
        ["git", "show", f"{revision}:{n}"], cwd=ROOT)).hexdigest() for n in listed if n.endswith((".py", ".json"))}}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("git", "package", "run"))
    p.add_argument("--runs", type=Path, default=ROOT.parents[1])
    p.add_argument("--git", type=Path, help="file written by the command git")
    p.add_argument("--views", type=Path, help="raw EXP-050 looks")
    p.add_argument("--kaggle", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.command == "git":
        sys.exit(git_files(args, None))
    checks = Audit()
    globals()[args.command](args, checks)
    sys.exit(checks.finish(args.output))
