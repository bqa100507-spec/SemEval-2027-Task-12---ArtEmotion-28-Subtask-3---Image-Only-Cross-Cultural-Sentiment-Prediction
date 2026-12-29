#!/usr/bin/env python3
"""EXP-051 rehearsal input and check. Never submit its output.

``pick``: 200 external paintings (names only). ``fetch``: their original pictures from the public Kaggle copy.
``build``: a fake test list with 70 of them under their own names, 70 renamed and 60 renamed and re-encoded, next to the
85 Development pictures as renamed PNG files. ``check``: the downloaded Kaggle output against the frozen limits.
"""

import argparse
import io
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from st3 import data, submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

DECOYS = ("English", "IsiXhosa", "Kazakh")


def settings():
    return read(ROOT / "configs/exp051.json")["january"]


def pick(args):
    spec = settings()["rehearsal"]
    table = pd.read_csv(args.table, keep_default_na=False)
    fields = pd.read_csv(args.fields, keep_default_na=False).set_index("id")
    kept = table[table.reason.eq("") & table.painting.map(str.isascii)]  # the picture files of other names differ
    if args.not_from:  # a repeated rehearsal needs paintings that did not shape the limit
        kept = kept[~kept.painting.isin(set(pd.read_csv(args.not_from, keep_default_na=False).painting))]
    chosen = kept.iloc[np.random.default_rng(spec["seed"]).choice(len(kept), spec["external_paintings"], replace=False)]
    kinds = [k for k, n in spec["kinds"].items() for _ in range(n)]
    args.output.mkdir(parents=True)
    pd.DataFrame({"painting": chosen.painting.to_numpy(), "style": fields.loc[chosen.id].art_style.to_numpy(),
                  "kind": kinds}).to_csv(args.output / "external.csv", index=False)


def fetch(args):
    from kaggle_exp048 import executable

    rows, folder = pd.read_csv(args.output / "external.csv", keep_default_na=False), args.output / "pictures"

    def one(row):
        target = folder / f"{row.Index:03d}"
        if not list(target.glob("*")):
            name = f"wikiart/wikiart/{row.style}/{row.painting}.jpg"
            subprocess.run([executable(), "datasets", "download", "kranant/wikiart-dataset", "-f", name, "-p", str(target)],
                           capture_output=True, timeout=300)
        return bool(list(target.glob("*")))

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(one, rows.itertuples()))
    print(f"{sum(got)} of {len(rows)} pictures", rows.painting[~np.array(got)].tolist()[:10])


def open_picture(folder):
    """The downloaded file; the CLI may wrap a single file in a ZIP."""
    from zipfile import ZipFile, is_zipfile

    path = next(f for f in folder.rglob("*") if f.is_file())
    if is_zipfile(path):
        with ZipFile(path) as z:
            return z.read(z.namelist()[0])
    return path.read_bytes()


def build(args):
    from PIL import Image

    from package_january_inputs import package
    from st3.exp038_io import artwork

    rng, spec = np.random.default_rng(settings()["rehearsal"]["seed"] + 1), settings()["rehearsal"]
    rows = pd.read_csv(args.output / "external.csv", keep_default_na=False)
    manifest, dev = read(args.base / "exp037_manifest.json"), data.read_dev_input(args.base)
    names = {p: f"rehearsal_{i:03d}" for i, p in enumerate(sorted(dev.painting.unique()))}
    languages, pairs, truth = sorted(dev.language.unique()), [], []
    with tempfile.TemporaryDirectory() as scratch:
        images = Path(scratch) / "images/rehearsal"
        images.mkdir(parents=True)
        for painting, image in dev[["painting", "image"]].drop_duplicates().itertuples(index=False):
            with Image.open(artwork(args.base, manifest, image)[0]) as source:
                source.convert("RGB").save(images / f"{names[painting]}.png")
        for i, row in rows.iterrows():
            content = open_picture(args.output / f"pictures/{i:03d}")
            name = row.painting if row.kind == "same_name" else f"unknown_{i:03d}"
            if row.kind == "renamed_reencoded":
                with Image.open(io.BytesIO(content)) as source:
                    small = source.convert("RGB").resize([max(28, round(s * .75)) for s in source.size], Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                small.save(buffer, "JPEG", quality=60)
                content = buffer.getvalue()
            (images / f"{name}.jpg").write_bytes(content)
            truth.append({"painting": name, "external": row.painting, "kind": row.kind})
            for language in rng.choice(languages, 3, replace=False):
                pairs.append({"painting": name, "language": str(language), "image": f"rehearsal/{name}.jpg"})
        real = dev[KEYS].assign(painting=dev.painting.map(names))
        real["image"] = "rehearsal/" + real.painting + ".png"
        decoys = pd.DataFrame([{"painting": p, "language": l, "image": f"rehearsal/{p}.png"}
                               for p in list(names.values())[::7] for l in DECOYS])
        frame = pd.concat([real, pd.DataFrame(pairs), decoys]).drop_duplicates(KEYS).sample(frac=1., random_state=spec["seed"])
        csv = Path(scratch) / "st3_test.csv"
        frame[data.INPUT_COLUMNS].to_csv(csv, index=False, lineterminator="\n")
        receipt = package(csv, scratch, args.output / "january_inputs.zip")
        frame.to_csv(args.output / "pairs.csv", index=False, lineterminator="\n")
    pd.DataFrame(truth).to_csv(args.output / "truth.csv", index=False)
    write(args.output / "rehearsal.json", receipt | {"names": names, "submit": False})
    print(json.dumps(receipt, indent=1))


def largest(a, b):
    both = a.merge(b, on=KEYS, suffixes=("_a", "_b"), validate="one_to_one")
    return len(both), float((both.p_positive_a - both.p_positive_b).abs().max())


def check(args):
    """``--reference``: painting, language, p_primary, p_fallback of the Development pairs; ``--replay``: the NE ZIP that
    ``deploy_exp051`` writes on Linux from the features exported by the Kaggle run."""
    spec, folder = settings(), args.downloads
    rule = spec["rehearsal"]["pass"]
    pairs = pd.read_csv(args.output / "pairs.csv", dtype=str)[data.INPUT_COLUMNS]
    names, truth = read(args.output / "rehearsal.json")["names"], pd.read_csv(args.output / "truth.csv", keep_default_na=False)
    status, receipt = read(folder / "exp051_status.json"), read(folder / "exp051_receipt.json")
    found = pd.read_csv(folder / "evaluation_paintings_checked.csv", keep_default_na=False)
    removed = set(pd.read_csv(folder / "removed_external_paintings.csv", keep_default_na=False).painting)
    hit = truth.merge(found, on="painting", validate="one_to_one")
    ne = submission.validate_archive(folder / f"rehearsal_{spec['primary']}", pairs)
    abc = submission.validate_archive(folder / spec["fallback"], pairs)
    reference = pd.read_csv(args.reference, dtype={k: str for k in KEYS})
    reference["painting"] = reference.painting.map(names)
    out = {}
    for name, mine, column in (("primary", ne, "p_primary"), ("fallback", abc, "p_fallback")):
        count, gap = largest(mine, reference[KEYS].assign(p_positive=reference[column]))
        out[name] = {"pairs": count, "max_abs_difference": gap,
                     "passed": count == len(reference) and gap <= rule[f"{name}_max_abs_difference"]}
    count, gap = largest(ne, submission.validate_archive(args.replay, pairs))
    out["replay"] = {"pairs": count, "max_abs_difference": gap, "passed": count == len(pairs) and gap <= rule["replay_max_abs_difference"]}
    grid = pd.read_csv(folder / spec["fullgrid"], dtype={k: str for k in KEYS}, keep_default_na=False)
    out["grid"] = {"rows": len(grid), "columns": list(grid), "passed": status["fullgrid"]["state"] == "COMPLETE"
                   and len(grid) == 25 * pairs.painting.nunique() and {"p_NE", "p_ABC", "p_primary"} <= set(grid)}
    by_kind = {k: {"by_name": int(g.by_name.sum()), "by_image": int(g.by_image.sum()), "of": len(g)} for k, g in hit.groupby("kind")}
    missed = hit[~hit.by_name & ~hit.by_image].external.tolist()
    out["filter"] = {"kinds": by_kind, "missed": missed, "not_removed": sorted(set(truth.external) - removed),
                     "development_pictures_matched": int((found.painting.isin(names.values()) & (found.by_name | found.by_image)).sum()),
                     "passed": not missed and set(truth.external) <= removed}
    hours = args.hours
    out["time"] = {"hours": hours, "external_fit_seconds": receipt["seconds"]["external_fit"], "passed": hours <= rule["maximum_hours"]}
    out["labels"] = {"passed": status["state"] == "COMPLETE" and status["rehearsal"] is True and receipt["rehearsal"] is True
                     and all(sha(folder / a["file"]) == a["sha256"] for a in receipt["archives"].values())}
    out["verdict"] = "REHEARSAL_PASS" if all(v["passed"] for v in out.values()) else "REHEARSAL_FAIL"
    write(args.output / "rehearsal_check.json", out)
    print(json.dumps(out, indent=1))
    return 0 if out["verdict"] == "REHEARSAL_PASS" else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("pick", "fetch", "build", "check"))
    p.add_argument("--output", type=Path, required=True, help="The rehearsal folder")
    for option in ("table", "fields", "base", "downloads", "reference", "replay", "not-from"):
        p.add_argument(f"--{option}", type=Path)
    p.add_argument("--hours", type=float)
    a = p.parse_args()
    sys.exit(globals()[a.command](a))
