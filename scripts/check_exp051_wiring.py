#!/usr/bin/env python3
"""EXP-051 January wiring (Linux, CPU) with the program inside the package.

``replay``: train-only population, Development as the test list. The external set and the NE predictions must equal the
P2 run's train-only NE exactly. The fit of the external model is not bit-exact between machines or thread counts, so the
wiring checks put a given fitted model (``--fitted``) in the place of that one call; the program in the package has no
such option. ``reference``: train + val on the rehearsal list, with sealed features for the 85
Development pictures and the external features for the 200 external ones; gives the reference for the Kaggle rehearsal. ``rerun``: the
NE stage again on the features and C6 values that the Kaggle run exported.
"""

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_exp042 as r42  # noqa: E402
import run_exp045 as r45  # noqa: E402
import run_exp046 as r46  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import INPUT_COLUMNS, KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402
from st3.exp038_io import write_submission  # noqa: E402

TYPES = {k: str for k in KEYS}


def unpack(path, target):
    from hashlib import sha256

    content = base64.b64decode(b"".join(path.read_bytes().split()), validate=True)
    if sha256(content).hexdigest() != read(path.with_suffix(".json") if path.with_suffix(".json").is_file()
                                           else path.parent.with_suffix(".json"))["zip_sha256"]:
        raise ValueError(f"{path.name} differs from its receipt")
    with ZipFile(io.BytesIO(content)) as z:
        z.extractall(target)
    return target


def inference_folder(folder, inputs, features, c6, abc):
    """What the EXP-046 run leaves behind, from sealed values. ``features`` and ``abc`` are indexed by requested name."""
    folder.mkdir(parents=True)
    unique = inputs[["painting", "image"]].drop_duplicates()
    keys = [f"{i:064d}" for i in range(len(unique))]
    np.savez(folder / "features.npz", image_sha256=np.array(keys),
             **{n: f.loc[unique.painting].to_numpy() for n, f in features.items()})
    csv = folder / "st3_test.csv"
    inputs[INPUT_COLUMNS].to_csv(csv, index=False, lineterminator="\n")
    c6[submission.COLUMNS].to_csv(folder / "C6_trainval.csv", index=False, lineterminator="\n", float_format="%.6f")
    archive = write_submission(abc[submission.COLUMNS], inputs, folder / "abc", "st3_primary_submission")
    write(folder / "inference_receipt.json", {"image_sha256": dict(zip(unique.image, keys)), "input_sha256": sha(csv),
          "primary": archive.name, "archives": {archive.name: {"sha256": sha(archive)}}})
    languages = sorted({*inputs.language})
    grid = unique.merge(pd.DataFrame({"language": languages}), how="cross").sort_values(KEYS, ignore_index=True)
    grid = grid.merge(abc[submission.COLUMNS].rename(columns={"p_positive": "p_primary"}), on=KEYS, how="left").merge(
        c6[submission.COLUMNS], on=KEYS, how="left").fillna({"p_primary": .5, "p_positive": .5})
    grid[[*KEYS, "p_primary"]].assign(p_fallback=.5).to_csv(folder / "grid.csv", index=False, lineterminator="\n", float_format="%.6f")
    (folder / "grid_c6").mkdir()
    grid[submission.COLUMNS].to_csv(folder / "grid_c6/predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
    return archive


def child(fitted, known, arguments):
    """The packaged program with ``fit_external`` replaced by a stored model. For checks only."""
    script = Path(arguments[0])
    for name in [n for n in sys.modules if n.split(".")[0] == "st3" or n.startswith(("run_exp", "deploy_exp", "package_exp"))]:
        del sys.modules[name]  # this checkout's copies, imported at the top
    sys.path[:0] = [str(script.parents[1] / "src"), str(script.parent)]
    import deploy_exp051 as program

    if Path(program.__file__).resolve() != script.resolve() or not Path(program.model.__file__).is_relative_to(script.parents[1]):
        raise ValueError("The check must run the packaged program")

    class Stored(program.model.ExternalModel):
        """phi of the P2 run where a feature row is known: it was computed on Windows, and a difference of 1e-15 moves a
        head's sixth decimal."""

        def phi(self, features):
            out = super().phi(features)
            if known:
                with np.load(Path(known) / "competition_v2.npz") as z, np.load(Path(known) / "external_full/phi.npz") as p:
                    at = {n: i for i, n in enumerate(z["names"].tolist())}
                    rows = z["values"][[at[n] for n in p["names"].tolist()]]
                    table = {r.tobytes(): v for r, v in zip(rows, p["values"])}
                hits = [(i, table[r.tobytes()]) for i, r in enumerate(np.asarray(features, dtype=rows.dtype)) if r.tobytes() in table]
                if len(hits) != len(out) or max(np.abs(out[i] - v).max() for i, v in hits) > 1e-12:
                    raise ValueError("The stored phi does not belong to these features")
                for i, v in hits:
                    out[i] = v
            return out

    def stored(features, votes, cfg, languages):
        with np.load(fitted) as z:
            return Stored(tuple(languages), *(z[k] for k in ("weights", "intercepts", "mean", "sd"))), {
                l: {"penalty": 0, "stored_model": sha(Path(fitted))} for l in languages}

    program.model.fit_external = stored
    sys.argv = arguments
    program.main()


def deploy(args, package, abc_package, inference, archive, population, name):
    out, config = args.work / f"{name}_out", read(package / "runtime/configs/exp051.json")["january"]
    out.mkdir()
    shutil.copyfile(archive, out / config["fallback"])
    start = [sys.executable, "-u"] + ([str(Path(__file__).resolve()), "--child", str(args.fitted.resolve()), str(args.phi.resolve()) if args.phi else ""] if args.fitted else [])
    subprocess.run([*start, str(package / "runtime/scripts/deploy_exp051.py"), "--package", str(package),
                    "--external", str(args.package.parent), "--abc-package", str(abc_package), "--inference", str(inference),
                    "--test-csv", str(inference / "st3_test.csv"), "--output", str(out), "--work", str(args.work / f"{name}_work"),
                    "--grid", str(inference / "grid.csv"), "--grid-c6", str(inference / "grid_c6/predictions.csv"),
                    "--population", population, "--rehearsal"], check=True)
    return out, submission.validate_archive(out / f"rehearsal_{config['primary']}",
                                            pd.read_csv(inference / "st3_test.csv", dtype=str, keep_default_na=False))


def main():
    if sys.argv[1] == "--child":
        return child(sys.argv[2], sys.argv[3], sys.argv[4:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("replay", "reference", "rerun"))
    for name in ("package", "exp046", "bundles", "base", "overlay", "score", "c6-trainval", "rehearsal", "receipt", "work"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--audit", type=Path, help="rerun: the audit folder of the Kaggle run")
    p.add_argument("--phi", type=Path, help="replay: the run folder with competition_v2.npz and external_full/phi.npz")
    p.add_argument("--fitted", type=Path, help="A fitted external model (npz) in place of a new fit")
    args = p.parse_args()
    tick = time.time()
    args.work.mkdir(parents=True)
    package = unpack(args.package, args.work / "package")
    abc_package = unpack(args.exp046, args.work / "abc_package")
    if args.stage == "rerun":
        kept = read(args.audit / "inference_receipt.json")
        shutil.copytree(args.audit, args.work / "inference")
        grid = args.audit.parent / "exp046/st3_fullgrid_predictions.csv"
        shutil.copyfile(grid, args.work / "inference/grid.csv")
        out, frame = deploy(args, package, abc_package, args.work / "inference", args.audit.parent / "exp046" / kept["primary"],
                            "trainval", "rerun")
        shutil.copyfile(next(out.glob("rehearsal_*.zip")), args.receipt.with_name("rerun_NE.zip"))
        write(args.receipt, {"status": "PASS", "stage": "rerun", "seconds": time.time() - tick,
                             "receipt": read(out / "exp051_receipt.json")})
        print(args.receipt.with_name("rerun_NE.zip"))
        return 0
    ctx = r46.context(args.base, args.overlay, args.work / "ctx")
    sealed, dev = r42.features_for(ctx), r45.dev_pairs(ctx)
    names = (*plan46.ENCODERS, plan46.ARM)
    if args.stage == "replay":
        # The ABC train-only bundle takes the place of the R1 one; the package's pin follows.
        shutil.rmtree(abc_package / "k1/trainonly")
        shutil.copytree(args.bundles / "trainonly", abc_package / "k1/trainonly")
        stored = pd.read_csv(args.score / "development.csv", dtype=TYPES)
        inputs = dev[INPUT_COLUMNS].reset_index(drop=True)
        pick = lambda column: inputs[KEYS].merge(stored[[*KEYS, column]], on=KEYS, validate="one_to_one").rename(  # noqa: E731
            columns={column: "p_positive"})
        c6 = inputs[KEYS].merge(r45.archived_c6(ctx)[submission.COLUMNS], on=KEYS, validate="one_to_one")
        archive = inference_folder(args.work / "inference", inputs, {n: sealed[n] for n in names}, c6, pick("ABC"))
        out, frame = deploy(args, package, abc_package, args.work / "inference", archive, "trainonly", "replay")
        difference = np.abs(frame.p_positive.to_numpy() - pick("NE").p_positive.to_numpy())
        receipt = read(out / "exp051_receipt.json")
        research = read(args.score / "p2.json")
        checks = {"rows": len(frame), "rows_differing": int((difference > 0).sum()), "max_abs_difference": float(difference.max()),
                  "penalties": {l: [receipt["external_model"]["fit"][l]["penalty"], research["external"][l]["penalty"]]
                                for l in ("english", "arabic", "chinese")},
                  "development": r46.science.development_scores(r45.dev_gold(ctx), {"stored": pick("NE"), "this_run": frame[
                      submission.COLUMNS]}, ctx.config["test_like_excluded"]),
                  "scale": receipt["scale_choice"]["scale"], "found": receipt["evaluation_filter"]["found_by_name"],
                  "filter": receipt["evaluation_filter"]}
        passed = checks["found"] == 0 and (checks["rows_differing"] == 0 if args.fitted else True)
    else:
        alias = read(args.rehearsal / "rehearsal.json")["names"]
        inputs = pd.read_csv(args.rehearsal / "pairs.csv", dtype=str)[INPUT_COLUMNS]
        truth = pd.read_csv(args.rehearsal / "truth.csv", keep_default_na=False)
        paintings = pd.read_csv(args.package.parent / "exp051_paintings.csv", keep_default_na=False).painting
        at = pd.Index(paintings).get_indexer(truth.external)
        own = {"V2": np.load(args.package.parent / "exp051_v2.npy", mmap_mode="r")[at].astype(np.float32),
               "clip_large": np.load(args.package.parent / "exp051_clip.npy")[at]}
        features = {}
        for n in names:  # CLIP-B and SigLIP2 of the external pictures are stand-ins; only Development pairs are compared
            some = own.get(n, np.repeat(sealed[n].iloc[[0]].to_numpy(), len(truth), 0))
            features[n] = pd.concat([sealed[n].loc[list(alias)].rename(index=alias), pd.DataFrame(some, index=truth.painting)])
        c6 = pd.read_csv(args.c6_trainval, dtype=TYPES)[submission.COLUMNS].assign(painting=lambda t: t.painting.map(alias))
        c6 = inputs[KEYS].merge(c6, on=KEYS, how="left").fillna({"p_positive": .5})
        old = pd.read_csv(args.exp046.with_name("rehearsal_reference.csv"), dtype=TYPES)
        old["painting"] = old.painting.map(alias)
        abc = inputs[KEYS].merge(old, on=KEYS, how="left").fillna({"p_primary": .5}).rename(columns={"p_primary": "p_positive"})
        archive = inference_folder(args.work / "inference", inputs, features, c6, abc)
        out, frame = deploy(args, package, abc_package, args.work / "inference", archive, "trainval", "reference")
        back, removed = {v: k for k, v in alias.items()}, set(pd.read_csv(out / "removed_external_paintings.csv", keep_default_na=False).painting)
        table = old[KEYS].merge(frame.rename(columns={"p_positive": "p_NE"}), on=KEYS, validate="one_to_one")
        table = table.assign(p_primary=table.p_NE, p_fallback=old.p_primary, painting=table.painting.map(back))
        table[[*KEYS, "p_primary", "p_fallback"]].to_csv(args.receipt.with_name("rehearsal_reference.csv"), index=False,
                                                        lineterminator="\n", float_format="%.6f")
        checks = {"rows": len(table), "external_removed": len(removed), "all_200_removed": set(truth.external) <= removed,
                  "filter": read(out / "evaluation_filter.json")}
        passed = checks["all_200_removed"]
    seconds = read(out / "exp051_status.json")
    write(args.receipt, {"status": "PASS" if passed else "FAIL", "stage": args.stage, "checks": checks,
                         "fullgrid": seconds["fullgrid"], "stage_seconds": seconds["seconds"], "seconds": time.time() - tick,
                         "ne_receipt_sha256": sha(out / "exp051_receipt.json")})
    print(args.receipt.read_text())
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
