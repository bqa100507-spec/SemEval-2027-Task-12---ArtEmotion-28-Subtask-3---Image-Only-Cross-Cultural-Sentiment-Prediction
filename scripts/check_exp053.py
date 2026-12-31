#!/usr/bin/env python3
"""EXP-053 checks on Linux (CPU) with the programs inside the packages.

``replay``: train-only population, Development as the test list, the research external models of EXP-051/052: FRT must
equal the stored EXP-052 rows exactly. After the Kaggle rehearsal, all with the external models it fitted:
``reference``: train + val on the rehearsal list from sealed Development features (ABC and NE references come with it);
``rerun``: FRT again from the features the Kaggle run exported; ``development``: the train-only population on the
Kaggle Development features, for the Contrast bug check; ``refit``: like ``rerun``, but psi is fitted again here.

Only these checks replace a fit or the GPU job; the program in the package has no such option.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import check_exp051_wiring as w51  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import INPUT_COLUMNS, KEYS  # noqa: E402
from st3.exp036_io import read, sha, write  # noqa: E402

TYPES = {k: str for k in KEYS}
NE_OUTPUT = ("evaluation_filter.json", "removed_external_paintings.csv", "evaluation_paintings_checked.csv", "exp051_receipt.json",
             "external_model_after_filter.npz", "st3_fallback_ABC_submission.zip", "rehearsal_st3_primary_NE_submission.zip")


def child(plan_file, arguments):
    """The packaged program with the GPU job, and where asked the psi fit or the stored tables, replaced."""
    plan, script = read(Path(plan_file)), Path(arguments[0])
    for name in [n for n in sys.modules if n.split(".")[0] == "st3" or n.startswith(("run_exp", "deploy_exp", "package_exp", "check_exp"))]:
        del sys.modules[name]  # this checkout's copies, imported at the top
    sys.path[:0] = [str(script.parents[1] / "src"), str(script.parent)]
    import deploy_exp053 as program

    if Path(program.__file__).resolve() != script.resolve() or not Path(program.january.__file__).is_relative_to(script.parents[1]):
        raise ValueError("The check must run the packaged program")

    class Stored:
        def __init__(self, cfg, spec, paths, gate_paths, stored, sealed, work):
            with np.load(plan["looks"], allow_pickle=False) as z:
                table = dict(zip(z["image_sha256"].tolist(), z["looks"]))
            self.values = np.stack([table[program.sha(Path(p))] for p in paths])

        def result(self):
            return self.values, {"stored_looks": plan["looks"]}

        def stop(self):
            pass

    program.LiveLooks = Stored
    program.gate_pictures = lambda sealed, known, base, count: (sealed.index[:1], known.painting[:1].tolist(), [])
    if plan.get("psi"):
        program.january.fit_psi = lambda *a, **k: (*program.january.load_psi(plan["psi"]), {"stored_model": program.sha(Path(plan["psi"]))})
    if plan.get("tables"):  # phi and psi were computed on Windows; a difference of 1e-15 moves a sixth decimal
        real, folder = program.january.tables, Path(plan["tables"])

        def tables(v2, *models):
            phi, psi = real(v2, *models)
            with np.load(folder / "phi.npz") as z:
                known_phi = pd.DataFrame(z["values"], index=z["names"]).loc[v2.index]
            with np.load(folder / "psi.npz") as z:
                known = {k: pd.DataFrame(z[k], index=z["names"]).loc[v2.index] for k in psi}
            gaps = [float(np.abs(a.to_numpy() - b.to_numpy()).max()) for a, b in ((phi, known_phi), *((psi[k], known[k]) for k in psi))]
            print(f"largest difference of phi, mlp, text from the stored tables: {gaps}", flush=True)
            if max(gaps) > 1e-9:
                raise ValueError("The stored tables do not belong to these models")
            return known_phi, known

        program.january.tables = tables
    sys.argv = arguments
    program.main()


def deploy_ne(args, ne_args, package51, abc_package, inference, archive, population):
    if not args.ne_out:
        return w51.deploy(ne_args, package51, abc_package, inference, archive, population, "ne")
    out = shutil.copytree(args.ne_out, args.work / "ne_out")
    for name in ("exp053_status.json", "exp053_receipt.json", "psi_model_after_filter.npz", "exp053_test_looks.npz"):
        (out / name).unlink(missing_ok=True)
    return out, submission.validate_archive(out / "rehearsal_st3_primary_NE_submission.zip",
                                            pd.read_csv(inference / "st3_test.csv", dtype=str, keep_default_na=False))


def deploy_frt(args, package, abc_package, inference, images, out, population, plan, name, grid=True):
    if args.frt_out:
        inputs = pd.read_csv(inference / "st3_test.csv", dtype=str, keep_default_na=False)
        for file in args.frt_out.glob("*"):
            if file.is_file():
                shutil.copy2(file, out / file.name)
        return submission.validate_archive(out / "rehearsal_st3_primary_FRT_submission.zip", inputs), read(out / "exp053_receipt.json")
    path = args.work / f"{name}_plan.json"
    write(path, plan)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", str(path),
               str(package / "runtime/scripts/deploy_exp053.py"), "--package", str(package), "--data", str(args.package.parent),
               "--external", str(args.package51.parent), "--abc-package", str(abc_package), "--inference", str(inference),
               "--test-csv", str(inference / "st3_test.csv"), "--images", str(images), "--base", str(args.base), "--output", str(out),
               "--work", str(args.work / f"{name}_work"), "--population", population, "--workers", str(args.workers), "--rehearsal"]
    if grid:
        command += ["--grid-c6", str(inference / "grid_c6/predictions.csv")]
    subprocess.run(command, check=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    inputs = pd.read_csv(inference / "st3_test.csv", dtype=str, keep_default_na=False)
    return submission.validate_archive(out / "rehearsal_st3_primary_FRT_submission.zip", inputs), read(out / "exp053_receipt.json")


def fake_images(folder, inputs, contents):
    """Small distinct files: the check needs their hashes only. ``contents``: painting -> bytes."""
    hashes = {}
    for painting, image in inputs[["painting", "image"]].drop_duplicates().itertuples(index=False):
        path = folder / "images" / image
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents(painting))
        hashes[image] = sha(path)
    return hashes


def use_hashes(inference, hashes):
    """The stand-in picture keys of ``check_exp051_wiring.inference_folder`` become real file hashes."""
    receipt = read(inference / "inference_receipt.json")
    old = {k: name for name, k in receipt["image_sha256"].items()}
    with np.load(inference / "features.npz") as z:
        arrays = {n: z[n] for n in z.files}
    names = [old[k] for k in arrays["image_sha256"].tolist()]
    arrays["image_sha256"] = np.array([hashes[n] for n in names])
    np.savez(inference / "features.npz", **arrays)
    write(inference / "inference_receipt.json", receipt | {"image_sha256": hashes})
    return arrays["image_sha256"].tolist(), names


def sealed_looks(args):
    known = pd.read_csv(args.work / "abc_package/training_population.csv", dtype=str, keep_default_na=False)
    with np.load(args.package.parent / "exp053_looks.npz") as z:
        table = pd.DataFrame(z["looks"], index=z["image_sha256"].tolist())
    return pd.DataFrame(table.loc[known.image_sha256].to_numpy(), index=known.painting.to_numpy())


def largest(a, b):
    both = a.merge(b, on=KEYS, suffixes=("_a", "_b"), validate="one_to_one")
    gap = np.abs(both.p_positive_a - both.p_positive_b)
    return {"pairs": len(both), "rows_differing": int((gap > 0).sum()), "max_abs_difference": float(gap.max()), "mean_abs_difference": float(gap.mean())}


def train_only_package(args, abc_package):
    shutil.rmtree(abc_package / "k1/trainonly")
    shutil.copytree(args.bundles / "trainonly", abc_package / "k1/trainonly")


def main():
    if sys.argv[1] == "--child":
        return child(sys.argv[2], sys.argv[3:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("replay", "reference", "rerun", "development", "refit"))
    for name in ("package", "package51", "exp046", "bundles", "base", "overlay", "receipt", "work"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--score", type=Path, help="replay: the EXP-052 score folder")
    p.add_argument("--exp051-run", type=Path, help="replay: runs/exp051 with the research phi model")
    p.add_argument("--exp052-run", type=Path, help="replay: runs/exp052 with the research psi model")
    p.add_argument("--rehearsal", type=Path, help="reference: the rehearsal folder")
    p.add_argument("--c6-trainval", type=Path)
    p.add_argument("--kaggle", type=Path, help="the downloaded Kaggle output")
    p.add_argument("--ne-out", type=Path, help="reuse the NE output of an earlier run of the same stage")
    p.add_argument("--frt-out", type=Path, help="development: score the FRT output of an earlier run, no new fit")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    tick = time.time()
    args.work.mkdir(parents=True)
    package = w51.unpack(args.package, args.work / "package")
    (package / "export_manifest.json").unlink()  # the notebook reads it from the archive and never extracts it
    package51, abc_package = w51.unpack(args.package51, args.work / "package51"), w51.unpack(args.exp046, args.work / "abc_package")
    fitted = args.exp051_run / "external_full/model_NOT_FOR_SUBMISSION.npz" if args.stage == "replay" else args.kaggle / "external_model_after_filter.npz"
    ne_args = argparse.Namespace(work=args.work, package=args.package51, fitted=fitted, phi=args.exp051_run if args.stage == "replay" else None)
    psi = args.exp052_run / "external/model_NOT_FOR_SUBMISSION.npz" if args.stage == "replay" else args.kaggle / "psi_model_after_filter.npz"
    inference, images, looks = args.work / "inference", args.work / "pictures", args.work / "looks.npz"
    out = args.work / "ne_out"
    checks = {}
    if args.stage in ("replay", "reference"):
        ctx = w51.r46.context(args.base, args.overlay, args.work / "ctx")
        sealed, dev = w51.r42.features_for(ctx), w51.r45.dev_pairs(ctx)
        names = (*w51.plan46.ENCODERS, w51.plan46.ARM)
    if args.stage == "replay":
        train_only_package(args, abc_package)
        stored = pd.read_csv(args.score / "development.csv", dtype=TYPES)
        inputs = dev[INPUT_COLUMNS].reset_index(drop=True)
        pick = lambda column: inputs[KEYS].merge(stored[[*KEYS, column]], on=KEYS, validate="one_to_one").rename(  # noqa: E731
            columns={column: "p_positive"})
        c6 = inputs[KEYS].merge(w51.r45.archived_c6(ctx)[submission.COLUMNS], on=KEYS, validate="one_to_one")
        old = pd.read_csv(args.exp051_run / "score/development.csv", dtype=TYPES)
        abc = inputs[KEYS].merge(old[[*KEYS, "ABC"]], on=KEYS, validate="one_to_one").rename(columns={"ABC": "p_positive"})
        archive = w51.inference_folder(inference, inputs, {n: sealed[n] for n in names}, c6, abc)
        alias = {p: p for p in inputs.painting.unique()}
        out, ne = deploy_ne(args, ne_args, package51, abc_package, inference, archive, "trainonly")
        checks["NE"] = largest(ne, pick("NE"))
    elif args.stage == "reference":
        alias = read(args.rehearsal / "rehearsal.json")["names"]
        inputs = pd.read_csv(args.rehearsal / "pairs.csv", dtype=str)[INPUT_COLUMNS]
        truth = pd.read_csv(args.rehearsal / "truth.csv", keep_default_na=False)
        paintings = pd.read_csv(args.package51.parent / "exp051_paintings.csv", keep_default_na=False).painting
        at = pd.Index(paintings).get_indexer(truth.external)
        own = {"V2": np.load(args.package51.parent / "exp051_v2.npy", mmap_mode="r")[at].astype(np.float32),
               "clip_large": np.load(args.package51.parent / "exp051_clip.npy")[at]}
        features = {}
        for n in names:  # stand-ins for the external pictures; only Development pairs are compared
            some = own.get(n, np.repeat(sealed[n].iloc[[0]].to_numpy(), len(truth), 0))
            features[n] = pd.concat([sealed[n].loc[list(alias)].rename(index=alias), pd.DataFrame(some, index=truth.painting)])
        c6 = pd.read_csv(args.c6_trainval, dtype=TYPES)[submission.COLUMNS].assign(painting=lambda t: t.painting.map(alias))
        c6 = inputs[KEYS].merge(c6, on=KEYS, how="left").fillna({"p_positive": .5})
        old = pd.read_csv(args.exp046.with_name("rehearsal_reference.csv"), dtype=TYPES)
        old["painting"] = old.painting.map(alias)
        abc = inputs[KEYS].merge(old, on=KEYS, how="left").fillna({"p_primary": .5}).rename(columns={"p_primary": "p_positive"})
        archive = w51.inference_folder(inference, inputs, features, c6, abc)
        out, ne = deploy_ne(args, ne_args, package51, abc_package, inference, archive, "trainval")
    else:
        shutil.copytree(args.kaggle / "audit", inference)
        inputs = pd.read_csv(inference / "st3_test.csv", dtype=str, keep_default_na=False)
    if args.stage in ("replay", "reference"):
        order, names_in_order = use_hashes(inference, fake_images(images, inputs, lambda painting: painting.encode()))
        every, back = sealed_looks(args), {v: k for k, v in alias.items()}
        by_image = inputs[["painting", "image"]].drop_duplicates().set_index("image").painting
        stand_in = every.iloc[0].to_numpy()
        np.savez(looks, image_sha256=np.array(order), looks=np.stack([
            every.loc[back[by_image[i]]].to_numpy() if by_image[i] in back else stand_in for i in names_in_order]))
    else:
        order = read(inference / "inference_receipt.json")["image_sha256"]
        with np.load(args.kaggle / "exp053_test_looks.npz") as z:
            table = dict(zip(z["image_sha256"].tolist(), z["looks"]))
        # The original picture files are not in the export: stand-in files, with their hashes in every table.
        new = fake_images(images, inputs, lambda painting: painting.encode())
        swap = {order[i]: h for i, h in new.items()}
        with np.load(inference / "features.npz") as z:
            arrays = {n: z[n] for n in z.files}
        kept = [k for k in arrays["image_sha256"].tolist() if k in swap]
        if len(set(swap)) != len(set(new.values())):
            raise ValueError("Two test paintings share a picture")
        rows = [arrays["image_sha256"].tolist().index(k) for k in kept]
        np.savez(inference / "features.npz", image_sha256=np.array([swap[k] for k in kept]),
                 **{n: a[rows] for n, a in arrays.items() if n != "image_sha256"})
        np.savez(looks, image_sha256=np.array([swap[k] for k in kept]), looks=np.stack([table[k] for k in kept]))
        write(inference / "inference_receipt.json", read(inference / "inference_receipt.json") | {"image_sha256": new})
    if args.stage == "development":
        train_only_package(args, abc_package)
        shutil.copyfile(inference / "C6_trainonly.csv", inference / "C6_trainval.csv")
        receipt = read(inference / "inference_receipt.json")
        shutil.copyfile(args.kaggle / "exp046/st3_fullgrid_predictions.csv", inference / "grid.csv")
        out, _ = deploy_ne(args, ne_args, package51, abc_package, inference, args.kaggle / "exp046" / receipt["primary"], "trainonly")
    elif args.stage in ("rerun", "refit"):
        out.mkdir()
        for name in NE_OUTPUT:
            shutil.copyfile(args.kaggle / name, out / name)
        grid = pd.read_csv(args.kaggle / "st3_fullgrid_predictions.csv", dtype=TYPES, keep_default_na=False)
        grid.drop(columns="p_FRT").to_csv(out / "st3_fullgrid_predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
    plan = {"looks": str(looks.resolve()), "psi": None if args.stage == "refit" else str(psi.resolve())}
    if args.stage == "replay":
        tables = args.work / "tables"
        tables.mkdir()
        shutil.copyfile(args.exp051_run / "external_full/phi.npz", tables / "phi.npz")
        shutil.copyfile(args.exp052_run / "external/psi.npz", tables / "psi.npz")
        plan["tables"] = str(tables.resolve())
    population = "trainonly" if args.stage in ("replay", "development") else "trainval"
    frt, receipt = deploy_frt(args, package, abc_package, inference, images, out, population, plan, "frt")
    limits = read(package / "runtime/configs/exp053.json")["rehearsal"]["pass"]
    if args.stage == "replay":
        checks["FRT"] = largest(frt, pick("FRT"))
        passed = all(checks[k]["rows_differing"] == 0 and checks[k]["pairs"] == len(inputs) for k in ("NE", "FRT"))
    elif args.stage == "reference":
        table = old[KEYS].merge(frt.rename(columns={"p_positive": "p_FRT"}), on=KEYS, validate="one_to_one")
        table = table.merge(ne.rename(columns={"p_positive": "p_NE"}), on=KEYS, validate="one_to_one").merge(
            old.rename(columns={"p_primary": "p_ABC"})[[*KEYS, "p_ABC"]], on=KEYS, validate="one_to_one")
        table[[*KEYS, "p_FRT", "p_NE", "p_ABC"]].to_csv(args.receipt.with_suffix(".csv"), index=False, lineterminator="\n", float_format="%.6f")
        checks, passed = {"pairs": len(table)}, len(table) == len(old)
    elif args.stage == "development":
        ctx = w51.r46.context(args.base, args.overlay, args.work / "ctx")
        back = {v: k for k, v in read(args.rehearsal / "rehearsal.json")["names"].items()}
        gold = w51.r45.dev_gold(ctx)
        mine = frt[frt.painting.isin(back)]  # without the external paintings of the rehearsal
        mine = mine.assign(painting=mine.painting.map(back)).merge(gold[KEYS], on=KEYS, validate="one_to_one")[submission.COLUMNS]
        scores = w51.r46.science.development_scores(gold, {"FRT": mine}, ctx.config["test_like_excluded"])
        value = scores["FRT"]["full"]["cultural_contrast"]
        checks = {"pairs": len(mine), "development": scores, "contrast": value,
                  "difference": value - limits["development_contrast"]}
        passed = len(mine) == len(gold) and abs(checks["difference"]) <= limits["development_contrast_tolerance"]
    else:
        other = submission.validate_archive(args.kaggle / "rehearsal_st3_primary_FRT_submission.zip", inputs)
        checks = largest(frt, other)
        passed = args.stage == "refit" or checks["max_abs_difference"] <= limits["replay_max_abs_difference"]
    write(args.receipt, {"status": "PASS" if passed else "FAIL", "stage": args.stage, "checks": checks,
                         "choices": {b: {k: c[k] for k in ("phi", "psi")} for b, c in receipt["choices"].items()},
                         "stage_seconds": receipt["seconds"], "fullgrid": read(out / "exp053_status.json")["fullgrid"],
                         "seconds": time.time() - tick})
    print(args.receipt.read_text())
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
