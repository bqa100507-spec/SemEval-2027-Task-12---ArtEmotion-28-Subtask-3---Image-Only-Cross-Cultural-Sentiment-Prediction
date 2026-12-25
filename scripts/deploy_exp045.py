#!/usr/bin/env python3
"""EXP-045 January path: raw images and a pair list in, two submission ZIPs out.

``infer`` reads the official ``st3_test.csv`` (any pair list, decoys included, in any order) and an images folder, and
the EXP-045 January package (``exp045_january``: both K1 bundles, the C6-4B adapters, the training population). It

1. checks every package hash and that no requested painting or image is in the training population;
2. extracts the three Fixed Ridge features (CLIP-B, SigLIP2-B, CLIP-L) with the Track 1 workers in their pinned
   Transformers overlays, and V2 (Qwen3-VL-Embedding-8B) split over two GPUs, images in name order, batches of 4;
3. runs C6-4B with ``run_exp037.py infer``, one bundle per GPU;
4. applies K1 (heads, mix, neighbourhood correction) and round6(0.80 K1 + 0.20 C6-4B);
5. writes ``st3_primary_submission.zip`` (train+val refit) and ``st3_fallback_submission.zip`` (train-only, the
   EXP-044 R1 system), both validated and byte-deterministic, and ``inference_receipt.json``.

``january`` is the notebook's entry point: Validate (package, base, test files, population), ``infer``, Submission
validation, Export to ``/kaggle/working``, then Full grid: ``st3_fullgrid_predictions.csv`` with both systems on every
evaluation painting x every trained language, for ST2. The grid starts after both ZIPs are exported and cannot change
them; its failure is recorded and leaves the submissions valid. Only artwork pixels and the target language reach a model.
The rehearsal in the EXP-045 Kaggle run calls the same
``infer`` function; it differs only in ``rehearsal=True``, which skips the population guard.
"""

import argparse
import json
import shutil
import sys
import threading
import time
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from zipfile import ZipFile, is_zipfile

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import deploy_exp039 as d39  # noqa: E402
import run_exp040 as r40  # noqa: E402
import run_exp041 as r41  # noqa: E402
import run_exp043 as r43  # noqa: E402
from st3 import exp038 as science  # noqa: E402
from st3 import exp045 as plan  # noqa: E402
from st3 import submission  # noqa: E402
from st3.competition_stack import ENCODERS  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.e50_inference import read_input, safe_image_path  # noqa: E402
from st3.exp036_io import check, read, sha, write  # noqa: E402
from st3.exp038_io import Clock, load_features, write_submission  # noqa: E402

CHILD = ROOT / "scripts/exp045_child.py"
PACKAGE = "january_package.json"
PRIMARY_ZIP, FALLBACK_ZIP = "st3_primary_submission.zip", "st3_fallback_submission.zip"
FULLGRID = "st3_fullgrid_predictions.csv"


class Backend(r43.Backend):
    """The EXP-043 Backend (GPU discovery, child registry, cancel, pinned fetch) with EXP-045's children."""

    def job(self, command, body, gpu, deadline, label, limit=None):
        python, env = self.main_environment(gpu)
        folder = self.ctx.root / "tmp_requests"
        folder.mkdir(parents=True, exist_ok=True)
        out, request = folder / f"{label}_out.json", folder / f"{label}.json"
        out.unlink(missing_ok=True)
        request.write_text(json.dumps(body | {"out": str(out.resolve())}), encoding="utf-8")
        capped = deadline if limit is None else min(deadline, time.time() + limit)
        try:
            r40.run_child([command, "--request", request], capped, self.ctx, env=env, label=f"{label} gpu{gpu}",
                          registry=self, executable=[python, "-u", str(CHILD)])
        except TimeoutError as error:
            if capped < deadline:
                raise RuntimeError(f"{label} exceeded its {limit}s limit") from error
            raise
        return read(out)


class Stages:
    """The model stages of ``infer``: Fixed Ridge features, V2 features and C6-4B predictions."""

    def __init__(self, backend, config, scratch, cache_dir):
        self.backend, self.config = backend, config
        self.scratch, self.cache_dir = Path(scratch), Path(cache_dir)
        self.ctx = backend.ctx

    def legacy_python(self, name):
        entry = self.ctx.interpreters.get(name) or {}
        if entry.get("error") or not entry.get("python"):
            raise RuntimeError(f"The {name} interpreter is unavailable: {entry.get('error', 'not built')}")
        return Path(entry["python"])

    def base(self, items):
        """Fixed Ridge features, one Track 1 worker per encoder. ``items`` is [(sha256, path)]."""
        from st3 import e50_inference
        from st3.competition_challenger import production_encoders

        folder = self.scratch / "base"
        folder.mkdir(parents=True, exist_ok=True)
        args = SimpleNamespace(device=self.config["january"]["device"], cache_dir=self.cache_dir,
                               feature_cache_dir=folder / "cache", siglip2_python=self.legacy_python("siglip2_base"),
                               clip_python=self.legacy_python("clip"), clip_batch_size=None,
                               siglip2_batch_size=None, clip_large_batch_size=None, disable_tf32=True)
        values, seconds, loads = {}, {}, {}
        for name in ENCODERS:
            tick = time.time()
            vectors, meta = e50_inference.run_feature_worker(name, {d: Path(p) for d, p in items}, args,
                                                             production_encoders()[name], folder)
            values[name] = np.stack([vectors[d] for d, _ in items])
            seconds[name] = time.time() - tick
            loads[name] = seconds[name] - meta["wall_seconds"] + (meta.get("model_startup_seconds") or 0.)
        return values, seconds, loads

    def v2(self, items):
        """V2 rows in the given order, through the EXP-041 Backend and child, split over both GPUs."""
        gpus = self.backend.gpus()
        folder = self.scratch / "features/V2"
        identity = {"january": True, "arm": plan.ARM, "spec": self.config["arms"][plan.ARM]}
        tick = time.time()
        r41.environment_check(self.ctx, self.backend, plan.ARM, gpus)
        self.backend.extract(plan.ARM, items, folder, identity, self.ctx.clock.work_deadline(), gpus)
        return load_features(folder, identity, [d for d, _ in items]), time.time() - tick, \
            self.config["january"]["v2_load_seconds"]

    def c6(self, bundles, input_csv, images):
        """{name: C6 frame} for every bundle, one per GPU at the same time."""
        gpus = self.backend.gpus()
        siglip, qwen = self.backend.fetch("SIGLIP2"), self.backend.fetch("QWEN4B")
        pending, lock, results = list(bundles.items()), threading.Lock(), {}

        def worker(gpu):
            while True:
                with lock:
                    if not pending:
                        return
                    name, bundle = pending.pop(0)
                folder = self.scratch / f"c6_{name}"
                receipt = self.backend.job("c6_infer", {
                    "bundle": str(Path(bundle).resolve()), "input": str(Path(input_csv).resolve()),
                    "images": str(Path(images).resolve()), "folder": str(folder.resolve()), "siglip": str(siglip),
                    "qwen": str(qwen)}, gpu, self.ctx.clock.work_deadline(), f"c6_infer_{name}")
                results[name] = receipt | {"csv": folder / "standalone" / submission.FILENAME, "gpu_index": gpu}

        tick = time.time()
        _, errors = r43.parallel({f"gpu{g}": (lambda g=g: worker(g)) for g in gpus}, self.backend)
        if errors:
            raise next(iter(errors.values()))
        return results, time.time() - tick


def verify_package(package):
    """The January package: every listed file and nothing else (the runtime copy is checked by the launcher)."""
    meta = read(package / PACKAGE)
    check(package, meta["files"])
    for name in ("k1/trainval/manifest.json", "k1/trainonly/manifest.json", "c6/trainonly/bundle.json",
                 "training_population.csv"):
        if name not in meta["files"]:
            raise ValueError(f"The January package lacks {name}")
    if meta["composition"]["primary_c6"] not in ("trainval", "trainonly"):
        raise ValueError("Unknown composition in the January package")
    if meta["composition"]["primary_c6"] == "trainval" and "c6/trainval/bundle.json" not in meta["files"]:
        raise ValueError("The composition needs the train+val C6 bundle, which is missing")
    return meta


def training_population(package):
    return pd.read_csv(package / "training_population.csv", dtype=str, keep_default_na=False)


def read_test(path, images):
    """The pair list, its image files (under ``images``/images) and their SHA-256. Every image must exist and decode."""
    from PIL import Image

    inputs = read_input(path, read(ROOT / "configs/e50_inference.json")["official_languages"])
    if not (images / "images").is_dir():
        raise FileNotFoundError(f"No images/ folder in {images}")
    files, missing = {}, []
    for name in sorted(inputs.image.unique()):
        try:
            files[name] = safe_image_path(images, name)
        except ValueError as error:
            missing.append(str(error))
            continue
        with Image.open(files[name]) as image:
            image.load()
    if missing:
        raise ValueError(f"{len(missing)} test images are missing or unsafe: {missing[:5]}")
    return inputs, files, {name: sha(p) for name, p in files.items()}


def infer(package, input_csv, images, output, stages, *, rehearsal=False, log=print):
    """Run the whole path and write both ZIPs into a new ``output`` folder; returns the receipt."""
    package, output = Path(package), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    meta = verify_package(package)
    config = stages.config
    inputs, files, hashes = read_test(input_csv, Path(images))
    guard = "skipped (rehearsal on Development images)" if rehearsal else plan.population_guard(
        inputs, hashes, training_population(package))
    order = plan.unique_images(inputs, hashes)
    items = [(digest, str(files[name])) for digest, name in order]
    log(f"January input: {len(inputs)} pairs, {inputs.painting.nunique()} paintings, {len(items)} distinct images")
    seconds, loads = {"checks": time.time() - started}, {}
    values, base_seconds, base_loads = stages.base(items)
    seconds |= {f"features_{k}": v for k, v in base_seconds.items()}
    loads |= {f"features_{k}": v for k, v in base_loads.items()}
    values[plan.ARM], seconds["features_V2"], loads["features_V2"] = stages.v2(items)
    unique = inputs[["painting", "image"]].drop_duplicates().set_index("painting").image
    row = {digest: i for i, (digest, _) in enumerate(items)}
    at = [row[hashes[name]] for name in unique]
    test = {name: pd.DataFrame(x[at], index=unique.index) for name, x in values.items()}
    primary_c6 = meta["composition"]["primary_c6"]
    bundles = {name: package / "c6" / name for name in dict.fromkeys(("trainonly", primary_c6))}
    c6, seconds["c6"] = stages.c6(bundles, input_csv, images)
    loads["c6"] = max(r["load_seconds"] for r in c6.values())
    tick = time.time()
    c6_frames = {name: science.canonical(submission.read_predictions(r["csv"], inputs), inputs)
                 for name, r in c6.items()}
    k1 = k1_predictions(package, inputs, test, config)
    finals = {PRIMARY_ZIP: plan.final(k1["trainval"], c6_frames[primary_c6], inputs, config),
              FALLBACK_ZIP: plan.final(k1["trainonly"], c6_frames["trainonly"], inputs, config)}
    archives = {}
    for name, frame in finals.items():
        frame = frame[submission.COLUMNS]
        archives[name] = plan.check_final(frame, inputs, name)
        archive = write_submission(frame, inputs, output, Path(name).stem)
        archives[name] |= {"sha256": sha(archive)}
    seconds["heads_and_compose"] = time.time() - tick
    np.savez(output / "features.npz", image_sha256=np.asarray([d for d, _ in items]), **values)
    parts = {f"K1_{k}": v for k, v in k1.items()} | {f"C6_{k}": v for k, v in c6_frames.items()}
    for kind, frame in parts.items():
        frame.to_csv(output / f"{kind}.csv", index=False, lineterminator="\n", float_format="%.6f")
    receipt = {"rehearsal": rehearsal, "package_sha256": sha(package / PACKAGE), "input_sha256": sha(Path(input_csv)),
               "pairs": len(inputs), "paintings": int(inputs.painting.nunique()), "images": len(items),
               "population_guard": guard, "image_sha256": hashes, "composition": meta["composition"],
               "archives": archives, "primary": PRIMARY_ZIP, "fallback": FALLBACK_ZIP,
               "c6": {k: {x: str(y) if isinstance(y, Path) else y for x, y in r.items()} for k, r in c6.items()},
               "stage_seconds": seconds, "load_seconds": loads, "total_seconds": time.time() - started,
               "eligibility": config["eligibility"]["label"],
               "inputs_used": "artwork pixels and target language only"}
    write(output / "inference_receipt.json", receipt)
    log(f"January inference: both ZIPs validated for {len(inputs)} pairs in {receipt['total_seconds']:.0f}s")
    return receipt


def k1_predictions(package, inputs, test, config):
    """K1 from each saved bundle (the EXP-039/042 deployment code) on the requested pairs."""
    from threadpoolctl import threadpool_limits

    out = {}
    with threadpool_limits(limits=config["runtime"]["ridge_threads"]):
        for name in ("trainval", "trainonly"):
            frame, _, _ = d39.predict(package / "k1" / name, inputs, test, plan.KEEP)
            out[name] = science.canonical(science.system_frame(frame, "K1"), inputs)
    return out


def context(config, root, interpreters, hours, snapshots=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(config=config, interpreters={"main": {"python": sys.executable}} | (interpreters or {}),
                           root=root, models={}, snapshots=snapshots or {}, clock=Clock(time.time(), hours, 0),
                           log=lambda message: print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True),
                           script=CHILD)


# Full grid for ST2.

def grid_languages(package):
    """The trained languages, from both C6 bundles (they must agree)."""
    found = {tuple(sorted(read(p)["languages"])) for p in sorted((package / "c6").glob("*/bundle.json"))}
    if len(found) != 1:
        raise ValueError("The C6 bundles do not share one language list")
    return list(found.pop())


def grid_inputs(inputs, languages):
    """Every requested painting x every trained language, in painting then language order."""
    unique = inputs[["painting", "image"]].drop_duplicates().sort_values("painting", ignore_index=True)
    if unique.painting.duplicated().any():
        raise ValueError("A painting has more than one image")
    return unique.merge(pd.DataFrame({"language": languages}), how="cross")[["painting", "language", "image"]]


def fullgrid(package, input_csv, images, inference, stages, output, *, log=print):
    """``output`` gets painting, language, p_primary, p_fallback for the whole grid. Reads the finished ``inference``
    folder (features, ZIPs) and never writes to it. Officially requested pairs carry the submitted values; the other
    pairs come from a separate C6 pass, so the submission path is untouched."""
    package, inference, tick = Path(package), Path(inference), time.time()
    config, meta = stages.config, read(package / PACKAGE)
    inputs = read_input(input_csv, read(ROOT / "configs/e50_inference.json")["official_languages"])
    hashes = read(inference / "inference_receipt.json")["image_sha256"]
    languages = grid_languages(package)
    grid = grid_inputs(inputs, languages)
    scratch = stages.scratch / "fullgrid"
    scratch.mkdir(parents=True)
    grid.to_csv(scratch / "grid.csv", index=False, lineterminator="\n")
    unique = grid.drop_duplicates("painting").set_index("painting").image
    with np.load(inference / "features.npz", allow_pickle=False) as saved:
        row = {d: i for i, d in enumerate(saved["image_sha256"].tolist())}
        at = [row[hashes[name]] for name in unique]
        test = {n: pd.DataFrame(saved[n][at], index=unique.index) for n in saved.files if n != "image_sha256"}
    primary = meta["composition"]["primary_c6"]
    bundles = {name: package / "c6" / name for name in dict.fromkeys(("trainonly", primary))}
    c6, _ = Stages(stages.backend, config, scratch, stages.cache_dir).c6(bundles, scratch / "grid.csv", images)
    frames = {n: science.canonical(submission.read_predictions(r["csv"], grid), grid) for n, r in c6.items()}
    k1 = k1_predictions(package, grid, test, config)
    table, differences = grid[KEYS].copy(), {}
    for column, archive, k1_name, c6_name in (("p_primary", PRIMARY_ZIP, "trainval", primary),
                                              ("p_fallback", FALLBACK_ZIP, "trainonly", "trainonly")):
        mine = plan.final(k1[k1_name], frames[c6_name], grid, config)[submission.COLUMNS]
        submitted = submission.validate_archive(inference / archive, inputs)[submission.COLUMNS].rename(
            columns={"p_positive": "submitted"})
        both = grid[KEYS].merge(submitted, on=KEYS, how="left", validate="one_to_one").submitted.to_numpy(dtype=float)
        fresh, official = mine.p_positive.to_numpy(dtype=float), ~np.isnan(both)
        differences[column] = float(np.abs(fresh[official] - both[official]).max()) if official.any() else 0.
        table[column] = np.where(official, both, fresh)
        plan.check_final(grid[KEYS].assign(p_positive=table[column].to_numpy()), grid, column)
    output = Path(output)
    temporary = output.with_name(output.name + ".tmp")
    table.to_csv(temporary, index=False, lineterminator="\n", float_format="%.6f")
    temporary.replace(output)
    log(f"Full grid: {len(table)} rows ({len(unique)} paintings x {len(languages)} languages) in "
        f"{time.time() - tick:.0f}s")
    return {"file": output.name, "sha256": sha(output), "rows": len(table), "paintings": len(unique),
            "languages": languages, "official_rows": int(official.sum()),
            "official_rows_outside_grid": int(len(inputs) - official.sum()),
            "max_abs_difference_grid_pass_vs_submission": differences, "seconds": time.time() - tick,
            "note": "for ST2; official rows carry the submitted values; not part of any ST3 submission"}


# The January notebook's stages.

UPLOAD = "january_inputs.json"


def restore_upload(source, work):
    """The official layout (``st3_test.csv`` and ``images/<official name>``) from ``package_january_inputs.py``'s
    upload form: its ZIP, or the folder Kaggle extracted from it. Every file is hash-checked."""
    source, target = Path(source), Path(work) / "test_inputs"
    if target.exists():
        raise ValueError(f"Output already exists: {target}")
    if source.is_file():
        with ZipFile(source) as archive:
            for name in archive.namelist():
                if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
                    raise ValueError(f"Unsafe archive member: {name}")
            archive.extractall(Path(work) / "test_upload")
        source = Path(work) / "test_upload"
    meta = read(source / UPLOAD)
    check(source, {"st3_test.csv": meta["test_sha256"]} | {f: d for f, d in meta["files"].items()})
    (target / "images").mkdir(parents=True)
    shutil.copyfile(source / "st3_test.csv", target / "st3_test.csv")
    for logical, stored in meta["images"].items():
        parts = PurePosixPath(logical).parts
        if PurePosixPath(logical).is_absolute() or ".." in parts or "\\" in logical or ":" in logical:
            raise ValueError(f"Unsafe image name: {logical}")
        path = target / "images" / logical
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / stored, path)
    return target


def find_test(mount, skip, work):
    """(CSV, folder holding ``images/``) from the attached inputs; the EXP-037 base (its Development CSV has the
    same name) is skipped. Exactly one candidate must exist."""
    mount, skip = Path(mount), [Path(s).resolve() for s in skip]

    def outside(path):
        return not any(path.resolve().is_relative_to(s) for s in skip) and "exp037_inputs" not in path.parts

    uploads = [p for p in sorted(mount.rglob(UPLOAD)) if outside(p)]
    zips = [p for p in sorted(mount.rglob("january_inputs.zip")) if p.is_file() and is_zipfile(p)]
    if len(uploads) + len(zips) > 1:
        raise ValueError(f"More than one January input is attached: {[*map(str, uploads), *map(str, zips)]}")
    if uploads or zips:
        root = restore_upload(uploads[0].parent if uploads else zips[0], work)
        return root / "st3_test.csv", root
    found = [p for p in sorted(mount.rglob("st3_test.csv")) if p.is_file() and outside(p)]
    if len(found) != 1:
        raise FileNotFoundError(f"Attach exactly one official st3_test.csv (found {len(found)}: {list(map(str, found))})."
                                " Set TEST_CSV and IMAGES_ROOT if the official layout differs.")
    folders = [p for p in (found[0].parent, *found[0].parents) if (p / "images").is_dir() and p != mount.parent]
    if not folders:
        raise FileNotFoundError(f"No images/ folder beside or above {found[0]}; set IMAGES_ROOT to the folder that "
                                "holds images/")
    return found[0], folders[0]


def base_population(base):
    """Paintings, image names and image contents of the train+val population, straight from the EXP-037 base."""
    from st3 import data

    images = read(base / "exp037_manifest.json")["images"]
    train = pd.read_csv(base / "training/annotations.csv", dtype=str, keep_default_na=False)
    pairs = pd.concat([data.training_pairs(train)[["painting", "image"]], data.read_dev_input(base)[["painting", "image"]]])
    known = pairs.drop_duplicates().sort_values("painting", ignore_index=True)
    return known.assign(image_sha256=known.image.map(lambda name: Path(images[name]).stem))


def january_validate(package, base, base_sha, input_csv, images_root):
    """Every input check before any model runs. Raises on the first problem of each kind."""
    from st3.exp037_io import verify_inputs

    meta = verify_package(package)
    verify_inputs(base, base_sha)
    if meta["base_manifest_sha256"] != base_sha:
        raise ValueError("The January package was built with a different base dataset")
    if meta["config_sha256"] != sha(ROOT / "configs/exp045.json"):
        raise ValueError("The January package's config differs from this runtime's")
    if not Path(input_csv).is_file():
        raise FileNotFoundError(f"st3_test.csv is missing: {input_csv}")
    inputs, _, hashes = read_test(input_csv, Path(images_root))
    known, independent = training_population(package), base_population(base)
    if not known[["painting", "image", "image_sha256"]].equals(independent[["painting", "image", "image_sha256"]]):
        raise ValueError("The package's training population differs from the base dataset's")
    guard = plan.population_guard(inputs, hashes, known)
    return {"package_files": len(meta["files"]), "composition": meta["composition"], "guard": guard,
            "pairs": len(inputs), "paintings": int(inputs.painting.nunique()), "images": len(set(hashes.values())),
            "languages": sorted(inputs.language.unique()), "input_sha256": sha(Path(input_csv))}


def january(args, stages=None, grid=True):
    """Validate -> infer -> Submission validation -> Export -> Full grid; ``january_status.json`` records where it
    stands. The state is COMPLETE once the ZIPs are exported; the grid only adds its own ``fullgrid`` entry."""
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    config = read(ROOT / "configs/exp045.json")
    ctx = context(config, args.work, read(args.interpreters) if args.interpreters else {}, args.hours)
    state = {"state": "IN_PROGRESS", "completed": []}
    for name in (PRIMARY_ZIP, FALLBACK_ZIP, FULLGRID, "inference_receipt.json"):
        (args.output / name).unlink(missing_ok=True)

    def step(name, function):
        state["stage"] = name
        write(args.output / "january_status.json", state)
        ctx.log(name)
        result = function()
        state["completed"].append(name)
        return result

    try:
        test = {}

        def validate():
            if args.input:
                test["csv"], test["root"] = Path(args.input), Path(args.images or Path(args.input).parent)
            else:
                test["csv"], test["root"] = find_test(args.mount, [args.base, args.package], args.work)
            return january_validate(args.package, args.base, args.base_sha, test["csv"], test["root"])

        state["validate"] = step("Validate", validate)
        out = args.work / "inference"
        stages = stages or Stages(Backend(ctx), config, args.work / "stages", args.cache_dir)
        receipt = step("infer", lambda: infer(args.package, test["csv"], test["root"], out, stages, log=ctx.log))
        inputs = read_input(test["csv"], read(ROOT / "configs/e50_inference.json")["official_languages"])

        def check_archives():
            for name in (PRIMARY_ZIP, FALLBACK_ZIP):
                if sha(out / name) != receipt["archives"][name]["sha256"]:
                    raise ValueError(f"{name} changed after inference")
                frame = submission.validate_archive(out / name, inputs)
                plan.check_final(frame[submission.COLUMNS], inputs, name)

        step("Submission validation", check_archives)

        def export():
            for name in (PRIMARY_ZIP, FALLBACK_ZIP, "inference_receipt.json"):
                shutil.copyfile(out / name, args.output / name)
                if sha(args.output / name) != sha(out / name):
                    raise ValueError(f"Copy verification failed: {name}")

        step("Export", export)
        state |= {"state": "COMPLETE", "primary": PRIMARY_ZIP, "fallback": FALLBACK_ZIP,
                  "sha256": {n: sha(args.output / n) for n in (PRIMARY_ZIP, FALLBACK_ZIP)},
                  "composition": receipt["composition"], "total_seconds": receipt["total_seconds"]}
        write(args.output / "january_status.json", state)
        ctx.log(f"COMPLETE: {json.dumps(state['sha256'])}")
    except BaseException as error:
        write(args.output / "january_status.json", state | {"state": "FAILED", "submission_produced": False,
                                                            "reason": f"{type(error).__name__}: {error}"})
        raise
    if not grid:
        return state
    # Outside the submission's error handling: both ZIPs are exported and stay valid whatever happens here.
    state |= {"stage": "Full grid", "fullgrid": {"state": "RUNNING"}}
    write(args.output / "january_status.json", state)
    ctx.log("Full grid (for ST2)")
    try:
        found = fullgrid(args.package, test["csv"], test["root"], out, stages, args.output / FULLGRID, log=ctx.log)
        for name, digest in state["sha256"].items():
            if sha(args.output / name) != digest:
                raise ValueError(f"{name} changed during the full grid")
        write(args.output / "inference_receipt.json", receipt | {"fullgrid": found})
        state["fullgrid"] = {"state": "COMPLETE"} | found
        state["completed"].append("Full grid")
    except Exception as error:
        (args.output / FULLGRID).unlink(missing_ok=True)
        state["fullgrid"] = {"state": "FAILED", "reason": f"{type(error).__name__}: {error}"}
        ctx.log(f"Full grid FAILED; the submissions are unaffected: {error}")
    write(args.output / "january_status.json", state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    i = sub.add_parser("infer")
    for name in ("package", "input", "images", "output", "work"):
        i.add_argument(f"--{name}", type=Path, required=True)
    i.add_argument("--interpreters", type=Path, required=True, help="Interpreter table (clip, siglip2_base)")
    i.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    i.add_argument("--hours", type=float, default=8.)
    j = sub.add_parser("january")
    for name in ("package", "base", "output", "work"):
        j.add_argument(f"--{name}", type=Path, required=True)
    j.add_argument("--base-sha", required=True)
    j.add_argument("--mount", type=Path, default=Path("/kaggle/input"), help="Searched when --input is not given")
    j.add_argument("--input", type=Path, help="st3_test.csv; found automatically when omitted")
    j.add_argument("--images", type=Path, help="Folder that holds images/; default: beside --input")
    j.add_argument("--interpreters", type=Path)
    j.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    j.add_argument("--hours", type=float, default=8.)
    j.add_argument("--no-fullgrid", action="store_true", help="Skip st3_fullgrid_predictions.csv")
    args = parser.parse_args()
    if args.command == "january":
        january(args, grid=not args.no_fullgrid)
        return
    config = read(ROOT / "configs/exp045.json")
    ctx = context(config, args.work, read(args.interpreters), args.hours)
    infer(args.package, args.input, args.images, args.output,
          Stages(Backend(ctx), config, args.work / "stages", args.cache_dir), log=ctx.log)


if __name__ == "__main__":
    main()
