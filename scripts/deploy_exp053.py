#!/usr/bin/env python3
"""EXP-053 Evaluation-day stage: row FRT, after the finished ABC and NE stages of the same notebook.

It reads the ABC features and C6 values, the NE filter and phi model, embeds seven looks of the test pictures, fits psi,
the inner choices and all heads from zero, and writes the FRT ZIP and the column ``p_FRT`` of the ST2 grid. It never
writes to an ABC or NE submission file. A failure leaves them as they are.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [p for p in (str(ROOT / "src"),) if p not in sys.path]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from st3 import exp038 as science  # noqa: E402
from st3 import exp045 as plan45  # noqa: E402
from st3 import exp046 as plan46  # noqa: E402
from st3 import exp050 as plan50  # noqa: E402
from st3 import exp051_external as external  # noqa: E402
from st3 import exp051_january as january51  # noqa: E402
from st3 import exp051_model as linear  # noqa: E402
from st3 import exp053_january as january  # noqa: E402
from st3 import submission  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.e50_inference import read_input, safe_image_path  # noqa: E402
from st3.exp036_io import check, read, sha, write  # noqa: E402
from st3.exp038_io import write_submission  # noqa: E402

META, STATUS, RECEIPT = "exp053_january_package.json", "exp053_status.json", "exp053_receipt.json"
CAPTIONS, COUNTS, LOOKS = "exp053_captions.npy", "exp053_captions.csv", "exp053_looks.npz"
SHIPPED = (CAPTIONS, COUNTS, LOOKS)
VOTES = ("trainval_votes.csv", "trainonly_votes.csv")
EXTERNAL = {"v2": "exp051_v2.npy", "clip": "exp051_clip.npy", "paintings": "exp051_paintings.csv", "votes": "exp051_votes.csv"}
NE_FILES = {"filter": "evaluation_filter.json", "removed": "removed_external_paintings.csv",
            "model": "external_model_after_filter.npz", "receipt": "exp051_receipt.json"}
PSI, TEST_LOOKS = "psi_model_after_filter.npz", "exp053_test_looks.npz"


def log(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def allowed_member(name):
    """Code, config and the votes of the training paintings. Nothing else may be in the package."""
    return name in VOTES or (name.startswith("runtime/") and name.endswith((".py", ".json")) and "st2" not in name)


def verify_package(package, folder):
    """The package and its three data files, exactly as built. STOP when anything could be a fitted object."""
    meta = read(package / META)
    extra = [n for n in meta["files"] if not allowed_member(n)]
    present = {p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    extra += sorted(present - set(meta["files"]) - {META})
    if extra or meta.get("contains_fitted_external_object") is not False or set(meta["data_files"]) != set(SHIPPED):
        raise RuntimeError(f"STOP: the package may hold an object fitted before the filter: {extra or sorted(meta['data_files'])}")
    stray = [p.name for p in folder.iterdir() if p.is_file() and p.suffix in (".npz", ".npy", ".pkl", ".pt", ".safetensors", ".csv")
             and p.name.startswith("exp053") and p.name not in SHIPPED]
    if stray:
        raise RuntimeError(f"STOP: unexpected files in the EXP-053 dataset: {stray}")
    check(package, meta["files"])
    check(folder, meta["data_files"])
    if sha(ROOT / "configs/exp053.json") != meta["config_sha256"]:
        raise ValueError("The package's config differs from this runtime's")
    return meta


def load_captions(folder, names, languages):
    """(painting and caption counts, values (languages, paintings, width)): one mean per painting and language."""
    table = pd.read_csv(folder / COUNTS, keep_default_na=False, dtype={"painting": str})
    values = np.load(folder / CAPTIONS, mmap_mode="r", allow_pickle=False)
    if list(table) != ["painting", *languages] or not table.painting.is_unique or set(table.painting) != set(names) \
            or values.ndim != 3 or values.shape[:2] != (len(languages), len(names)):
        raise RuntimeError("STOP: the caption file is not one mean per external painting and language")
    return table, values


def load_looks(folder):
    """The sealed seven-look feature of the train and validation pictures by image SHA-256; nothing else is inside."""
    with np.load(folder / LOOKS, allow_pickle=False) as z:
        if sorted(z.files) != ["image_sha256", "looks"]:
            raise RuntimeError(f"STOP: unexpected arrays in {LOOKS}: {sorted(z.files)}")
        frame = pd.DataFrame(z["looks"], index=z["image_sha256"].tolist())
    if not frame.index.is_unique or not np.allclose(np.linalg.norm(frame.to_numpy(), axis=1), 1, atol=1e-3):
        raise ValueError("The seven-look features are damaged")
    return frame


def load_external(folder, digests):
    check(folder, digests)
    names = pd.read_csv(folder / EXTERNAL["paintings"], dtype=str, keep_default_na=False).painting.to_numpy(dtype=str)
    return (names, np.load(folder / EXTERNAL["v2"], mmap_mode="r"), np.load(folder / EXTERNAL["clip"]),
            pd.read_csv(folder / EXTERNAL["votes"], keep_default_na=False))


def load_votes(package, name):
    votes = pd.read_csv(package / f"{name}_votes.csv", keep_default_na=False, dtype={k: str for k in KEYS})
    counts = votes[list(plan46.EMOTIONS)].to_numpy()
    return votes.assign(k=counts[:, plan46.IS_POSITIVE].sum(1), n=counts.sum(1))


def ne_stage(folder, input_sha):
    """(NE receipt, phi model) of the finished NE stage, or a stop."""
    receipt, found = read(folder / NE_FILES["receipt"]), read(folder / NE_FILES["filter"])
    fitted = external.refuse_research(receipt["external_model"])
    for name, digest in ((NE_FILES["model"], fitted["model_sha256"]), (NE_FILES["filter"], fitted["filter_sha256"]),
                         *found["files"].items()):
        if sha(folder / name) != digest:
            raise ValueError(f"{name} is not the one of this NE run")
    if receipt["input_sha256"] != input_sha or found["checked_again"]["left"] or found["competition_paintings_left"]:
        raise RuntimeError("STOP: the NE stage used another test list, or its filter left a painting")
    with np.load(folder / NE_FILES["model"], allow_pickle=False) as z:
        phi = linear.ExternalModel(tuple(read(ROOT / "configs/exp051.json")["external"]["languages"]),
                                   *(z[k] for k in ("weights", "intercepts", "mean", "sd")))
    return receipt, phi


def kept_after_filter(folder, external_data, inputs, clip, cfg51):
    """The kept rows in painting order. The filter runs again and must remove the same paintings as in the NE stage."""
    names, _, external_clip, _ = external_data
    keep, _, _, counts = january51.evaluation_filter(names, external_clip, inputs, clip, cfg51["january"]["evaluation_clip_cosine"])
    removed = set(pd.read_csv(folder / NE_FILES["removed"], keep_default_na=False, dtype=str).painting)
    if removed != set(names[~keep]):
        raise RuntimeError("STOP: the evaluation filter does not repeat the NE stage")
    rows = np.flatnonzero(keep)
    return rows[pd.Index(names[rows]).argsort()], counts


def test_features(inference, inputs):
    """(four feature frames by requested painting, image SHA-256 by painting, the stored order of the images)."""
    hashes = read(inference / "inference_receipt.json")["image_sha256"]
    unique = inputs[["painting", "image"]].drop_duplicates().set_index("painting").image
    digests = unique.map(hashes)
    with np.load(inference / "features.npz", allow_pickle=False) as saved:
        order = saved["image_sha256"].tolist()
        at = pd.Index(order).get_indexer(digests)
        if (at < 0).any():
            raise ValueError("A test picture has no feature")
        return {n: pd.DataFrame(saved[n][at], index=unique.index) for n in (*plan46.ENCODERS, plan46.ARM)}, digests, order, unique


def compare(name, mine, reference, tolerance):
    gap = float(np.abs(np.asarray(mine, dtype=np.float64) - np.asarray(reference, dtype=np.float64)).max())
    log(f"{name}: {len(mine)} pictures, largest difference {gap:.2e}")
    if not gap <= tolerance:
        raise ValueError(f"{name}: {gap} is above {tolerance}")
    return {"pictures": len(mine), "max_abs_difference": gap}


class LiveLooks:
    """The GPU child: V2 of the seven looks of the test pictures and of the gate pictures, checked when it is done.

    ``stored``: V2 of the test pictures from the ABC run. ``sealed``: (V2, seven-look feature) of the gate pictures."""

    def __init__(self, cfg, spec, test_paths, gate_paths, stored, sealed, work):
        self.folder, self.stored, self.sealed, self.tolerance = work / "looks", stored, sealed, cfg["gate"]["tolerance"]
        self.folder.mkdir()
        request = self.folder / "request.json"
        request.write_text(json.dumps({"spec": spec, "crop_share": cfg["crop_share"], "folder": str(self.folder),
                                       "test": [str(p) for p in test_paths], "gate": [str(p) for p in gate_paths]}), encoding="utf-8")
        env = os.environ | {"CUDA_VISIBLE_DEVICES": "0,1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONPATH": str(ROOT / "src"),
                            "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "TOKENIZERS_PARALLELISM": "false"}
        self.process = subprocess.Popen([sys.executable, "-u", "-m", "st3.exp053_gpu", str(request)], env=env)

    def result(self):
        """(seven-look feature of the test pictures, the three comparisons)."""
        if self.process.wait():
            raise RuntimeError(f"The seven-look job ended with exit code {self.process.returncode}")
        test, gate = np.load(self.folder / "test.npy"), np.load(self.folder / "gate.npy")
        return plan50.mean_look(test), {
            "train_look1": compare("Look 1 of sealed pictures", gate[0], self.sealed[0], self.tolerance),
            "train_mean": compare("Seven-look mean of sealed pictures", plan50.mean_look(gate), self.sealed[1], self.tolerance),
            "test_look1": compare("Look 1 of test pictures against the ABC run", test[0], self.stored, self.tolerance)}

    def stop(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()


def first_rows(frame, digests, order):
    """The rows of ``frame`` (by painting) in the order of the picture hashes."""
    painting = {d: p for p, d in reversed(list(digests.items()))}
    return frame.loc[[painting[d] for d in order]]


def gate_pictures(sealed, known, base, count):
    """The first ``count`` pictures of the sealed order: (image SHA-256, painting, path)."""
    first = known.drop_duplicates("image_sha256").set_index("image_sha256").painting
    keys = sealed.index[:count]
    paths = [base / f"artwork/{key}.jpg" for key in keys]
    if any(sha(p) != k for p, k in zip(paths, keys)):
        raise ValueError("A gate picture differs from its key")
    return keys, first.loc[keys].tolist(), paths


def run(args, status):
    package, output, seconds, started = args.package, args.output, {}, time.time()
    cfg, cfg52, cfg51 = (read(ROOT / f"configs/exp05{i}.json") for i in (3, 2, 1))
    languages = tuple(cfg51["external"]["languages"])

    def stage(name):
        status.update(stage=name)
        write(output / STATUS, status)
        log(name)

    stage("Verify")
    meta, abc = verify_package(package, args.data), args.abc_package
    if sha(abc / "january_package.json") != meta["abc_package_json_sha256"]:
        raise ValueError("The EXP-046 package is not the one this package was built for")
    inputs = read_input(args.test_csv, read(ROOT / "configs/e50_inference.json")["official_languages"])
    receipt46 = read(args.inference / "inference_receipt.json")
    if sha(args.test_csv) != receipt46["input_sha256"]:
        raise ValueError("The test input differs from the one the ABC run used")
    receipt51, phi_model = ne_stage(output, receipt46["input_sha256"])
    if receipt51["rehearsal"] != args.rehearsal or receipt51["population"] != args.population:
        raise ValueError("The NE stage ran in another mode")
    earlier = {k: output / a["file"] for k, a in receipt51["archives"].items()}
    kept_sha = {k: receipt51["archives"][k]["sha256"] for k in earlier}
    rows = {k: submission.validate_archive(p, inputs) for k, p in earlier.items() if sha(p) == kept_sha[k]}
    if set(rows) != {"primary_NE", "fallback_ABC"}:
        raise ValueError("The ABC or NE ZIP differs from the NE receipt")
    test, digests, order, unique = test_features(args.inference, inputs)
    data51 = load_external(args.external, meta["external_files"])
    captions, sealed = load_captions(args.data, data51[0], languages), load_looks(args.data)
    bundle = plan46.load_bundle(abc / "k1" / args.population)
    train_v2 = bundle[3][plan46.ARM]
    known = pd.read_csv(abc / "training_population.csv", dtype=str, keep_default_na=False)
    known = known[known.painting.isin(set(train_v2.index))]
    if set(known.painting) != set(train_v2.index) or not set(known.image_sha256) <= set(sealed.index):
        raise ValueError("The sealed seven-look features do not cover the training paintings")
    seconds["verify"] = time.time() - started

    stage("Evaluation filter again")
    tick = time.time()
    rows_kept, counts = kept_after_filter(output, data51, inputs, test["clip_large"], cfg51)
    names = data51[0][rows_kept]
    seconds["filter"] = time.time() - tick
    log(f"{len(names)} external paintings kept, the same as in the NE stage")

    stage("Seven looks and psi")
    path = {}
    for painting, name in unique.items():
        path.setdefault(digests[painting], safe_image_path(args.images, name))
    if any(sha(path[d]) != d for d in order):
        raise ValueError("A test picture changed after the ABC run")
    sealed_keys, gate_names, gate_paths = gate_pictures(sealed, known, args.base, cfg["gate"]["pictures"])
    live = LiveLooks(cfg, read(ROOT / "configs/exp045.json")["arms"][plan46.ARM], [path[d] for d in order], gate_paths,
                     first_rows(test[plan46.ARM], digests, order), (train_v2.loc[gate_names], sealed.loc[sealed_keys]), args.work)
    try:
        tick = time.time()
        x = np.asarray(data51[1][rows_kept], dtype=np.float32)
        votes = data51[3]
        emotion_counts = linear.count_table(votes[votes.painting.isin(set(names))], pd.Index(names), languages)
        means = january.kept_captions(*captions, names, languages)
        mlp, text, psi_receipt = january.fit_psi(x, emotion_counts, means, cfg52["external_model"], cfg["external_threads"], log)
        del x, means
        january.save_psi(output / PSI, mlp, text)
        seconds["psi_fit"], tick = time.time() - tick, time.time()
        mean_test, gates = live.result()
        seconds["wait_for_looks"] = time.time() - tick
    finally:
        live.stop()
    np.savez(output / TEST_LOOKS, image_sha256=np.asarray(order), looks=mean_test)
    by_digest = pd.DataFrame(mean_test, index=order)
    looks = pd.concat([pd.DataFrame(sealed.loc[known.image_sha256].to_numpy(), index=known.painting.to_numpy()),
                       pd.DataFrame(by_digest.loc[digests.to_numpy()].to_numpy(), index=digests.index)])

    stage("FRT heads")
    v2 = pd.concat([train_v2, test[plan46.ARM].astype(train_v2.dtypes.iloc[0])])
    phi, psi = january.tables(v2, phi_model.phi, mlp, text)
    grid_path = output / cfg["fullgrid"]
    grid = pd.read_csv(grid_path, dtype={k: str for k in KEYS}, keep_default_na=False) if args.grid_c6 and grid_path.is_file() else None
    query = inputs[KEYS] if grid is None else pd.concat([inputs[KEYS], grid[KEYS]]).drop_duplicates()
    k1, info = january.predict(load_votes(package, args.population), bundle, test, looks, query, phi, psi, cfg52, cfg51,
                               read(ROOT / "configs/competition_track1.json"), read(ROOT / "configs/exp046.json")["kernel"],
                               args.work, args.workers or cfg["workers"], log)
    seconds |= info.pop("seconds")

    stage("Compose and validate")
    config45, c6_name = read(ROOT / "configs/exp045.json"), read(abc / "january_package.json")["composition"]["primary_c6"]

    def final(keys, c6):
        mine = keys[KEYS].merge(k1, on=KEYS, validate="one_to_one")[submission.COLUMNS]
        return plan45.final(science.canonical(mine, keys), c6, keys, config45)[submission.COLUMNS]

    c6 = science.canonical(pd.read_csv(args.inference / f"C6_{c6_name}.csv", dtype={k: str for k in KEYS}, keep_default_na=False), inputs)
    frame = final(inputs, c6)
    summary = plan45.check_final(frame, inputs, january.ROW)
    archive = write_submission(frame, inputs, args.work / "frt", Path(cfg["primary"]).stem)
    changes = {}
    for label, other in rows.items():
        gap = np.abs(frame.p_positive.to_numpy() - other.p_positive.to_numpy())
        if not gap.max():
            raise ValueError(f"FRT equals {label} on every pair")
        changes[label] = {"mean_abs": float(gap.mean()), "max_abs": float(gap.max()),
                          "correlation": plan45.correlation(frame.p_positive, other.p_positive)}
    target = output / (("rehearsal_" if args.rehearsal else "") + cfg["primary"])
    temporary = target.with_suffix(".tmp")
    shutil.copyfile(archive, temporary)
    submission.validate_archive(temporary, inputs)
    if any(sha(p) != kept_sha[k] for k, p in earlier.items()):
        raise ValueError("The ABC or NE ZIP changed during the FRT stage")
    os.replace(temporary, target)
    seconds["frt_total"] = time.time() - started
    psi_label = external.refuse_research({"label": "EVALUATION_DAY", "fitted_after_evaluation_filter": True, "fit": psi_receipt,
                                          "filter_sha256": sha(output / NE_FILES["filter"]), "model_sha256": sha(output / PSI)})
    write(output / RECEIPT, {
        "experiment": "EXP-053", "row": january.ROW, "decision": cfg["owner_decision"], "rehearsal": args.rehearsal,
        "eligibility": config45["eligibility"]["label"], "package_sha256": sha(package / META), "source": meta["source"],
        "input_sha256": receipt46["input_sha256"], "pairs": len(inputs), "paintings": int(inputs.painting.nunique()),
        "population": args.population, "archives": {"primary_FRT": {"file": target.name, "sha256": sha(target)} | summary,
                                                   **{k: receipt51["archives"][k] for k in earlier}},
        "FRT_minus": changes, "evaluation_filter": counts, "phi_model_sha256": receipt51["external_model"]["model_sha256"],
        "psi_model": psi_label, "gates": gates, "test_looks_sha256": sha(output / TEST_LOOKS), **info, "seconds": seconds,
        "platform": platform.platform(), "numpy": np.__version__,
        "inputs_used": "artwork pixels and target language only; external votes and captions of paintings outside the test list"})
    status.update(state="COMPLETE", stage="Export", primary=target.name, sha256={target.name: sha(target)}, seconds=seconds)
    write(output / STATUS, status)
    log(f"FRT COMPLETE: {target.name} {sha(target)}")
    if grid is None:
        status["fullgrid"] = {"state": "MISSING", "reason": "the NE stage left no grid"}
    else:
        try:
            status["fullgrid"] = add_to_grid(grid_path, grid, args.grid_c6, inputs, frame, final)
        except Exception as error:  # the ZIPs are finished and stay valid
            status["fullgrid"] = {"state": "FAILED", "reason": f"{type(error).__name__}: {error}"}
    write(output / STATUS, status)
    log(f"Full grid for ST2: {status['fullgrid']['state']}")


def add_to_grid(path, grid, grid_c6, inputs, frame, final):
    """The NE stage's grid plus ``p_FRT``. ``p_primary`` stays NE: ST2 was tuned on it."""
    if "p_NE" not in grid or not np.array_equal(grid.p_primary, grid.p_NE) or not np.array_equal(grid.p_fallback, grid.p_ABC):
        raise ValueError("The grid is not the one of a finished NE stage")
    c6 = science.canonical(submission.read_predictions(grid_c6, grid[KEYS]), grid[KEYS])
    fresh = final(grid[KEYS], c6)
    submitted = grid[KEYS].merge(frame, on=KEYS, how="left", validate="one_to_one").p_positive.to_numpy(dtype=float)
    official, values = ~np.isnan(submitted), fresh.p_positive.to_numpy(dtype=float)
    gap = float(np.abs(values[official] - submitted[official]).max()) if official.any() else 0.
    mine = np.where(official, submitted, values)
    plan45.check_final(grid[KEYS].assign(p_positive=mine), grid, "grid FRT")
    table, temporary = grid.assign(p_FRT=mine), path.with_suffix(".tmp")
    table.to_csv(temporary, index=False, lineterminator="\n", float_format="%.6f")
    again = pd.read_csv(temporary, dtype={k: str for k in KEYS}, keep_default_na=False)
    if not again.drop(columns="p_FRT").equals(grid):
        raise ValueError("Adding p_FRT changed another column")
    os.replace(temporary, path)
    return {"state": "COMPLETE", "file": path.name, "sha256": sha(path), "rows": len(table), "official_rows": int(official.sum()),
            "columns": list(table), "max_abs_difference_c6_grid_pass": gap,
            "note": "for ST2; p_primary is NE, p_fallback is ABC; never a submission"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, text in (("package", "the unpacked exp053_january.b64"), ("data", "the folder of the EXP-053 dataset"),
                       ("external", "the folder of the EXP-051 dataset"), ("abc-package", "the unpacked EXP-046 package"),
                       ("inference", "the work folder of the ABC run"), ("test-csv", "st3_test.csv"), ("images", "holds images/"),
                       ("base", "the EXP-037 input"), ("output", "the notebook output with the finished NE stage"), ("work", "scratch")):
        p.add_argument(f"--{name}", type=Path, required=True, help=text)
    p.add_argument("--grid-c6", type=Path, help="C6 predictions.csv of the EXP-046 grid pass")
    p.add_argument("--population", choices=("trainval", "trainonly"), default="trainval")
    p.add_argument("--workers", type=int, default=0, help="0: the config value")
    p.add_argument("--rehearsal", action="store_true")
    args = p.parse_args()
    args.work.mkdir(parents=True)
    status = {"state": "IN_PROGRESS", "rehearsal": args.rehearsal}
    try:
        run(args, status)
    except BaseException as error:
        if status["state"] != "COMPLETE":  # no FRT file may look finished
            for name in ("", "rehearsal_"):
                (args.output / (name + read(ROOT / "configs/exp053.json")["primary"])).unlink(missing_ok=True)
        status |= {"state": "FAILED", "reason": f"{type(error).__name__}: {error}", "submit_instead": "the NE ZIP"}
        write(args.output / STATUS, status)
        raise


if __name__ == "__main__":
    main()
