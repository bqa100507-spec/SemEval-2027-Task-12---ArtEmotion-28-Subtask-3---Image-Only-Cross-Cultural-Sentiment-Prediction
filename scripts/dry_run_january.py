#!/usr/bin/env python3
"""Dry run of the January notebook itself on the real January package (no GPU, no Kaggle).

Executes the notebook's own code cells with ``/kaggle`` redirected to a scratch folder: package check, runtime update,
launch command. The captured launch command is then run through ``deploy_exp045.january`` from the updated runtime
copy, with only the process boundary stubbed (``entrypoint_dry_run``), on a fake ``st3_test.csv`` of 342 new
paintings: once with the full grid and once without. Both ZIPs must be byte-identical between the two, and must equal
the ZIPs that the package's own, un-updated runtime writes. K1 is real; model features and C6 values are stand-ins.

``--experiment exp046`` checks the EXP-046 package instead: its worker is ``deploy_exp046``, decoy pairs are added, and
the third variant is the EXP-045 package (``--parent-b64``) on the same input: the two fallback ZIPs must be identical
and the two primary ZIPs must differ. ``--experiment exp047`` does the same with the EXP-046 package as the parent; the
EXP-046 notebook then gets the new file through its own ``PACKAGE_INPUT`` and ``PACKAGE_SHA256`` settings.
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def notebook_cells(path):
    cells = json.loads(Path(path).read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


def run_cells(code, root, package_sha, package_input=""):
    """Every cell up to the launch; returns the launch command (not run)."""
    calls, real = [], subprocess.run

    def fake(command, *args, **kwargs):
        if command[0] == "nvidia-smi":
            return subprocess.CompletedProcess(command, 0, "GPU 0: Tesla T4\nGPU 1: Tesla T4\n", "")
        return real(command, *args, **kwargs)

    scope = {"__name__": "notebook"}
    subprocess.run = fake
    try:
        for i, cell in enumerate(code[:-1]):
            cell = cell.replace('Path("/kaggle/', f'Path("{root.as_posix()}/')  # not inside the embedded files
            cell = cell.replace("AUTHORIZE_RUN = False", "AUTHORIZE_RUN = True").replace(
                'PACKAGE_SHA256 = ""', f'PACKAGE_SHA256 = "{package_sha}"').replace(
                'PACKAGE_INPUT = ""', f'PACKAGE_INPUT = "{package_input}"')
            if i == len(code) - 2:
                scope["stream"] = lambda command, **kwargs: calls.append(command)
            exec(compile(cell, f"cell{i}", "exec"), scope)
    finally:
        subprocess.run = real
    return calls[0]


def inner(args):
    """Runs inside one runtime copy: its own modules, its own config."""
    runtime = args.runtime
    sys.path[:0] = [str(runtime / "src"), str(runtime / "scripts")]
    import importlib

    import entrypoint_dry_run as dry

    deploy = importlib.import_module(args.worker)

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    options = {} if args.variant in ("original", "parent") else {"grid": args.variant == "grid"}
    folder = args.output
    folder.mkdir(parents=True)
    namespace = argparse.Namespace(package=args.package or Path(spec["package"]), base=Path(spec["base"]), base_sha=spec["base_sha"],
                                   output=folder / "out", work=folder / "work", mount=Path(spec["mount"]), input=None,
                                   images=None, interpreters=Path(spec["interpreters"]), cache_dir=folder / "cache",
                                   hours=8.)
    with dry.process_boundary(folder, {}, [], child=spec["settings"] | {"calls": str(folder / "calls")}):
        deploy.january(namespace, **options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b64", type=Path, help="exp045_january.b64")
    parser.add_argument("--package-sha", help="zip_sha256 from exp045_january.json")
    for name in ("base", "overlay", "notebook", "output", "receipt", "runtime", "spec"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--base-sha")
    parser.add_argument("--overlay-sha")
    parser.add_argument("--paintings", type=int, default=342)
    parser.add_argument("--variant", choices=("grid", "nogrid", "original", "parent"))
    parser.add_argument("--experiment", choices=("exp045", "exp046", "exp047"), default="exp045")
    parser.add_argument("--parent-b64", type=Path, help="the previous package, with --experiment exp046 or exp047")
    parser.add_argument("--worker", default="deploy_exp045")
    parser.add_argument("--package", type=Path)
    args = parser.parse_args()
    if args.variant:
        inner(args)
        return 0
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    import dry_run_exp045 as dry45
    import package_january_inputs
    import pandas as pd
    import run_exp045 as worker
    from st3 import submission
    from st3.exp036_io import read, sha, write
    from st3.exp038_io import Clock

    tick, output = time.time(), args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("--output must be empty")
    mount = output / "input"
    (mount / "package").mkdir(parents=True)
    (output / "working").mkdir()
    shutil.copyfile(args.b64, mount / f"package/{args.experiment}_january.b64")
    shutil.copytree(args.base, mount / "base/exp037_inputs")
    official = dry45.fake_test(output / "official", args.paintings)
    if args.experiment != "exp045":  # decoy pairs, two of the languages without any n >= 5 training pair
        frame = pd.read_csv(official / "st3_test.csv", dtype=str)
        some = frame.drop_duplicates("painting").iloc[::5]
        frame = pd.concat([frame, *[some.assign(language=l) for l in ("English", "IsiXhosa", "Kazakh")]])
        frame.sample(frac=1., random_state=46).to_csv(official / "st3_test.csv", index=False, lineterminator="\n")
    (mount / "test").mkdir()
    package_january_inputs.package(official / "st3_test.csv", official, mount / "test/january_inputs.zip")
    command = run_cells(notebook_cells(args.notebook), output, args.package_sha,
                        (mount / "package/exp047_january.b64").as_posix() if args.experiment == "exp047" else "")
    runtime, package = Path(command[2]).resolve().parents[1], Path(command[command.index("--package") + 1])
    base = Path(command[command.index("--base") + 1])
    ctx = worker.Context(base=args.base, overlay=args.overlay, root=output / "ctx", output=output / "ctx",
                         base_sha=args.base_sha, overlay_sha=args.overlay_sha, clock=Clock(time.time(), 1, 0))
    settings = dry45.lookup_settings(ctx, output / "lookup") | {"environments": ctx.config["environments"]}
    write(output / "interpreters.json", {
        "main": {"python": sys.executable, "env": {"EXP041_DRY_RUN_ENVIRONMENT": "main"}},
        "clip": {"python": sys.executable}, "siglip2_base": {"python": sys.executable}})
    write(output / "spec.json", {"package": str(package), "base": str(base), "base_sha": args.base_sha,
                                 "mount": str(mount), "interpreters": str(output / "interpreters.json"),
                                 "settings": settings})
    runs, processes = {}, {}
    new = args.experiment != "exp045"
    parent_worker = "deploy_exp046" if args.experiment == "exp047" else "deploy_exp045"
    third, third_package = "original", package
    if new:
        from hashlib import sha256

        third, third_package = "parent", output / "parent_package"
        receipt = read(args.parent_b64.with_suffix(".json"))
        dry45.decode_package(args.parent_b64, receipt, third_package)
        (third_package / "export_manifest.json").unlink()
        if sha256((package / "c6/trainval/inference.pt").read_bytes()).hexdigest() != sha(
                third_package / "c6/trainval/inference.pt"):
            raise ValueError("The two packages hold different C6 train+val adapters")
    for variant, source in (("grid", runtime), ("nogrid", runtime), (third, third_package / "runtime")):
        deploy_name = parent_worker if variant == "parent" or not new else "deploy_exp046"
        log = (output / f"{variant}.log").open("w", encoding="utf-8")
        processes[variant] = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--variant", variant, "--worker", deploy_name,
             "--package", str(third_package if variant == third else package), "--runtime", str(source), "--spec",
             str(output / "spec.json"), "--output", str(output / variant)], stdout=log, stderr=subprocess.STDOUT)
    for variant, process in processes.items():
        if process.wait():
            raise RuntimeError(f"{variant} failed:\n" + (output / f"{variant}.log").read_text(encoding="utf-8")[-4000:])
        out = output / variant / "out"
        runs[variant] = {"status": read(out / "january_status.json"),
                         "zips": {n: sha(out / n) for n in (worker.deploy.PRIMARY_ZIP, worker.deploy.FALLBACK_ZIP)}}
    problems = [f"{v} is {r['status']['state']}" for v, r in runs.items() if r["status"]["state"] != "COMPLETE"]
    same = runs["grid"]["zips"] == runs["nogrid"]["zips"]
    if new:
        mine, old = runs["grid"]["zips"], runs["parent"]["zips"]
        same &= mine[worker.deploy.FALLBACK_ZIP] == old[worker.deploy.FALLBACK_ZIP]
        if mine[worker.deploy.PRIMARY_ZIP] == old[worker.deploy.PRIMARY_ZIP]:
            problems.append("the primary system is still the parent's")
        if Path(command[2]).name != "january_kaggle_exp046.py":
            problems.append(f"the notebook launches {command[2]}")
    else:
        same &= runs["grid"]["zips"] == runs["original"]["zips"]
    if not same:
        problems.append(f"ZIP bytes differ: { {v: r['zips'] for v, r in runs.items()} }")
    out, grid = output / "grid/out", runs["grid"]["status"].get("fullgrid", {})
    table = pd.read_csv(out / worker.deploy.FULLGRID, dtype={"painting": str}, keep_default_na=False)
    inputs = pd.read_csv(official / "st3_test.csv", dtype=str)
    if grid.get("state") != "COMPLETE" or grid.get("sha256") != sha(out / worker.deploy.FULLGRID):
        problems.append(f"full grid: {grid}")
    if list(table.columns) != ["painting", "language", "p_primary", "p_fallback"] or len(table) != 25 * args.paintings \
            or table[["painting", "language"]].duplicated().any() or set(table.painting) != set(inputs.painting):
        problems.append("full grid coverage")
    if (output / "nogrid/out" / worker.deploy.FULLGRID).exists():
        problems.append("the grid was written although it was off")
    if read(out / "inference_receipt.json")["fullgrid"]["sha256"] != grid.get("sha256"):
        problems.append("the receipt does not hold the grid's SHA-256")
    for name, column in ((worker.deploy.PRIMARY_ZIP, "p_primary"), (worker.deploy.FALLBACK_ZIP, "p_fallback")):
        sent = inputs[["painting", "language", "image"]].merge(submission.validate_archive(
            out / name, inputs[["painting", "language", "image"]]), on=["painting", "language"])
        both = sent.merge(table, on=["painting", "language"], validate="one_to_one")
        if len(both) != inputs.language.isin(table.language).sum() or len(sent) != len(inputs) or not (both.p_positive == both[column]).all():
            problems.append(f"{column} differs from {name}")
    receipt = {"status": "FAIL" if problems else "PASS", "problems": problems, "seconds": time.time() - tick,
               "notebook_sha256": sha(args.notebook), "package_zip_sha256": args.package_sha,
               "launch_command": [Path(c).name if ("/" in c or "\\" in c) else c for c in command],
               "official_pairs": len(inputs), "paintings": args.paintings, "runs": runs, "fullgrid": grid,
               "stubs": "GPU stages, snapshots, nvidia-smi; K1 heads and composition are real"}
    write(args.receipt, receipt)
    print(json.dumps({k: receipt[k] for k in ("status", "problems", "official_pairs", "seconds")} | {
        "zips": runs["grid"]["zips"], "fullgrid": {k: grid.get(k) for k in ("state", "rows", "sha256")}}, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
