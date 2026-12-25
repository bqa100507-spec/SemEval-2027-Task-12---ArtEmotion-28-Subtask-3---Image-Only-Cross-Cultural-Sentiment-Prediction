#!/usr/bin/env python3
"""EXP-045 entrypoint dry run (pre-upload checklist item 11): the smoke, the full run, and the January notebook path.

Real entrypoints with the real ``Backend``; GPU children are real subprocesses whose bodies are
``entrypoint_dry_run`` fakes. nvidia-smi, the pinned-snapshot fetch, the package probe and the three Track 1 feature
workers are stubbed; the feature stubs return the archived features by image hash, and the C6 stubs return the
archived C6-4B predictions, so the rehearsal arithmetic is checked for real (PASS needs exact pair and image joins).

1. ``run --smoke``: Setup -> Validate -> Smoke;
2. ``run``: every full stage, with the real K1 fits, and ``exp045_january.b64``;
3. January: the ``.b64`` decoded as the notebook does, a fake ``st3_test.csv`` (new paintings and images), then
   ``deploy_exp045.january`` from the mounted inputs; and one refusal, a test painting from the training population.
"""

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import deploy_exp045 as deploy  # noqa: E402
import run_exp038 as r38  # noqa: E402
import run_exp039 as r39  # noqa: E402
import run_exp042 as r42  # noqa: E402
import run_exp045 as worker  # noqa: E402
from st3 import exp045 as plan  # noqa: E402
from st3.competition_stack import ENCODERS  # noqa: E402
from st3.exp036_io import read, write  # noqa: E402
from st3.exp038_io import restore_overlay  # noqa: E402


def lookup_settings(ctx, folder):
    """The dry run's stand-ins for real models: archived features and C6 predictions."""
    import entrypoint_dry_run as dry

    pop, features = r38.population(ctx), r42.features_for(ctx)
    digests = dict(zip(pop["paintings"].painting, pop["paintings"].image_sha256))
    image_sha = dict(zip(pop["paintings"].image, pop["paintings"].image_sha256))
    return dry.write_lookup(folder, {n: features[n] for n in (*ENCODERS, plan.ARM)}, digests, r39.components(ctx)[1],
                            image_sha, pop["dev"])


def fake_test(folder, count=6):
    """New paintings with new images: nothing in it can be in the training population."""
    import pandas as pd
    from PIL import Image

    rows = []
    for i in range(count):
        name = f"Evaluation/test {i}.jpg"
        path = folder / "images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), color=(40 * i % 255, 17 * i % 255, 200 - 9 * i)).save(path, format="JPEG")
        rows += [(f"test_{i:03d}", language, name) for language in ("Korean", "Thai", "Darija")[: 2 + i % 2]]
    frame = pd.DataFrame(rows, columns=["painting", "language", "image"]).sample(frac=1., random_state=3)
    frame.to_csv(folder / "st3_test.csv", index=False, lineterminator="\n")
    return folder


def decode_package(b64, receipt, target):
    """As the January notebook: decode, check the SHA-256, extract."""
    content = base64.decodebytes(b64.read_bytes())
    if plan.digest(content) != receipt["zip_sha256"]:
        raise ValueError("The January .b64 differs from its receipt")
    with ZipFile(io.BytesIO(content)) as z:
        z.extractall(target)
    return target


def january_args(args, package, output, work, mount, interpreters):
    return argparse.Namespace(package=package, base=args.base, base_sha=args.base_sha, output=output, work=work,
                              mount=mount, input=None, images=None, interpreters=interpreters,
                              cache_dir=work / "cache", hours=8.)


def entrypoint_dry_run(args):
    import entrypoint_dry_run as dry

    output = args.output
    if output.exists() and any(output.iterdir()):
        raise ValueError("--output must be empty for the entrypoint dry run")
    output.mkdir(parents=True, exist_ok=True)
    tick = time.time()
    overlay = restore_overlay(args.overlay, args.overlay_sha, args.base_sha, output / "tmp_overlay_restored",
                              manifest_name=worker.MANIFEST)
    interpreters = output / "interpreters.json"
    write(interpreters, {"main": {"python": sys.executable, "env": {"EXP041_DRY_RUN_ENVIRONMENT": "main"}},
                         "clip": {"python": sys.executable}, "siglip2_base": {"python": sys.executable}})
    record, problems, found = [], [], {}
    settings = None
    for label, smoke in (("smoke", True), ("full", False)):
        folder = output / label
        folder.mkdir()
        ctx, backend = worker.build_run(argparse.Namespace(**(vars(args) | {
            "overlay": overlay, "output": folder, "smoke": smoke, "started": time.time(), "resume": None,
            "interpreters": interpreters, "session": "ALL", "session_a": None, "session_a_sha": None,
            "cache_dir": None})))
        settings = settings or lookup_settings(ctx, output / "tmp_lookup") | {
            "environments": ctx.config["environments"]}
        calls = folder / "tmp_dry_run_child_calls"
        with dry.process_boundary(folder, {}, record, child=settings | {"calls": str(calls)}):
            result = worker.run_pipeline(ctx, backend, smoke=smoke)
        status = read(ctx.root / "status.json")
        found[label] = {"state": status["state"], "stages_completed": status["completed_stages"],
                        "child_calls": [read(p) for p in sorted(calls.glob("*.json"))]}
        if smoke:
            found[label] |= {"verdict": result["verdict"], "problems": result["problems"],
                             "forecast": result["forecast"], "validate": result["validate"]}
            if status["state"] != "SMOKE_COMPLETE" or list(folder.rglob("*submission*.zip")):
                problems.append(f"smoke: state {status['state']} or a submission was written")
            if result["verdict"] != "SMOKE_PASS":
                problems.append(f"smoke verdict {result['verdict']}: {result['problems']}")
        else:
            compose, rehearsal = read(ctx.root / "compose/compose.json"), read(ctx.root / "rehearsal/rehearsal.json")
            found[label] |= {"decision": result, "c6_replay": compose["c6_replay"], "rehearsal": {
                k: rehearsal[k] for k in ("verdict", "max_abs_difference", "development_contrast_difference", "input")}}
            if status["state"] != "COMPLETE" or status["completed_stages"] != list(worker.STAGES):
                problems.append(f"full: state {status['state']} {status['completed_stages']}")
            if rehearsal["verdict"] != "REHEARSAL_PASS" or compose["composition"]["case"] != "K1_TV+C6_TV":
                problems.append(f"full: {rehearsal['verdict']}, {compose['composition']}")
    found["january"] = january_dry_run(args, output, ctx, settings, interpreters, record, problems, dry)
    receipt = {"status": "FAIL" if problems else "PASS", "problems": problems, "seconds": time.time() - tick,
               "entrypoint": "run_exp045.py run --smoke, run_exp045.py run, and deploy_exp045.january on the exported "
                             "package", "backend_class": f"{type(backend).__module__}.{type(backend).__qualname__}",
               "stages_completed": found["full"]["stages_completed"], "gpus": [0, 1], "sessions": found,
               "child_calls": [c | {"run": k} for k in ("smoke", "full") for c in found[k]["child_calls"]],
               "forecast": found["smoke"]["forecast"], "stubs": sorted({r["stub"] for r in record}),
               "stub_calls": len(record), "overlay_manifest_sha256": args.overlay_sha,
               "base_manifest_sha256": args.base_sha}
    write(output / "entrypoint_dry_run.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("status", "problems", "backend_class", "stages_completed")}, indent=1))
    if problems:
        raise RuntimeError(f"Entrypoint dry run failed: {problems}")
    return receipt


def january_dry_run(args, output, ctx, settings, interpreters, record, problems, dry):
    import package_january_inputs
    import pandas as pd

    folder = output / "january"
    package = decode_package(ctx.output / f"{worker.JANUARY}.b64", read(ctx.output / f"{worker.JANUARY}.json"),
                             folder / "package")
    official = fake_test(folder / "official")
    mount = folder / "mount"
    mount.mkdir()
    package_january_inputs.package(official / "st3_test.csv", official, mount / "january_inputs.zip")
    child = settings | {"calls": str(folder / "calls")}
    with dry.process_boundary(folder, {}, record, child=child):
        state = deploy.january(january_args(args, package, folder / "out", folder / "work", mount, interpreters))
    if state["state"] != "COMPLETE" or state["completed"] != ["Validate", "infer", "Submission validation", "Export",
                                                               "Full grid"]:
        problems.append(f"january: {state}")
    known = pd.read_csv(package / "training_population.csv", dtype=str)
    bad = pd.read_csv(official / "st3_test.csv", dtype=str)
    bad.loc[bad.painting.eq("test_000"), "painting"] = known.painting.iloc[0]
    leak = folder / "leak"
    leak.mkdir()
    bad.to_csv(leak / "st3_test.csv", index=False, lineterminator="\n")
    refused = january_args(args, package, folder / "out_leak", folder / "work_leak", mount, interpreters)
    refused.input, refused.images = leak / "st3_test.csv", official
    try:
        with dry.process_boundary(folder, {}, record, child=child):
            deploy.january(refused)
        problems.append("january: a training painting in st3_test.csv was accepted")
        reason = None
    except ValueError as error:
        reason = str(error)
        if "overlaps the training population" not in reason or list((folder / "out_leak").glob("*.zip")):
            problems.append(f"january refusal: {reason}")
    return {"state": state["state"], "completed": state["completed"], "sha256": state["sha256"], "refusal": reason}
