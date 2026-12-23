#!/usr/bin/env python3
"""EXP-044 entrypoint dry run (pre-upload checklist item 11), for every SESSION.

The real ``run`` entrypoint (``build_run`` -> ``run_pipeline``) with the real ``run_exp044.Backend``: GPU children
are real subprocesses of ``scripts/exp044_child.py`` started through the worker's ``run_child``; only the process
boundary is stubbed (nvidia-smi, the pinned-snapshot fetch, the package probe) and the child bodies are
``entrypoint_dry_run.fake_exp044_child`` (real fold split and leakage assertions, fake probabilities and rates).

Sessions:
- ALL and A: Setup -> Validate -> Smoke (``--smoke``);
- B: first a full Session A (Setup -> Validate -> Benchmark -> OOF training with five fake fold jobs and the fake
  full-data job -> export of ``exp044_session_a.b64``), then Session B's Setup -> Validate (which imports that file
  and verifies every seal) -> Smoke.
Raises on any problem; writes ``entrypoint_dry_run.json``.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import run_exp044 as worker  # noqa: E402
from st3.exp036_io import read, write  # noqa: E402
from st3.exp038_io import restore_overlay  # noqa: E402

SMOKE_COMMANDS = ["smoke_c6_8b"]
JOB_COMMANDS = ("c6_8b_fold", "c6_8b_full")


def calls_in(folder):
    return [read(path) for path in sorted(Path(folder).glob("*.json"))]


def statuses(validate):
    return {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v}


def one(args, overlay, output, session, smoke, record, session_a=None, session_a_sha=None):
    import entrypoint_dry_run as dry

    run_args = argparse.Namespace(**(vars(args) | {
        "overlay": overlay, "output": output, "smoke": smoke, "started": time.time(), "resume": None,
        "interpreters": None, "session": session, "session_a": session_a, "session_a_sha": session_a_sha}))
    output.mkdir(parents=True, exist_ok=True)
    ctx, backend = worker.build_run(run_args)
    calls = output / "tmp_dry_run_child_calls"
    with dry.process_boundary(output, {}, record, child={"calls": str(calls)}):
        result = worker.run_pipeline(ctx, backend, smoke=smoke)
    return ctx, backend, result, calls_in(calls)


def check_smoke(ctx, result, calls, expected, problems, label):
    status = read(ctx.root / "status.json")
    if status["state"] != "SMOKE_COMPLETE" or status["completed_stages"] != list(worker.SMOKE_STAGES):
        problems.append(f"{label}: smoke state {status['state']} {status.get('completed_stages')}")
    validate = read(ctx.root / "validate_smoke.json")
    bad = {k: v for k, v in statuses(validate).items() if v != "PASS"}
    if bad:
        problems.append(f"{label}: Validate not PASS: {bad}")
    commands = sorted(c["command"] for c in calls)
    if commands != sorted(expected):
        problems.append(f"{label}: child calls {commands} != {sorted(expected)}")
    if any(c["offline"] != "1" or c["visible_devices"] not in ("0", "1") for c in calls):
        problems.append(f"{label}: a child was not offline on exactly one GPU: {calls}")
    if not (ctx.output / "exp044_smoke.json").is_file() or list(ctx.output.rglob("*submission*.zip")):
        problems.append(f"{label}: smoke report missing or a submission was written")
    if result.get("submission_produced") is not False:
        problems.append(f"{label}: the smoke claims a submission")
    return {"state": status["state"], "stages_completed": status["completed_stages"], "validate": statuses(validate),
            "child_calls": calls, "gpus": validate["gpu_list"], "forecast": result["forecast"],
            "determinism": result["determinism"], "inference": result["inference"],
            "reused_exp043": result["reused_exp043"],
            "replays": {k: {"exact": v.get("exact")} if isinstance(v, dict) else v
                        for k, v in result["replays"].items()}}


def entrypoint_dry_run(args):
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise ValueError("--output must be empty for the entrypoint dry run")
    output.mkdir(parents=True, exist_ok=True)
    tick = time.time()
    overlay = restore_overlay(args.overlay, args.overlay_sha, args.base_sha, output / "tmp_overlay_restored",
                              manifest_name=worker.MANIFEST)
    record, problems, sessions = [], [], {}
    for session in ("ALL", "A"):
        ctx, backend, result, calls = one(args, overlay, output / session, session, True, record)
        sessions[session] = check_smoke(ctx, result, calls, SMOKE_COMMANDS, problems, session)
        backend_class = f"{type(backend).__module__}.{type(backend).__qualname__}"
    # Session B needs a real Session A output: a full Session A with fake fold jobs.
    ctx, _, receipt, calls = one(args, overlay, output / "A_full", "A", False, record)
    state = read(ctx.root / "status.json")["state"]
    folds = sorted(c["command"] for c in calls if c["command"] in JOB_COMMANDS)
    if state != "SESSION_A_COMPLETE" or receipt.get("remaining") or folds != ["c6_8b_fold"] * 5 + ["c6_8b_full"]:
        problems.append(f"A_full: state {state}, remaining {receipt.get('remaining')}, fold jobs {len(folds)}")
    encoded = ctx.output / f"{worker.SESSION_A}.b64"
    sessions["A_full"] = {"state": state, "fold_jobs": len(folds), "session_a": receipt,
                          "stages_completed": read(ctx.root / "status.json")["completed_stages"]}
    ctx, _, result, calls = one(args, overlay, output / "B", "B", True, record, session_a=encoded,
                                session_a_sha=receipt.get("zip_sha256"))
    sessions["B"] = check_smoke(ctx, result, calls, SMOKE_COMMANDS, problems, "B")
    imported = read(ctx.root / "validate_smoke.json").get("session_a", {})
    if imported.get("status") != "PASS" or len(imported["result"]["jobs"]) != 6:
        problems.append(f"B: Session A import {imported.get('status')}")
    sessions["B"]["session_a_import"] = {"status": imported.get("status"),
                                         "jobs": len((imported.get("result") or {}).get("jobs", []))}
    receipt = {"status": "FAIL" if problems else "PASS", "problems": problems, "seconds": time.time() - tick,
               "entrypoint": "run_exp044.py run (build_run -> run_pipeline) for SESSION ALL, A (smoke), A (full, "
                             "fake jobs) and B (smoke with the Session A output)",
               "backend_class": backend_class, "sessions": sessions,
               "stages_completed": sessions["ALL"]["stages_completed"], "gpus": sessions["ALL"]["gpus"],
               "child_calls": [c | {"session": s} for s in ("ALL", "A", "B") for c in sessions[s]["child_calls"]],
               "forecast": sessions["ALL"]["forecast"], "stubs": sorted({r["stub"] for r in record}),
               "stub_calls": len(record), "overlay_manifest_sha256": args.overlay_sha,
               "base_manifest_sha256": args.base_sha}
    write(output / "entrypoint_dry_run.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("status", "problems", "backend_class", "stages_completed", "gpus")},
                     indent=1))
    if problems:
        raise RuntimeError(f"Entrypoint dry run failed: {problems}")
    return receipt
