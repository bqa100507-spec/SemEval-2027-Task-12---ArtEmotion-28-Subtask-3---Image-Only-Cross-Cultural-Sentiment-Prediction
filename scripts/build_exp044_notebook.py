#!/usr/bin/env python3
"""Write notebooks/EXP044_Kaggle.ipynb pinned to one packaged overlay and the existing EXP-037 base dataset.

``SMOKE_ONLY = True`` runs Setup, the collect-all Validate (inputs, every reused EXP-043 seal, worker pins,
R0/C2/V2/K1 replays and the B2_K1 byte check), 16 real C6-8B steps on fold 1 twice, a 32-image C6-8B inference
timing, and writes ``exp044_smoke.json`` with the forecast for one Run All and for two sessions. It produces no
submission and no SUCCESS marker. ``SESSION`` is "ALL", "A" or "B" (B attaches Session A's output).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from build_exp039_notebook import DEFS  # noqa: E402
from build_exp038_notebook import cell  # noqa: E402

INTRO = """# EXP-044 · C6 at 8B (out of fold and full data), CS-CVA-3 dropped from the wrapper

Attach **two private datasets**: the existing EXP-037 input (`exp037_inputs.zip`) and the EXP-044 overlay
(`exp044_inputs.zip`, which carries everything reused from EXP-038 to EXP-043, including the B2_K1 ZIP
`e7a48d8f…` and the sealed EXP-043 P2 outputs and caption sums). Select **GPU T4 ×2** and **Internet on**. The GPUs
train C6 on Qwen3-VL-8B-Instruct with the exact EXP-037 C6 recipe: five P2 fold jobs and one full-data job (one
T4 per job). Everything else runs on CPU; no 4B or CS-CVA job is retrained.

1. **Smoke first:** keep `SMOKE_ONLY = True`, `SESSION = "ALL"`, set `AUTHORIZE_RUN = True`, **Run All**. It
   validates everything, runs 16 real C6-8B steps twice on fold 1 (determinism), times C6-8B inference on 32
   images, and writes `exp044_smoke.json`: `forecast.plans.recommended` says whether one Run All fits (`ALL`) or two
   sessions are needed (`A+B`, expected). No submission is produced.
2. **Full run, two sessions (expected):** Session A: `SMOKE_ONLY = False`, `SESSION = "A"`, **Run All**; download
   `exp044_session_a.b64` and `exp044_session_a.json`. Create a private dataset from the `.b64`, attach it, then
   Session B: `SESSION = "B"`, `SESSION_A_SHA256` = `zip_sha256` from `exp044_session_a.json`, **Run All**. A session
   never starts a job that its forecast cannot finish; unfinished jobs are left for the next session.
3. **Full run, one session:** only if the smoke recommends `ALL`: `SMOKE_ONLY = False`, `SESSION = "ALL"`.

Keep everything private. Download from **Output**: `exp044_smoke.json`, or `exp044_results.zip`,
`exp044_best_submission.zip`, every `exp044_R*_submission.zip`, `exp044_C6_8B_standalone_submission.zip` and the
`.sha256` files (or `exp044_diagnostic.zip`; `exp044_progress.zip` to resume). Every ZIP is
`CONFIRMED_ELIGIBLE (organizer ruling 2026-12-07)`. Never upload from here.
"""

CONFIG = """AUTHORIZE_RUN = False
SMOKE_ONLY = True   # Run the smoke first; set False for the full run
SESSION = "ALL"     # "ALL" (one Run All), "A" (first of two sessions) or "B" (second; attach Session A's .b64)
SESSION_A_SHA256 = ""   # SESSION "B" only: zip_sha256 from exp044_session_a.json
SESSION_A_INPUT = ""    # SESSION "B" only, optional: absolute path to exp044_session_a.b64 (found automatically)
RESUME_INPUT = ""   # Optional absolute path to a previous exp044_progress.zip / exp044_results.zip or its extracted root
SESSION_HOURS = 10.5
"""

LOCATE = """WORKER_SOURCE = "{source}"
BASE_MANIFEST_SHA256 = "{base_manifest}"
BASE_ARCHIVE_SHA256 = "{base_archive}"
OVERLAY_MANIFEST_SHA256 = "{overlay_manifest}"
OVERLAY_ARCHIVE_SHA256 = "{overlay_archive}"

STARTED = time.time()
MOUNT, OUTPUT = Path("/kaggle/input"), Path("/kaggle/working")
if not AUTHORIZE_RUN:
    raise RuntimeError("Attach both private inputs, enable GPU and Internet, set AUTHORIZE_RUN = True, then Run All.")
if SESSION not in ("ALL", "A", "B"):
    raise ValueError('SESSION must be "ALL", "A" or "B"')
if not MOUNT.is_dir() or not OUTPUT.is_dir():
    raise RuntimeError("Open this notebook in Kaggle with both private inputs attached.")
probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True) if Path("/dev/nvidia0").exists() else None
if probe is None or probe.returncode != 0 or "GPU 0" not in probe.stdout:
    raise RuntimeError("Select a CUDA GPU in Kaggle Settings, then Run All again.")
print(probe.stdout.strip())
if "GPU 1" not in probe.stdout:
    print("WARNING: one GPU is visible; the fold queues will run on one T4 only. Select GPU T4 x2.")
base_root, base_manifest = locate(MOUNT, Path("/kaggle/temp/exp044_base"), "exp037_manifest.json",
                                  BASE_MANIFEST_SHA256, "exp037_inputs.zip", BASE_ARCHIVE_SHA256, "exp037_inputs")
overlay_root, overlay_manifest = locate(MOUNT, Path("/kaggle/temp/exp044_overlay_zip"), "exp044_manifest.json",
                                        OVERLAY_MANIFEST_SHA256, "exp044_inputs.zip", OVERLAY_ARCHIVE_SHA256,
                                        "exp044_inputs")
if overlay_manifest["source"] != WORKER_SOURCE or overlay_manifest["base"]["manifest_sha256"] != BASE_MANIFEST_SHA256:
    raise ValueError("The overlay was prepared for a different worker or base dataset")
print("Verified", len(base_manifest["files"]), "base files and", len(overlay_manifest["files"]), "overlay files;",
      len(overlay_manifest.get("encoded", {{}})), "archives are stored as .b64 and restored by the launcher")
session_a = None
if SESSION == "B":
    if len(SESSION_A_SHA256) != 64:
        raise ValueError("SESSION B: set SESSION_A_SHA256 to zip_sha256 from exp044_session_a.json")
    found = [Path(SESSION_A_INPUT)] if SESSION_A_INPUT else sorted(MOUNT.rglob("exp044_session_a.b64"))
    if len(found) != 1 or not found[0].is_file():
        raise FileNotFoundError(f"SESSION B: attach exactly one exp044_session_a.b64 (found {{found}})")
    session_a = found[0]
    print("Session A input:", session_a)
"""

LAUNCH = """launcher = overlay_root / "runtime/scripts/exp044_kaggle.py"
command = [sys.executable, "-u", str(launcher), "--base", str(base_root), "--overlay", str(overlay_root),
           "--base-sha", BASE_MANIFEST_SHA256, "--overlay-sha", OVERLAY_MANIFEST_SHA256,
           "--started", str(STARTED), "--hours", str(SESSION_HOURS), "--session", SESSION]
if session_a is not None:
    command.extend(("--session-a", str(session_a), "--session-a-sha", SESSION_A_SHA256))
if RESUME_INPUT:
    path = Path(RESUME_INPUT)
    if not path.is_absolute() or not path.exists():
        raise FileNotFoundError(f"Set RESUME_INPUT to its actual absolute Kaggle path: {path}")
    command.extend(("--resume", str(path)))
if SMOKE_ONLY:
    command.append("--smoke")
stream(command, env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"})
"""

SUMMARY = """run_dir = OUTPUT / "exp044_run"
for name in ("status.json", "budget_plan.json", "oof_status.json", "decision.json", "selection.json"):
    path = run_dir / name
    if path.is_file():
        print(name, json.dumps(json.loads(path.read_text()), indent=1)[:4000])
smoke = OUTPUT / "exp044_smoke.json"
if smoke.is_file():
    result = json.loads(smoke.read_text())
    print("SMOKE_ONLY receipt:", json.dumps({k: result[k] for k in ("validate", "fits_one_t4", "determinism",
                                                                    "inference", "forecast")}, indent=1)[:12000])
for name in ("exp044_SUCCESS.json", "exp044_session_a.json", "exp044_results.zip", "exp044_best_submission.zip",
             "exp044_progress.zip", "exp044_diagnostic.zip"):
    path = OUTPUT / name
    if path.is_file():
        receipt = OUTPUT / f"{name}.sha256"
        print(path, receipt.read_text().strip() if receipt.is_file() else "")
"""


def build(handoff):
    pins = {"source": handoff["source"], "base_manifest": handoff["base_manifest_sha256"],
            "base_archive": handoff["base_zip_sha256"], "overlay_manifest": handoff["manifest_sha256"],
            "overlay_archive": handoff["archive_sha256"]}
    cells = [cell("markdown", INTRO), cell("code", CONFIG), cell("code", DEFS), cell("code", LOCATE.format(**pins)),
             cell("code", LAUNCH), cell("code", SUMMARY)]
    return {"cells": cells, "metadata": {"kaggle": {"accelerator": "gpu", "isInternetEnabled": True,
                                                    "language": "python"},
                                         "kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python", "version": "3.12.10"}},
            "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "notebooks/EXP044_Kaggle.ipynb")
    args = parser.parse_args()
    notebook = build(json.loads(args.handoff.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
