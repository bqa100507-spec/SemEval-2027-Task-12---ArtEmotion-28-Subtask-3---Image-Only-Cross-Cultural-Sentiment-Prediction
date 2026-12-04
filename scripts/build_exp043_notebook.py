#!/usr/bin/env python3
"""Write notebooks/EXP043_Kaggle.ipynb pinned to one packaged overlay and the existing EXP-037 base dataset.

``SMOKE_ONLY = True`` runs Setup, the collect-all Validate (inputs, seals, worker pins, R0/C2/V2/K1 replays and
the B2_K1 byte check), the caption reproduction, 16 real CS-CVA and C6-4B steps on fold 1 twice, the C6-8B
measurement, and writes ``exp043_smoke.json`` with the forecast for one Run All and for two sessions. It produces
no submission and no SUCCESS marker. ``SESSION`` is "ALL", "A" or "B" (B attaches Session A's output).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from build_exp039_notebook import DEFS  # noqa: E402
from build_exp038_notebook import cell  # noqa: E402

INTRO = """# EXP-043 · B2 wrapper on P2 (CS-CVA-3 and C6 out-of-fold), K1r, deterministic ZIPs

Attach **two private datasets**: the existing EXP-037 input (`exp037_inputs.zip`) and the EXP-043 overlay
(`exp043_inputs.zip`, which carries everything reused from EXP-038 to EXP-042, including the B2_K1 ZIP
`e7a48d8f…`). Select **GPU T4 ×2** and **Internet on**. The GPUs train CS-CVA (3 seeds) and C6-4B out-of-fold on the
five P2 folds with the exact EXP-036/037 recipes; everything else runs on CPU.

1. **Smoke first:** keep `SMOKE_ONLY = True`, `SESSION = "ALL"`, set `AUTHORIZE_RUN = True`, **Run All**. It
   validates everything, reproduces the EXP-036 caption targets, runs 16 real CS-CVA and C6-4B steps twice on fold 1,
   measures C6 on Qwen3-VL-8B (16 steps, one T4), and writes `exp043_smoke.json`: `forecast.plans.recommended` says
   whether one Run All fits (`ALL`) or two sessions are needed (`A+B`). No submission is produced.
2. **Full run, one session:** `SMOKE_ONLY = False`, `SESSION = "ALL"`, **Run All**.
3. **Full run, two sessions:** Session A: `SESSION = "A"`, **Run All**; download `exp043_session_a.b64` and
   `exp043_session_a.json`. Create a private dataset from the `.b64`, attach it, then Session B: `SESSION = "B"`,
   `SESSION_A_SHA256` = `zip_sha256` from `exp043_session_a.json`, **Run All**. A session never starts a fold that
   its forecast cannot finish; unfinished folds are left for the next session.

Keep everything private. Download from **Output**: `exp043_smoke.json`, or `exp043_results.zip`,
`exp043_best_submission.zip`, every `exp043_W*_submission.zip` (and `exp043_K1r_submission.zip` if K1r passed),
`c6_scaling_gate.json` and the `.sha256` files (or `exp043_diagnostic.zip`; `exp043_progress.zip` to resume). Every
ZIP is `UNCONFIRMED_QWEN_ST3`. Never upload from here.
"""

CONFIG = """AUTHORIZE_RUN = False
SMOKE_ONLY = True   # Run the smoke first; set False for the full run
SESSION = "ALL"     # "ALL" (one Run All), "A" (first of two sessions) or "B" (second; attach Session A's .b64)
SESSION_A_SHA256 = ""   # SESSION "B" only: zip_sha256 from exp043_session_a.json
SESSION_A_INPUT = ""    # SESSION "B" only, optional: absolute path to exp043_session_a.b64 (found automatically)
RESUME_INPUT = ""   # Optional absolute path to a previous exp043_progress.zip / exp043_results.zip or its extracted root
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
base_root, base_manifest = locate(MOUNT, Path("/kaggle/temp/exp043_base"), "exp037_manifest.json",
                                  BASE_MANIFEST_SHA256, "exp037_inputs.zip", BASE_ARCHIVE_SHA256, "exp037_inputs")
overlay_root, overlay_manifest = locate(MOUNT, Path("/kaggle/temp/exp043_overlay_zip"), "exp043_manifest.json",
                                        OVERLAY_MANIFEST_SHA256, "exp043_inputs.zip", OVERLAY_ARCHIVE_SHA256,
                                        "exp043_inputs")
if overlay_manifest["source"] != WORKER_SOURCE or overlay_manifest["base"]["manifest_sha256"] != BASE_MANIFEST_SHA256:
    raise ValueError("The overlay was prepared for a different worker or base dataset")
print("Verified", len(base_manifest["files"]), "base files and", len(overlay_manifest["files"]), "overlay files;",
      len(overlay_manifest.get("encoded", {{}})), "archives are stored as .b64 and restored by the launcher")
session_a = None
if SESSION == "B":
    if len(SESSION_A_SHA256) != 64:
        raise ValueError("SESSION B: set SESSION_A_SHA256 to zip_sha256 from exp043_session_a.json")
    found = [Path(SESSION_A_INPUT)] if SESSION_A_INPUT else sorted(MOUNT.rglob("exp043_session_a.b64"))
    if len(found) != 1 or not found[0].is_file():
        raise FileNotFoundError(f"SESSION B: attach exactly one exp043_session_a.b64 (found {{found}})")
    session_a = found[0]
    print("Session A input:", session_a)
"""

LAUNCH = """launcher = overlay_root / "runtime/scripts/exp043_kaggle.py"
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

SUMMARY = """run_dir = OUTPUT / "exp043_run"
for name in ("status.json", "budget_plan.json", "oof_status.json", "decision.json", "selection.json"):
    path = run_dir / name
    if path.is_file():
        print(name, json.dumps(json.loads(path.read_text()), indent=1)[:4000])
smoke = OUTPUT / "exp043_smoke.json"
if smoke.is_file():
    result = json.loads(smoke.read_text())
    print("SMOKE_ONLY receipt:", json.dumps({k: result[k] for k in ("validate", "determinism", "c6_8b", "forecast")},
                                            indent=1)[:12000])
for name in ("exp043_SUCCESS.json", "exp043_session_a.json", "exp043_results.zip", "exp043_best_submission.zip",
             "c6_scaling_gate.json", "exp043_progress.zip", "exp043_diagnostic.zip"):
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
    parser.add_argument("--output", type=Path, default=ROOT.parent / "notebooks/EXP043_Kaggle.ipynb")
    args = parser.parse_args()
    notebook = build(json.loads(args.handoff.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
