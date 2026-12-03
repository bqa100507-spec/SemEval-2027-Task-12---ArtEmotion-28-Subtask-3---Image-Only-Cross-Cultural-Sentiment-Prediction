#!/usr/bin/env python3
"""Write notebooks/EXP042_Kaggle.ipynb pinned to one packaged overlay and the existing EXP-037 base dataset.

``SMOKE_ONLY = True`` runs Setup, the collect-all Validate (reused-cache seals, R0/C2/V2 replays, the V2 key audit,
environment and snapshot), a V2 load with 32 real images twice, and writes ``exp042_smoke.json`` with the forecast.
It produces no submission and no SUCCESS marker.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from build_exp039_notebook import DEFS  # noqa: E402
from build_exp038_notebook import cell  # noqa: E402

INTRO = """# EXP-042 · V2-centred blend (Qwen3-VL-Embedding-8B replaces the E-arm mean)

Attach **two private datasets**: the existing EXP-037 input (`exp037_inputs.zip`) and the EXP-042 overlay
(`exp042_inputs.zip`, which already carries everything reused from EXP-038/039/040/041). Select **GPU T4 ×2** and
**Internet on**. Nothing is re-extracted: the P2 and refit work runs on CPU from sealed features. The GPUs run only
the January path: V2 split over both T4s, embedding the 85 Development images live.

1. **Smoke first:** keep `SMOKE_ONLY = True`, set `AUTHORIZE_RUN = True`, **Run All**. It downloads V2 (16.3 GB),
   validates everything (including the R0, C2 and V2 replays), and runs 32 real images twice through V2.
   `exp042_smoke.json` holds the forecast. No submission is produced.
2. **Full run:** set `SMOKE_ONLY = False` and **Run All** once. Stages: Setup → Validate → Benchmark → V2 live
   Development check → P2 evaluation → Full refit and Development → Submission validation → Export → Release.
   If live V2 does not reproduce the sealed features inside their original batches, the result is NO_GO.

Keep everything private. Download from **Output**: `exp042_smoke.json`, or `exp042_results.zip`,
`exp042_best_submission.zip` and their `.sha256` files (or `exp042_diagnostic.zip`; `exp042_progress.zip` to
resume). Every ZIP is `UNCONFIRMED_QWEN_ST3`. Never upload from here.
"""

CONFIG = """AUTHORIZE_RUN = False
SMOKE_ONLY = True   # Run the smoke first; set False for the full run
RESUME_INPUT = ""   # Optional absolute path to a previous exp042_progress.zip / exp042_results.zip or its extracted root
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
if not MOUNT.is_dir() or not OUTPUT.is_dir():
    raise RuntimeError("Open this notebook in Kaggle with both private inputs attached.")
probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True) if Path("/dev/nvidia0").exists() else None
if probe is None or probe.returncode != 0 or "GPU 0" not in probe.stdout:
    raise RuntimeError("Select a CUDA GPU in Kaggle Settings, then Run All again.")
print(probe.stdout.strip())
if "GPU 1" not in probe.stdout:
    print("WARNING: one GPU is visible. V2 needs two GPUs and will be FAILED_OPTIONAL; select GPU T4 x2.")
base_root, base_manifest = locate(MOUNT, Path("/kaggle/temp/exp042_base"), "exp037_manifest.json",
                                  BASE_MANIFEST_SHA256, "exp037_inputs.zip", BASE_ARCHIVE_SHA256, "exp037_inputs")
overlay_root, overlay_manifest = locate(MOUNT, Path("/kaggle/temp/exp042_overlay_zip"), "exp042_manifest.json",
                                        OVERLAY_MANIFEST_SHA256, "exp042_inputs.zip", OVERLAY_ARCHIVE_SHA256,
                                        "exp042_inputs")
if overlay_manifest["source"] != WORKER_SOURCE or overlay_manifest["base"]["manifest_sha256"] != BASE_MANIFEST_SHA256:
    raise ValueError("The overlay was prepared for a different worker or base dataset")
print("Verified", len(base_manifest["files"]), "base files and", len(overlay_manifest["files"]), "overlay files;",
      len(overlay_manifest.get("encoded", {{}})), "archives are stored as .b64 and restored by the launcher")
"""

LAUNCH = """launcher = overlay_root / "runtime/scripts/exp042_kaggle.py"
command = [sys.executable, "-u", str(launcher), "--base", str(base_root), "--overlay", str(overlay_root),
           "--base-sha", BASE_MANIFEST_SHA256, "--overlay-sha", OVERLAY_MANIFEST_SHA256,
           "--started", str(STARTED), "--hours", str(SESSION_HOURS)]
if RESUME_INPUT:
    path = Path(RESUME_INPUT)
    if not path.is_absolute() or not path.exists():
        raise FileNotFoundError(f"Set RESUME_INPUT to its actual absolute Kaggle path: {path}")
    command.extend(("--resume", str(path)))
if SMOKE_ONLY:
    command.append("--smoke")
stream(command, env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"})
"""

SUMMARY = """run_dir = OUTPUT / "exp042_run"
for name in ("status.json", "budget_plan.json", "decision.json", "selection.json"):
    path = run_dir / name
    if path.is_file():
        print(name, json.dumps(json.loads(path.read_text()), indent=1)[:4000])
smoke = OUTPUT / "exp042_smoke.json"
if smoke.is_file():
    result = json.loads(smoke.read_text())
    print("SMOKE_ONLY receipt:", json.dumps({k: result[k] for k in ("validate", "replays", "evaluation_day", "forecast")},
                                            indent=1)[:9000])
for name in ("exp042_SUCCESS.json", "exp042_results.zip", "exp042_best_submission.zip", "exp042_progress.zip",
             "exp042_diagnostic.zip"):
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
    parser.add_argument("--output", type=Path, default=ROOT.parent / "notebooks/EXP042_Kaggle.ipynb")
    args = parser.parse_args()
    notebook = build(json.loads(args.handoff.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
