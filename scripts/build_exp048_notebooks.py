#!/usr/bin/env python3
"""Write the three EXP-048 Kaggle notebooks (H1, and H2 for each new seed), pinned to one overlay."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from build_exp038_notebook import cell  # noqa: E402
from build_exp039_notebook import DEFS  # noqa: E402
from build_exp045_notebook import notebook, pins_of  # noqa: E402

HEADER = """# EXP-048 · {title}

Attach **two private datasets**: the existing EXP-037 input (`exp037_inputs.zip`) and `exp048_inputs.zip`. Select
**GPU T4 ×2** and **Internet on**, set `AUTHORIZE_RUN = True`, then **Save Version → Save & Run All**.

{body}

`exp048_status.json` ends with `COMPLETE`, or with `RESUMABLE_STOP` when the session was too short. To resume, add this
notebook version's output as an input of a new run and select Run All again; finished pieces are checked and reused.

Download **`{archive}.zip`**, its `.sha256` and `exp048_status.json`. Nothing here is a submission. Keep it private.
"""
H1 = ("H1: language-instructed V2 embeddings",
      "It embeds 1,656 images with 25 language instructions and one neutral one. First it re-embeds 64 images with the "
      "original V2 instruction and stops unless they match the sealed V2 features. Expected time: about 4 hours. The "
      "download is about 0.7 GB.")
H2 = ("H2: C6-4B with seed {seed}",
      "It first runs a short smoke (8 real steps, twice) and stops if that fails. Then it trains the unchanged EXP-037 "
      "recipe seven times with this seed: five P2 folds, train+val and train-only, on both GPUs in parallel. Expected "
      "time: about 8.5 hours. `SMOKE_ONLY = True` stops after the smoke (about 25 minutes).")

CONFIG = """AUTHORIZE_RUN = False
{smoke}SESSION_HOURS = 11
"""

LOCATE = """ARM, SEED = "{arm}", {seed}
WORKER_SOURCE = "{source}"
BASE_MANIFEST_SHA256 = "{base_manifest}"
BASE_ARCHIVE_SHA256 = "{base_archive}"
OVERLAY_MANIFEST_SHA256 = "{overlay_manifest}"
OVERLAY_ARCHIVE_SHA256 = "{overlay_archive}"

STARTED = time.time()
MOUNT, OUTPUT, TEMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/kaggle/temp")
if not AUTHORIZE_RUN:
    raise RuntimeError("Attach both private inputs, enable GPU T4 x2 and Internet, set AUTHORIZE_RUN = True.")
probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
if probe.returncode != 0 or "GPU 1" not in probe.stdout:
    raise RuntimeError("Select GPU T4 x2 in Kaggle Settings, then Run All again.")
print(probe.stdout.strip())
base_root, base_manifest = locate(MOUNT, TEMP / "exp048_base", "exp037_manifest.json", BASE_MANIFEST_SHA256,
                                  "exp037_inputs.zip", BASE_ARCHIVE_SHA256, "exp037_inputs")
overlay_root, overlay_manifest = locate(MOUNT, TEMP / "exp048_overlay_zip", "exp048_manifest.json",
                                        OVERLAY_MANIFEST_SHA256, "exp048_inputs.zip", OVERLAY_ARCHIVE_SHA256,
                                        "exp048_inputs")
if overlay_manifest["source"] != WORKER_SOURCE or overlay_manifest["base"]["manifest_sha256"] != BASE_MANIFEST_SHA256:
    raise ValueError("The overlay was prepared for a different worker or base dataset")
print("Verified", len(base_manifest["files"]), "base files and", len(overlay_manifest["files"]), "overlay files")
RESUME = sorted(p for p in MOUNT.rglob("{folder}") if p.is_dir())
print("Earlier output to resume:", RESUME or "none")
"""

LAUNCH = """command = [sys.executable, "-u", str(overlay_root / "runtime/scripts/exp048_kaggle.py"), "--base", str(base_root),
           "--overlay", str(overlay_root), "--base-sha", BASE_MANIFEST_SHA256, "--overlay-sha", OVERLAY_MANIFEST_SHA256,
           "--arm", ARM, "--started", str(STARTED), "--hours", str(SESSION_HOURS)]
if SEED is not None:
    command.extend(("--seed", str(SEED)))
    if SMOKE_ONLY:
        command.append("--smoke-only")
if RESUME:
    command.extend(("--resume", *map(str, RESUME)))
stream(command, env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"})
"""

SUMMARY = """print((OUTPUT / "exp048_status.json").read_text())
"""


def folder_of(arm, seed):
    return "exp048_H1" if arm == "H1" else f"exp048_H2_seed{seed}"


def build(handoff, arm, seed=None):
    title, body = H1 if arm == "H1" else (part.format(seed=seed) for part in H2)
    folder = folder_of(arm, seed)
    smoke = "" if arm == "H1" else "SMOKE_ONLY = False\n"
    return notebook([cell("markdown", HEADER.format(title=title, body=body, archive=folder)),
                     cell("code", CONFIG.format(smoke=smoke)), cell("code", DEFS),
                     cell("code", LOCATE.format(arm=arm, seed=seed, folder=folder, **pins_of(handoff))),
                     cell("code", LAUNCH), cell("code", SUMMARY)])


def notebooks(handoff):
    seeds = json.loads((ROOT.parent / "configs/exp048.json").read_text(encoding="utf-8"))["H2"]["seeds"]
    return {"EXP048_H1_Kaggle.ipynb": build(handoff, "H1")} | {
        f"EXP048_H2_seed{s}_Kaggle.ipynb": build(handoff, "H2", s) for s in seeds}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--handoff", type=Path, required=True, help="exp048_handoff.json")
    p.add_argument("--output", type=Path, default=ROOT.parent / "notebooks")
    args = p.parse_args()
    for name, content in notebooks(json.loads(args.handoff.read_text(encoding="utf-8"))).items():
        (args.output / name).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                        newline="\n")
        print(f"Wrote {args.output / name}")
