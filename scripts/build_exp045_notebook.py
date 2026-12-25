#!/usr/bin/env python3
"""Write notebooks/EXP045_Kaggle.ipynb (pinned to one overlay) and notebooks/ST3_January_Kaggle.ipynb."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import build_exp044_notebook as nb44  # noqa: E402
from build_exp038_notebook import cell  # noqa: E402
from build_exp039_notebook import DEFS  # noqa: E402


def renamed(text):
    return text.replace("exp044", "exp045").replace("EXP-044", "EXP-045").replace("EXP044", "EXP045")


INTRO = """# EXP-045 · Final train+val refit of R1 and the January rehearsal

Attach **two private datasets**: the existing EXP-037 input (`exp037_inputs.zip`) and the EXP-045 overlay
(`exp045_inputs.zip`). Select **GPU T4 ×2** and **Internet on**.

Nothing is selected here. The run refits `round6(0.80 K1 + 0.20 C6-4B)` on the 1,571 training and 85 validation
paintings, replays the train-only version to prove the code, and rehearses the January pipeline from raw images.

1. **Smoke first:** keep `SMOKE_ONLY = True`, set `AUTHORIZE_RUN = True`, **Run All** (about 1 hour). Download
   `exp045_smoke.json`. Continue only if `verdict` is `SMOKE_PASS`; `forecast.recommended` is `ALL` or `A+B`.
2. **Full run:** `SMOKE_ONLY = False`, `SESSION = "ALL"`, **Run All** in a new session. If the smoke says `A+B`:
   run `SESSION = "A"`, make a private dataset from `exp045_session_a.b64`, then run `SESSION = "B"` with
   `SESSION_A_SHA256` from `exp045_session_a.json`.
3. **Download from Output:** `exp045_results.zip`, `exp045_january.b64`, `exp045_january.json`,
   `exp045_best_submission.zip` (this is EXP-044 R1 again, byte for byte) and the `.sha256` files, or
   `exp045_diagnostic.zip` after a failure.

The train+val system has no Development ZIP, because Development is its training data. Keep everything private and
never upload from here.
"""

LAUNCH = renamed(nb44.LAUNCH)
LOCATE = renamed(nb44.LOCATE).replace("the fold queues will run on one T4 only", "V2 needs two; the rehearsal will fail")
SUMMARY = """run_dir = OUTPUT / "exp045_run"
for name in ("status.json", "budget_plan.json", "refit_status.json", "decision.json"):
    path = run_dir / name
    if path.is_file():
        print(name, json.dumps(json.loads(path.read_text()), indent=1)[:4000])
for name, keys in (("compose/compose.json", ("composition", "c6_replay", "k1_replay", "sanity")),
                   ("rehearsal/rehearsal.json", ("verdict", "max_abs_difference", "development_contrast_difference",
                                                  "primary", "january_budget"))):
    path = run_dir / name
    if path.is_file():
        found = json.loads(path.read_text())
        print(name, json.dumps({k: found.get(k) for k in keys}, indent=1)[:6000])
smoke = OUTPUT / "exp045_smoke.json"
if smoke.is_file():
    result = json.loads(smoke.read_text())
    print("SMOKE_ONLY receipt:", json.dumps({k: result[k] for k in ("verdict", "problems", "validate", "population",
          "k1_trainonly_replay", "determinism", "features", "forecast")}, indent=1)[:12000])
for name in ("exp045_SUCCESS.json", "exp045_session_a.json", "exp045_january.json", "exp045_january.b64",
             "exp045_results.zip", "exp045_best_submission.zip", "exp045_progress.zip", "exp045_diagnostic.zip"):
    path = OUTPUT / name
    if path.is_file():
        receipt = OUTPUT / f"{name}.sha256"
        print(path, receipt.read_text().strip() if receipt.is_file() else "")
"""

JANUARY_INTRO = """# SemEval-2027 Task 12 ST3 · January inference (10–16 January 2027 UTC)

Attach **three private datasets**: the EXP-037 input (`exp037_inputs.zip`), the EXP-045 January package
(`exp045_january.b64`) and the official test inputs (either `january_inputs.zip` from
`scripts/package_january_inputs.py`, recommended, or the official `st3_test.csv` beside its `images/` folder).
Select **GPU T4 ×2** and **Internet on**, fill in the first code cell, **Run All**.

Stages: Setup → Validate → infer → Submission validation → Export → Full grid. Validate stops the run when an input hash
differs, `st3_test.csv` or an image is missing, or a test painting is in the training population.

Download `st3_primary_submission.zip` (train+val refit, submit this one), `st3_fallback_submission.zip` (train-only
EXP-044 R1), `st3_fullgrid_predictions.csv` (every painting in 25 languages, input for ST2; never submit it),
`inference_receipt.json` and `january_status.json`. The owner uploads manually.

The full grid runs after both ZIPs are exported. If it fails, the ZIPs are still valid.
"""

JANUARY_CONFIG = """AUTHORIZE_RUN = False
PACKAGE_SHA256 = ""   # zip_sha256 from exp045_january.json
PACKAGE_INPUT = ""    # Optional absolute path to exp045_january.b64 (found automatically)
TEST_CSV = ""         # Optional absolute path to st3_test.csv (found automatically)
IMAGES_ROOT = ""      # Optional absolute path to the folder that holds images/ (with TEST_CSV)
SESSION_HOURS = 8
"""

JANUARY_LOCATE = """BASE_MANIFEST_SHA256 = "{base_manifest}"
BASE_ARCHIVE_SHA256 = "{base_archive}"

import base64, hashlib, shutil, zipfile
STARTED = time.time()
MOUNT, OUTPUT, TEMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/kaggle/temp")


def unpack_package(source, expected, target):
    content = base64.decodebytes(Path(source).read_bytes())
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"exp045_january.b64 does not decode to PACKAGE_SHA256: {{source}}")
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    archive = target.parent / "exp045_january.zip"
    archive.write_bytes(content)
    with zipfile.ZipFile(archive) as z:
        files = json.loads(z.read("export_manifest.json"))["files"]
        if sorted(z.namelist()) != sorted([*files, "export_manifest.json"]):
            raise ValueError("The January package's member list differs from its manifest")
        for name, digest in files.items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Unsafe package member: {{name}}")
            if hashlib.sha256(z.read(name)).hexdigest() != digest:
                raise ValueError(f"Corrupt package member: {{name}}")
            z.extract(name, target)
    return target


if not AUTHORIZE_RUN:
    raise RuntimeError("Attach the three private inputs, enable GPU T4 x2 and Internet, set PACKAGE_SHA256 and "
                       "AUTHORIZE_RUN = True, then Run All.")
if len(PACKAGE_SHA256) != 64:
    raise ValueError("Set PACKAGE_SHA256 to zip_sha256 from exp045_january.json")
if bool(IMAGES_ROOT) and not TEST_CSV:
    raise ValueError("IMAGES_ROOT needs TEST_CSV")
probe = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
if probe.returncode != 0 or "GPU 1" not in probe.stdout:
    raise RuntimeError("Select GPU T4 x2 in Kaggle Settings, then Run All again.")
print(probe.stdout.strip())
base_root, base_manifest = locate(MOUNT, TEMP / "january_base", "exp037_manifest.json", BASE_MANIFEST_SHA256,
                                  "exp037_inputs.zip", BASE_ARCHIVE_SHA256, "exp037_inputs")
found = [Path(PACKAGE_INPUT)] if PACKAGE_INPUT else sorted(MOUNT.rglob("exp045_january.b64"))
if len(found) != 1 or not found[0].is_file():
    raise FileNotFoundError(f"Attach exactly one exp045_january.b64 (found {{found}})")
package = unpack_package(found[0], PACKAGE_SHA256, TEMP / "january_package/package")
print("Verified", len(base_manifest["files"]), "base files and the January package", PACKAGE_SHA256[:12])
"""

# The package was exported before the full-grid output existed. The notebook carries the changed runtime files and
# applies them to a copy; the package keeps its own hashes and is verified as exported.
PATCHED = ("scripts/deploy_exp045.py", "scripts/january_kaggle.py")
JANUARY_PATCH = """# Pinned updates of the package's runtime (adds st3_fullgrid_predictions.csv; the submission path is unchanged).
PACKAGE_SOURCE = {source}
UPDATES = {updates}

if json.loads((package / "january_package.json").read_text())["source"] != PACKAGE_SOURCE:
    raise ValueError("The January package comes from another source revision than this notebook expects")
runtime = TEMP / "january_runtime"
shutil.rmtree(runtime, ignore_errors=True)
shutil.copytree(package / "runtime", runtime)
for name, update in UPDATES.items():
    if hashlib.sha256((runtime / name).read_bytes()).hexdigest() != update["replaces_sha256"]:
        raise ValueError(f"Unexpected runtime file in the package: {{name}}")
    content = update["text"].encode("utf-8")
    if hashlib.sha256(content).hexdigest() != update["sha256"]:
        raise ValueError(f"Corrupt runtime update: {{name}}")
    (runtime / name).write_bytes(content)
print("Runtime ready:", ", ".join(UPDATES))
"""

JANUARY_LAUNCH = """command = [sys.executable, "-u", str(runtime / "scripts/january_kaggle.py"), "--package", str(package),
           "--base", str(base_root), "--base-sha", BASE_MANIFEST_SHA256, "--started", str(STARTED),
           "--hours", str(SESSION_HOURS)]
if TEST_CSV:
    command.extend(("--input", TEST_CSV))
if IMAGES_ROOT:
    command.extend(("--images", IMAGES_ROOT))
stream(command, env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"})
"""

JANUARY_SUMMARY = """status = json.loads((OUTPUT / "january_status.json").read_text())
print(json.dumps(status, indent=1)[:4000])
if status["state"] != "COMPLETE":
    raise RuntimeError("Not complete: do not submit anything from this session.")
for name in ("st3_primary_submission.zip", "st3_fallback_submission.zip"):
    print(OUTPUT / name, hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest())
grid = status.get("fullgrid", {})
print("Full grid for ST2:", grid.get("state"), grid.get("rows"), grid.get("sha256"), grid.get("reason", ""))
"""


def notebook(cells):
    return {"cells": cells, "metadata": {"kaggle": {"accelerator": "gpu", "isInternetEnabled": True,
                                                    "language": "python"},
                                         "kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python", "version": "3.12.10"}},
            "nbformat": 4, "nbformat_minor": 5}


def pins_of(handoff):
    return {"source": handoff["source"], "base_manifest": handoff["base_manifest_sha256"],
            "base_archive": handoff["base_zip_sha256"], "overlay_manifest": handoff["manifest_sha256"],
            "overlay_archive": handoff["archive_sha256"]}


def build(handoff):
    return notebook([cell("markdown", INTRO), cell("code", renamed(nb44.CONFIG)), cell("code", DEFS),
                     cell("code", LOCATE.format(**pins_of(handoff))), cell("code", LAUNCH), cell("code", SUMMARY)])


def updates(handoff):
    """{file: new text, its SHA-256, and the SHA-256 of the packaged file it replaces}. LF text throughout."""
    out = {}
    for name in PATCHED:
        text = (ROOT.parent / name).read_text(encoding="utf-8")
        out[name] = {"replaces_sha256": handoff["runtime_sha256"][name], "text": text,
                     "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    return out


def build_january(handoff):
    patch = JANUARY_PATCH.format(source=json.dumps(handoff["source"]), updates=json.dumps(updates(handoff), indent=1))
    return notebook([cell("markdown", JANUARY_INTRO), cell("code", JANUARY_CONFIG), cell("code", DEFS),
                     cell("code", JANUARY_LOCATE.format(**pins_of(handoff))), cell("code", patch),
                     cell("code", JANUARY_LAUNCH),
                     cell("code", JANUARY_SUMMARY)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "notebooks")
    args = parser.parse_args()
    handoff = json.loads(args.handoff.read_text(encoding="utf-8"))
    manifest = json.loads((args.handoff.parent / "exp045_manifest.json").read_text(encoding="utf-8"))
    handoff["runtime_sha256"] = {n: manifest["files"][f"runtime/{n}"] for n in PATCHED}
    for name, content in (("EXP045_Kaggle.ipynb", build(handoff)),
                          ("ST3_January_Kaggle.ipynb", build_january(handoff))):
        (args.output / name).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                        newline="\n")
        print(f"Wrote {args.output / name}")
