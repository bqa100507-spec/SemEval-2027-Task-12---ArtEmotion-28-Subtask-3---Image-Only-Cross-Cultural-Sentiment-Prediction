"""Write notebooks/ST3_January_EXP051_Kaggle.ipynb: the unchanged EXP-046 notebook path, then the NE stage.

The EXP-046 cells keep their code; only the settings are filled in and the time limit is 4 hours. The ABC ZIP is written and checked before any
EXP-051 file is opened. Everything after that is caught, so a failure of NE leaves the ABC ZIP in place.
"""

import argparse
import json
from pathlib import Path

import build_exp045_notebook as nb45
import build_exp046_notebook as nb46

ROOT = Path(__file__).resolve().parents[1]
NAME = "ST3_January_EXP051_Kaggle.ipynb"

INTRO = """# SemEval-2027 Task 12 ST3 · January run with EXP-051 NE (10–16 January 2027 UTC)

Attach **four private datasets**: the EXP-037 input, the EXP-046 January package (`exp046_january.b64`), the EXP-051
January package (`exp051_january.b64` with its four external files) and the test input (`january_inputs.zip`).
**GPU T4 ×2**, **Internet on**, set `AUTHORIZE_RUN = True`, **Run All**.

1. The EXP-046 path runs unchanged. `st3_fallback_ABC_submission.zip` is written and checked.
2. Every evaluation painting is removed from the external paintings, by name and by picture. The run prints how many it
   found and stops NE if one is left. Lists: `removed_external_paintings.csv`, `evaluation_paintings_checked.csv`.
3. The external model, its penalties, the scale and the heads are fitted from zero.
   `st3_primary_NE_submission.zip` is written and checked.

If step 2 or 3 fails, `st3_fallback_ABC_submission.zip` is still valid. `exp051_status.json` says which file to submit.
`st3_fullgrid_predictions.csv` is for ST2 only. The owner uploads manually.
"""

ABC = """# The ABC ZIP first: copy it under its own name and check it before anything of EXP-051 is opened.
import csv, io

status = json.loads((OUTPUT / "january_status.json").read_text())
print(json.dumps(status, indent=1)[:3000])
if status["state"] != "COMPLETE":
    raise RuntimeError("The EXP-046 run is not complete: do not submit anything from this session.")
ABC_ZIP, KEPT = OUTPUT / "st3_fallback_ABC_submission.zip", OUTPUT / "exp046"
shutil.copyfile(OUTPUT / status["primary"], ABC_ZIP)


def check_zip(path, expected_sha, pairs):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError(f"{path.name} has another SHA-256 than its receipt")
    with zipfile.ZipFile(path) as z:
        if z.namelist() != ["predictions.csv"]:
            raise ValueError(f"{path.name} must hold predictions.csv only")
        rows = list(csv.DictReader(io.TextIOWrapper(z.open("predictions.csv"), encoding="utf-8", newline="")))
    if len(rows) != pairs or not all(0 < float(r["p_positive"]) < 1 for r in rows):
        raise ValueError(f"{path.name} does not hold {pairs} valid rows")
    return expected_sha


ABC_SHA = check_zip(ABC_ZIP, status["sha256"][status["primary"]], status["validate"]["pairs"])
KEPT.mkdir(exist_ok=True)
for name in (status["primary"], status["fallback"], "st3_fullgrid_predictions.csv", "january_status.json",
             "inference_receipt.json"):
    if (OUTPUT / name).is_file():
        os.replace(OUTPUT / name, KEPT / name)
print(f"ABC is safe after {(time.time() - STARTED) / 60:.0f} min: {ABC_ZIP.name} {ABC_SHA}")
"""

NE = """import signal, threading


def run_ne():
    found = [Path(NE_PACKAGE_INPUT)] if NE_PACKAGE_INPUT else sorted(MOUNT.rglob("exp051_january.b64"))
    if len(found) != 1:
        raise FileNotFoundError(f"Attach exactly one exp051_january.b64 (found {found})")
    package = unpack_package(found[0], NE_PACKAGE_SHA256, TEMP / "exp051_package/package")
    scratch = TEMP / "st3_january"
    work = max(scratch.glob("work_*"), key=lambda p: int(p.name.split("_")[1]))
    test = Path(TEST_CSV) if TEST_CSV else work / "test_inputs/st3_test.csv"
    if not test.is_file():
        test = [p for p in sorted(MOUNT.rglob("st3_test.csv")) if "exp037_inputs" not in str(p)][0]
    command = [str(scratch / "venv/bin/python"), "-u", str(package / "runtime/scripts/deploy_exp051.py"),
               "--package", str(package), "--external", str(found[0].parent), "--abc-package", str(globals()["package"]),
               "--inference", str(work / "inference"), "--test-csv", str(test), "--output", str(OUTPUT),
               "--work", str(TEMP / f"exp051_work_{time.time_ns()}")]
    composition = json.loads((globals()["package"] / "january_package.json").read_text())["composition"]
    grid, c6 = KEPT / "st3_fullgrid_predictions.csv", work / f"stages/fullgrid/c6_{composition['primary_c6']}/standalone/predictions.csv"
    if grid.is_file() and c6.is_file():
        command += ["--grid", str(grid), "--grid-c6", str(c6)]
    if REHEARSAL:
        command.append("--rehearsal")
    audit = OUTPUT / "audit"
    audit.mkdir(exist_ok=True)
    for path in [*sorted((work / "inference").glob("*.csv")), work / "inference/features.npz", work / "inference/inference_receipt.json"]:
        shutil.copyfile(path, audit / path.name)
    if c6.is_file():
        (audit / "grid_c6").mkdir(exist_ok=True)
        shutil.copyfile(c6, audit / "grid_c6/predictions.csv")
    shutil.copyfile(test, audit / "st3_test.csv")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")} | {
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_CORETYPE": "Haswell"}
    left = STARTED + SESSION_HOURS * 3600 - time.time()
    if left < 60:
        raise TimeoutError("No time left for NE")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                               start_new_session=True)
    late = threading.Event()

    def stop():
        late.set()
        os.killpg(process.pid, signal.SIGKILL)

    timer = threading.Timer(left, stop)
    timer.start()
    try:
        with (OUTPUT / "exp051.log").open("w") as log:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
        code = process.wait()
    finally:
        timer.cancel()
    if late.is_set():
        raise TimeoutError(f"NE did not finish within {SESSION_HOURS} hours")
    if code:
        raise RuntimeError(f"The NE stage ended with exit code {code}")
    status = json.loads((OUTPUT / "exp051_status.json").read_text())
    if status["state"] != "COMPLETE":
        raise RuntimeError(status.get("reason", "NE is not complete"))
    return status


NE_ERROR = None
try:
    ne = run_ne()
    check_zip(OUTPUT / ne["primary"], ne["sha256"][ne["primary"]], status["validate"]["pairs"])
except Exception as error:
    NE_ERROR = f"{type(error).__name__}: {error}"
    for name in ("st3_primary_NE_submission.zip", "rehearsal_st3_primary_NE_submission.zip"):
        (OUTPUT / name).unlink(missing_ok=True)
"""

SUMMARY = """if hashlib.sha256(ABC_ZIP.read_bytes()).hexdigest() != ABC_SHA:
    raise RuntimeError("The ABC ZIP changed: do not submit anything from this session.")
status_file, grid = OUTPUT / "exp051_status.json", OUTPUT / "st3_fullgrid_predictions.csv"
final = json.loads(status_file.read_text()) if status_file.is_file() else {}
if NE_ERROR:
    final |= {"state": "FAILED", "reason": final.get("reason", NE_ERROR), "notebook_error": NE_ERROR}
if not grid.is_file() and (KEPT / grid.name).is_file():  # p_primary is ABC in this file
    shutil.copyfile(KEPT / grid.name, grid)
    final["fullgrid_file"] = "copied from the EXP-046 run: p_primary is ABC"
final |= {"rehearsal": REHEARSAL, "submit": "NOTHING, this is a rehearsal" if REHEARSAL else
          (ABC_ZIP.name if NE_ERROR else final["primary"]), "abc": {"file": ABC_ZIP.name, "sha256": ABC_SHA},
          "notebook_hours": (time.time() - STARTED) / 3600}
status_file.write_text(json.dumps(final, indent=1))
print(json.dumps(final, indent=1))
print("NE FAILED, the ABC ZIP is valid:" if NE_ERROR else "NE and ABC are valid.", NE_ERROR or "")
print("SUBMIT:", final["submit"])
"""


def build(handoff, abc, ne):
    cells = nb46.build(handoff, abc["source"])["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    config = nb46.swap(code[0], ('PACKAGE_SHA256 = ""   # zip_sha256 from exp046_january.json',
                                 f'PACKAGE_SHA256 = "{abc["zip_sha256"]}"  # EXP-046 ABC'),
                       ("SESSION_HOURS = 8", "SESSION_HOURS = 4"))
    config += f'''NE_PACKAGE_SHA256 = "{ne["zip_sha256"]}"  # EXP-051 NE
NE_PACKAGE_INPUT = ""  # Optional absolute path to exp051_january.b64 (found automatically)
REHEARSAL = False
'''
    launch = nb46.swap(code[4], ("stream(command, env=os.environ", "try:\n    stream(command, env=os.environ")) + '''except Exception as error:  # a late full grid does not touch the finished ZIPs
    saved = OUTPUT / "january_status.json"
    if not saved.is_file() or json.loads(saved.read_text())["state"] != "COMPLETE":
        raise
    print("The EXP-046 ZIPs are complete, but its run ended early:", error)
'''
    return nb45.notebook([nb45.cell("markdown", INTRO), *[nb45.cell("code", c) for c in (
        config, code[1], code[2], code[3], launch, ABC, NE, SUMMARY)]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, text in (("handoff", "exp045_handoff.json"), ("abc", "exp046_january.json"), ("package", "exp051_january.json")):
        parser.add_argument(f"--{name}", type=Path, required=True, help=text)
    args = parser.parse_args()
    content = build(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.handoff, args.abc, args.package)))
    (ROOT / "notebooks" / NAME).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                           newline="\n")
    print(f"Wrote notebooks/{NAME}")
