"""Write notebooks/ST3_January_EXP053_Kaggle.ipynb: ABC and NE exactly as in the EXP-051 notebook, then FRT.

The ABC and NE cells are those of ``build_exp051_notebook``; only the time limit becomes 6 hours. Each ZIP is written and
checked before the next stage starts, and every later failure is caught.
"""

import argparse
import json
from pathlib import Path

import build_exp045_notebook as nb45
import build_exp046_notebook as nb46
import build_exp051_notebook as nb51

ROOT = Path(__file__).resolve().parents[1]
NAME = "ST3_January_EXP053_Kaggle.ipynb"

INTRO = """# SemEval-2027 Task 12 ST3 · January run with FRT, NE and ABC (10–16 January 2027 UTC)

Attach **five private datasets**: `exp037-inputs`, `exp046-january`, `exp051-january`, `exp053-january` and the test input
(`january_inputs.zip`). **GPU T4 ×2**, **Internet on**, set `AUTHORIZE_RUN = True`, **Run All**. At most 6 hours.

1. **ABC** (EXP-046, unchanged). `st3_fallback_ABC_submission.zip` is written and checked.
2. **Evaluation filter and NE** (EXP-051, unchanged). `st3_primary_NE_submission.zip` is written and checked.
3. **FRT** (EXP-052 recipe). Seven looks of the test pictures on the GPUs; psi, every inner choice and every head are
   fitted from zero on the filtered data. `st3_primary_FRT_submission.zip` is written and checked.

A later failure leaves the earlier ZIPs valid. The last line prints the one file to submit. Read
`evaluation_filter.json` first: NE and FRT both need the filter to have found enough evaluation paintings.
`st3_fullgrid_predictions.csv` is for ST2 only. The owner uploads manually.
"""

FRT = """NE_SHA = None if NE_ERROR else ne["sha256"][ne["primary"]]


def run_frt():
    if NE_ERROR:
        raise RuntimeError("FRT needs the filter and the external model of a finished NE stage")
    found = [Path(FRT_PACKAGE_INPUT)] if FRT_PACKAGE_INPUT else sorted(MOUNT.rglob("exp053_january.b64"))
    if len(found) != 1:
        raise FileNotFoundError(f"Attach exactly one exp053_january.b64 (found {found})")
    package = unpack_package(found[0], FRT_PACKAGE_SHA256, TEMP / "exp053_package/package")
    external = [Path(NE_PACKAGE_INPUT)] if NE_PACKAGE_INPUT else sorted(MOUNT.rglob("exp051_january.b64"))
    scratch = TEMP / "st3_january"
    work = max(scratch.glob("work_*"), key=lambda p: int(p.name.split("_")[1]))
    test = OUTPUT / "audit/st3_test.csv"  # the list that the NE stage used
    source = Path(TEST_CSV) if TEST_CSV else work / "test_inputs/st3_test.csv"
    if not source.is_file():
        source = [p for p in sorted(MOUNT.rglob("st3_test.csv")) if "exp037_inputs" not in str(p)][0]
    images = Path(IMAGES_ROOT) if IMAGES_ROOT else next(p for p in source.parents if (p / "images").is_dir())
    command = [str(scratch / "venv/bin/python"), "-u", str(package / "runtime/scripts/deploy_exp053.py"),
               "--package", str(package), "--data", str(found[0].parent), "--external", str(external[0].parent),
               "--abc-package", str(globals()["package"]), "--inference", str(work / "inference"), "--test-csv", str(test),
               "--images", str(images), "--base", str(base_root), "--output", str(OUTPUT),
               "--work", str(TEMP / f"exp053_work_{time.time_ns()}")]
    if (OUTPUT / "audit/grid_c6/predictions.csv").is_file():
        command += ["--grid-c6", str(OUTPUT / "audit/grid_c6/predictions.csv")]
    if REHEARSAL:
        command.append("--rehearsal")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")} | {
        "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_CORETYPE": "Haswell",
        "HF_HOME": str(scratch / "hf"), "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}
    left = STARTED + SESSION_HOURS * 3600 - time.time() - 60
    if left < 60:
        raise TimeoutError("No time left for FRT")
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                               start_new_session=True)
    late = threading.Event()

    def stop():
        late.set()
        os.killpg(process.pid, signal.SIGKILL)

    timer = threading.Timer(left, stop)
    timer.start()
    try:
        with (OUTPUT / "exp053.log").open("w") as log:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
        code = process.wait()
    finally:
        timer.cancel()
    if late.is_set():
        raise TimeoutError(f"FRT did not finish within {SESSION_HOURS} hours")
    if code:
        raise RuntimeError(f"The FRT stage ended with exit code {code}")
    status = json.loads((OUTPUT / "exp053_status.json").read_text())
    if status["state"] != "COMPLETE":
        raise RuntimeError(status.get("reason", "FRT is not complete"))
    return status


if NE_SHA:
    print(f"NE is safe after {(time.time() - STARTED) / 60:.0f} min: {ne['primary']} {NE_SHA}")
FRT_ERROR = None
try:
    frt = run_frt()
    check_zip(OUTPUT / frt["primary"], frt["sha256"][frt["primary"]], status["validate"]["pairs"])
except Exception as error:
    FRT_ERROR = f"{type(error).__name__}: {error}"
    for name in ("st3_primary_FRT_submission.zip", "rehearsal_st3_primary_FRT_submission.zip"):
        (OUTPUT / name).unlink(missing_ok=True)
"""

SUMMARY = """if hashlib.sha256(ABC_ZIP.read_bytes()).hexdigest() != ABC_SHA:
    raise RuntimeError("The ABC ZIP changed: do not submit anything from this session.")
if NE_SHA and hashlib.sha256((OUTPUT / ne["primary"]).read_bytes()).hexdigest() != NE_SHA:
    raise RuntimeError("The NE ZIP changed: submit the ABC ZIP.")
grid = OUTPUT / "st3_fullgrid_predictions.csv"
if not grid.is_file() and (KEPT / grid.name).is_file():  # NE failed: p_primary is ABC in this file
    shutil.copyfile(KEPT / grid.name, grid)
status_file = OUTPUT / "exp053_status.json"
final = json.loads(status_file.read_text()) if status_file.is_file() else {}
if FRT_ERROR:
    final |= {"state": "FAILED", "reason": final.get("reason", FRT_ERROR), "notebook_error": FRT_ERROR}
chosen = frt["primary"] if not FRT_ERROR else ne["primary"] if not NE_ERROR else ABC_ZIP.name
files = {"FRT": None if FRT_ERROR else frt["primary"], "NE": None if NE_ERROR else ne["primary"], "ABC": ABC_ZIP.name}
final |= {"rehearsal": REHEARSAL, "submit": "NOTHING, this is a rehearsal" if REHEARSAL else chosen, "first_valid_file": chosen,
          "valid": {k: {"file": v, "sha256": hashlib.sha256((OUTPUT / v).read_bytes()).hexdigest()} for k, v in files.items() if v},
          "ne_error": NE_ERROR, "frt_error": FRT_ERROR, "notebook_hours": (time.time() - STARTED) / 3600}
status_file.write_text(json.dumps(final, indent=1))
print(json.dumps(final, indent=1))
if not NE_ERROR:
    found = json.loads((OUTPUT / "evaluation_filter.json").read_text())
    print("CHECK evaluation_filter.json FIRST:", {k: found[k] for k in (
        "evaluation_paintings", "found_by_name", "found_by_image_at_the_earlier_limit", "found_by_image")})
    print("At least 180 of 242 found: submit the file below. 160 to 179: ask first. Fewer than 160: submit", ABC_ZIP.name)
print("ABC valid. NE", "FAILED: " + NE_ERROR if NE_ERROR else "valid.", "FRT", "FAILED: " + FRT_ERROR if FRT_ERROR else "valid.")
print("SUBMIT:", final["submit"])
"""


def build(handoff, abc, ne, frt):
    cells = nb51.build(handoff, abc, ne)["cells"]
    code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    config = nb46.swap(code[0], ("SESSION_HOURS = 4", "SESSION_HOURS = 6")) + f'''FRT_PACKAGE_SHA256 = "{frt["zip_sha256"]}"  # EXP-053 FRT
FRT_PACKAGE_INPUT = ""  # Optional absolute path to exp053_january.b64 (found automatically)
'''
    if code[-3:] != [nb51.ABC, nb51.NE, nb51.SUMMARY]:
        raise ValueError("The EXP-051 notebook changed its cells")
    return nb45.notebook([nb45.cell("markdown", INTRO), *[nb45.cell("code", c) for c in (
        config, *code[1:-1], FRT, SUMMARY)]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name, text in (("handoff", "exp045_handoff.json"), ("abc", "exp046_january.json"), ("ne", "exp051_january.json"),
                       ("package", "exp053_january.json")):
        parser.add_argument(f"--{name}", type=Path, required=True, help=text)
    args = parser.parse_args()
    content = build(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.handoff, args.abc, args.ne, args.package)))
    (ROOT / "notebooks" / NAME).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                           newline="\n")
    print(f"Wrote notebooks/{NAME}")
