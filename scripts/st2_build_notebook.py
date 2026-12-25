"""Build notebooks/ST2_January.ipynb: one Run All, CPU, with src/st2/core.py and the fitted model embedded."""
import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/ST2_January.ipynb"


def normal(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def build():
    core, model = normal(ROOT / "src/st2/core.py"), normal(ROOT / "configs/st2_january_model.json")
    text = core.decode("utf-8")
    if "'''" in text:
        raise ValueError("core.py cannot be embedded in a raw triple-quoted string")
    packed = base64.b64encode(zlib.compress(model, 9)).decode()
    lines = "\n".join(f'    "{packed[i:i + 110]}"' for i in range(0, len(packed), 110))
    cells = [
        ("markdown", "# ST2 January submission (CPU, one Run All)\n\nAttach two files: the official `st2_test.csv` (17 January)"
         " and `st3_fullgrid_predictions.csv` from the 10 January ST3 run. Leave the paths empty to search under"
         " `/kaggle/input`.\n\nWithout the ST3 grid the notebook writes only the no-image fallback (S3) and says so."
         " Runbook: `docs/st2_january.md`."),
        ("code", 'TEST_CSV = ""  # path of st2_test.csv\nST3_CSV = ""   # path of st3_fullgrid_predictions.csv\n'
         'OUTPUT = ""    # empty: /kaggle/working on Kaggle, ./st2_january elsewhere'),
        ("code", "import base64, hashlib, importlib.util, json, sys, zlib\nfrom pathlib import Path\n\n"
         f"CORE = r'''{text}'''\nCORE_SHA256 = \"{hashlib.sha256(core).hexdigest()}\"\n"
         'assert hashlib.sha256(CORE.encode("utf-8")).hexdigest() == CORE_SHA256, "The embedded code was changed"'),
        ("code", f'MODEL = zlib.decompress(base64.b64decode(\n{lines}))\n'
         f'MODEL_SHA256 = "{hashlib.sha256(model).hexdigest()}"\n'
         'assert hashlib.sha256(MODEL).hexdigest() == MODEL_SHA256, "The embedded model was changed"'),
        ("code", '''kaggle = Path("/kaggle/working").is_dir()
output = Path(OUTPUT or ("/kaggle/working" if kaggle else "st2_january"))
output.mkdir(parents=True, exist_ok=True)
(output / "st2_core.py").write_bytes(CORE.encode("utf-8"))
spec = importlib.util.spec_from_file_location("st2_core", output / "st2_core.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)


def locate(given, name):
    if given:
        return given
    found = sorted(Path("/kaggle/input").rglob(name)) if kaggle else []
    if len(found) > 1:
        raise core.InputError(f"Found {len(found)} files named {name}: {found}. Set the path by hand.")
    return found[0] if found else None


test_csv = locate(TEST_CSV, "st2_test.csv")
if test_csv is None:
    raise core.InputError("Attach st2_test.csv or set TEST_CSV")
receipt = core.january(test_csv, json.loads(MODEL), output, locate(ST3_CSV, "st3_fullgrid_predictions.csv"))
print(json.dumps(receipt, indent=2))''')]
    out = []
    for i, (kind, source) in enumerate(cells):
        cell = {"cell_type": kind, "id": f"st2-{i}", "metadata": {}, "source": source.splitlines(keepends=True)}
        out.append(cell | ({"execution_count": None, "outputs": []} if kind == "code" else {}))
    return json.dumps({"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                                 "name": "python3"},
                                                  "language_info": {"name": "python"}},
                       "nbformat": 4, "nbformat_minor": 5}, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    NOTEBOOK.write_text(build(), encoding="utf-8", newline="\n")
    print(NOTEBOOK, hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest())
