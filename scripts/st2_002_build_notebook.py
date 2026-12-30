"""Build notebooks/ST2_January_002.ipynb: one Run All, CPU, with the code, the ST2-001 model and the ST2-002 model inside.

The model comes from ``configs/st2_002_january_model.json`` (clean refit after 10 January). Until that file exists the
research model is embedded; the notebook then writes a primary only with REHEARSAL = True."""
import base64
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/ST2_January_002.ipynb"
CLEAN, TRIAL = ROOT / "configs/st2_002_january_model.json", ROOT / "configs/st2_002_model_NOT_FOR_SUBMISSION.json"


def normal(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def embedded(name, data):
    packed = base64.b64encode(zlib.compress(data, 9)).decode()
    lines = "\n".join(f'    "{packed[i:i + 110]}"' for i in range(0, len(packed), 110))
    return (f'{name} = zlib.decompress(base64.b64decode(\n{lines}))\n'
            f'assert hashlib.sha256({name}).hexdigest() == "{hashlib.sha256(data).hexdigest()}", "{name} was changed"')


def build(model=None):
    model = normal(model or (CLEAN if CLEAN.is_file() else TRIAL))
    label = json.loads(model)["label"]
    code = "import base64, hashlib, importlib, json, sys, zlib\nfrom pathlib import Path\n\nSOURCES = {}\n"
    for name, path in (("st2_core", "core"), ("st2_blend", "blend")):
        data = normal(ROOT / f"src/st2/{path}.py")
        if "'''" in data.decode("utf-8"):
            raise ValueError(f"{path}.py cannot be embedded in a raw triple-quoted string")
        code += (f"SOURCES[\"{name}\"] = r'''{data.decode('utf-8')}'''\n"
                 f'assert hashlib.sha256(SOURCES["{name}"].encode("utf-8")).hexdigest() == "{hashlib.sha256(data).hexdigest()}"\n')
    cells = [
        ("markdown", "# ST2 January submission, ST2-002 (CPU, one Run All)\n\nAttach the official `st2_test.csv` (17 January) and"
         " `st3_fullgrid_predictions.csv` from the 10 January EXP-051 run. Leave the paths empty to search under"
         " `/kaggle/input`.\n\nThe last line names the file to upload. `st2_primary_submission.zip` reads `p_NE`,"
         " `st2_fallback_ABC_submission.zip` reads `p_ABC`, `st2_fallback_noimage_submission.zip` needs no grid.\n\n"
         f"Label of the embedded ST2-002 model: **{label}**. Runbook: `docs/st2_january.md`."),
        ("code", 'TEST_CSV = ""  # path of st2_test.csv\nST3_CSV = ""   # path of st3_fullgrid_predictions.csv\n'
         'OUTPUT = ""    # empty: /kaggle/working on Kaggle, ./st2_january_002 elsewhere\nREHEARSAL = False'),
        ("code", code),
        ("code", embedded("OLD_MODEL", normal(ROOT / "configs/st2_january_model.json"))),
        ("code", embedded("MODEL", model)),
        ("code", '''kaggle = Path("/kaggle/working").is_dir()
output = Path(OUTPUT or ("/kaggle/working" if kaggle else "st2_january_002")).resolve()
(output / "code").mkdir(parents=True, exist_ok=True)
for name, text in SOURCES.items():
    (output / "code" / f"{name}.py").write_bytes(text.encode("utf-8"))
sys.path.insert(0, str(output / "code"))
core, blend = importlib.import_module("st2_core"), importlib.import_module("st2_blend")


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
receipt = blend.january(test_csv, json.loads(MODEL), json.loads(OLD_MODEL), output,
                        locate(ST3_CSV, "st3_fullgrid_predictions.csv"), REHEARSAL)
print(json.dumps(receipt, indent=2))
print("SUBMIT:", receipt["submit"])''')]
    out = []
    for i, (kind, source) in enumerate(cells):
        cell = {"cell_type": kind, "id": f"st2b-{i}", "metadata": {}, "source": source.splitlines(keepends=True)}
        out.append(cell | ({"execution_count": None, "outputs": []} if kind == "code" else {}))
    return json.dumps({"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                                 "name": "python3"},
                                                  "language_info": {"name": "python"}},
                       "nbformat": 4, "nbformat_minor": 5}, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    NOTEBOOK.write_text(build(), encoding="utf-8", newline="\n")
    print(NOTEBOOK, hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest())
