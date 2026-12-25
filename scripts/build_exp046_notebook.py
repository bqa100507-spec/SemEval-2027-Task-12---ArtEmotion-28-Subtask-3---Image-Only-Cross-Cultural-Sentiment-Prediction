"""Write notebooks/ST3_January_EXP046_Kaggle.ipynb: the EXP-045 January notebook for the EXP-046 package.

The package already carries its complete runtime, so the notebook embeds no file updates.
"""

import argparse
import json
from pathlib import Path

import build_exp045_notebook as nb45

ROOT = Path(__file__).resolve().parents[1]
NAME = "ST3_January_EXP046_Kaggle.ipynb"


def swap(text, *pairs):
    for old, new in pairs:
        if old not in text:
            raise ValueError(f"The EXP-045 notebook no longer contains {old!r}")
        text = text.replace(old, new)
    return text


def build(handoff, source):
    package = ("exp045_january", "exp046_january")
    intro = swap(nb45.JANUARY_INTRO, ("the EXP-045 January package", "the EXP-046 January package"), package,
                 ("(train+val refit, submit this one)", "(EXP-046 train+val refit, submit this one)"))
    patch = swap(nb45.JANUARY_PATCH.format(source=json.dumps(source), updates="{}"),
                 ("# Pinned updates of the package's runtime (adds st3_fullgrid_predictions.csv; the submission path is "
                  "unchanged).", "# The package carries its complete runtime; it runs from a copy."),
                 ('print("Runtime ready:", ", ".join(UPDATES))', 'print("Runtime ready")'))
    return nb45.notebook([
        nb45.cell("markdown", intro), nb45.cell("code", swap(nb45.JANUARY_CONFIG, package)),
        nb45.cell("code", nb45.DEFS),
        nb45.cell("code", swap(nb45.JANUARY_LOCATE.format(**nb45.pins_of(handoff)), package)),
        nb45.cell("code", patch),
        nb45.cell("code", swap(nb45.JANUARY_LAUNCH, ("january_kaggle.py", "january_kaggle_exp046.py"))),
        nb45.cell("code", nb45.JANUARY_SUMMARY)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True, help="exp045_handoff.json")
    parser.add_argument("--package", type=Path, required=True, help="exp046_january.json")
    args = parser.parse_args()
    source = json.loads(args.package.read_text(encoding="utf-8"))["source"]
    content = build(json.loads(args.handoff.read_text(encoding="utf-8")), source)
    (ROOT / "notebooks" / NAME).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                           newline="\n")
    print(f"Wrote notebooks/{NAME}")
