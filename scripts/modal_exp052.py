#!/usr/bin/env python3
"""EXP-052 caption jobs on Modal through the Research Hub: ``build TASK | plan TASK | run TASK`` (see modal_exp051)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import modal_exp051 as launcher  # noqa: E402

launcher.TASKS = {
    "captions": launcher.CPU | {"cpu": 2, "memory": 8192, "command": "scripts/exp052_captions.py export", "timeout": "10m",
                                "pip": ["pandas==2.2.3", "pyarrow==19.0.1"]},
    "embed": {"cpu": 4, "memory": 16384, "gpu": "A10", "command": "scripts/exp052_captions.py embed", "timeout": "60m",
              "pip": ["numpy==2.2.6", "pandas==2.2.3", "pyarrow==19.0.1", "torch==2.7.1", "transformers==4.57.1",
                      "sentencepiece==0.2.1", "safetensors==0.6.2"]}}
launcher.CODE = ("configs/exp052.json", "scripts/exp052_captions.py")

if __name__ == "__main__":
    if "--folder" not in sys.argv:
        sys.argv += ["--folder", str(ROOT.parents[1] / "exp052")]
    launcher.main()
