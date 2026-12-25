#!/usr/bin/env python3
"""January path of the EXP-046 package: ``deploy_exp045`` with the EXP-046 K1 for the primary system.

Only ``k1_predictions`` differs. The primary K1 comes from the EXP-046 bundle, the fallback K1 (train-only R1) from its
unchanged EXP-045 bundle and code. Feature extraction, C6, composition, validation, export and the full grid are the
rehearsed ``deploy_exp045`` functions. Same command line.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import deploy_exp045 as d45  # noqa: E402
from st3 import exp046  # noqa: E402


def k1_predictions(package, inputs, test, config):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=config["runtime"]["ridge_threads"]):
        fallback, _, _ = d45.d39.predict(package / "k1/trainonly", inputs, test, d45.plan.KEEP)
        primary = exp046.predict_bundle(package / "k1/trainval", inputs, test)
    return {name: d45.science.canonical(d45.science.system_frame(frame, "K1"), inputs)
            for name, frame in (("trainval", primary), ("trainonly", fallback))}


d45.k1_predictions = k1_predictions
january, infer, main = d45.january, d45.infer, d45.main

if __name__ == "__main__":
    main()
