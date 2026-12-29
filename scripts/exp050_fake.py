"""Stand-in for the EXP-050 encoder (local dry run and tests only): the real loop around meaningless unit vectors."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from st3 import exp050_gpu as gpu  # noqa: E402


def encoder(body, wrong=0.):
    """``100_last`` of an original picture is its sealed V2 row; everything else depends on the pixels only."""
    from st3.exp038_gpu import load_rgb

    with np.load(body["v2_features"], allow_pickle=False) as saved:
        sealed = dict(zip(saved["keys"].tolist(), saved["values"]))
    code = lambda image: hash(np.asarray(image).tobytes())  # noqa: E731
    known = {}
    paths, views = iter([p for _, p in body["items"]]), len(gpu.view_names(body["depths"]))
    names = {p: k for k, p in body["items"]}

    def embed(images, instructions):
        rows = []
        for image in images:
            while code(image) not in known and (path := next(paths, None)) is not None:
                known[code(load_rgb(path))] = sealed[names[path]]
            rng = np.random.default_rng(int(np.asarray(image, dtype=np.int64).sum()) % 2**31)
            row = rng.normal(size=(views, body["spec"]["width"])).astype(np.float32)
            row[-2] = known.get(code(image), row[-2])
            row[-2, 0] += np.float32(wrong)
            exact = row[-2].copy()
            row /= np.linalg.norm(row, axis=1, keepdims=True)
            if code(image) in known and not wrong:
                row[-2] = exact
            rows.append(row)
        return np.stack(rows)

    return embed


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(request["out"]).write_text(json.dumps(gpu.run(request, encoder(request))), encoding="utf-8")
