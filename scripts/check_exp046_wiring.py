#!/usr/bin/env python3
"""Prove that the January code runs the new K1 heads (CPU, Linux), with the runtime inside the EXP-046 package.

The package is unpacked and its k1/trainval slot is replaced by the train-only bundle of the same row. ``infer`` then
runs on the real Development images with sealed features and archived C6 values in place of the GPU stages. Required:
- primary = the P2 pipeline's train-only Development predictions of the row, exactly (K1' and the final system);
- fallback ZIP = the R1 ZIP, byte for byte;
- shuffled pairs plus decoy pairs change nothing on the real pairs.
The real train+val bundle is also scored in-sample on Development, for the record only.
"""

import argparse
import base64
import io
import json
import shutil
import sys
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
R1_ZIP = "61246ae3964a1b0bb7c27e623de13b37f3ff3bcb15472b8ee86e158b5eb7dd86"


def unpack(args):
    from hashlib import sha256

    content = base64.b64decode(b"".join(args.package.read_bytes().split()), validate=True)
    if sha256(content).hexdigest() != json.loads(args.package.with_suffix(".json").read_text())["zip_sha256"]:
        raise ValueError("The package differs from its receipt")
    target = args.work / "package"
    with ZipFile(io.BytesIO(content)) as archive:
        archive.extractall(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "bundles", "base", "overlay", "run", "c6_trainval", "work", "receipt"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    args = parser.parse_args()
    tick = time.time()
    shutil.rmtree(args.work, ignore_errors=True)
    package = unpack(args)
    runtime = args.work / "runtime"
    shutil.copytree(package / "runtime", runtime)
    sys.path[:0] = [str(runtime / "src"), str(runtime / "scripts")]
    import numpy as np
    import pandas as pd

    import deploy_exp046 as deploy
    import run_exp038 as r38
    import run_exp042 as r42
    import run_exp045 as r45
    from st3 import exp046 as plan
    from st3 import submission
    from st3.data import KEYS
    from st3.exp036_io import read, sha, write
    from st3.exp038_io import Clock, artwork

    if runtime.resolve() not in Path(deploy.__file__).resolve().parents:
        raise ValueError("The check must run the packaged runtime")
    pins = read(runtime / "configs/exp046.json")["inputs"]
    ctx = r45.Context(base=args.base, overlay=args.overlay, root=args.work / "ctx", output=args.work / "ctx",
                      base_sha=pins["base_manifest_sha256"], overlay_sha=pins["overlay_manifest_sha256"],
                      clock=Clock(time.time(), 2, 0))
    config, pop, features = read(runtime / "configs/exp045.json"), r38.population(ctx), r42.features_for(ctx)
    content = pop["paintings"].drop_duplicates("image_sha256").set_index("image_sha256").painting
    images, dev = args.work / "images", r45.dev_pairs(ctx)
    for name in dev.image.unique():
        target = images / "images" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(artwork(ctx.base, pop["base_manifest"], name)[0], target)
    c6 = r45.archived_c6(ctx)

    class Stages:
        """Sealed Development features and archived C6-4B in place of the GPU stages."""

        def __init__(self, folder):
            self.config, self.folder = config, folder

        def rows(self, name, items):
            return features[name].loc[content[[d for d, _ in items]]].to_numpy()

        def base(self, items):
            values = {n: self.rows(n, items) for n in plan.ENCODERS}
            return values, dict.fromkeys(values, 0.), dict.fromkeys(values, 0.)

        def v2(self, items):
            return self.rows(plan.ARM, items), 0., 0.

        def c6(self, bundles, input_csv, _):
            inputs = pd.read_csv(input_csv, dtype=str)[KEYS]
            frame = inputs.merge(c6[[*KEYS, "p_positive"]], on=KEYS, how="left").fillna({"p_positive": .5})
            self.folder.mkdir(parents=True, exist_ok=True)
            frame.to_csv(self.folder / "predictions.csv", index=False, lineterminator="\n", float_format="%.6f")
            return {n: {"csv": self.folder / "predictions.csv", "load_seconds": 0.} for n in bundles}, 0.

    trial = args.work / "trainonly_package"
    shutil.copytree(package, trial)
    shutil.rmtree(trial / "k1/trainval")
    shutil.copytree(args.bundles / "trainonly", trial / "k1/trainval")
    meta = read(trial / "january_package.json")
    meta["files"] = {p.relative_to(trial).as_posix(): sha(p) for p in sorted(trial.rglob("*"))
                     if p.is_file() and p.name not in ("january_package.json", "export_manifest.json")}
    write(trial / "january_package.json", meta)
    (trial / "export_manifest.json").unlink()
    (package / "export_manifest.json").unlink()

    def run(name, folder, inputs):
        csv = args.work / f"{name}.csv"
        inputs.to_csv(csv, index=False, lineterminator="\n")
        out = args.work / name
        deploy.infer(folder, csv, images, out, Stages(args.work / f"{name}_c6"), rehearsal=True)
        return out

    row = read(package / "k1/trainval/manifest.json")["row"]
    expected = dev[KEYS].merge(pd.read_csv(args.run / "development/predictions.csv", dtype={
        "painting": str, "language": str}), on=KEYS, validate="one_to_one")
    checks = {}

    def compare(name, inputs, frame, column):
        joined = inputs[KEYS].merge(expected, on=KEYS).merge(frame, on=KEYS, validate="one_to_one")
        difference = np.abs(joined.p_positive - joined[column])
        checks[name] = {"rows": len(joined), "rows_differing": int((difference > 0).sum()),
                        "max_abs_difference": float(difference.max()),
                        "passed": len(joined) == len(expected) and bool((difference == 0).all())}

    pairs = dev[[*KEYS, "image"]]
    plain = run("development", trial, pairs)
    compare("k1_equals_p2_pipeline", pairs, pd.read_csv(plain / "K1_trainval.csv"), f"K1_{row}")
    compare("final_equals_p2_pipeline", pairs, submission.validate_archive(plain / deploy.d45.PRIMARY_ZIP, pairs), row)
    checks["fallback_zip_is_r1"] = {"sha256": sha(plain / deploy.d45.FALLBACK_ZIP),
                                    "passed": sha(plain / deploy.d45.FALLBACK_ZIP) == R1_ZIP}
    languages = sorted({*dev.language, "IsiXhosa", "Kazakh"})
    grid = pairs[["painting", "image"]].drop_duplicates().merge(pd.DataFrame({"language": languages}), how="cross")
    decoys = grid.merge(pairs[KEYS], on=KEYS, how="left", indicator=True).query("_merge == 'left_only'")
    mixed = pd.concat([pairs, decoys[[*KEYS, "image"]].sample(120, random_state=46)]).sample(frac=1., random_state=46)
    shuffled = run("shuffled_with_decoys", trial, mixed)
    for name, archive, column in (("primary", deploy.d45.PRIMARY_ZIP, row), ("fallback", deploy.d45.FALLBACK_ZIP, "R1")):
        frame = submission.validate_archive(shuffled / archive, mixed)
        compare(f"shuffled_with_decoys_{name}", pairs, frame, column)
        checks[f"shuffled_with_decoys_{name}"]["passed"] &= len(frame) == len(mixed)
    names = sorted(dev.painting.unique())
    alias = {n: f"check_{i:03d}" for i, n in enumerate(names)}
    renamed = pairs.assign(painting=pairs.painting.map(alias))
    test = {n: features[n].loc[names].rename(index=alias) for n in (*plan.ENCODERS, plan.ARM)}
    k1 = deploy.k1_predictions(package, renamed, test, config)
    back = {v: k for k, v in alias.items()}
    k1 = {n: f.assign(painting=f.painting.map(back)) for n, f in k1.items()}
    tv = pd.read_csv(args.c6_trainval, dtype={"painting": str, "language": str})
    final = {n: r45.plan.final(k1[n], c, pairs, config) for n, c in (("trainval", tv), ("trainonly", c6))}
    p, f = final["trainval"].p_positive.to_numpy(), final["trainonly"].p_positive.to_numpy()
    # Reference for the Kaggle rehearsal (make_exp046_rehearsal.py check).
    pairs[KEYS].merge(final["trainval"][[*KEYS, "p_positive"]].rename(columns={"p_positive": "p_primary"}), on=KEYS).merge(
        final["trainonly"][[*KEYS, "p_positive"]].rename(columns={"p_positive": "p_fallback"}), on=KEYS).to_csv(
        args.receipt.with_name("rehearsal_reference.csv"), index=False, lineterminator="\n", float_format="%.6f")
    scores = deploy.d45.science.development_scores(r45.dev_gold(ctx), {"primary": final["trainval"]},
                                                   ctx.config["test_like_excluded"])["primary"]
    record = {"in_sample_development": scores, "note": "in-sample: Development is training data here; not a score",
              "correlation_primary_fallback": float(np.corrcoef(p, f)[0, 1]),
              "primary": {"mean": float(p.mean()), "sd": float(p.std())},
              "fallback": {"mean": float(f.mean()), "sd": float(f.std())}}
    passed = all(c["passed"] for c in checks.values())
    write(args.receipt, {"status": "PASS" if passed else "FAIL", "row": row, "checks": checks, "trainval": record,
                         "package_zip_sha256": read(args.package.with_suffix(".json"))["zip_sha256"],
                         "platform": sys.platform, "seconds": time.time() - tick})
    print(args.receipt.read_text())
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
