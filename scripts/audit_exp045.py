#!/usr/bin/env python3
"""Independent CPU audit of the EXP-045 full Kaggle run. Run it on Linux (WSL): the K1 checks are exact there.

Verifies the delivered archives, every seal, the run identity, environment and worker pins, and the population
receipts against a separate recount of the official annotations. Then recomputes from the archived files, not from
the run's metric JSON:
- K1 train-only and train+val: predictions of the saved heads and banks on Development, against the archived EXP-042
  columns and the run's table;
- the C6 train-only replay: predictions and all adapter tensors against the EXP-037 bundle, and both Contrasts;
- both composed systems (own numpy arithmetic), their scores, spreads and correlation; the R1 ZIP rebuilt;
- the rehearsal: pairs matched through the image names (not the run's alias), max |dp|, Contrast, decoys, budget.
The January package is checked file by file against one rebuilt from the sealed results; with ``--january-b64`` the
delivered file itself is decoded and checked. Any metric difference above 1e-9 is a mismatch.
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(_path))

import audit_exp043 as a43  # noqa: E402
import run_exp045 as worker  # noqa: E402
from audit_exp038 import Audit  # noqa: E402
from st3 import data, submission  # noqa: E402
from st3 import exp045 as plan  # noqa: E402
from st3.data import KEYS  # noqa: E402
from st3.exp036_io import read, sha  # noqa: E402
from st3.exp038_io import Clock, write_submission  # noqa: E402
from st3.metrics import score  # noqa: E402

FILES = {"exp045_results.zip": "c0eea3bbaedeed1b2d46408e0f765348bf877715e994ffddab53652e0e5131c2",
         "exp045_progress.zip": "a57109cccf32888a7f5f264bac06227eec826c98136ece5c9fe2fb4dd6a5a3dc",
         "exp045_best_submission.zip": "61246ae3964a1b0bb7c27e623de13b37f3ff3bcb15472b8ee86e158b5eb7dd86"}
EXPECTED = {"overlay_manifest_sha256": "b9460f32023325f4a9aa4f5709c00a0c2479cac4bb8cb2e722a682203036ec94",
            "base_manifest_sha256": "026720f406c02236aeaf5bfdc806853816323b66267f81f0e3e2dbbfe1ce7e0e",
            "source": "7143363b0a0412da739810ebf01cb5bb4027a6cf", "python": "3.12.10", "gpu": "Tesla T4"}
SEALS = {"validate", "compose", "rehearsal", "k1/trainonly", "k1/trainval", "jobs/captions_trainval",
         "jobs/C6_trainonly_replay", "jobs/C6_trainval", "jobs/C6_trainonly_replay/bundle", "jobs/C6_trainval/bundle"}
a43.EXPECTED = EXPECTED


def seals_audit(root, audit, label):
    run, found = read(root / "run.json"), {}
    for path in sorted(root.rglob("seal.json")):
        name, meta = path.parent.relative_to(root).as_posix(), read(path)
        identity = meta["identity"]
        if path.parent.name == "bundle":
            ok = identity == {"job": path.parent.parent.name}
        elif "job" in identity:
            wanted = {"trainonly": "K1_trainonly", "trainval": "K1_trainval"}.get(path.parent.name, path.parent.name)
            ok = identity["job"]["name"] == wanted and {k: v for k, v in identity.items() if k != "job"} == {
                k: run[k] for k in identity if k != "job"}
        else:
            ok = identity == run | {"mode": "full"}
        present = {p.relative_to(path.parent).as_posix() for p in path.parent.rglob("*") if p.is_file()} - {"seal.json"}
        ok &= present == set(meta["files"]) and all(sha(path.parent / n) == d for n, d in meta["files"].items())
        found[name] = audit.require(f"{label} seal {name}", ok)
    audit.require(f"{label} seal coverage", set(found) == SEALS)
    return found


def environment_audit(root, audit):
    run, config = read(root / "run.json"), read(ROOT / "configs/exp045.json")
    for key, value in EXPECTED.items():
        audit.require(f"identity {key}", run[key] == value)
    audit.require("transformers 4.57.6", run["packages"]["transformers"] == "4.57.6")
    audit.require("run config is the committed config", read(root / "configs_used.json")["exp045"] == config)
    validate = read(root / "validate/validate.json")
    statuses = {k: v["status"] for k, v in validate.items() if isinstance(v, dict) and "status" in v}
    audit.require("every Validate check PASS", len(statuses) == 15 and set(statuses.values()) == {"PASS"})
    audit.require("two T4s", validate["gpu_list"] == [0, 1])
    pins = config["worker_pins"]["files_sha256"] | config["worker_pins"].get("runtime_only_sha256", {})
    audit.require("worker pins", validate["worker_pins"]["result"]["files_sha256"] == pins)
    for rel, value in pins.items():
        audit.require(f"worker pin {rel} equals this checkout",
                      plan.digest((ROOT / rel).read_bytes()) == value
                      or plan.digest((ROOT / rel).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")) == value)
    return {"run": run, "validate": statuses, "worker_pins": len(pins)}


def recount(annotations, minimum=5):
    """Binary vote counts per pair, straight from the annotation rows."""
    rows = annotations.loc[annotations.emotion.isin(data.POSITIVE | data.NEGATIVE)]
    table = rows.assign(k=rows.emotion.isin(data.POSITIVE)).groupby(KEYS).k.agg(["sum", "size"]).reset_index()
    return table.loc[table["size"].ge(minimum)].rename(columns={"sum": "k", "size": "n"}).reset_index(drop=True)


def population_audit(ctx, root, audit):
    train = pd.read_csv(ctx.base / "training/annotations.csv", dtype=str, keep_default_na=False)
    val = pd.read_csv(worker.val_file(ctx), dtype=str, keep_default_na=False)
    a, b = recount(train), recount(val)
    gold = pd.read_csv(ctx.base / "scoring/dev_gold.csv")
    b = b.merge(data.read_dev_input(ctx.base)[KEYS], on=KEYS)
    merged = b.merge(gold, on=KEYS, suffixes=("", "_gold"))
    audit.require("val votes equal the Development gold", len(merged) == len(gold) == len(b)
                  and (merged.k == merged.k_gold).all() and (merged.n == merged.n_gold).all())
    audit.require("splits share no painting", not set(a.painting) & set(b.painting))
    mine = {"paintings": a.painting.nunique() + b.painting.nunique(), "pairs": len(a) + len(b),
            "train_paintings": a.painting.nunique(), "val_paintings": b.painting.nunique(), "val_pairs": len(b),
            "languages": len(set(a.language) | set(b.language)), "votes": int(a.n.sum() + b.n.sum())}
    receipts = {"validate": read(root / "validate/validate.json")["population"]["result"]["trainval"],
                "captions": read(root / "jobs/captions_trainval/captions.json")["population"],
                "k1": read(root / "k1/trainval/fit.json")["population"],
                "c6": read(root / "jobs/C6_trainval/train.json")["leakage"]["population"]}
    for name, receipt in receipts.items():
        audit.require(f"population receipt {name}", all(receipt[k] == v for k, v in mine.items())
                      and receipt["duplicate_paintings"] == receipt["image_overlap"] == 0)
    replay = read(root / "jobs/C6_trainonly_replay/train.json")
    audit.require("replay trained without Development", replay["training_paintings"] == a.painting.nunique()
                  and all(replay["leakage"][k] == 0 for k in ("development_in_training_list",
                                                             "development_in_caption_targets", "development_in_sampler")))
    captions = read(root / "jobs/captions_trainval/captions.json")
    return mine | {k: captions[k] for k in ("target_pairs", "val_target_pairs", "val_pairs_masked",
                                            "training_rows_vs_sealed")}


def tensors(tree, prefix=""):
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from tensors(value, f"{prefix}/{key}")
    else:
        yield prefix, tree


def contrast_of(gold, frame, languages=None):
    block = gold if languages is None else gold.loc[~gold.language.isin(languages)]
    result = score(block[[*KEYS, "k", "n"]], block[KEYS].merge(frame, on=KEYS, validate="one_to_one"))
    return {k: result[k] for k in ("cultural_contrast", "log_loss")}


def systems_audit(ctx, root, scratch, audit):
    import torch

    dev, compose = worker.dev_pairs(ctx), read(root / "compose/compose.json")
    table = dev[KEYS].merge(pd.read_csv(root / "compose/development_predictions.csv", dtype=worker.KEY_TYPES), on=KEYS,
                            validate="one_to_one")
    archived = dev[KEYS].merge(pd.read_csv(ctx.overlay / "exp042/development_predictions.csv", dtype=worker.KEY_TYPES),
                               on=KEYS, validate="one_to_one")
    out = {"k1_replay": {}}
    frame = worker.k1_predict(ctx, root / "k1/trainonly/bundle", dev)
    for column in (plan.ARM, "K1_mix", "K1"):
        difference = np.abs(frame[column].to_numpy() - archived[column].to_numpy())
        out["k1_replay"][column] = {"rows_differing": int((difference > 0).sum()),
                                    "max_abs_difference": float(difference.max())}
        audit.require(f"K1 train-only replay {column} exact", difference.max() == 0)
    alias = {n: f"audit_{i:03d}" for i, n in enumerate(sorted(dev.painting.unique()))}
    refit = worker.k1_predict(ctx, root / "k1/trainval/bundle", dev, alias)
    audit.require("K1 train+val predictions rebuilt", np.array_equal(refit.K1.to_numpy(), table.K1_trainval.to_numpy()))
    c6 = {n: dev[KEYS].merge(pd.read_csv(root / f"jobs/{n}/heldout.csv", dtype=worker.KEY_TYPES), on=KEYS,
                             validate="one_to_one").p_positive.to_numpy() for n in (plan.REPLAY, plan.TRAINVAL)}
    old = worker.archived_c6(ctx).p_positive.to_numpy()
    gold = pd.read_csv(ctx.base / "scoring/dev_gold.csv")
    a, b = (dict(tensors(torch.load(p / "inference.pt", map_location="cpu", weights_only=True)))
            for p in (worker.archived_c6_bundle(ctx), root / f"jobs/{plan.REPLAY}/bundle"))
    differing = [k for k in a if not (torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k])]
    replay = {"rows": len(old), "rows_equal": int((c6[plan.REPLAY] == old).sum()), "tensors": len(a),
              "tensors_differing": len(differing),
              "contrast": {n: contrast_of(gold, dev[KEYS].assign(p_positive=v))["cultural_contrast"]
                           for n, v in (("replay", c6[plan.REPLAY]), ("archived", old))}}
    audit.require("C6 replay bitwise", replay["rows_equal"] == len(old) == 849 and a.keys() == b.keys()
                  and not differing)
    for name, value in replay["contrast"].items():
        audit.same(f"C6 {name} Contrast", value, compose["c6_replay"]["development_contrast"][name])
    out["c6_replay"] = replay
    audit.require("composition", compose["composition"] == {"case": "K1_TV+C6_TV", "primary_c6": "trainval", "flags": []}
                  and compose["c6_replay"]["verdict"] == "PASS" and not compose["failed_jobs"])
    finals = {plan.PRIMARY: np.round(.8 * refit.K1.to_numpy() + .2 * c6[plan.TRAINVAL], 6),
              plan.FALLBACK: np.round(.8 * archived.K1.to_numpy() + .2 * old, 6)}
    out["development"] = {}
    excluded = ctx.config["test_like_excluded"]
    for name, values in finals.items():
        audit.require(f"{name} composed values", np.abs(values - table[name].to_numpy()).max() < 1e-9)
        frame = dev[KEYS].assign(p_positive=values)
        theirs = compose["sanity"]["development_in_sample_scores"][name]
        mine = {"full": contrast_of(gold, frame), "evaluation_like": contrast_of(gold, frame, excluded)}
        for scope in mine:
            for metric in mine[scope]:
                audit.same(f"{name} {scope} {metric}", mine[scope][metric], theirs[scope][metric])
        spread = {"mean": float(values.mean()), "sd": float(values.std())}
        for key, value in spread.items():
            audit.same(f"{name} {key}", value, compose["sanity"]["predictions"][name][key])
        out["development"][name] = mine | spread
    out["correlation"] = audit.same("correlation", np.corrcoef(*finals.values())[0, 1],
                                    compose["sanity"]["correlation_primary_fallback"])
    archive = write_submission(dev[KEYS].assign(p_positive=finals[plan.FALLBACK]), dev, scratch / "r1", "rebuilt")
    out["r1_zip_sha256"] = sha(archive)
    audit.require("R1 ZIP rebuilt byte for byte", sha(archive) == FILES["exp045_best_submission.zip"])
    return out, dev, gold, finals[plan.FALLBACK]


def rehearsal_audit(ctx, root, dev, gold, r1, audit):
    archived = read(root / "rehearsal/rehearsal.json")
    inputs = pd.read_csv(root / "rehearsal/rehearsal_input.csv", dtype=str)
    predictions = submission.validate_archive(root / "rehearsal" / worker.deploy.FALLBACK_ZIP, inputs)
    primary = submission.validate_archive(root / "rehearsal" / worker.deploy.PRIMARY_ZIP, inputs)
    joined = inputs.merge(predictions, on=KEYS, validate="one_to_one")
    mine = dev.assign(archived=r1).merge(joined[["image", "language", "p_positive"]], on=["image", "language"],
                                         validate="one_to_one")
    difference = np.abs(mine.p_positive - mine.archived)
    scores = {"rehearsal": contrast_of(gold, mine[[*KEYS, "p_positive"]])["cultural_contrast"],
              "archived": contrast_of(gold, dev[KEYS].assign(p_positive=r1))["cultural_contrast"]}
    out = {"pairs": len(inputs), "images": inputs.image.nunique(), "real_pairs": len(mine),
           "decoy_pairs": len(inputs) - len(mine), "max_abs_difference": float(difference.max()),
           "pairs_differing": int((difference > 0).sum()), "contrast_difference": scores["rehearsal"] - scores["archived"]}
    audit.require("rehearsal coverage", len(mine) == 849 and len(inputs) == 885 and inputs.image.nunique() == 93)
    audit.same("rehearsal max |dp|", out["max_abs_difference"], archived["max_abs_difference"])
    audit.same("rehearsal Contrast difference", out["contrast_difference"], archived["development_contrast_difference"])
    rule = ctx.config["rehearsal"]
    out["verdict"] = "REHEARSAL_PASS" if out["max_abs_difference"] <= rule["maximum_abs_difference"] and abs(
        out["contrast_difference"]) <= rule["maximum_contrast_difference"] else "REHEARSAL_FAIL"
    audit.require("rehearsal verdict", out["verdict"] == archived["verdict"] == "REHEARSAL_PASS")
    q = primary.p_positive.to_numpy()
    audit.require("rehearsal primary finite", np.isfinite(q).all() and (q > 0).all() and (q < 1).all())
    receipt = read(root / "rehearsal/inference_receipt.json")
    for name in (worker.deploy.PRIMARY_ZIP, worker.deploy.FALLBACK_ZIP):
        audit.require(f"rehearsal {name} SHA", sha(root / "rehearsal" / name) == receipt["archives"][name]["sha256"])
    budget = archived["january_budget"]
    stages = budget["stages"].values()
    projected = sum(s["load_seconds"] + (s["rehearsal_seconds"] - s["load_seconds"]) * 342 / 93 for s in stages)
    upper = sum(max(s["rehearsal_seconds"], s["rehearsal_seconds"] * 342 / 93) for s in stages)
    audit.same("budget inference", projected, budget["inference_seconds"])
    audit.same("budget upper bound", upper, budget["inference_upper_bound_seconds"])
    out["january_seconds"] = {"inference": projected, "inference_upper_bound": upper, "total": projected + 1800,
                              "total_upper_bound": upper + 1800}
    return out


def rebuild_january(ctx, root, output):
    """The package from the sealed results and the overlay's runtime, through the run's own builder."""
    ctx.root, ctx.output = root, output
    ctx.identity = read(root / "run.json") | {"mode": "full"}
    package = worker.build_january(ctx, read(root / "compose/compose.json"))
    receipt = worker.export_january(ctx, package)
    members = {p.relative_to(package).as_posix(): sha(p) for p in sorted(package.rglob("*")) if p.is_file()}
    shutil.rmtree(package)
    return receipt, members


def january_audit(b64, receipt, members, audit):
    """The delivered .b64: strict decoding, SHA-256, no nested archive, and the rebuilt package's exact members."""
    content = base64.b64decode(b"".join(Path(b64).read_bytes().split()), validate=True)
    found = {"b64_sha256": sha(Path(b64)), "zip_sha256": plan.digest(content), "zip_bytes": len(content)}
    if receipt:
        given = read(Path(receipt))
        audit.require("January SHA equals exp045_january.json", all(given[k] == v for k, v in found.items()))
    with ZipFile(io.BytesIO(content)) as z:
        manifest = json.loads(z.read("export_manifest.json"))
        mine = {n: plan.digest(z.read(n)) for n in z.namelist() if n != "export_manifest.json"}
    audit.require("January manifest", manifest["files"] == mine)
    audit.require("January members equal the rebuilt package", mine == members)
    return found | {"members": len(mine)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("closure", "base", "overlay", "scratch"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--january-b64", type=Path)
    parser.add_argument("--january-json", type=Path)
    args = parser.parse_args()
    audit, tick = Audit(), time.time()
    shutil.rmtree(args.scratch, ignore_errors=True)
    args.scratch.mkdir(parents=True)
    for name, value in FILES.items():
        audit.require(f"delivered {name}", sha(args.closure / "raw" / name) == value)
    roots, exports, seals = {}, {}, {}
    for label in ("results", "progress"):
        roots[label] = args.scratch / label
        with ZipFile(args.closure / f"raw/exp045_{label}.zip") as z:
            z.extractall(roots[label])
        exports[label] = a43.verify_archive(args.closure / f"raw/exp045_{label}.zip", roots[label], audit, label)
        seals[label] = seals_audit(roots[label], audit, label)
    root = roots["results"]
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_file() and rel.parts[0] in ("compose", "jobs", "k1", "rehearsal", "validate"):
            audit.require(f"progress {rel.as_posix()} equals results", sha(roots["progress"] / rel) == sha(path))
    environment = environment_audit(root, audit)
    ctx = worker.Context(base=args.base, overlay=args.overlay, root=args.scratch / "ctx", output=args.scratch,
                         base_sha=EXPECTED["base_manifest_sha256"], overlay_sha=EXPECTED["overlay_manifest_sha256"],
                         clock=Clock(time.time(), 10, 0))
    population = population_audit(ctx, root, audit)
    systems, dev, gold, r1 = systems_audit(ctx, root, args.scratch, audit)
    rehearsal = rehearsal_audit(ctx, root, dev, gold, r1, audit)
    (args.closure / "rebuilt_january").mkdir(exist_ok=True)
    rebuilt, members = rebuild_january(ctx, root, args.closure / "rebuilt_january")
    check = january_audit(args.closure / "rebuilt_january/exp045_january.b64",
                          args.closure / "rebuilt_january/exp045_january.json", members, audit)
    audit.require("January package contents", {"k1/trainval/heads.npz", "k1/trainval/banks.npz", "k1/trainonly/heads.npz",
                                               "k1/trainonly/banks.npz", "c6/trainval/inference.pt",
                                               "c6/trainonly/inference.pt", "training_population.csv",
                                               "january_package.json"} <= set(members))
    delivered = january_audit(args.january_b64, args.january_json, members, audit) if args.january_b64 else \
        "NOT DELIVERED: exp045_january.b64/.json are not in the owner's downloads; run again with --january-b64"
    result = {"exports": exports, "seals": seals, "environment": environment, "population": population,
              "systems": systems, "rehearsal": rehearsal, "decision": read(root / "decision.json")["decision"],
              "january_delivered": delivered, "january_rebuilt": rebuilt | check, "january_members": members,
              "jobs_seconds": {j["job"]: j["seconds"] for j in read(root / "refit_status.json")["ran"]},
              "mismatches": audit.mismatches, "largest_metric_difference": audit.largest,
              "platform": sys.platform, "seconds": time.time() - tick}
    (args.closure / "audit.json").write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"mismatches": audit.mismatches[:20], "count": len(audit.mismatches), "largest": audit.largest,
                      "systems": systems, "rehearsal": rehearsal, "population": population, "rebuilt": rebuilt | check,
                      "delivered": delivered}, indent=1, default=float))
    return 1 if audit.mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
