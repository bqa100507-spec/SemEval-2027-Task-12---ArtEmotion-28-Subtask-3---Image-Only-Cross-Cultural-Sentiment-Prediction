"""ST2-002 prediction: kriging with scaled residuals and source reliabilities, and the logit ensemble of arm D.

Needs only numpy, pandas and ``core``. The January notebook embeds this file unchanged next to ``core.py``.

    share = m + s z + e,  s = (m (1 - m))^gamma,  z ~ (0, Sigma),  Var(e) = c m (1 - m) / n
With gamma = 0 and c = 1 this is S4 of ST2-001, to the last bit.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import core
except ImportError:  # inside the notebook
    import st2_core as core

MAIN = np.isin(core.LANGUAGES, ["English", "Arabic", "Chinese"])
CURRENT = {"A": "current", "gamma": 0, "c_main": 1, "c_other": 1}
MEMBERS = ["kriging", "S3", "ABC", "S0m", "learner"]
RESEARCH = "NOT_FOR_SUBMISSION"


def spread(mean, gamma):
    m = core.clip(np.asarray(mean, dtype=float))
    return (m * (1 - m)) ** gamma


def krige(sigma, mean, observed, n, revealed, options, variance=False):
    """Predictions, and the posterior variance on request. Only cells with ``revealed`` enter."""
    size, mean = sigma.shape[0], np.asarray(mean, dtype=float)
    s, factor = spread(mean, options["gamma"]), np.where(MAIN, options["c_main"], options["c_other"])
    inside = np.where(revealed, core.clip(mean), .5)
    noise = np.where(revealed, inside * (1 - inside) / np.maximum(n, 1) * factor / s ** 2, 1.)
    gate = revealed.astype(float)
    system = sigma[None] * gate[:, :, None] * gate[:, None, :]
    system[:, np.arange(size), np.arange(size)] += noise
    rhs = np.where(revealed, (np.where(revealed, observed, 0.) - np.where(revealed, mean, 0.)) / s, 0.)
    weights = np.linalg.solve(system, rhs[..., None])[..., 0] * gate
    q = mean + s * (weights @ sigma)
    if not variance:
        return q
    cross = sigma[None] * gate[:, :, None]
    return q, s ** 2 * (np.diag(sigma) - (cross * np.linalg.solve(system, cross)).sum(1))


def multi_source(member, observed, revealed):
    """S0m from its stored coefficients: paintings x languages."""
    used, coef = np.asarray(member["used"], dtype=int), np.asarray(member["coef"], dtype=float)
    target, flag, centred, level = coef.reshape(4, len(used))
    shift = np.where(revealed, np.where(revealed, observed, 0.) - np.asarray(member["prior"], dtype=float), 0.)
    mean = shift.sum(1) / np.maximum(revealed.sum(1), 1)
    base = member["intercept"] + revealed[:, used] @ flag + shift[:, used] @ centred
    z = np.tile(base[:, None], (1, len(core.LANGUAGES)))
    z[:, used] += target + mean[:, None] * level
    return 1 / (1 + np.exp(-z))


def learner_features(mean, observed, revealed, variance):
    """paintings x languages x 5 continuous features."""
    count = revealed.sum(1)
    residual = np.where(revealed, np.where(revealed, observed, 0.) - mean, 0.)
    centre = residual.sum(1) / np.maximum(count, 1)
    sd = np.sqrt((np.where(revealed, residual - centre[:, None], 0.) ** 2).sum(1) / np.maximum(count, 1))
    wide = [np.tile(v[:, None], (1, mean.shape[1])) for v in (count.astype(float), centre, sd)]
    return np.stack([core.logit(mean), *wide, variance], axis=-1)


def learner(member, kriging, features):
    x = (features - np.asarray(member["mean"])) / np.asarray(member["sd"])
    return 1 / (1 + np.exp(-(core.logit(kriging) + x @ np.asarray(member["coef"]) + np.asarray(member["languages"]))))


def mix(weights, members):
    """``members``: list of probabilities in the order of MEMBERS."""
    z = sum(w * core.logit(p) for w, p in zip(weights, members))
    return 1 / (1 + np.exp(-z))


def members_of(model, observed, n, revealed, mean, mean_abc):
    """Every member's prediction for one reveal pattern."""
    options, parts = model["options"], model["D"]
    sigma = {k: np.asarray(v, dtype=float) for k, v in (("NE", model["sigma"]), ("S3", parts["S3"]["sigma"]),
                                                        ("ABC", parts["ABC"]["sigma"]))}
    prior = np.tile(np.asarray(parts["S3"]["prior"], dtype=float), (len(observed), 1))
    q, variance = krige(sigma["NE"], mean, observed, n, revealed, options, True)
    return [q, krige(sigma["S3"], prior, observed, n, revealed, options),
            krige(sigma["ABC"], mean_abc, observed, n, revealed, options), multi_source(parts["S0m"], observed, revealed),
            learner(parts["learner"], q, learner_features(mean, observed, revealed, variance))]


def predict_arrays(model, observed, n, revealed, mean, mean_abc=None):
    mean = np.where(np.isnan(mean), .5, mean)
    if model.get("D") is None:
        return krige(np.asarray(model["sigma"], dtype=float), mean, observed, n, revealed, model["options"])
    return mix(model["D"]["weights"], members_of(model, observed, n, revealed, mean,
                                                 np.where(np.isnan(mean_abc), .5, mean_abc)))


# ---------------------------------------------------------------- January

def read_grid(path):
    """{NE or None, ABC} tables of the full grid file, read by the columns p_NE and p_ABC only."""
    frame = pd.read_csv(path, dtype={"painting": str, "language": str}, keep_default_na=False)
    if "p_ABC" not in frame and "p_NE" not in frame:
        if {"p_primary", "p_fallback"} <= set(frame):
            # The EXP-051 notebook copies the EXP-046 grid when NE failed; its p_primary is ABC.
            return {"NE": None, "ABC": None, "old_schema": True}
        raise core.InputError(f"{path}: needs the columns p_NE and p_ABC; found {list(frame)}")
    out = {"old_schema": False}
    for name in ("NE", "ABC"):
        out[name] = None
        if f"p_{name}" in frame:
            part = frame[["painting", "language", f"p_{name}"]].rename(columns={f"p_{name}": "p"})
            part["p"] = pd.to_numeric(part.p, errors="coerce")
            if part.empty or not part.p.between(0, 1).all():
                raise core.InputError(f"{path}: p_{name} is empty, missing or outside [0, 1]")
            if part.duplicated(["painting", "language"]).any():
                raise core.InputError(f"{path}: duplicate painting-language rows")
            out[name] = part
    return out


def predict(test, model, ne, abc=None):
    """p_positive of the selected ST2-002 row for every row of ``test``."""
    if model.get("D") is not None and abc is None:
        raise core.InputError("The selected row also reads p_ABC, and the grid does not have it")
    row, observed, n, revealed, mean = core.tensors(test, ne)
    mean_abc = core.tensors(test, abc)[4] if model.get("D") is not None else None
    q = predict_arrays(model, observed, n, revealed, mean, mean_abc)
    cells = q[test.painting.map(row).to_numpy(), test.target_language.map(core.INDEX).to_numpy()]
    return test[core.KEYS].assign(p_positive=np.round(core.clip(cells), 6))


def refusal(model, rehearsal):
    """Why this ST2-002 model may not write a submission, or an empty text."""
    if model.get("label") == RESEARCH and not rehearsal:
        return ("The embedded ST2-002 model was fitted on research NE predictions (NOT_FOR_SUBMISSION), so no primary was "
                "written. Do the clean refit and build the notebook again.")
    if model.get("label") not in (RESEARCH, "EVALUATION_DAY") or model.get("languages") != core.LANGUAGES:
        return "The embedded ST2-002 model has an unknown label or other languages, so no primary was written."
    return ""


NAMES = {"NE": "st2_primary_submission.zip", "ABC": "st2_fallback_ABC_submission.zip",
         "S3": "st2_fallback_noimage_submission.zip"}


def january(test_csv, model, old_model, output, st3_csv=None, rehearsal=False, log=print):
    """Write every submission the inputs allow and name the one to upload. S3 and ABC come from the ST2-001 model.

    The primary may be missing for three reasons (no grid, NE failed on 10 January, research model); each one is named
    and the best remaining file becomes the one to submit."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in NAMES.values():
        for old in (output / name, output / f"rehearsal_{name}"):
            old.unlink(missing_ok=True)
    test = core.read_test(test_csv)
    log(f"Validate: {len(test)} triples, {test.painting.nunique()} paintings, {test.target_language.nunique()} target languages")
    receipt = {"state": "COMPLETE", "rehearsal": rehearsal, "triples": len(test), "paintings": int(test.painting.nunique()),
               "test_sha256": core.sha256(test_csv), "st3_sha256": None, "submissions": {}, "warnings": [],
               "models": {"ST2-002": model["id"], "ST2-001": old_model["id"]}}
    frames, grid = {}, {"NE": None, "ABC": None}
    if st3_csv is not None and str(st3_csv) != "":
        if not Path(st3_csv).is_file():
            raise core.InputError(f"ST3 grid not found at {st3_csv}. To submit without ST3, leave the path empty.")
        receipt["st3_sha256"], grid = core.sha256(st3_csv), read_grid(st3_csv)
        if grid["old_schema"]:
            receipt["warnings"].append("The grid has no p_NE and p_ABC: NE failed on 10 January and p_primary is ABC.")
            grid["ABC"] = core.read_st3(st3_csv)
    else:
        receipt["warnings"].append("No ST3 grid: only the no-image fallback (S3) was written.")
    if grid["NE"] is not None and grid["ABC"] is not None and np.array_equal(grid["NE"].p, grid["ABC"].p):
        receipt["warnings"].append("p_NE equals p_ABC on every row: NE did not run. The ABC file is the one to submit.")
        grid["NE"] = None
    if grid["NE"] is not None and refusal(model, rehearsal):
        receipt["warnings"].append(refusal(model, rehearsal))
        grid["NE"] = None
    if grid["NE"] is not None:
        frames["NE"] = predict(test, model, grid["NE"], grid["ABC"]), model["selected"]
    elif grid["ABC"] is not None and not receipt["warnings"]:
        receipt["warnings"].append("The grid has no p_NE: the ABC file is the one to submit.")
    if grid["ABC"] is not None:
        frames["ABC"] = core.predict(test, old_model, grid["ABC"], "S4"), "ST2-001 S4"
    frames["S3"] = core.predict(test, old_model, system="S3"), "ST2-001 S3"
    for name, (frame, system) in frames.items():
        file = ("rehearsal_" if rehearsal else "") + NAMES[name]
        receipt["submissions"][file] = {"system": system, "st3": name if name != "S3" else None,
                                        "sha256": core.write_zip(frame, test, output / file)}
    best = next(iter(receipt["submissions"]))
    receipt["submit"] = "NOTHING, this is a rehearsal" if rehearsal else best
    receipt["would_submit"] = best
    first = next(iter(frames.values()))[0]
    receipt["mean_abs_difference_to_the_first"] = {
        k: float((f.p_positive - first.p_positive).abs().mean()) for k, (f, _) in frames.items()}
    (output / "st2_january_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    for text in receipt["warnings"]:
        log("WARNING: " + text)
    log(f"COMPLETE. SUBMIT: {receipt['submit']}")
    return receipt
