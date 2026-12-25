"""ST2 prediction: kriging over a painting's revealed languages, plus the January submission path.

Needs only numpy and pandas, and never imports ``st3``: ST3 enters as a table ``painting, language, p``. The January
notebook embeds this file unchanged, so keep it self-contained.

Model, in p_positive units, for painting i and language l:  observed_il = m_il + r_il + e_il,  r_i ~ (0, Sigma),
Var(e_il) = m_il (1 - m_il) / n_il.  Prediction for a hidden language t from the revealed set R:
    q_t = m_t + Sigma_tR (Sigma_RR + D_R)^-1 (observed_R - m_R)
S3 uses the language prior as m, S4 the ST3 prediction. S5 adds a logit offset and temperature per target language.
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

LANGUAGES = ("Arabic Burmese Chinese Darija Emakhuwa English Hausa Hindi Igbo Indonesian IsiNdebele IsiXhosa IsiZulu "
             "Kazakh Kinyarwanda Korean Kyrgyz Malay Setswana Swahili Tagalog Tamil Thai Turkish Urdu Uzbek "
             "Vietnamese Yoruba").split()
INDEX = {name: i for i, name in enumerate(LANGUAGES)}
KEYS = ["painting", "source_language", "target_language"]
COLUMNS = KEYS + ["p_positive"]
LOW, HIGH = .01, .99
MIN_ANNOTATORS = 5
MAX_ANNOTATORS = 40


class InputError(ValueError):
    """An input file breaks the contract. The message says which file and what to do."""


def clip(p):
    return np.clip(p, LOW, HIGH)


def logit(p):
    p = clip(p)
    return np.log(p / (1 - p))


def infer_counts(share):
    """Annotator count behind a revealed share. The official input has no count, so take the smallest n >= 5 for which
    some k/n equals the share to six decimals. Unanimous and simple shares may come from more annotators."""
    share = np.asarray(share, dtype=float)
    n = np.arange(MIN_ANNOTATORS, MAX_ANNOTATORS + 1)
    fits = np.abs(np.round(share[..., None] * n) / n - share[..., None]) <= 1.5e-6
    return np.where(fits.any(-1), n[fits.argmax(-1)], MIN_ANNOTATORS)


# ---------------------------------------------------------------- kriging

def covariance(residual, mean, n, kappa):
    """Noise-corrected covariance of the true residuals across languages.

    ``residual``, ``mean``, ``n`` are paintings x languages, n = 0 where nothing was observed. Off-diagonal moments are
    unbiased because languages have different annotators. The diagonal removes the binomial noise:
    E r^2 = V + (m(1-m) - V)/n. Every entry is shrunk toward one common variance and correlation with ``kappa``
    pseudo-paintings, which also covers languages without data, then projected to positive semidefinite."""
    seen = n > 0
    e = np.where(seen, residual, 0.)
    inverse = np.where(seen, 1 / np.maximum(n, 1), 0.)
    count = seen.sum(0).astype(float)
    top = (e ** 2 - np.where(seen, mean * (1 - mean), 0.) * inverse).sum(0)
    bottom = (seen - inverse).sum(0)
    common = max(top.sum() / bottom.sum(), 1e-4)
    raw = np.divide(top, bottom, out=np.full(len(top), common), where=bottom > 0)
    variance = np.maximum((count * raw + kappa * common) / (count + kappa), .1 * common)
    both = seen.T.astype(float) @ seen
    cross = e.T @ e
    scale = np.sqrt(np.outer(variance, variance))
    off = ~np.eye(len(top), dtype=bool)
    rho = float(np.clip(cross[off].sum() / (both * scale)[off].sum(), 0., .99))
    sigma = (cross + kappa * rho * scale) / (both + kappa)
    sigma[~off] = variance
    values, vectors = np.linalg.eigh((sigma + sigma.T) / 2)
    return (vectors * np.maximum(values, 1e-6)) @ vectors.T


def krige(sigma, mean, observed, n, revealed):
    """Predictions for every painting and language. Only cells with ``revealed`` enter; the rest may hold anything."""
    size = sigma.shape[0]
    mean = np.asarray(mean, dtype=float)
    inside = np.where(revealed, clip(mean), .5)
    noise = np.where(revealed, inside * (1 - inside) / np.maximum(n, 1), 1.)
    gate = revealed.astype(float)
    system = sigma[None] * gate[:, :, None] * gate[:, None, :]
    system[:, np.arange(size), np.arange(size)] += noise
    rhs = np.where(revealed, np.where(revealed, observed, 0.) - np.where(revealed, mean, 0.), 0.)
    weights = np.linalg.solve(system, rhs[..., None])[..., 0] * gate
    return mean + weights @ sigma


# ---------------------------------------------------------------- calibration (S5)

def calibrate(x, k, n, weight, ridge, steps=50):
    """Minimise sum weight * binomial loss of sigmoid(a + b x) + ridge/2 (a^2 + (b-1)^2). Returns a, b."""
    a, b = 0., 1.
    if len(x) == 0:
        return a, b
    design = np.c_[np.ones(len(x)), x]
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(a + b * x)))
        gradient = design.T @ (weight * (n * p - k)) + ridge * np.array([a, b - 1])
        hessian = (design * (weight * n * p * (1 - p))[:, None]).T @ design + ridge * np.eye(2)
        step = np.linalg.solve(hessian, gradient)
        a, b = a - step[0], b - step[1]
        if np.abs(step).max() < 1e-10:
            break
    return float(a), float(b)


def apply_calibration(p, table):
    """``table`` is languages x (offset, temperature); ``p`` has languages on its last axis."""
    table = np.asarray(table, dtype=float)
    return 1 / (1 + np.exp(-(table[:, 0] + table[:, 1] * logit(p))))


# ---------------------------------------------------------------- January input and output

def read_test(path):
    """The official ST2 input: painting, source_language, target_language, source_p_positive."""
    try:
        frame = pd.read_csv(path, dtype={c: str for c in KEYS}, keep_default_na=False)
    except FileNotFoundError:
        raise InputError(f"ST2 test file not found: {path}") from None
    needed = KEYS + ["source_p_positive"]
    missing = [c for c in needed if c not in frame]
    if missing:
        raise InputError(f"{path}: missing columns {missing}; found {list(frame)}. The official format changed: stop.")
    frame["source_p_positive"] = pd.to_numeric(frame.source_p_positive, errors="coerce")
    bad = ~frame.source_p_positive.between(0, 1)
    if frame.empty or bad.any():
        raise InputError(f"{path}: empty, or {int(bad.sum())} source_p_positive values are not in [0, 1]")
    if frame.duplicated(KEYS).any():
        raise InputError(f"{path}: {int(frame.duplicated(KEYS).sum())} duplicate triples")
    unknown = sorted((set(frame.source_language) | set(frame.target_language)) - set(LANGUAGES))
    if unknown:
        raise InputError(f"{path}: unknown languages {unknown}")
    if (frame.groupby(["painting", "source_language"]).source_p_positive.nunique() > 1).any():
        raise InputError(f"{path}: one source language has two different shares on the same painting")
    sources = set(zip(frame.painting, frame.source_language))
    if any(cell in sources for cell in zip(frame.painting, frame.target_language)):
        raise InputError(f"{path}: a target language is also a revealed source on the same painting")
    return frame


def read_st3(path):
    """The ST3 contract: painting, language, p. The January full grid has p_primary instead, which is renamed."""
    frame = pd.read_csv(path, dtype={"painting": str, "language": str}, keep_default_na=False)
    if "p" not in frame and "p_primary" in frame:
        frame = frame.rename(columns={"p_primary": "p"})
    if not {"painting", "language", "p"} <= set(frame):
        raise InputError(f"{path}: needs painting, language and p (or p_primary); found {list(frame)}")
    frame = frame[["painting", "language", "p"]].copy()
    frame["p"] = pd.to_numeric(frame.p, errors="coerce")
    if frame.empty or not frame.p.between(0, 1).all():
        raise InputError(f"{path}: empty, or some ST3 values are missing or outside [0, 1]")
    if frame.duplicated(["painting", "language"]).any():
        raise InputError(f"{path}: duplicate painting-language rows")
    return frame


def tensors(test, st3=None):
    """Paintings x languages arrays of the revealed cells, and of the ST3 mean when ``st3`` is given."""
    paintings = sorted(set(test.painting))
    row = {p: i for i, p in enumerate(paintings)}
    shape = (len(paintings), len(LANGUAGES))
    observed, n, revealed = np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=bool)
    source = test.drop_duplicates(["painting", "source_language"])
    at = source.painting.map(row).to_numpy(), source.source_language.map(INDEX).to_numpy()
    observed[at], revealed[at] = source.source_p_positive, True
    n[at] = infer_counts(source.source_p_positive.to_numpy())
    if st3 is None:
        return row, observed, n, revealed, None
    needed = set(zip(test.painting, test.source_language)) | set(zip(test.painting, test.target_language))
    absent = sorted(needed - set(zip(st3.painting, st3.language)))
    if absent:
        raise InputError(f"The ST3 grid misses {len(absent)} of {len(needed)} painting-language cells, e.g. {absent[:3]}."
                         " Check that it comes from the 10 January run. To submit without ST3, leave the ST3 file out.")
    mean = np.full(shape, np.nan)
    use = st3[st3.painting.isin(row) & st3.language.isin(INDEX)]
    mean[use.painting.map(row).to_numpy(), use.language.map(INDEX).to_numpy()] = clip(use.p.to_numpy())
    return row, observed, n, revealed, mean


def predict(test, model, st3=None, system=None):
    """p_positive for every row of ``test``, in its order. Without ``st3`` the system is S3 (no image)."""
    system = system or (model["selected"] if st3 is not None else "S3")
    if system not in ("S3", "S4", "S5"):
        raise InputError(f"System {system} has no January path")
    if system != "S3" and st3 is None:
        raise InputError(f"{system} needs the ST3 grid")
    row, observed, n, revealed, mean = tensors(test, None if system == "S3" else st3)
    if system == "S3":
        mean = np.tile(np.asarray(model["S3"]["prior"], dtype=float), (len(row), 1))
        sigma = np.asarray(model["S3"]["sigma"], dtype=float)
    else:
        sigma = np.asarray(model["S4"]["sigma"], dtype=float)
    # A language missing from the ST3 grid is neither source nor target here (tensors checked that), so any value does.
    q = krige(sigma, np.where(np.isnan(mean), .5, mean), observed, n, revealed)
    if system == "S5":
        q = apply_calibration(q, model["S5"]["table"])
    cells = q[test.painting.map(row).to_numpy(), test.target_language.map(INDEX).to_numpy()]
    return test[KEYS].assign(p_positive=np.round(clip(cells), 6))


def check_predictions(frame, test):
    if list(frame) != COLUMNS:
        raise InputError(f"Submission columns are {list(frame)}")
    mine, wanted = list(map(tuple, frame[KEYS].to_numpy())), list(map(tuple, test[KEYS].to_numpy()))
    if len(mine) != len(set(mine)) or set(mine) != set(wanted):
        raise InputError(f"Submission triples differ from the test file: {len(set(wanted) - set(mine))} missing, "
                         f"{len(set(mine) - set(wanted))} extra, {len(mine) - len(set(mine))} duplicated")
    p = frame.p_positive.to_numpy(dtype=float)
    if not (np.isfinite(p).all() and (p >= LOW).all() and (p <= HIGH).all()):
        raise InputError("Submission has a missing value or one outside [0.01, 0.99]")


def write_zip(frame, test, path):
    """Deterministic ZIP with one predictions.csv, validated by reading it back."""
    check_predictions(frame, test)
    data = frame.to_csv(index=False, lineterminator="\n", float_format="%.6f").encode("utf-8")
    member = zipfile.ZipInfo("predictions.csv", (1980, 1, 1, 0, 0, 0))
    member.compress_type, member.external_attr, member.create_system = zipfile.ZIP_DEFLATED, 0o644 << 16, 3
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, data, compresslevel=6)
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != ["predictions.csv"]:
            raise InputError(f"{path}: unexpected ZIP members")
        back = pd.read_csv(io.BytesIO(archive.read("predictions.csv")), dtype={c: str for c in KEYS},
                           keep_default_na=False)
    check_predictions(back, test)
    return sha256(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def january(test_csv, model, output, st3_csv=None, log=print):
    """Validate, predict, validate the submission, write the ZIPs and a receipt. No ST3 file means S3 only."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    test = read_test(test_csv)
    log(f"Validate: {len(test)} triples, {test.painting.nunique()} paintings, "
        f"{test.target_language.nunique()} target languages")
    st3 = None
    if st3_csv is not None and str(st3_csv) != "":
        if not Path(st3_csv).is_file():
            raise InputError(f"ST3 grid not found at {st3_csv}. To submit without ST3, leave the path empty.")
        st3 = read_st3(st3_csv)
    receipt = {"state": "COMPLETE", "triples": len(test), "paintings": int(test.painting.nunique()),
               "test_sha256": sha256(test_csv), "st3_sha256": sha256(st3_csv) if st3 is not None else None,
               "model_id": model["id"], "submissions": {}}
    primary = None
    if st3 is not None:
        primary = predict(test, model, st3)
        name = "st2_primary_submission.zip"
        receipt["submissions"][name] = {"system": model["selected"], "sha256": write_zip(primary, test, output / name)}
    fallback = predict(test, model, system="S3")
    name = "st2_fallback_submission.zip"
    receipt["submissions"][name] = {"system": "S3", "sha256": write_zip(fallback, test, output / name)}
    receipt["submit"] = next(iter(receipt["submissions"]))
    if st3 is None:
        log("WARNING: no ST3 grid. Only the no-image fallback (S3) was written.")
    else:
        receipt["mean_abs_difference_primary_fallback"] = float(
            (primary.p_positive - fallback.p_positive).abs().mean())
    (output / "st2_january_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    log(f"COMPLETE. Submit {receipt['submit']} ({receipt['submissions'][receipt['submit']]['system']})")
    return receipt


def main(arguments=None):
    parser = argparse.ArgumentParser(description="ST2 January submission (CPU)")
    parser.add_argument("--test", required=True)
    parser.add_argument("--st3", default=None, help="st3_fullgrid_predictions.csv; leave out for the S3 fallback")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(arguments)
    january(args.test, json.loads(Path(args.model).read_text(encoding="utf-8")), args.output, args.st3)


if __name__ == "__main__":
    main()
