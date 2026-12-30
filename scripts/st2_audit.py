"""Independent check of ST2-001: S4 is recomputed with plain loops from the raw files, without importing ``st2.study``.
Covers the Development ZIP, one cross-validation draw per fold, the headline CV scores and the decision."""
import csv
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parents[1]
RUN = RUNS / "st2_001/run"
PROJECTION = []
POSITIVE, NEGATIVE = {"amusement", "awe", "contentment", "excitement"}, {"anger", "disgust", "fear", "sadness"}


def rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def clip(p):
    return min(.99, max(.01, p))


def count_behind(share):
    return next((n for n in range(5, 41) if any(abs(k / n - share) < 1.5e-6 for k in range(n + 1))), 5)


def covariance(cells, st3, paintings, languages, kappa):
    """Same estimator as the study, written as sums over paintings."""
    L = len(languages)
    cross, both, top, bottom, seen = np.zeros((L, L)), np.zeros((L, L)), np.zeros(L), np.zeros(L), np.zeros(L)
    for p in paintings:
        here = [(languages.index(l), k / n - clip(st3[p, l]), clip(st3[p, l]), n) for l, (k, n) in cells[p].items()]
        for a, ra, m, n in here:
            top[a] += ra ** 2 - m * (1 - m) / n
            bottom[a] += 1 - 1 / n
            seen[a] += 1
            for b, rb, _, _ in here:
                cross[a, b] += ra * rb
                both[a, b] += 1
    common = top.sum() / bottom.sum()
    variance = [max((seen[a] * (top[a] / bottom[a] if bottom[a] else common) + kappa * common) / (seen[a] + kappa),
                    .1 * common) for a in range(L)]
    pairs = [(a, b) for a in range(L) for b in range(L) if a != b]
    rho = sum(cross[a, b] for a, b in pairs) / sum(both[a, b] * math.sqrt(variance[a] * variance[b]) for a, b in pairs)
    sigma = np.diag(variance)
    for a, b in pairs:
        sigma[a, b] = (cross[a, b] + kappa * rho * math.sqrt(variance[a] * variance[b])) / (both[a, b] + kappa)
    # Positive semidefinite projection, written as a correction: remove each eigenvalue below 1e-6 and put 1e-6 there.
    fixed = sigma.copy()
    values, vectors = np.linalg.eigh(sigma)
    for value, vector in zip(values, vectors.T):  # eigenvectors are columns
        if value < 1e-6:
            fixed += (1e-6 - value) * np.outer(vector, vector)
    PROJECTION.append({"min_eigenvalue": float(np.linalg.eigvalsh(sigma).min()),
                       "largest_entry_change": float(np.abs(fixed - sigma).max()), "largest_entry": float(sigma.max())})
    return fixed


def krige(sigma, languages, st3, painting, revealed, target):
    index = [languages.index(l) for l in revealed]
    mean = [clip(st3[painting, l]) for l in revealed]
    system = sigma[np.ix_(index, index)] + np.diag([m * (1 - m) / count_behind(x) for m, x in
                                                     zip(mean, revealed.values())])
    weight = np.linalg.inv(system) @ (np.array(list(revealed.values())) - mean)
    return clip(clip(st3[painting, target]) + sigma[languages.index(target), index] @ weight)


def main():
    cells = {}
    for r in rows(RUNS.parent / "data/upstream/annotations/artelingo28_train_val.csv"):
        if r["split"] == "train" and r["emotion"] in POSITIVE | NEGATIVE:
            k, n = cells.setdefault(r["painting"], {}).get(r["language"], (0, 0))
            cells[r["painting"]][r["language"]] = k + (r["emotion"] in POSITIVE), n + 1
    cells = {p: {l: c for l, c in v.items() if c[1] >= 5} for p, v in cells.items()}
    st3, fold = {}, {}
    for r in rows(RUNS / "exp046/run2/p2/rows.csv"):
        st3[r["painting"], r["language"]], fold[r["painting"]] = float(r["ABC"]), int(r["fold"])
    for r in rows(RUNS / "exp046/run2/development/predictions.csv"):
        st3[r["painting"], r["language"]] = float(r["ABC"])
    languages = json.loads((ROOT / "configs/st2_january_model.json").read_text(encoding="utf-8"))["languages"]
    report = {}
    development = json.loads((RUN / "development.json").read_text(encoding="utf-8"))
    sigma = covariance(cells, st3, sorted(fold), languages, development["fits"]["p2"]["S4"]["kappa"])
    test, shown = list(rows(RUNS / "st2_001/official/phase_inputs/dev/st2_test.csv")), {}
    for r in test:
        shown.setdefault(r["painting"], {})[r["source_language"]] = float(r["source_p_positive"])
    with zipfile.ZipFile(RUNS / "st2_001/submissions/st2_001_S4_development.zip") as archive:
        text = archive.read("predictions.csv").decode().splitlines()
    saved = {(r["painting"], r["source_language"], r["target_language"]): float(r["p_positive"])
             for r in csv.DictReader(text)}
    gap = max(abs(saved[r["painting"], r["source_language"], r["target_language"]]
                  - krige(sigma, languages, st3, r["painting"], shown[r["painting"]], r["target_language"]))
              for r in test)
    report["development_S4"] = {"rows": len(saved), "expected": len(test), "max_abs_difference": gap}
    # Cross-validation: the reveal pattern comes from the study's own seed, everything else is recomputed.
    sys.path.insert(0, str(ROOT / "src"))
    from st2 import study
    weights = json.loads((ROOT / "configs/st2_reveal_propensity.json").read_text(encoding="utf-8"))["log_weights"]
    config = json.loads((ROOT / "configs/st2_001.json").read_text(encoding="utf-8"))
    order, worst = sorted(fold), 0.
    for f in range(1, 6):
        info = json.loads((RUN / f"folds/official_{f}.json").read_text(encoding="utf-8"))
        sigma = covariance(cells, st3, [p for p in order if fold[p] != f], languages, info["S4"]["kappa"])
        q = np.load(RUN / f"folds/official_{f}.npz")["S4"][0]
        for i, p in enumerate([p for p in order if fold[p] == f]):
            here = sorted(cells[p], key=languages.index)
            rng = np.random.default_rng([config["seed"], *p.encode("utf-8")])
            flags = study.draw_subset(np.exp([weights[languages.index(l)] for l in here]), len(here) // 2, rng)
            revealed = {l: round(cells[p][l][0] / cells[p][l][1], 6) for l, on in zip(here, flags) if on}
            for t in (l for l, on in zip(here, flags) if not on):
                if revealed:
                    worst = max(worst, abs(clip(q[i, languages.index(t)])
                                           - krige(sigma, languages, st3, p, revealed, t)))
    report["cv_S4_draw_0"] = {"folds": 5, "max_abs_difference": worst}
    cv = json.loads((RUN / "cv.json").read_text(encoding="utf-8"))
    main_run = cv["scenarios"]["official"]
    s = {k: v["log_loss"] for k, v in main_run["systems"].items()}
    wins = sum(main_run["systems"]["S5"]["folds"][f] < main_run["systems"]["S4"]["folds"][f] for f in "12345")
    accept = s["S4"] - s["S5"] >= .002 and wins >= 4 and s["S4"] - s["S5_nested"] > 0
    expected = min(("S0", "S0m", "S1", "S2", "S3"), key=s.get)
    expected = expected if s[expected] < s["S4"] else "S5" if accept else "S4"
    report["decision"] = {"recomputed": expected, "recorded": cv["decision"]["selected"]}
    report["psd_projection"] = PROJECTION
    report["state"] = "PASS" if gap <= 1e-6 and worst <= 1e-9 and expected == cv["decision"]["selected"] and len(
        saved) == len(test) else "FAIL"
    (RUNS / "st2_001/audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["state"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
