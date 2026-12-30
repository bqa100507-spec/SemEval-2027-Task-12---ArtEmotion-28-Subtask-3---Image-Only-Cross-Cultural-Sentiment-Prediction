"""Independent check of ST2-002. Imports neither ``st2.fit`` nor ``st2.blend``: data, covariance, kriging, arm D, metric,
bootstrap, rule and nested check are written again, mostly as plain loops. The reveal patterns come from ST2-001."""
import argparse
import csv
import json
import math
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parents[1]
RUN = RUNS / "st2_002/run"
CONFIG = json.loads((ROOT / "configs/st2_002.json").read_text(encoding="utf-8"))
BASE = json.loads((ROOT / "configs/st2_001.json").read_text(encoding="utf-8"))
POSITIVE, NEGATIVE = {"amusement", "awe", "contentment", "excitement"}, {"anger", "disgust", "fear", "sadness"}
MAIN = ("English", "Arabic", "Chinese")
sys.path.insert(0, str(ROOT / "src"))
from st2 import core, study  # noqa: E402

LANGUAGES = list(core.LANGUAGES)


def rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        yield from csv.DictReader(handle)


def clip(p):
    return min(.99, max(.01, p))


def logit(p):
    return math.log(clip(p) / (1 - clip(p)))


def expit(x):
    return 1 / (1 + math.exp(-x))


def shown_count(share):
    return next((n for n in range(5, 41) if any(abs(k / n - share) < 1.5e-6 for k in range(n + 1))), 5)


class World:
    def __init__(self):
        votes, self.fold, stored = {}, {}, {}
        for r in rows(RUNS.parent / "data/upstream/annotations/artelingo28_train_val.csv"):
            if r["emotion"] in POSITIVE | NEGATIVE:
                cell = votes.setdefault((r["split"], r["painting"]), {}).setdefault(r["language"], [0, 0])
                cell[0] += r["emotion"] in POSITIVE
                cell[1] += 1
        for r in rows(RUNS / "exp051/score/rows.csv"):
            stored[r["painting"], r["language"]], self.fold[r["painting"]] = r, int(r["fold"])
        for r in rows(RUNS / "exp051/score/development.csv"):
            stored[r["painting"], r["language"]] = r
        self.all = {p: v for (_, p), v in votes.items()}
        self.cells = {p: {l: c for l, c in v.items() if c[1] >= 5} for p, v in self.all.items()}
        table = list(rows(RUNS / "st2_002/subfive/subfive.csv"))
        self.mean = {m: self.means(table, stored, m) for m in ("NE", "ABC")}
        self.paintings = sorted(self.fold)

    @staticmethod
    def means(table, stored, name):
        """Stored final value, or 0.8 K1 + 0.2 (K1 + language mean + painting mean of the rest of C6 - K1)."""
        gap = {(r["painting"], r["language"]): float(r["C6"]) - float(r[f"K1_{name}"]) for r in table if r["C6"]}
        by_language, by_painting = {}, {}
        for (_, l), v in gap.items():
            by_language.setdefault(l, []).append(v)
        level, overall = {l: sum(v) / len(v) for l, v in by_language.items()}, sum(gap.values()) / len(gap)
        for (p, l), v in gap.items():
            by_painting.setdefault(p, []).append(v - level[l])
        rest = {p: sum(v) / len(v) for p, v in by_painting.items()}
        out = {}
        for r in table:
            key = r["painting"], r["language"]
            out[key] = clip(float(stored[key][name]) if r["C6"] else min(1, max(0, float(r[f"K1_{name}"]) + .2 * (
                level.get(r["language"], overall) + rest.get(r["painting"], 0)))))
        return out

    def prior(self, paintings):
        k, n = dict.fromkeys(LANGUAGES, 0), dict.fromkeys(LANGUAGES, 0)
        for p in paintings:
            for l, c in self.cells[p].items():
                k[l], n[l] = k[l] + c[0], n[l] + c[1]
        overall = sum(k.values()) / sum(n.values())
        return {l: k[l] / n[l] if n[l] else overall for l in LANGUAGES}

    def mean_for(self, name, paintings):
        if name == "S3":
            prior = self.prior(paintings)
            return lambda p, l: prior[l]
        return lambda p, l: self.mean[name].get((p, l), .5)


def covariance(world, paintings, mean, options, kappa):
    L, g, weighted = len(LANGUAGES), options["gamma"], options["A"] == "weighted"

    def cells(source):
        for p in paintings:
            here = []
            for l, (k, n) in source[p].items():
                m = mean(p, l)
                s = (clip(m) * (1 - clip(m))) ** g
                here.append((LANGUAGES.index(l), (k / n - m) / s, m * (1 - m) / s ** 2, n))
            yield here

    if weighted:
        up = down = 0.
        for here in cells(world.cells):
            for _, e, v, n in here:
                up, down = up + e * e - v / n, down + 1 - 1 / n
        v0 = max(up / down, 1e-4)
    top, bottom, count = np.zeros(L), np.zeros(L), np.zeros(L)
    cross, both = np.zeros((L, L)), np.zeros((L, L))
    for here in cells(world.all if weighted else world.cells):
        w = [(v0 + v / 5) / (v0 + v / n) if weighted else 1. for _, _, v, n in here]
        for (a, e, v, n), wa in zip(here, w):
            information = 1 - 1 / n
            h = information / .8 if weighted else 1.
            top[a] += wa * wa * h * (e * e - v / n)
            bottom[a] += wa * wa * h * information
            count[a] += wa * wa * h * h
            for (b, f, _, _), wb in zip(here, w):
                cross[a, b] += wa * wb * e * f
                both[a, b] += wa * wb
    common = max(top.sum() / bottom.sum(), 1e-4)
    variance = [max((count[a] * (top[a] / bottom[a] if bottom[a] else common) + kappa * common) / (count[a] + kappa),
                    .1 * common) for a in range(L)]
    pairs = [(a, b) for a in range(L) for b in range(L) if a != b]
    rho = sum(cross[a, b] for a, b in pairs) / sum(both[a, b] * math.sqrt(variance[a] * variance[b]) for a, b in pairs)
    rho, sigma = min(.99, max(0., rho)), np.diag(variance)
    for a, b in pairs:
        sigma[a, b] = (cross[a, b] + kappa * rho * math.sqrt(variance[a] * variance[b])) / (both[a, b] + kappa)
    fixed = sigma.copy()
    for value, vector in zip(*(lambda e: (e[0], e[1].T))(np.linalg.eigh(sigma))):
        if value < 1e-6:
            fixed += (1e-6 - value) * np.outer(vector, vector)
    return fixed


def krige(sigma, mean, options, painting, revealed, targets):
    """{target: (prediction, posterior variance)}; ``revealed``: {language: share}."""
    names, g = list(revealed), options["gamma"]
    index, m = [LANGUAGES.index(l) for l in names], [mean(painting, l) for l in names]
    scale = lambda v: (clip(v) * (1 - clip(v))) ** g
    noise = [clip(v) * (1 - clip(v)) / shown_count(revealed[l]) * (options["c_main"] if l in MAIN else options["c_other"])
             / scale(v) ** 2 for l, v in zip(names, m)]
    inverse = np.linalg.inv(sigma[np.ix_(index, index)] + np.diag(noise))
    z = np.array([(revealed[l] - v) / scale(v) for l, v in zip(names, m)])
    out = {}
    for t in targets:
        row, mt = sigma[LANGUAGES.index(t), index], mean(painting, t)
        out[t] = (mt + scale(mt) * row @ inverse @ z,
                  scale(mt) ** 2 * (sigma[LANGUAGES.index(t), LANGUAGES.index(t)] - row @ inverse @ row))
    return out


def multi(member, revealed, target):
    used = [LANGUAGES[i] for i in member["used"]]
    a, b, c, d = np.array(member["coef"]).reshape(4, len(used))
    shift = {l: v - member["prior"][LANGUAGES.index(l)] for l, v in revealed.items()}
    z = member["intercept"] + sum(b[used.index(l)] + c[used.index(l)] * v for l, v in shift.items() if l in used)
    if target in used:
        z += a[used.index(target)] + d[used.index(target)] * sum(shift.values()) / len(shift)
    return expit(z)


def predict(model, world, sigmas, means, painting, revealed, targets):
    options, q = model["options"], krige(sigmas["NE"], means["NE"], model["options"], painting, revealed, targets)
    if model["D"] is None:
        return {t: clip(v[0]) for t, v in q.items()}
    parts, out = model["D"], {}
    other = {m: krige(sigmas[m], means[m], options, painting, revealed, targets) for m in ("S3", "ABC")}
    residual = [x - means["NE"](painting, l) for l, x in revealed.items()]
    centre = sum(residual) / len(residual)
    sd = math.sqrt(sum((r - centre) ** 2 for r in residual) / len(residual))
    for t in targets:
        x = [logit(means["NE"](painting, t)), len(revealed), centre, sd, q[t][1]]
        fit = parts["learner"]
        eta = logit(q[t][0]) + fit["languages"][LANGUAGES.index(t)] + sum(
            c * (v - m) / s for c, v, m, s in zip(fit["coef"], x, fit["mean"], fit["sd"]))
        values = [q[t][0], other["S3"][t][0], other["ABC"][t][0], multi(parts["S0m"], revealed, t), expit(eta)]
        out[t] = clip(expit(sum(w * logit(v) for w, v in zip(parts["weights"], values))))
    return out


def sigmas_of(model, world, paintings):
    names = {"NE": model["kappa"]} | ({m: model["D"][m]["kappa"] for m in ("S3", "ABC")} if model["D"] else {})
    means = {m: world.mean_for(m, paintings) for m in names}
    return {m: covariance(world, paintings, means[m], model["options"], k) for m, k in names.items()}, means


def reveal(world, painting, uniform=False, draws=BASE["draws"]):
    weights = json.loads((ROOT / "configs/st2_reveal_propensity.json").read_text(encoding="utf-8"))["log_weights"]
    here = sorted(world.cells[painting], key=LANGUAGES.index)
    rng = np.random.default_rng([BASE["seed"], *painting.encode("utf-8")])
    out = []
    for _ in range(draws):
        flags = study.draw_subset(np.array([1. if uniform else math.exp(weights[LANGUAGES.index(l)]) for l in here]),
                                  len(here) // 2, rng)
        out.append(({l: round(world.cells[painting][l][0] / world.cells[painting][l][1], 6) for l, on in zip(here, flags) if on},
                    [l for l, on in zip(here, flags) if not on]))
    return out


def replay_job(job):
    """Sigma from the raw files, then draws 0 and 1 of one fold, for S4N and the selected row."""
    fold, selected = job
    world, models = World(), json.loads((RUN / f"cv/fold_{fold}.json").read_text(encoding="utf-8"))
    train, held = ([p for p in world.paintings if (world.fold[p] == fold) == x] for x in (False, True))
    saved, out = np.load(RUN / f"cv/fold_{fold}.npz"), {}
    for name in dict.fromkeys(("S4N", selected)):
        sigmas, means = sigmas_of(models[name], world, train)
        gap = 0.
        for c in ("official", "uniform"):
            q = saved[f"{c}|{name}"]
            for i, p in enumerate(held):
                for d, (shown, hidden) in enumerate(reveal(world, p, c == "uniform", 2)):
                    if shown:
                        for t, v in predict(models[name], world, sigmas, means, p, shown, hidden).items():
                            gap = max(gap, abs(v - clip(q[d, i, LANGUAGES.index(t)])))
        out[name] = {"sigma": float(np.abs(sigmas["NE"] - np.array(models[name]["sigma"])).max()), "prediction": gap,
                     "min_eigenvalue": float(np.linalg.eigvalsh(sigmas["NE"]).min())}
    return fold, out


def scored(world, name, scenario):
    """(painting index, draw, source, target, loss) of every scored triple, as arrays."""
    out, file = [], "uniform" if scenario == "uniform" else "official"
    saved = {f: np.load(RUN / f"cv/fold_{f}.npz")[f"{file}|{name}"] for f in range(1, 6)}
    position = {p: i for f in range(1, 6) for i, p in enumerate([p for p in world.paintings if world.fold[p] == f])}
    for number, p in enumerate(world.paintings):
        for d, (shown, hidden) in enumerate(world.reveals[file][p]):
            for t in hidden:
                if scenario == "test_like" and t in MAIN:
                    continue
                k, n = world.cells[p][t]
                q = clip(saved[world.fold[p]][d, position[p], LANGUAGES.index(t)])
                loss = -(k * math.log2(q) + (n - k) * math.log2(1 - q)) / n
                out += [(number, d, LANGUAGES.index(s), LANGUAGES.index(t), loss) for s in shown]
    table = np.array(out)
    return table[:, :4].astype(int), table[:, 4]


def metric(keys, loss, weight):
    """Mean over draws of the official hierarchical mean, with painting multiplicities."""
    values, L = [], len(LANGUAGES)
    for d in range(BASE["draws"]):
        at = (keys[:, 1] == d) & (weight[keys[:, 0]] > 0)
        k, w = keys[at], weight[keys[at, 0]]
        pair = k[:, 2] * L + k[:, 3]
        count, total = np.bincount(pair, w, L * L).reshape(L, L), np.bincount(pair, w * loss[at], L * L).reshape(L, L)
        seen = np.unique(k[:, 0] * L + k[:, 3]) % L
        paintings, per = np.bincount(seen, minlength=L), []
        for t in range(L):
            sources = np.flatnonzero(count[:, t])
            if len(sources) >= 5 and paintings[t] >= 3:
                per.append((total[sources, t] / count[sources, t]).mean())
        values.append(np.mean(per))
    return float(np.mean(values))


def rule(table, wins):
    """``table``: {row: (loss, gain, lower bound, fold wins, sensitivity gains)}."""
    r = CONFIG["decision"]
    good = {s: v[0] for s, v in table.items() if v[1] >= r["minimum_gain_bits"] and v[2] > 0 and v[3] >= wins and min(v[4]) >= 0}
    if not good:
        return "S4N"
    near = [s for s, v in good.items() if v <= min(good.values()) + r["tie_bits"]]
    return sorted(near, key=lambda s: (len(s), "D" in s, s))[0]


def rule_job(held):
    """The whole rule on the paintings outside ``held``, with another bootstrap (1,000 draws, another seed)."""
    world = World()
    world.reveals = {c: {p: reveal(world, p, c == "uniform") for p in world.paintings} for c in ("official", "uniform")}
    keep = np.array([world.fold[p] != held for p in world.paintings], float)
    fold = np.array([world.fold[p] for p in world.paintings])
    folds, names, primary = [f for f in range(1, 6) if f != held], ["S4N", *CONFIG["rows"]], CONFIG["primary"]
    data = {(c, s): scored(world, s, c) for c in CONFIG["scenarios"] for s in names}
    loss = {k: metric(*v, keep) for k, v in data.items()}
    per = {(s, f): metric(*data[primary, s], (fold == f).astype(float)) for s in names for f in folds}
    rng, index = np.random.default_rng(99 + held), np.flatnonzero(keep)
    boot = np.empty((1000, len(names)))
    for b in range(len(boot)):
        weight = np.bincount(rng.choice(index, len(index)), minlength=len(keep)).astype(float)
        boot[b] = [metric(*data[primary, s], weight) for s in names]
    table = {s: (loss[primary, s], loss[primary, "S4N"] - loss[primary, s],
                 float(np.percentile(boot[:, 0] - boot[:, j], 2.5)), sum(per["S4N", f] > per[s, f] for f in folds),
                 [loss[c, "S4N"] - loss[c, s] for c in CONFIG["decision"]["not_worse_in"]]) for j, s in enumerate(names) if j}
    choice = rule(table, min(CONFIG["decision"]["minimum_fold_wins"], len(folds)))
    out = {"choice": choice, "loss": {f"{c}|{s}": v for (c, s), v in loss.items()}, "table": table}
    if held:
        weight = (fold == held).astype(float)
        out["held_out_gain"] = metric(*data[primary, "S4N"], weight) - metric(*data[primary, choice], weight)
    return held, out


def development(world, selected):
    models = json.loads((RUN / "development_models.json").read_text(encoding="utf-8"))
    test, shown, out = list(rows(RUNS / "st2_001/official/phase_inputs/dev/st2_test.csv")), {}, {}
    for r in test:
        shown.setdefault(r["painting"], {})[r["source_language"]] = float(r["source_p_positive"])
    for name in dict.fromkeys(("S4N", selected)):
        sigmas, means = sigmas_of(models[name], world, world.paintings)
        with zipfile.ZipFile(RUNS / f"st2_002/submissions/NOT_FOR_SUBMISSION_st2_002_{name}_development.zip") as archive:
            text = archive.read("predictions.csv").decode().splitlines()
        saved = {(r["painting"], r["source_language"], r["target_language"]): float(r["p_positive"]) for r in csv.DictReader(text)}
        mine = {p: predict(models[name], world, sigmas, means, p, s, sorted({r["target_language"] for r in test if r["painting"] == p}))
                for p, s in shown.items()}
        out[name] = {"rows": len(saved), "expected": len(test), "max_abs_difference": max(
            abs(saved[r["painting"], r["source_language"], r["target_language"]] - mine[r["painting"]][r["target_language"]])
            for r in test)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    workers, tick = parser.parse_args().workers, time.time()
    cv = json.loads((RUN / "cv.json").read_text(encoding="utf-8"))
    selected, report = cv["selected"], {}
    report["development"] = development(World(), selected)
    with ProcessPoolExecutor(workers) as pool:
        ruled = pool.map(rule_job, range(6))
        report["replay"] = dict(pool.map(replay_job, [(f, selected) for f in range(1, 6)]))
        ruled = dict(ruled)
    gaps = [abs(v - cv["systems"][k.split("|")[0]][k.split("|")[1]]["log_loss"]) for k, v in ruled[0]["loss"].items()]
    mean = float(np.mean([ruled[f]["held_out_gain"] for f in range(1, 6)]))
    report["score_gap"], report["choice"] = max(gaps), ruled[0]["choice"]
    report["nested"] = {str(f): {"mine": ruled[f]["choice"], "recorded": cv["nested"]["folds"][f - 1]["selected_on_the_others"],
                                 "gain": ruled[f]["held_out_gain"]} for f in range(1, 6)}
    report["nested_mean"] = {"mine": mean, "recorded": cv["nested"]["mean_held_out_gain"]}
    report["final"] = {"mine": ruled[0]["choice"] if mean > 0 else "S4N", "recorded": selected}
    report["bootstrap_lower_bounds"] = {s: [v[2], cv["report"]["rows"][s]["gain_95"][0]] for s, v in ruled[0]["table"].items()}
    replays = [v for part in report["replay"].values() for v in part.values()]
    checks = {"development": all(v["rows"] == v["expected"] and v["max_abs_difference"] <= 1e-6 for v in report["development"].values()),
              "sigma": max(v["sigma"] for v in replays) < 1e-9, "predictions": max(v["prediction"] for v in replays) < 1e-9,
              "positive": min(v["min_eigenvalue"] for v in replays) > 0, "scores": report["score_gap"] < 2e-6,
              "choice": report["choice"] == cv["choice_before_nested"]["selected"], "final": report["final"]["mine"] == selected,
              "nested_choices": all(v["mine"] == v["recorded"] for v in report["nested"].values()),
              "nested_mean": abs(mean - cv["nested"]["mean_held_out_gain"]) < 2e-6}
    checks = {k: bool(v) for k, v in checks.items()}  # numpy booleans are not JSON
    report |= {"checks": checks, "state": "PASS" if all(checks.values()) else "FAIL", "seconds": time.time() - tick}
    text = json.dumps(report, indent=1, default=lambda v: v.item())
    (RUNS / "st2_002/audit.json").write_text(text, encoding="utf-8")
    print(text)
    if report["state"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
