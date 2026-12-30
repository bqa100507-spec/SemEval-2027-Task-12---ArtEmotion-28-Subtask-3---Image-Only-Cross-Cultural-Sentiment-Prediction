#!/usr/bin/env python3
"""
SemEval 2027 Task 12 (ArtEmotion-28) -- Subtask 2 scoring program.

Cross-Cultural Sentiment Divergence Prediction.

Given an artwork and the source-language annotator sentiment distribution,
predict the target-language distribution for the same artwork.

Submission:
    predictions.csv   painting,source_language,target_language,p_positive

Reference data:
    reference.csv     painting,language,p_positive,n_annotators,n_positive
    triples.csv       painting,source_language,target_language

Primary metric is log loss (lower is better): the negative log-likelihood, in
bits per annotator, of the observed target-language annotator counts under the
predicted p_positive. Gold distributions come from as few as five annotators,
so the observed proportion is a noisy sample of the language's true rate. Log
loss is a proper scoring rule -- its expected value is minimised by predicting
that true rate. JSD against the observed proportion is not: it rewards pushing
predictions toward 0 or 1. Predictions are clipped to [EPSILON, 1 - EPSILON] so
a single confident miss costs at most log2(1 / EPSILON) bits.

Aggregated hierarchically as described in the task definition:
    mean log loss per (source, target) language pair
      -> averaged across each target language's eligible source partners
        -> macro-averaged across target languages
Only target languages with at least MIN_ELIGIBLE_PAIRS pairs, on at least
MIN_TARGET_PAINTINGS paintings, are included in the macro-average. Smaller
targets are still scored and shown, unranked, in the detailed results.

Secondary diagnostics: JSD (same aggregation, for comparability with the
proposal) and the Pearson correlation between predicted and observed
cross-lingual sentiment shift, computed globally rather than per language.

Pure standard library: no numpy/scipy, so this runs on any Codabench image.
"""
import csv
import json
import math
import os
import sys

PREDICTIONS = "predictions.csv"
REFERENCE = "reference.csv"
TRIPLES = "triples.csv"

MIN_ELIGIBLE_PAIRS = 5
MIN_TARGET_PAINTINGS = 3
EPSILON = 0.01


def fail(message):
    print("ERROR: {}".format(message), file=sys.stderr)
    sys.exit(1)


def find_file(root, filename):
    direct = os.path.join(root, filename)
    if os.path.isfile(direct):
        return direct
    for dirpath, _dirnames, filenames in os.walk(root):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    return None


def kl_divergence(p, q):
    """KL(p||q) over a two-class distribution, in bits."""
    total = 0.0
    for p_i, q_i in zip(p, q):
        if p_i > 0:
            total += p_i * math.log(p_i / q_i, 2)
    return total


def jensen_shannon(p_positive_a, p_positive_b):
    """JSD between two Bernoulli distributions, in bits. Range [0, 1]."""
    p = (p_positive_a, 1.0 - p_positive_a)
    q = (p_positive_b, 1.0 - p_positive_b)
    m = tuple((p_i + q_i) / 2.0 for p_i, q_i in zip(p, q))
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def log_loss(predicted, n_positive, n_annotators):
    """Negative log-likelihood of the annotator counts, in bits per annotator."""
    q = min(1.0 - EPSILON, max(EPSILON, predicted))
    n_negative = n_annotators - n_positive
    return -(n_positive * math.log(q, 2) + n_negative * math.log(1.0 - q, 2)) / n_annotators


def hierarchical(by_pair, paintings_of):
    """Pair means -> per-target means -> macro-average over eligible targets."""
    by_target = {}
    for (_source_language, target_language), values in by_pair.items():
        by_target.setdefault(target_language, []).append(sum(values) / len(values))
    all_targets = {target: sum(values) / len(values) for target, values in by_target.items()}
    per_target = {
        target: value
        for target, value in all_targets.items()
        if len(by_target[target]) >= MIN_ELIGIBLE_PAIRS
        and len(paintings_of[target]) >= MIN_TARGET_PAINTINGS
    }
    macro = sum(per_target.values()) / len(per_target) if per_target else None
    return macro, per_target, by_target, all_targets


def pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return 0.0
    return covariance / math.sqrt(var_x * var_y)


def parse_probability(raw, context):
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        fail("could not parse {!r} as a probability in {}".format(raw, context))
    if not 0.0 <= value <= 1.0:
        fail("probability {} out of range [0,1] in {}".format(value, context))
    return value


def read_reference(path):
    """(painting, language) -> (p_positive, n_positive, n_annotators)."""
    gold = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["painting"].strip(), row["language"].strip())
            try:
                n_annotators = int(row["n_annotators"])
                n_positive = int(row["n_positive"])
            except (KeyError, TypeError, ValueError):
                fail("reference data needs integer n_annotators and n_positive columns")
            gold[key] = (
                parse_probability(row["p_positive"], "reference data"),
                n_positive,
                n_annotators,
            )
    if not gold:
        fail("reference data is empty")
    return gold


def read_triples(path):
    triples = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            triples.append(
                (
                    row["painting"].strip(),
                    row["source_language"].strip(),
                    row["target_language"].strip(),
                )
            )
    if not triples:
        fail("triples file is empty")
    # Every source distribution is printed in the participants' input file, so a
    # language that is a target on a painting must never be a source on it too.
    sources = {(painting, source) for painting, source, _ in triples}
    leaked = [t for t in triples if (t[0], t[2]) in sources]
    if leaked:
        fail(
            "reference triples leak gold: {} targets also appear as a source on the "
            "same painting (e.g. {}). Regenerate with make_data.evaluation_triples."
            .format(len(leaked), "/".join(leaked[0]))
        )
    return triples


def read_predictions(path, required):
    predictions = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            fail("{} is empty".format(PREDICTIONS))
        fields = {name.strip().lower() for name in reader.fieldnames}
        needed = {"painting", "source_language", "target_language", "p_positive"}
        if not needed.issubset(fields):
            fail(
                "{} must have header "
                "'painting,source_language,target_language,p_positive' "
                "(found: {})".format(PREDICTIONS, ",".join(reader.fieldnames))
            )
        for row in reader:
            normalized = {k.strip().lower(): v for k, v in row.items() if k}
            key = (
                normalized["painting"].strip(),
                normalized["source_language"].strip(),
                normalized["target_language"].strip(),
            )
            predictions[key] = parse_probability(
                normalized["p_positive"], PREDICTIONS
            )

    missing = set(required) - set(predictions)
    if missing:
        sample = ["/".join(item) for item in sorted(missing)[:3]]
        fail(
            "{} is missing {} of {} required triples (e.g. {})".format(
                PREDICTIONS, len(missing), len(required), "; ".join(sample)
            )
        )
    return predictions


def main():
    input_dir = sys.argv[1] if len(sys.argv) > 1 else "/app/input"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "/app/output"

    submission_dir = os.path.join(input_dir, "res")
    reference_dir = os.path.join(input_dir, "ref")
    if not os.path.isdir(submission_dir):
        submission_dir = input_dir
    if not os.path.isdir(reference_dir):
        reference_dir = input_dir
    os.makedirs(output_dir, exist_ok=True)

    reference_path = find_file(reference_dir, REFERENCE)
    triples_path = find_file(reference_dir, TRIPLES)
    if reference_path is None or triples_path is None:
        fail("reference data must contain {} and {}".format(REFERENCE, TRIPLES))

    gold = read_reference(reference_path)
    triples = read_triples(triples_path)

    predictions_path = find_file(submission_dir, PREDICTIONS)
    if predictions_path is None:
        fail("submission must contain {}".format(PREDICTIONS))
    predictions = read_predictions(predictions_path, triples)

    # Per (source, target) language pair, collect per-triple scores across artworks.
    loss_by_pair = {}
    jsd_by_pair = {}
    paintings_of = {}
    shift_predicted = []
    shift_observed = []

    for painting, source_language, target_language in triples:
        target_key = (painting, target_language)
        source_key = (painting, source_language)
        if target_key not in gold or source_key not in gold:
            continue

        gold_target, n_positive, n_annotators = gold[target_key]
        gold_source = gold[source_key][0]
        predicted_target = predictions[(painting, source_language, target_language)]

        pair = (source_language, target_language)
        paintings_of.setdefault(target_language, set()).add(painting)
        loss_by_pair.setdefault(pair, []).append(
            log_loss(predicted_target, n_positive, n_annotators)
        )
        jsd_by_pair.setdefault(pair, []).append(
            jensen_shannon(predicted_target, gold_target)
        )
        shift_predicted.append(predicted_target - gold_source)
        shift_observed.append(gold_target - gold_source)

    if not loss_by_pair:
        fail("no scorable triples: none matched the reference distributions")

    macro_loss, loss_per_target, by_target, loss_all = hierarchical(loss_by_pair, paintings_of)
    macro_jsd, _, _, jsd_all = hierarchical(jsd_by_pair, paintings_of)
    if macro_loss is None:
        fail(
            "no target language reached the minimum of {} eligible source "
            "partners on {} paintings".format(MIN_ELIGIBLE_PAIRS, MIN_TARGET_PAINTINGS)
        )
    correlation = pearson(shift_predicted, shift_observed)

    scores = {
        "log_loss": round(macro_loss, 6),
        "jsd": round(macro_jsd, 6),
        "pearson": round(correlation, 6),
        "languages_scored": len(loss_per_target),
    }

    with open(os.path.join(output_dir, "scores.json"), "w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)

    rows = "".join(
        "<tr><td>{}</td><td>{:.4f}</td><td>{:.4f}</td><td>{}</td><td>{}</td></tr>".format(
            target if target in loss_per_target else target + " (unranked)",
            value, jsd_all[target], len(by_target[target]), len(paintings_of[target])
        )
        for target, value in sorted(loss_all.items(), key=lambda kv: kv[1])
    )
    html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Per-language results</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2em; color: #333; }}
table {{ border-collapse: collapse; width: 100%; max-width: 640px; }}
th, td {{ border-bottom: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
th {{ background: #f5f5f5; }}
td:not(:first-child) {{ text-align: right; font-variant-numeric: tabular-nums; }}
caption {{ text-align: left; font-weight: 600; margin-bottom: 0.75em; }}
</style></head><body>
<table>
<caption>Per target language (lower is better). Targets with fewer than {} source
partners or {} paintings are unranked: shown here, left out of the averages.</caption>
<thead><tr><th>Target language</th><th>Log loss (bits)</th><th>JSD</th><th>Source partners</th><th>Paintings</th></tr></thead>
<tbody>{}</tbody>
</table>
</body></html>""".format(MIN_ELIGIBLE_PAIRS, MIN_TARGET_PAINTINGS, rows)
    with open(
        os.path.join(output_dir, "detailed_results.html"), "w", encoding="utf-8"
    ) as handle:
        handle.write(html)

    print(
        "Scored {} triples over {} language pairs; {} target languages met the "
        "{}-pair, {}-painting threshold".format(
            len(triples), len(loss_by_pair), len(loss_per_target), MIN_ELIGIBLE_PAIRS,
            MIN_TARGET_PAINTINGS
        )
    )
    for name, value in scores.items():
        print("  {}: {}".format(name, value))


if __name__ == "__main__":
    main()
