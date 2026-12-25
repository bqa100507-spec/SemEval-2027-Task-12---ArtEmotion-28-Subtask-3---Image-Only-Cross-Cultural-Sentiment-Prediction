"""EXP-045: the final train+val refit of R1 and its proof rules (pure CPU logic).

Nothing is selected here: no weight, hyperparameter or epoch changes. New code only:
- the training populations (1,571 official training paintings, and those plus the 85 official validation
  paintings), built from official votes and asserted free of duplicates and overlap;
- the caption rows for the EXP-036 target builder and the eight-way vote counts on either population, through the
  pinned EXP-036/037 functions;
- the replay verdicts, the composition rule and the two final compositions;
- the rehearsal input (renamed paintings, shuffled pairs, decoys) and its verdict;
- the validators that the January path uses (population guard, final predictions).
"""

import hashlib
from collections import namedtuple

import numpy as np
import pandas as pd

from . import data
from . import exp044 as plan44
from .data import KEYS

ARM = "V2"
K1 = {"K1": (ARM,)}
KEEP = (ARM,)
CAPTIONS, REPLAY, TRAINVAL = "captions_trainval", "C6_trainonly_replay", "C6_trainval"
JOBS = (CAPTIONS, REPLAY, TRAINVAL)
PRIMARY, FALLBACK = "final_trainval", "final_trainonly"
Job = namedtuple("Job", "name component fold seed")
Population = namedtuple("Population", "pairs annotations summary")


def job(name):
    if name not in JOBS:
        raise ValueError(f"Unknown job {name}")
    return Job(name, name, 0, None)


# Training populations.

def validation_rows(annotations, dev, gold=None):
    """The official validation votes: exactly the Development paintings and images; ``gold`` (k, n) must agree."""
    if set(annotations.split) != {"val"}:
        raise ValueError("Validation annotations must be the official val split only")
    if list(annotations.columns) != [*data.ANNOTATION_COLUMNS, "caption"]:
        raise ValueError("Unexpected validation annotation columns")
    if set(annotations.emotion) - data.POSITIVE - data.NEGATIVE - data.AMBIGUOUS:
        raise ValueError("Unknown emotion label in the validation annotations")
    data.check_dev_isolation(annotations, dev)
    pairs = data.validation_gold(annotations, dev)
    if gold is not None:
        both = pairs.merge(gold[[*KEYS, "k", "n"]], on=KEYS, how="outer", suffixes=("", "_gold"), indicator=True)
        if not both._merge.eq("both").all() or not (both.k.eq(both.k_gold) & both.n.eq(both.n_gold)).all():
            raise ValueError("The official val votes do not aggregate to the Development gold counts")
    images = dev.drop_duplicates("painting").set_index("painting").image
    return pairs.assign(image=pairs.painting.map(images))


def population(train_annotations, dev, val_annotations=None, gold=None, image_sha=None, expected=None):
    """Training pairs on the official train split, plus the official val split when ``val_annotations`` is given.

    ``image_sha`` maps an image name to the SHA-256 of its file; images must be unique by name and by content
    across the two splits. ``expected`` holds the exact painting and pair counts. The returned annotations carry
    split "train" in memory only, because the pinned EXP-037 count builder accepts nothing else.
    """
    if set(train_annotations.split) != {"train"}:
        raise ValueError("Training annotations contain a non-training split")
    train = data.training_pairs(train_annotations)
    parts, rows = [train.assign(origin="train")], [train_annotations]
    if val_annotations is not None:
        val = validation_rows(val_annotations, dev, gold)
        if set(train_annotations.painting) & set(val_annotations.painting):
            raise ValueError("A painting is in both the train and the val split")
        if set(train_annotations.image_name) & set(val_annotations.image_name):
            raise ValueError("An image is in both the train and the val split")
        parts.append(val.assign(origin="val"))
        rows.append(val_annotations.assign(split="train"))
    elif set(train.painting) & set(dev.painting) or set(train.image) & set(dev.image):
        raise ValueError("Training data overlaps Development")
    pairs = pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)
    data.unique_pairs(pairs)
    images = pairs[["painting", "image", "origin"]].drop_duplicates()
    if images.painting.duplicated().any() or images.image.duplicated().any():
        raise ValueError("Paintings and images of the training population must map one-to-one")
    if image_sha is not None:
        content = images.image.map(image_sha)
        if content.isna().any():
            raise ValueError("A training image has no content hash")
        shared = set(content[images.origin.eq("train")]) & set(content[images.origin.eq("val")])
        if shared:
            raise ValueError(f"{len(shared)} image contents are in both the train and the val split")
    summary = {"paintings": len(images), "pairs": len(pairs),
               "train_paintings": int(images.origin.eq("train").sum()),
               "val_paintings": int(images.origin.eq("val").sum()),
               "val_pairs": int(pairs.origin.eq("val").sum()), "languages": int(pairs.language.nunique()),
               "votes": int(pairs.n.sum()), "duplicate_paintings": 0, "image_overlap": 0,
               "source": "official ArtELingo-28 votes only; at least five binary votes per pair"}
    if expected is not None and any(summary[k] != v for k, v in expected.items()):
        raise ValueError(f"Training population {summary} differs from the expected {expected}")
    return Population(pairs, pd.concat(rows, ignore_index=True), summary)


def caption_rows(annotations, pairs):
    """The caption rows the EXP-036 target builder takes (the rule of ``exp036_train.panels``)."""
    mapped = annotations.emotion.isin(data.POSITIVE | data.NEGATIVE)
    valid = annotations.caption.str.strip().ne("") & ~annotations.caption.str.contains("\x00", regex=False)
    eligible = annotations.loc[mapped & valid, [*KEYS, "caption"]]
    return pairs[KEYS].assign(pair=np.arange(len(pairs))).merge(eligible, on=KEYS, validate="one_to_many")


def caption_decision(val_annotations, val_pairs):
    """Which caption case applies to the val pairs. Without captions their loss is masked, never invented."""
    rows = caption_rows(val_annotations, val_pairs[KEYS].reset_index(drop=True))
    covered = int(rows.pair.nunique())
    return {"case": "INCLUDED" if covered else "MASKED", "val_pairs": len(val_pairs),
            "val_pairs_with_captions": covered, "val_caption_rows": len(rows),
            "rule": "the official val release carries captions, and the unchanged EXP-036 target builder takes the "
                    "train+val panel; a pair without a caption is masked by the builder's own mask"}


def population_leakage(pop, sampler, target_pairs):
    """The clean-population receipt for the train+val fit (Development is training data here, by design)."""
    known = set(pop.pairs.painting)
    if set(sampler) != known or len(sampler) != len(known):
        raise ValueError("The sampler does not hold exactly the training population")
    if target_pairs != len(pop.pairs):
        raise ValueError("The caption targets are not aligned with the training population")
    return {"fold": 0, "population": pop.summary, "sampler_paintings": len(sampler),
            "development": "training data by the organizer ruling of 2026-12-07; Development scores nothing here"}


# Replay verdicts and the composition rule.

def compare_replay(new, archived, scores, rule):
    """PASS when bitwise, or when max |dp| and the Development Contrast change are both within the rule."""
    a, b = new.p_positive.to_numpy(dtype=float), archived.p_positive.to_numpy(dtype=float)
    if not new[KEYS].reset_index(drop=True).equals(archived[KEYS].reset_index(drop=True)):
        raise ValueError("Replay and archived predictions cover different pairs")
    difference = np.abs(a - b)
    contrast = scores["replay"] - scores["archived"]
    bitwise = bool(np.array_equal(a, b))
    within = bool(difference.max() <= rule["maximum_abs_difference"] + 1e-12
                  and abs(contrast) <= rule["maximum_contrast_difference"])
    return {"verdict": "PASS" if bitwise or within else "FAIL", "kind": "bitwise" if bitwise else
            "within_tolerance" if within else "outside_tolerance", "pairs": len(a),
            "max_abs_difference": float(difference.max()), "mean_abs_difference": float(difference.mean()),
            "pairs_differing": int((difference > 0).sum()), "correlation": correlation(a, b),
            "development_contrast": scores, "development_contrast_difference": float(contrast), "rule": rule}


def composition(k1_exact, replay, trainval_error=None):
    """Which C6 the primary system uses. A K1 replay that is not exact is a code-path bug and stops the run."""
    if not k1_exact:
        raise ValueError("K1 train-only replay is not exact: a code-path bug; the run stops before export")
    if trainval_error is None and replay is not None and replay["verdict"] == "PASS":
        return {"case": "K1_TV+C6_TV", "primary_c6": "trainval", "flags": []}
    reason = ("the C6 train+val fit failed: " + trainval_error if trainval_error else
              "the C6 train-only replay failed its tolerance" if replay is not None else
              "the C6 train-only replay did not finish")
    return {"case": "K1_TV+C6_ARCHIVED", "primary_c6": "trainonly",
            "flags": ["the C6 refit is not trusted"], "reason": reason}


def final(k1, c6, keys, config):
    """round6(0.80 K1 + 0.20 C6-4B), through the EXP-044 R1 code."""
    weights = config["final"]["weights"]
    row = {"K": weights["K1"], "CSCVA3": 0., "C6": weights["C6"], plan44.NEW: 0.}
    return plan44.compose("final", row, {"K": k1, "C6": c6}, keys, {"rows": {"final": {}}})


def correlation(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None


def spread(frame):
    q = frame.p_positive.to_numpy(dtype=float)
    return {"mean": float(q.mean()), "sd": float(q.std()), "min": float(q.min()), "max": float(q.max())}


def training_losses(train):
    """{stage+epoch: total loss} from one C6 job's train.json history."""
    return {f"{h['stage']}{h['epoch']}": h["train"] for h in train.get("history", []) if "train" in h}


# January inference.

def check_final(frame, inputs, name):
    """Every requested pair, no extras, finite six-decimal probabilities strictly inside (0, 1)."""
    data.require_same_pairs(inputs[KEYS], frame[KEYS])
    if not frame[KEYS].reset_index(drop=True).equals(inputs[KEYS].reset_index(drop=True)):
        raise ValueError(f"{name}: the pair order differs from the input")
    q = frame.p_positive.to_numpy(dtype=float)
    if not np.isfinite(q).all():
        raise ValueError(f"{name}: non-finite probabilities")
    if (q <= 0).any() or (q >= 1).any() or not np.array_equal(q, np.round(q, 6)):
        raise ValueError(f"{name}: probabilities must be six-decimal values strictly inside (0, 1)")
    return {"pairs": len(frame), **spread(frame)}


def population_guard(inputs, image_sha, known):
    """Stop when a requested painting, image name or image content is in the training population."""
    unique = inputs[["painting", "image"]].drop_duplicates()
    found = {"painting": sorted(set(unique.painting) & set(known.painting)),
             "image name": sorted(set(unique.image) & set(known.image)),
             "image content": sorted({name for name in unique.image if image_sha[name] in set(known.image_sha256)})}
    hits = {k: v for k, v in found.items() if v}
    if hits:
        detail = "; ".join(f"{len(v)} by {k} (first: {v[:3]})" for k, v in hits.items())
        raise ValueError(f"The test input overlaps the training population: {detail}. Do not submit; the refit "
                         "must exclude these paintings.")
    return {"test_paintings": int(unique.painting.nunique()), "training_paintings": len(known), "overlap": 0}


def unique_images(inputs, image_sha):
    """Distinct image contents in the Evaluation-day order (first image name, ascending)."""
    out = {}
    for name in sorted(inputs.image.unique()):
        out.setdefault(image_sha[name], name)
    return list(out.items())


# Rehearsal.

DECOY_FOLDER = "zz_rehearsal_decoy"


def rehearsal_input(dev, decoy_sources, seed, missing_pairs):
    """A fake ``st3_test.csv`` from the Development images, its painting map and its image map.

    Paintings are renamed (a requested painting may not be a bank painting), pairs are shuffled, and two kinds of
    decoys are added: new image names copied from ``decoy_sources``, and real paintings in languages they lack.
    Decoy image names sort last, so the real images keep the batches the EXP-042 live check measured.
    """
    rng = np.random.default_rng(seed)
    names = sorted(dev.painting.unique())
    alias = {name: f"rehearsal_{i:03d}" for name, i in zip(names, rng.permutation(len(names)))}
    languages = sorted(dev.language.unique())
    images = {name: name for name in dev.image.unique()}
    real = dev.assign(painting=dev.painting.map(alias))[data.INPUT_COLUMNS]
    decoys = []
    for i, source in enumerate(decoy_sources):
        image = f"{DECOY_FOLDER}/decoy_{i:03d}.jpg"
        images[image] = source
        for language in rng.choice(languages, size=min(3, len(languages)), replace=False):
            decoys.append({"painting": f"decoy_{i:03d}", "language": str(language), "image": image})
    lacking = []
    for painting, part in dev.groupby("painting"):
        for language in sorted(set(languages) - set(part.language))[:1]:
            lacking.append({"painting": alias[painting], "language": language, "image": part.image.iloc[0]})
    decoys += lacking[:missing_pairs]
    frame = pd.concat([real, pd.DataFrame(decoys, columns=data.INPUT_COLUMNS)], ignore_index=True)
    frame = frame.sample(frac=1., random_state=seed).reset_index(drop=True)
    data.unique_pairs(frame)
    return frame, alias, images, {"real_pairs": len(real), "decoy_pairs": len(decoys),
                                  "decoy_images": len(decoy_sources), "missing_language_pairs": len(lacking[:missing_pairs])}


def rehearsal_frame(predictions, alias, dev):
    """The rehearsal predictions of the real pairs, under their Development names and order."""
    back = {v: k for k, v in alias.items()}
    frame = predictions.loc[predictions.painting.isin(back)].assign(painting=lambda t: t.painting.map(back))
    return dev[KEYS].merge(frame, on=KEYS, validate="one_to_one")[[*KEYS, "p_positive"]]


def rehearsal_verdict(mine, archived, scores, rule):
    if not mine[KEYS].reset_index(drop=True).equals(archived[KEYS].reset_index(drop=True)):
        raise ValueError("The rehearsal does not cover the Development pairs")
    difference = np.abs(mine.p_positive.to_numpy(dtype=float) - archived.p_positive.to_numpy(dtype=float))
    contrast = scores["rehearsal"] - scores["archived"]
    passed = bool(difference.max() <= rule["maximum_abs_difference"]
                  and abs(contrast) <= rule["maximum_contrast_difference"])
    return {"verdict": "REHEARSAL_PASS" if passed else "REHEARSAL_FAIL", "pairs": len(mine),
            "max_abs_difference": float(difference.max()), "mean_abs_difference": float(difference.mean()),
            "pairs_differing": int((difference > 0).sum()), "development_contrast": scores,
            "development_contrast_difference": float(contrast), "rule": rule}


def january_budget(seconds, loads, rehearsed_images, images, fixed):
    """Projected Evaluation-day seconds: load times stay, per-image work scales; the upper bound scales all."""
    stages = {}
    for name, wall in seconds.items():
        load = max(0., min(loads.get(name) or 0., wall))
        stages[name] = {"rehearsal_seconds": wall, "load_seconds": load,
                        "projected_seconds": load + (wall - load) * images / rehearsed_images,
                        "upper_bound_seconds": max(wall, wall * images / rehearsed_images)}
    total = sum(s["projected_seconds"] for s in stages.values())
    upper = sum(s["upper_bound_seconds"] for s in stages.values())
    return {"rehearsed_images": rehearsed_images, "evaluation_day_images": images, "stages": stages,
            "fixed_seconds": fixed, "inference_seconds": total, "inference_upper_bound_seconds": upper,
            "total_seconds": total + sum(fixed.values()), "total_upper_bound_seconds": upper + sum(fixed.values())}


def digest(content):
    return hashlib.sha256(content).hexdigest()
