"""EXP-051 external data: names, the exclusion filter and the research label (no torch; runs on the CPU everywhere).

The filter is the same for the competition paintings now and for the published evaluation paintings on 10 January:
first by normalized name, then by the CLIP-L cosine of the pictures. ``require_clean`` checks the result again with
separate code and stops if anything is left.
"""

import re
import unicodedata

import numpy as np
import pandas as pd

RESEARCH = "NOT_FOR_SUBMISSION"


def repair(name):
    """Undo UTF-8 text that was read as Latin-1 and lower-cased (``ba\u0303\xb6cklin`` is ``b\xf6cklin``)."""
    name = unicodedata.normalize("NFC", name)
    try:
        return re.sub("[\xe0-\xf4](?=[\x80-\xbf])", lambda m: m[0].upper(), name).encode("latin-1").decode("utf-8")
    except UnicodeError:
        return name


def normalize_name(name):
    """``Style/Artist_Title-1961(1).jpg`` and ``artist_title-1961`` become the same key."""
    name = repair(str(name))
    name = re.sub(r"\.(jpe?g|png|webp)$", "", str(name).replace("\\", "/").rsplit("/", 1)[-1], flags=re.I)
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"\(\d+\)\s*$", "", name)).strip("-")


def unit(values):
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(values).all() or (norms <= 0).any():
        raise ValueError("Invalid image features")
    return values / norms


def nearest(external, blocked, block=4096):
    """(largest cosine, index of that blocked picture) of every external picture."""
    external, blocked = unit(external), unit(blocked)
    best, where = [], []
    for start in range(0, len(external), block):
        cosine = external[start:start + block] @ blocked.T
        where.append(cosine.argmax(1))
        best.append(cosine.max(1))
    return np.concatenate(best), np.concatenate(where)


def exclude(names, features, blocked_names, blocked_features, threshold):
    """One row per external picture: ``reason`` is ``name``, ``image`` or empty (kept)."""
    if len(names) != len(features) or len(blocked_names) != len(blocked_features):
        raise ValueError("Every external and every blocked painting needs a picture feature")
    if not len(blocked_names):
        raise ValueError("The list of blocked paintings is empty")
    blocked = {normalize_name(n) for n in blocked_names}
    if "" in blocked:
        raise ValueError("A blocked painting has no usable name")
    cosine, where = nearest(features, blocked_features)
    table = pd.DataFrame({"painting": list(names), "cosine": cosine,
                          "nearest": [list(blocked_names)[i] for i in where]})
    by_name = np.array([normalize_name(n) in blocked for n in names])
    table["reason"] = np.where(by_name, "name", np.where(cosine >= threshold, "image", ""))
    return table


def require_clean(names, features, blocked_names, blocked_features, threshold):
    """Stop if one blocked painting is still in the external data."""
    keys = [normalize_name(n) for n in blocked_names]
    left = sorted(set(keys).intersection(map(normalize_name, names)))
    a = np.asarray(features, dtype=np.float64)
    a /= np.sqrt((a * a).sum(1))[:, None]
    for name, row in zip(blocked_names, np.asarray(blocked_features, dtype=np.float64)):
        if (a @ (row / np.sqrt(row @ row)) >= threshold).any():
            left.append(name)
    if left:
        raise RuntimeError(f"STOP: {len(left)} blocked paintings are still in the external data, for example {left[:5]}")
    return {"checked": len(keys), "external_kept": len(a), "left": 0}


def counts(table):
    return {"external": len(table), "removed_by_name": int(table.reason.eq("name").sum()),
            "removed_by_image": int(table.reason.eq("image").sum()), "kept": int(table.reason.eq("").sum())}


def group_to_exclude(splits, share):
    """The original split that holds at least ``share`` of the found competition paintings, or None."""
    portions = pd.Series(list(splits)).value_counts(normalize=True)
    return portions.index[0] if len(portions) and portions.iloc[0] >= share else None


def refuse_research(receipt):
    """The January notebook calls this before it uses any fitted external artifact."""
    if receipt.get("label") == RESEARCH or not receipt.get("fitted_after_evaluation_filter"):
        raise RuntimeError(f"STOP: a research artifact ({RESEARCH}) cannot be used for a submission")
    return receipt
