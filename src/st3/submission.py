"""Strict CSV and ZIP validation for development predictions."""

import io
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .data import KEYS, read_exact_csv, require_same_pairs

FILENAME = "predictions.csv"
COLUMNS = [*KEYS, "p_positive"]


def validate_predictions(frame, dev):
    if list(frame.columns) != COLUMNS:
        raise ValueError(f"Expected prediction columns {COLUMNS}, in that order")
    require_same_pairs(dev, frame)
    q = pd.to_numeric(frame["p_positive"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(q).all() or ((q < 0) | (q > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    return q


def _read_predictions(handle, dev):
    frame = read_exact_csv(handle, COLUMNS)
    return frame.assign(p_positive=validate_predictions(frame, dev))


def read_predictions(path, dev):
    if path.name != FILENAME:
        raise ValueError(f"Expected CSV filename {FILENAME}")
    with path.open(encoding="utf-8", newline="") as handle:
        return _read_predictions(handle, dev)


def validate_archive(path, dev):
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != [FILENAME]:
            raise ValueError(f"ZIP must contain only top-level {FILENAME}")
        with archive.open(FILENAME) as member, io.TextIOWrapper(member, encoding="utf-8", newline="") as handle:
            return _read_predictions(handle, dev)


# Deterministic archives (EXP-043): the same predictions always give the same ZIP bytes. Before EXP-043 the
# member carried the write time, so re-deploying identical predictions changed the ZIP hash.
FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)
FIXED_MODE = 0o100644  # regular file, rw-r--r--
COMPRESS_LEVEL = 6


def member_info(name, *, date_time=FIXED_DATE_TIME, mode=FIXED_MODE):
    """A ZipInfo with every platform- and time-dependent field fixed."""
    info = zipfile.ZipInfo(name, date_time=tuple(date_time))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3  # Unix, on every platform (Windows would otherwise write 0)
    info.external_attr = mode << 16
    return info


def write_zip(destination, members, *, date_time=FIXED_DATE_TIME, mode=FIXED_MODE):
    """Write ``members`` ({name: bytes}) sorted by name, with fixed time, permissions and compression."""
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=COMPRESS_LEVEL) as archive:
        for name in sorted(members):
            archive.writestr(member_info(name, date_time=date_time, mode=mode), members[name])


def pack(path, destination, dev, *, date_time=FIXED_DATE_TIME, mode=FIXED_MODE):
    """Validated top-level predictions.csv ZIP. ``date_time``/``mode`` exist only to rebuild a legacy archive."""
    frame = read_predictions(path, dev)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        staged = Path(scratch) / "submission.zip"
        write_zip(staged, {FILENAME: frame.to_csv(index=False, lineterminator="\n").encode("utf-8")},
                  date_time=date_time, mode=mode)
        validate_archive(staged, dev)
        staged.replace(destination)
