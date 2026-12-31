"""Loading, integrity checks and the chronological split.

The UCI Bank Marketing file (`bank-additional-full.csv`) lists one row per
outbound marketing contact, ordered by contact date (May 2008 - Nov 2010,
per the dataset documentation). That ordering is the only time signal in the
file: there is no explicit date column, so the split is made on row position
and the ordering itself is verified by `chronology_evidence`.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bank-additional-full.csv"
TARGET = "y"
POSITIVE = "yes"

# 80 / 20 chronological cut: train on earlier contacts, test on later ones.
TEST_FRACTION = 0.20
# The last 10% of the training block is held back for threshold selection only.
VALIDATION_FRACTION = 0.10


def sha256(path: Path = DATA_PATH) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the semicolon-separated UCI file with the target kept as text."""
    df = pd.read_csv(path, sep=";")
    if TARGET not in df.columns:
        raise ValueError(f"expected a '{TARGET}' column, got {list(df.columns)}")
    return df


def to_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    y = (df[TARGET] == POSITIVE).astype(int)
    return df.drop(columns=[TARGET]), y


def chronological_split(
    df: pd.DataFrame,
    test_fraction: float = TEST_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, validation, test) as contiguous blocks in file order.

    train  = rows [0, cut_train)
    val    = rows [cut_train, cut_test)   (threshold selection only)
    test   = rows [cut_test, n)           (never used for fitting or tuning)
    """
    n = len(df)
    n_test = int(round(n * test_fraction))
    cut_test = n - n_test
    n_val = int(round(cut_test * validation_fraction))
    cut_train = cut_test - n_val
    if not 0 < cut_train < cut_test < n:
        raise ValueError("split fractions leave an empty block")
    return df.iloc[:cut_train].copy(), df.iloc[cut_train:cut_test].copy(), df.iloc[cut_test:].copy()


def chronology_evidence(df: pd.DataFrame) -> dict:
    """Facts that support (and falsify) the claim that rows are time ordered.

    `nr.employed` is a national macro series published quarterly. If the file
    were shuffled, the same value would reappear in scattered places. We count
    the contiguous runs of each distinct value: ordered data gives exactly one
    run per distinct value, shuffled data gives many.
    """
    runs = (df["nr.employed"] != df["nr.employed"].shift()).cumsum()
    blocks = runs.nunique()
    distinct = df["nr.employed"].nunique()
    months = df["month"].drop_duplicates().tolist()
    return {
        "distinct_nr_employed_values": int(distinct),
        "contiguous_nr_employed_blocks": int(blocks),
        "months_in_first_seen_order": [str(m) for m in months],
    }


def walk_forward_folds(
    df: pd.DataFrame, n_folds: int = 4, test_share: float = 0.15
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Expanding-window folds: each fold trains on everything before its test block.

    The last fold's test block ends at the final row, so the folds cover the most
    recent 60% of the file. A single holdout can be lucky or unlucky; the folds
    show whether a result survives being moved along the timeline.
    """
    n = len(df)
    step = int(round(n * test_share))
    folds = []
    for k in range(n_folds):
        end = n - (n_folds - 1 - k) * step
        start = end - step
        if start <= 0:
            raise ValueError("not enough rows for the requested folds")
        folds.append((df.iloc[:start].copy(), df.iloc[start:end].copy()))
    return folds
