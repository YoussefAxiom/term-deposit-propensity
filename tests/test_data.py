"""The data contract: provenance, shape, and a split that never looks forward."""
from __future__ import annotations

import pandas as pd
import pytest

from src.data import (
    DATA_PATH,
    POSITIVE,
    TEST_FRACTION,
    chronological_split,
    chronology_evidence,
    load_raw,
    sha256,
    walk_forward_folds,
)

EXPECTED_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
EXPECTED_ROWS = 41188
EXPECTED_COLUMNS = 21


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return load_raw()


def test_data_file_is_the_documented_one():
    assert DATA_PATH.exists(), f"missing raw data file at {DATA_PATH}"
    assert sha256() == EXPECTED_SHA256, "raw data changed; update the checksum and the README together"


def test_shape_and_target(df):
    assert len(df) == EXPECTED_ROWS
    assert df.shape[1] == EXPECTED_COLUMNS
    assert set(df["y"].unique()) == {"yes", "no"}
    assert df["y"].isna().sum() == 0
    assert df.isna().sum().sum() == 0


def test_split_is_chronological_and_disjoint(df):
    train, val, test = chronological_split(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert train.index.max() < val.index.min() < test.index.min()
    assert len(test) == pytest.approx(round(len(df) * TEST_FRACTION), abs=1)
    assert set(train.index).isdisjoint(test.index)
    assert set(val.index).isdisjoint(test.index)


def test_chronology_evidence_shows_one_block_per_value(df):
    ev = chronology_evidence(df)
    assert ev["contiguous_nr_employed_blocks"] == ev["distinct_nr_employed_values"]
    assert ev["months_in_first_seen_order"][0] == "may"


def test_chronology_evidence_detects_shuffling(df):
    shuffled = df.sample(frac=1.0, random_state=0)
    ev = chronology_evidence(shuffled)
    assert ev["contiguous_nr_employed_blocks"] > ev["distinct_nr_employed_values"]


def test_walk_forward_folds_only_train_on_the_past(df):
    folds = walk_forward_folds(df, n_folds=4)
    assert len(folds) == 4
    for train, test in folds:
        assert train.index.max() < test.index.min()
        assert len(train) > len(test)
    # the folds walk forward along the timeline
    assert folds[0][1].index.min() < folds[-1][1].index.min()
    assert folds[-1][1].index.max() == df.index.max()


def test_positive_rate_is_the_documented_one(df):
    assert (df["y"] == POSITIVE).mean() == pytest.approx(0.1127, abs=5e-4)
