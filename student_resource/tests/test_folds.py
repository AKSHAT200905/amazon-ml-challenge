"""Leakage guard: verify src/folds.py's fold/lockbox assignment on the real
training data (STRATEGY.md sec.8's leakage rules -- split unit is the S1 entity,
no id in two folds, lockbox disjoint and untouched)."""
import sys

sys.path.insert(0, ".")

import pandas as pd
import pytest

from src.folds import N_FOLDS, LOCKBOX_FRAC, build_folds_and_labels

DATA_DIR = "dataset/train"


@pytest.fixture(scope="module")
def folds_and_labels():
    return build_folds_and_labels(
        f"{DATA_DIR}/train_source1.tsv", f"{DATA_DIR}/train_ground_truth.tsv"
    )


def test_every_s1_id_appears_exactly_once(folds_and_labels):
    folds, _ = folds_and_labels
    s1 = pd.read_csv(f"{DATA_DIR}/train_source1.tsv", sep="\t", dtype=str, keep_default_na=False)
    assert set(folds["s1_id"]) == set(s1["entity_id"])
    assert not folds["s1_id"].duplicated().any()


def test_no_id_in_two_folds(folds_and_labels):
    folds, _ = folds_and_labels
    counts = folds.groupby("s1_id")["fold"].nunique()
    assert (counts == 1).all()


def test_lockbox_disjoint_from_folds(folds_and_labels):
    folds, _ = folds_and_labels
    lockbox_ids = set(folds.loc[folds["fold"] == "lockbox", "s1_id"])
    fold_ids = set(folds.loc[folds["fold"] != "lockbox", "s1_id"])
    assert lockbox_ids.isdisjoint(fold_ids)


def test_lockbox_size_matches_fraction(folds_and_labels):
    folds, _ = folds_and_labels
    lockbox_frac = (folds["fold"] == "lockbox").mean()
    assert abs(lockbox_frac - LOCKBOX_FRAC) < 0.005


def test_five_folds_present_and_roughly_balanced(folds_and_labels):
    folds, _ = folds_and_labels
    non_lockbox = folds[folds["fold"] != "lockbox"]
    fold_ids = sorted(non_lockbox["fold"].unique())
    assert fold_ids == [str(i) for i in range(N_FOLDS)]
    sizes = non_lockbox["fold"].value_counts()
    assert sizes.max() / sizes.min() < 1.1


def test_cardinality_and_country_balanced_across_folds(folds_and_labels):
    folds, _ = folds_and_labels
    non_lockbox = folds[folds["fold"] != "lockbox"]
    singleton_rate_by_fold = non_lockbox.groupby("fold").apply(
        lambda d: (d["cardinality"] == 0).mean()
    )
    assert singleton_rate_by_fold.max() - singleton_rate_by_fold.min() < 0.01

    country_rate_by_fold = non_lockbox.groupby("fold").apply(
        lambda d: (d["country"] == "US").mean()
    )
    assert country_rate_by_fold.max() - country_rate_by_fold.min() < 0.01


def test_labels_have_no_rows_for_singletons(folds_and_labels):
    folds, labels = folds_and_labels
    singleton_ids = set(folds.loc[folds["cardinality"] == 0, "s1_id"])
    assert singleton_ids.isdisjoint(set(labels["s1_id"]))


def test_labels_row_count_matches_cardinality_sum(folds_and_labels):
    folds, labels = folds_and_labels
    assert len(labels) == folds["cardinality"].sum()
    assert labels.groupby("s1_id").size().to_dict() == (
        folds.set_index("s1_id")["cardinality"].loc[lambda s: s > 0].to_dict()
    )
