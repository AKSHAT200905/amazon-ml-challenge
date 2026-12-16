"""Fast, in-memory correctness tests for src/features.py (TASKS.md E3)."""
import sys

sys.path.insert(0, ".")

import pandas as pd
import pytest

from src.blocking import generate_all_candidates
from src.features import FEATURE_COLUMNS, build_chain_density, build_word_idf, compute_features
from src.normalization import annotate_records


def _records(rows):
    df = pd.DataFrame(rows, columns=["entity_id", "business_name", "business_address", "country"])
    return annotate_records(df)


@pytest.fixture
def toy_world():
    s1 = _records(
        [
            ("S1-1", "Joe's Pizza Inc", "12 Main St", "US"),
            ("S1-2", "Antonio's Cafe Delight", "45 Oak Ave", "US"),
        ]
    )
    s2 = _records(
        [
            ("S2-1", "Joe's Pizza Incorporated", "12 Main Street", "US"),
            ("S2-2", "Antonio's Cafe Delite", "45 Oak Avenue", "US"),
            ("S2-3", "Totally Different Biz", "999 Nowhere Rd", "US"),
        ]
    )
    s3 = _records([("S3-1", "placeholder", "placeholder", "US")]).iloc[0:0]
    return s1, s2, s3


@pytest.fixture
def full_records(toy_world):
    s1, s2, s3 = toy_world
    return pd.concat([s1, s2, s3], ignore_index=True)


def test_schema_has_s1_cand_and_all_feature_columns(toy_world, full_records):
    s1, s2, s3 = toy_world
    candidates = generate_all_candidates(s1, s2, s3)
    cand_s2 = candidates[candidates["target_source"] == "S2"]
    word_idf = build_word_idf(full_records)
    chain_density = build_chain_density(full_records)
    feats = compute_features(cand_s2, s1, s2, word_idf, chain_density)
    assert list(feats.columns) == ["s1_id", "cand_id"] + FEATURE_COLUMNS
    assert not feats[FEATURE_COLUMNS].isna().all(axis=None)  # not everything NaN


def test_exact_suffix_variant_scores_high_on_name_features(toy_world, full_records):
    s1, s2, s3 = toy_world
    candidates = generate_all_candidates(s1, s2, s3)
    cand_s2 = candidates[candidates["target_source"] == "S2"]
    word_idf = build_word_idf(full_records)
    chain_density = build_chain_density(full_records)
    feats = compute_features(cand_s2, s1, s2, word_idf, chain_density)

    row = feats[(feats["s1_id"] == "S1-1") & (feats["cand_id"] == "S2-1")].iloc[0]
    assert row["name_core_exact"] == 1.0
    assert row["name_token_sort_ratio"] > 0.7
    assert row["ch_c1"] == 1.0


def test_unrelated_pair_never_reaches_features_because_not_a_candidate(toy_world, full_records):
    s1, s2, s3 = toy_world
    candidates = generate_all_candidates(s1, s2, s3)
    cand_s2 = candidates[candidates["target_source"] == "S2"]
    pairs = set(zip(cand_s2["s1_id"], cand_s2["cand_id"]))
    assert ("S1-1", "S2-3") not in pairs
    assert ("S1-2", "S2-3") not in pairs


def test_numeric_state_conflict_vs_missing_vs_match():
    from src.features import _numeric_state

    assert _numeric_state(frozenset({"100"}), frozenset({"100"})) == 1
    assert _numeric_state(frozenset({"100"}), frozenset({"200"})) == -1
    assert _numeric_state(frozenset(), frozenset({"200"})) == 0
    assert _numeric_state(frozenset(), frozenset()) == 0


def test_country_agree_never_uses_raw_country_value():
    """GUIDELINES.md sec.3 rule 3: raw country is never a feature, only
    country_agree/country_missing -- assert those are the only country-derived
    columns in the spec (no raw 'country' column leaks into FEATURE_COLUMNS)."""
    assert "country" not in FEATURE_COLUMNS
    assert "country_agree" in FEATURE_COLUMNS
    assert "country_missing" in FEATURE_COLUMNS


def test_gap_to_best_same_source_is_zero_for_the_top_candidate(toy_world, full_records):
    s1, s2, s3 = toy_world
    candidates = generate_all_candidates(s1, s2, s3)
    cand_s2 = candidates[candidates["target_source"] == "S2"]
    word_idf = build_word_idf(full_records)
    chain_density = build_chain_density(full_records)
    feats = compute_features(cand_s2, s1, s2, word_idf, chain_density)
    for s1_id, group in feats.groupby("s1_id"):
        assert (group["gap_to_best_same_source"] >= -1e-9).all()
        assert group["gap_to_best_same_source"].min() < 1e-9
