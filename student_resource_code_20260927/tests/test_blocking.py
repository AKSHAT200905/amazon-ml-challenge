"""Fast, in-memory correctness tests for src/blocking.py's C1/C2/C3 candidate
generation (TASKS.md E2). Deliberately tiny synthetic data -- these must run in
seconds, not minutes, so bugs are caught before paying the cost of a full-data
run (GUIDELINES.md sec.8: develop on a sample first)."""
import sys

sys.path.insert(0, ".")

import pandas as pd
import pytest

from src.blocking import (
    MAX_CANDIDATES_PER_S1,
    TFIDF_FLOOR,
    generate_all_candidates,
    generate_c1_pairs,
)
from src.normalization import annotate_records


def _records(rows):
    """rows: list of (entity_id, business_name, business_address, country)."""
    df = pd.DataFrame(rows, columns=["entity_id", "business_name", "business_address", "country"])
    return annotate_records(df)


@pytest.fixture
def toy_split():
    s1 = _records(
        [
            ("S1-1", "Joe's Pizza Inc", "12 Main St", "US"),
            ("S1-2", "Antonio's Cafe Delight", "45 Oak Ave", "US"),
            ("S1-3", "Ganesh Traders", "7 MG Road", "India"),
            ("S1-4", "Unique Nowhere Business Xyz", "99 Nowhere Ln", "US"),
        ]
    )
    s2 = _records(
        [
            ("S2-1", "Joe's Pizza Incorporated", "12 Main Street", "US"),  # exact C1 (name_core matches)
            ("S2-2", "Antonio's Cafe Delite", "45 Oak Avenue", "US"),  # near-typo, C2/C3 only
            ("S2-3", "Ganesh Traders", "7 MG Road", "US"),  # same name, WRONG country -> must not match S1-3
            ("S2-4", "Completely Unrelated Shop", "1 Far Away Blvd", "US"),  # no relation at all
        ]
    )
    s3 = _records(
        [
            ("S3-1", "Ganesh Traders", "7 MG Road", "India"),  # exact C1 match for S1-3, correct country
        ]
    )
    return s1, s2, s3


def test_c1_exact_key_hits_suffix_variant(toy_split):
    s1, s2, _ = toy_split
    pairs = generate_c1_pairs(s1, s2)
    assert {"s1_id": "S1-1", "cand_id": "S2-1"}.items() <= set(pairs.iloc[0].items()) or (
        (pairs["s1_id"] == "S1-1") & (pairs["cand_id"] == "S2-1")
    ).any()


def test_country_partition_blocks_cross_country_exact_name_match(toy_split):
    """S1-3 (India) and S2-3 (US) share an identical normalized name but different
    countries -- Exp-000 found 0/7.6M true train pairs cross a country boundary,
    so this must never become a candidate."""
    s1, s2, s3 = toy_split
    all_cands = generate_all_candidates(s1, s2, s3)
    bad = all_cands[(all_cands["s1_id"] == "S1-3") & (all_cands["cand_id"] == "S2-3")]
    assert len(bad) == 0


def test_c1_correct_country_match_found(toy_split):
    s1, s2, s3 = toy_split
    all_cands = generate_all_candidates(s1, s2, s3)
    good = all_cands[(all_cands["s1_id"] == "S1-3") & (all_cands["cand_id"] == "S3-1")]
    assert len(good) == 1
    assert bool(good.iloc[0]["ch_c1"])
    assert good.iloc[0]["best_rank"] == 0  # C1 pairs are always top priority


def test_c2_c3_catch_near_typo_that_c1_misses(toy_split):
    """S1-2 / S2-2 differ by one character ('Delight' vs 'Delite') -- C1's exact
    key must NOT match them (that's the point of adding C2/C3), but the char-trigram
    channels should, since most trigrams still overlap."""
    s1, s2, s3 = toy_split
    c1_only = generate_c1_pairs(s1, s2)
    assert not ((c1_only["s1_id"] == "S1-2") & (c1_only["cand_id"] == "S2-2")).any()

    all_cands = generate_all_candidates(s1, s2, s3)
    hit = all_cands[(all_cands["s1_id"] == "S1-2") & (all_cands["cand_id"] == "S2-2")]
    assert len(hit) == 1
    assert hit.iloc[0]["ch_c2"] or hit.iloc[0]["ch_c3"]


def test_unrelated_pair_never_becomes_a_candidate(toy_split):
    s1, s2, s3 = toy_split
    all_cands = generate_all_candidates(s1, s2, s3)
    unrelated = all_cands[(all_cands["s1_id"] == "S1-4") & (all_cands["cand_id"] == "S2-4")]
    assert len(unrelated) == 0


def test_floor_is_respected():
    """Two names with almost no trigram overlap must score below TFIDF_FLOOR and
    therefore never appear, even though sp_matmul_topn always has room in top_n."""
    s1 = _records([("S1-1", "Zephyr Quorum Blitzcorp", "1 A St", "US")])
    s2 = _records([("S2-1", "Wobblefish Nautical Depot", "2 B St", "US")])
    s3 = _records([("S3-1", "placeholder", "placeholder", "US")]).iloc[0:0]
    all_cands = generate_all_candidates(s1, s2, s3)
    assert len(all_cands) == 0


def test_schema_matches_contract(toy_split):
    from src.blocking import CANDIDATE_COLUMNS

    s1, s2, s3 = toy_split
    all_cands = generate_all_candidates(s1, s2, s3)
    assert list(all_cands.columns) == CANDIDATE_COLUMNS
    assert all_cands["s1_id"].notna().all()
    assert all_cands["cand_id"].notna().all()
    assert all_cands["target_source"].isin(["S2", "S3"]).all()
    # no duplicate (s1_id, cand_id) pairs
    assert not all_cands.duplicated(subset=["s1_id", "cand_id"]).any()


def test_cap_never_drops_c1_pairs():
    """MAX_CANDIDATES_PER_S1 caps the total candidate set per S1, but a C1 (exact
    key) pair must never be the one dropped -- it always gets best_rank 0."""
    s1 = _records([("S1-1", "Common Name Co", "1 Main St", "US")])
    # One exact-name C1 hit, plus more S2 near-duplicates than the cap allows so
    # the cap is forced to drop something.
    s2_rows = [("S2-1", "Common Name Co", "1 Main St", "US")]
    for i in range(MAX_CANDIDATES_PER_S1 + 20):
        s2_rows.append((f"S2-fuzzy-{i}", "Common Name Company", f"{i} Main St", "US"))
    s2 = _records(s2_rows)
    s3 = _records([("S3-1", "x", "x", "US")]).iloc[0:0]

    all_cands = generate_all_candidates(s1, s2, s3)
    assert len(all_cands) <= MAX_CANDIDATES_PER_S1
    assert ((all_cands["s1_id"] == "S1-1") & (all_cands["cand_id"] == "S2-1")).any()
    assert (all_cands["ch_c1"] | (all_cands["best_rank"] > 0)).all()


def test_scores_are_at_least_floor(toy_split):
    s1, s2, s3 = toy_split
    all_cands = generate_all_candidates(s1, s2, s3)
    for col in ("score_c2", "score_c3"):
        present = all_cands[col].dropna()
        assert (present >= TFIDF_FLOOR - 1e-6).all()
