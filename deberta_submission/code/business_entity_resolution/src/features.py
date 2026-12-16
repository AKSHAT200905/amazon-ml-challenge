"""Pairwise similarity features for candidate (s1_id, cand_id) pairs
(CONTRACTS.md sec.5, STRATEGY.md sec.4, TASKS.md E3: "core feature groups,
skip phonetic and embeddings").

Every feature describes how similar two records are, never which tokens or
which country they contain (STRATEGY.md sec.4) -- that is what keeps the
model transferable to France. Raw country is never used as a feature
(GUIDELINES.md sec.3 rule 3); only country_agree / country_missing are.

Unsupervised stats used here (word IDF, chain density) are fit per split,
label-free, on the records being matched (GUIDELINES.md sec.3 rule 5): build them
once from cache/{split}/records.parquet and reuse across every candidate pair
in that split, never refit per pair and never touching labels.

This is a first-pass, representative implementation of each STRATEGY.md sec.4
Core group -- not every listed metric variant is included (e.g. ASCII-field
string metrics are a reduced subset, IDF-weighted token Jaccard is plain
Jaccard for now). STRATEGY.md sec.4's own ablation rule ("drop a group that
moves the score by < 0.1 points") argues for measuring before expanding
further, not gold-plating on the first pass.
"""
import numpy as np
import pandas as pd
from rapidfuzz import distance, fuzz

# name/address string metrics use rapidfuzz's C++-implemented scorers per pair
# (GUIDELINES.md sec.8 "rapidfuzz batch APIs"): rapidfuzz has no aligned two-list
# elementwise batch function (process.cdist is all-pairs, not what we need for
# already-selected candidate pairs), so the accepted fast pattern is a Python
# loop calling the C-optimized scorer per pair -- each call is O(len), not the
# pure-Python string algorithm GUIDELINES.md's rule is actually ruling out.

FEATURE_SPEC = {
    # --- Name string (STRATEGY sec.4 Core) ---
    "name_ratio": {"group": "name_string", "noise_pattern": "typos, minor edits", "monotone": 1},
    "name_token_sort_ratio": {"group": "name_string", "noise_pattern": "word reordering", "monotone": 1},
    "name_token_set_ratio": {"group": "name_string", "noise_pattern": "extra/missing words (DBA, suffix)", "monotone": 1},
    "name_partial_ratio": {"group": "name_string", "noise_pattern": "one name is a substring of the other", "monotone": 1},
    "name_jaro_winkler": {"group": "name_string", "noise_pattern": "typos, prefix-weighted", "monotone": 1},
    "name_ratio_ascii": {"group": "name_string", "noise_pattern": "transliteration/accent variants", "monotone": 1},
    "name_core_exact": {"group": "name_string", "noise_pattern": "legal-suffix-stripped exact match", "monotone": 1},
    # --- Name weighted (Core) ---
    "name_char_tfidf_cosine": {"group": "name_weighted", "noise_pattern": "typos/spacing (reused C2 blocker score)", "monotone": 1},
    "name_addr_tfidf_cosine": {"group": "name_weighted", "noise_pattern": "chain saturation (reused C3 blocker score)", "monotone": 1},
    "name_token_jaccard": {"group": "name_weighted", "noise_pattern": "word overlap regardless of order", "monotone": 1},
    # --- Unmatched rare token (Core) ---
    "max_idf_unshared_token": {"group": "unmatched_rare_token", "noise_pattern": "one rare token present on only one side ('Acme Corp' vs 'Acme Logistics')", "monotone": -1},
    # --- Address (Core) ---
    "addr_ratio": {"group": "address", "noise_pattern": "address typos/abbreviation variants", "monotone": 1},
    "addr_token_set_ratio": {"group": "address", "noise_pattern": "address component reordering/omission", "monotone": 1},
    "addr_token_jaccard": {"group": "address", "noise_pattern": "address word overlap regardless of order", "monotone": 1},
    # --- Numeric agreement (Core) ---
    "housenum_state": {"group": "numeric_agreement", "noise_pattern": "house-number match(1)/conflict(-1)/missing(0)", "monotone": 1},
    "postcode_state": {"group": "numeric_agreement", "noise_pattern": "postcode match(1)/conflict(-1)/missing(0)", "monotone": 1},
    "numeric_jaccard": {"group": "numeric_agreement", "noise_pattern": "overlap of all digit-run tokens", "monotone": 1},
    # --- Cross-field (Core) ---
    "name_tokens_in_other_addr": {"group": "cross_field", "noise_pattern": "name/address swapped at entry", "monotone": 1},
    # --- Missingness and length (Core) ---
    "name_missing_s1": {"group": "missingness", "noise_pattern": "asymmetric missingness may correlate with singletons", "monotone": 0},
    "name_missing_other": {"group": "missingness", "noise_pattern": "asymmetric missingness may correlate with singletons", "monotone": 0},
    "addr_missing_s1": {"group": "missingness", "noise_pattern": "asymmetric missingness may correlate with singletons", "monotone": 0},
    "addr_missing_other": {"group": "missingness", "noise_pattern": "asymmetric missingness may correlate with singletons", "monotone": 0},
    "name_len_ratio": {"group": "missingness", "noise_pattern": "truncated/abbreviated name on one side", "monotone": 0},
    # --- Source and country (Core) ---
    "target_is_s2": {"group": "source_country", "noise_pattern": "S2/S3 have different noise profiles", "monotone": 0},
    "country_agree": {"group": "source_country", "noise_pattern": "country field noise/missingness (never raw country, GUIDELINES.md sec.3)", "monotone": 1},
    "country_missing": {"group": "source_country", "noise_pattern": "country field noise/missingness", "monotone": 0},
    # --- Retrieval context (Core) ---
    "ch_c1": {"group": "retrieval_context", "noise_pattern": "exact-key channel fired -- strong prior", "monotone": 1},
    "ch_c2": {"group": "retrieval_context", "noise_pattern": "name-similarity channel fired", "monotone": 1},
    "ch_c3": {"group": "retrieval_context", "noise_pattern": "name+address-similarity channel fired", "monotone": 1},
    "rank_c2": {"group": "retrieval_context", "noise_pattern": "how contested the C2 slot is", "monotone": -1},
    "rank_c3": {"group": "retrieval_context", "noise_pattern": "how contested the C3 slot is", "monotone": -1},
    "score_c2": {"group": "retrieval_context", "noise_pattern": "C2 blocker cosine score", "monotone": 1},
    "score_c3": {"group": "retrieval_context", "noise_pattern": "C3 blocker cosine score", "monotone": 1},
    "gap_to_best_same_source": {"group": "retrieval_context", "noise_pattern": "margin to the strongest rival candidate for this S1/source", "monotone": 1},
    "candidates_for_s1": {"group": "retrieval_context", "noise_pattern": "how contested this S1 is overall", "monotone": -1},
    # --- Chain density (Core) ---
    "chain_density": {"group": "chain_density", "noise_pattern": "franchise branches need address evidence, not name evidence", "monotone": -1},
}

FEATURE_COLUMNS = list(FEATURE_SPEC.keys())


def build_word_idf(records: pd.DataFrame) -> dict:
    """Word-level IDF over name_norm tokens, fit on the whole split (all
    sources), label-free (GUIDELINES.md sec.3 rule 5). Used by
    max_idf_unshared_token."""
    n_docs = len(records)
    token_lists = records["name_norm"].str.split(" ")
    doc_freq = {}
    for toks in token_lists:
        for tok in set(t for t in toks if t):
            doc_freq[tok] = doc_freq.get(tok, 0) + 1
    return {tok: np.log(n_docs / df) for tok, df in doc_freq.items()}


def build_chain_density(records: pd.DataFrame) -> pd.Series:
    """Count of S2/S3 records sharing (source, country, name_core), fit on the
    whole split, label-free -- "how many target records share this name_core in
    the same country" (STRATEGY.md sec.4).

    Two prunings, both meaning-preserving for this feature's purpose (flagging
    *contested* names, not just existing ones):
    - S1 rows are dropped: chain_density is only ever looked up with
      target_source in {S2, S3} (compute_features), so S1 groups are dead
      weight.
    - count == 1 groups are dropped: a name_core with exactly one candidate
      isn't a chain-saturation case (STRATEGY.md sec.4's "franchise branches"
      concern only applies once there are multiple same-named competitors), so
      collapsing count-1 into the same "0" default as count-0 loses no signal
      the feature is meant to carry.
    This also fixes a real bug: the unpruned table had 9,027,507 groups (most
    business names are unique) which is large enough to hit a Windows
    multiprocessing limitation -- pickling an object at roughly this size
    through the spawn IPC pipe fails with "OSError: [Errno 22] Invalid
    argument" -- when passed to worker processes in src/run_e3.py."""
    other = records[records["source"] != "S1"]
    counts = other.groupby(["source", "country", "name_core"]).size()
    return counts[counts >= 2]


def _index_records(records: pd.DataFrame) -> pd.DataFrame:
    return records.set_index("entity_id", drop=False)


def _word_jaccard(a: str, b: str) -> float:
    ta, tb = set(a.split(" ")) - {""}, set(b.split(" ")) - {""}
    if not ta and not tb:
        return 0.0
    union = ta | tb
    if not union:
        return 0.0
    return len(ta & tb) / len(union)


def _numeric_state(a: frozenset, b: frozenset) -> int:
    """1 = at least one shared value, -1 = both non-empty but disjoint (conflict),
    0 = at least one side missing."""
    if not a or not b:
        return 0
    return 1 if (a & b) else -1


def compute_features(candidates: pd.DataFrame, s1_records: pd.DataFrame, other_records: pd.DataFrame, word_idf: dict, chain_density: pd.Series) -> pd.DataFrame:
    """candidates: one target_source's slice of the CONTRACTS.md sec.4 schema
    (s1_id, cand_id, target_source, ch_*, rank_c2, score_c2, rank_c3, score_c3,
    best_rank). s1_records/other_records: CONTRACTS.md sec.1 records, indexed
    by entity_id. word_idf/chain_density: build_word_idf / build_chain_density
    on the full split (label-free, shared across all candidate calls).

    Returns CONTRACTS.md sec.5 schema: s1_id, cand_id, <FEATURE_COLUMNS>. No
    label column (labels are joined only in training/scoring code)."""
    if len(candidates) == 0:
        out = candidates[["s1_id", "cand_id"]].copy()
        for col in FEATURE_COLUMNS:
            out[col] = pd.Series(dtype=float)
        return out

    s1_idx = _index_records(s1_records)
    other_idx = _index_records(other_records)

    s1 = s1_idx.loc[candidates["s1_id"].values]
    other = other_idx.loc[candidates["cand_id"].values]
    s1 = s1.reset_index(drop=True)
    other = other.reset_index(drop=True)

    out = candidates[["s1_id", "cand_id"]].reset_index(drop=True).copy()

    # Name string
    name_a, name_b = s1["name_norm"].tolist(), other["name_norm"].tolist()
    out["name_ratio"] = [fuzz.ratio(a, b) / 100.0 for a, b in zip(name_a, name_b)]
    out["name_token_sort_ratio"] = [fuzz.token_sort_ratio(a, b) / 100.0 for a, b in zip(name_a, name_b)]
    out["name_token_set_ratio"] = [fuzz.token_set_ratio(a, b) / 100.0 for a, b in zip(name_a, name_b)]
    out["name_partial_ratio"] = [fuzz.partial_ratio(a, b) / 100.0 for a, b in zip(name_a, name_b)]
    out["name_jaro_winkler"] = [distance.JaroWinkler.similarity(a, b) for a, b in zip(name_a, name_b)]
    name_ascii_a, name_ascii_b = s1["name_ascii"].tolist(), other["name_ascii"].tolist()
    out["name_ratio_ascii"] = [fuzz.ratio(a, b) / 100.0 for a, b in zip(name_ascii_a, name_ascii_b)]
    out["name_core_exact"] = (s1["name_core"].values == other["name_core"].values).astype(float)

    # Name weighted (score_c2/score_c3 are reused directly from the blocker, below)
    out["name_token_jaccard"] = [_word_jaccard(a, b) for a, b in zip(name_a, name_b)]

    # Unmatched rare token
    def _max_idf_unshared(a: str, b: str) -> float:
        ta, tb = set(a.split(" ")) - {""}, set(b.split(" ")) - {""}
        unshared = ta.symmetric_difference(tb)
        if not unshared:
            return 0.0
        return max(word_idf.get(t, 0.0) for t in unshared)

    out["max_idf_unshared_token"] = [_max_idf_unshared(a, b) for a, b in zip(name_a, name_b)]

    # Address
    addr_a, addr_b = s1["addr_norm"].tolist(), other["addr_norm"].tolist()
    out["addr_ratio"] = [fuzz.ratio(a, b) / 100.0 for a, b in zip(addr_a, addr_b)]
    out["addr_token_set_ratio"] = [fuzz.token_set_ratio(a, b) / 100.0 for a, b in zip(addr_a, addr_b)]
    out["addr_token_jaccard"] = [_word_jaccard(a, b) for a, b in zip(addr_a, addr_b)]

    # Numeric agreement
    out["housenum_state"] = [
        _numeric_state(frozenset(a), frozenset(b)) for a, b in zip(s1["housenum_like"], other["housenum_like"])
    ]
    out["postcode_state"] = [
        _numeric_state(frozenset(a), frozenset(b)) for a, b in zip(s1["postcode_like"], other["postcode_like"])
    ]

    def _all_numeric_jaccard(pa, ha, pb, hb):
        a = frozenset(pa) | frozenset(ha)
        b = frozenset(pb) | frozenset(hb)
        if not a and not b:
            return 0.0
        union = a | b
        return len(a & b) / len(union) if union else 0.0

    out["numeric_jaccard"] = [
        _all_numeric_jaccard(pa, ha, pb, hb)
        for pa, ha, pb, hb in zip(
            s1["postcode_like"], s1["housenum_like"], other["postcode_like"], other["housenum_like"]
        )
    ]

    # Cross-field: share of s1 name tokens appearing in other's address tokens
    def _cross_field(name: str, addr: str) -> float:
        name_toks = set(name.split(" ")) - {""}
        addr_toks = set(addr.split(" ")) - {""}
        if not name_toks:
            return 0.0
        return len(name_toks & addr_toks) / len(name_toks)

    out["name_tokens_in_other_addr"] = [_cross_field(a, b) for a, b in zip(name_a, addr_b)]

    # Missingness and length
    out["name_missing_s1"] = s1["name_missing"].astype(float).values
    out["name_missing_other"] = other["name_missing"].astype(float).values
    out["addr_missing_s1"] = s1["addr_missing"].astype(float).values
    out["addr_missing_other"] = other["addr_missing"].astype(float).values
    len_a = s1["name_norm"].str.len().replace(0, np.nan)
    len_b = other["name_norm"].str.len().replace(0, np.nan)
    ratio = (len_a / len_b).where((len_a <= len_b), (len_b / len_a))
    out["name_len_ratio"] = ratio.fillna(0.0).values

    # Source and country
    out["target_is_s2"] = (candidates["target_source"].values == "S2").astype(float)
    s1_country = s1["country"]
    other_country = other["country"]
    out["country_missing"] = (s1_country.isna() | other_country.isna()).astype(float).values
    out["country_agree"] = np.where(
        s1_country.isna().values | other_country.isna().values, 0.0, (s1_country.values == other_country.values).astype(float)
    )

    # Retrieval context (reuse blocker output directly -- STRATEGY.md sec.4)
    out["ch_c1"] = candidates["ch_c1"].astype(float).values
    out["ch_c2"] = candidates["ch_c2"].astype(float).values
    out["ch_c3"] = candidates["ch_c3"].astype(float).values
    out["rank_c2"] = candidates["rank_c2"].values
    out["rank_c3"] = candidates["rank_c3"].values
    out["score_c2"] = candidates["score_c2"].values
    out["score_c3"] = candidates["score_c3"].values
    out["name_char_tfidf_cosine"] = candidates["score_c2"].fillna(0.0).values
    out["name_addr_tfidf_cosine"] = candidates["score_c3"].fillna(0.0).values

    combined_score = candidates["score_c3"].fillna(candidates["score_c2"].fillna(0.0))
    best_by_s1_source = combined_score.groupby([candidates["s1_id"], candidates["target_source"]]).transform("max")
    out["gap_to_best_same_source"] = (best_by_s1_source - combined_score).fillna(0.0).values
    out["candidates_for_s1"] = candidates.groupby("s1_id")["cand_id"].transform("size").values

    # Chain density: how many other-source records share this s1's name_core in this country
    def _lookup_density(country, name_core, target_source):
        if not name_core:
            return 0.0
        return float(chain_density.get((target_source, country, name_core), 0))

    out["chain_density"] = [
        _lookup_density(c, nc, ts)
        for c, nc, ts in zip(s1["country"].values, s1["name_core"].values, candidates["target_source"].values)
    ]

    return out[["s1_id", "cand_id"] + FEATURE_COLUMNS]
