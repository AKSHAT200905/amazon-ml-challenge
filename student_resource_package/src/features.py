"""Pairwise similarity features for candidate (S1, S2/S3) pairs.

Minimal baseline feature set only (CLAUDE.md sec.6/sec.13): each feature is
tied to a specific noise pattern, and heavier features (Levenshtein, TF-IDF
cosine) are deliberately deferred until the baseline's own errors justify them.
"""
import pandas as pd


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def compute_features(pairs: pd.DataFrame, s1_df: pd.DataFrame, other_df: pd.DataFrame) -> pd.DataFrame:
    """pairs must have source1_entity_id, candidate_entity_id.
    s1_df/other_df must be indexed by entity_id and carry norm_name, name_tokens,
    norm_address, address_tokens, numeric_tokens, country.
    """
    s1_attrs = s1_df.loc[pairs["source1_entity_id"]].reset_index(drop=True)
    other_attrs = other_df.loc[pairs["candidate_entity_id"]].reset_index(drop=True)

    out = pairs.reset_index(drop=True).copy()
    out["country_match"] = (s1_attrs["country"].values == other_attrs["country"].values).astype(int)
    out["name_exact"] = (s1_attrs["norm_name"].values == other_attrs["norm_name"].values).astype(int)

    name_jaccard = [
        _jaccard(a, b) for a, b in zip(s1_attrs["name_tokens"], other_attrs["name_tokens"])
    ]
    out["name_jaccard"] = name_jaccard

    addr_exact = (s1_attrs["norm_address"].values == other_attrs["norm_address"].values).astype(int)
    out["addr_exact"] = addr_exact

    addr_jaccard = [
        _jaccard(a, b) for a, b in zip(s1_attrs["address_tokens"], other_attrs["address_tokens"])
    ]
    out["addr_jaccard"] = addr_jaccard

    numeric_jaccard = [
        _jaccard(a, b) for a, b in zip(s1_attrs["numeric_tokens"], other_attrs["numeric_tokens"])
    ]
    out["numeric_jaccard"] = numeric_jaccard

    return out


FEATURE_COLUMNS = [
    "country_match",
    "name_exact",
    "name_jaccard",
    "addr_exact",
    "addr_jaccard",
    "numeric_jaccard",
]
