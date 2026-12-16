"""Multi-channel blocking / candidate generation.

Country-restricted (verified 0% country mismatch among true matches on
train ground truth, see experiments/experiment_log.md Exp-000) with three
unioned channels, each targeting a specific noise pattern from CLAUDE.md sec.1:

  A. Exact normalized-name match (survives case/punctuation/whitespace noise).
  B. Significant-token-pair key, order-independent (survives word-order
     transpositions and legal-suffix / DBA variation, since legal-suffix
     tokens are excluded from the key).
  C. Shared numeric address token -- house number / PIN / municipal numbering
     (survives full renaming when the address anchors the match, and survives
     address component reordering since it's a set-membership key, not a
     string match). Restricted to >=4-digit runs: 1-2 digit runs (unit/floor
     numbers) are extremely common per country and caused a real blowup here
     (211M candidate rows on a 5,000-row smoke sample, OOM) -- see
     experiments/experiment_log.md Exp-001.

Blocking recall is a hard ceiling on final recall (CLAUDE.md sec.6), so this
module is deliberately over-inclusive: precision is handled downstream by
the scorer/threshold, not here. But "over-inclusive" still has a ceiling --
MAX_KEY_GROUP_SIZE below drops any single key that is so common within a
country that it can't plausibly be discriminative, regardless of channel.
"""
import pandas as pd

SUFFIX_TOKENS = {"corp", "inc", "ltd", "llc", "llp", "pvt", "co"}
MIN_NUMERIC_TOKEN_LEN = 4
# A block key shared by more than this many rows within one country/source is
# almost certainly a non-discriminative common value (e.g. a short number, a
# generic word) rather than a real blocking signal -- drop it rather than
# join it, matching CLAUDE.md sec.6's recall-vs-precision-vs-cost tradeoff.
MAX_KEY_GROUP_SIZE = 3000


def _significant_token_key(tokens: frozenset) -> str:
    """Order-independent key from up to 2 significant (non-suffix) tokens."""
    sig = sorted(t for t in tokens if t not in SUFFIX_TOKENS and len(t) > 1)
    if not sig:
        sig = sorted(tokens)  # fall back to whatever exists (e.g. all-suffix names)
    key_tokens = sig[:2]
    return "|".join(key_tokens)


def add_block_keys(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["block_key_b"] = out["name_tokens"].map(_significant_token_key)
    return out


def _explode_numeric(df: pd.DataFrame) -> pd.DataFrame:
    exp = df[["entity_id", "country", "numeric_tokens"]].explode("numeric_tokens")
    exp = exp.dropna(subset=["numeric_tokens"])
    exp = exp[exp["numeric_tokens"].str.len() >= MIN_NUMERIC_TOKEN_LEN]
    return exp


def _drop_oversized_keys(df: pd.DataFrame, key_cols: list) -> pd.DataFrame:
    """Drop rows whose key group (within key_cols, which should include country)
    exceeds MAX_KEY_GROUP_SIZE -- protects the join from a non-discriminative key
    (a short number, a generic word) blowing up into millions of pairs."""
    sizes = df.groupby(key_cols)[key_cols[0]].transform("size")
    return df[sizes <= MAX_KEY_GROUP_SIZE]


def prepare_other_source(other_df: pd.DataFrame) -> dict:
    """One-time prep for a source2/source3 dataframe: drop oversized-key rows and
    explode numeric tokens ONCE, so every split's generate_candidates() call reuses
    this instead of redoing full-corpus work per split (this was the main cost in
    experiments/experiment_log.md Exp-001's OOM run)."""
    other_a = other_df[other_df["norm_name"] != ""][["entity_id", "country", "norm_name"]]
    other_a = _drop_oversized_keys(other_a, ["country", "norm_name"])

    other_b = other_df[other_df["block_key_b"] != ""][["entity_id", "country", "block_key_b"]]
    other_b = _drop_oversized_keys(other_b, ["country", "block_key_b"])

    other_numeric = _explode_numeric(other_df)
    other_numeric = _drop_oversized_keys(other_numeric, ["country", "numeric_tokens"])

    return {"a": other_a, "b": other_b, "numeric": other_numeric}


def _merge_channel(s1_df, other_prepped, on_cols, channel_name):
    merged = s1_df[["entity_id"] + on_cols].merge(
        other_prepped, on=on_cols, how="inner", suffixes=("_s1", "_other")
    )
    merged = merged.rename(
        columns={"entity_id_s1": "source1_entity_id", "entity_id_other": "candidate_entity_id"}
    )
    merged["channel"] = channel_name
    return merged[["source1_entity_id", "candidate_entity_id", "channel"]]


def generate_candidates(s1_df: pd.DataFrame, other_prepped: dict) -> pd.DataFrame:
    """Generate unioned candidate pairs between s1_df and one other source (s2 or s3).

    s1_df must already carry: country, norm_name, block_key_b, numeric_tokens.
    other_prepped must be prepare_other_source(other_df), computed once per
    source and reused across every split.

    Returns deduped (source1_entity_id, candidate_entity_id) pairs with a
    'channels' column listing which channel(s) proposed the pair (comma-joined).
    """
    # Guard against degenerate blowup: an empty normalized name/key would match
    # every other empty one within a country, which is not a meaningful signal.
    s1_a = s1_df[s1_df["norm_name"] != ""]
    chan_a = _merge_channel(s1_a, other_prepped["a"], ["country", "norm_name"], "A_exact_name")

    s1_b = s1_df[s1_df["block_key_b"] != ""]
    chan_b = _merge_channel(s1_b, other_prepped["b"], ["country", "block_key_b"], "B_token_key")

    s1_numeric_exploded = _explode_numeric(s1_df)
    chan_c = _merge_channel(
        s1_numeric_exploded, other_prepped["numeric"], ["country", "numeric_tokens"], "C_numeric_addr"
    )

    combined = pd.concat([chan_a, chan_b, chan_c], ignore_index=True)
    grouped = (
        combined.groupby(["source1_entity_id", "candidate_entity_id"])["channel"]
        .agg(lambda s: ",".join(sorted(set(s))))
        .reset_index()
        .rename(columns={"channel": "channels"})
    )
    return grouped
