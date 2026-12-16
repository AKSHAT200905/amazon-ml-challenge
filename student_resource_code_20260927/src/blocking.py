"""Candidate generation / blocking (STRATEGY.md sec.3).

E2 (TASKS.md) adds C2 and C3 to E1's C1, unioned:
  C1 Exact key    -- (country, name_core) hash join; (country, first name
                     token, postcode_like token) hash join. Trivial matches,
                     zero cost (E1).
  C2 Name TF-IDF  -- char_wb 3-grams on name_norm, cosine top-K=25, floor 0.2.
  C3 Name+addr TF-IDF -- char_wb 3-grams on name_norm+" "+addr_norm, same K/floor.

C2/C3 are retrieved per target source (S2, S3 separately -- STRATEGY.md sec.3
"Retrieve per source": a shared top-K across S2+S3 lets one source crowd out
the other) and inside each country partition (Exp-000: 0/7,638,365 true train
pairs cross a country boundary -- partitioning is both a correctness no-op and
a large cost cut, since it shrinks the corpus each vectorizer/matmul touches).
Records with a missing/unparseable country get one unpartitioned global pass
(STRATEGY.md sec.3 "Country partitioning").

IDF is fit per split, label-free, on the corpus being matched (GUIDELINES.md sec.3
rule 5): one TfidfVectorizer per (country, channel), fit once on that
partition's s1+s2+s3 text and reused for both target-source matmuls, rather
than refit per source pair -- this is the main lever for "fast without losing
recall" the union step doesn't need repeated fits to be correct.

sp_matmul_topn (sparse_dot_topn) computes the top-K per row directly during
the sparse matmul instead of materializing the full similarity matrix -- the
same OOM class as experiments/experiment_log.md Exp-001 otherwise applies at
this row count.

The final candidate set is capped at MAX_CANDIDATES_PER_S1 (STRATEGY.md sec.3),
keeping the lowest best_rank pairs -- C1 (exact key) pairs are never dropped
by this cap (best_rank 0, most trusted), so a C2/C3 candidate can only push
out a *weaker* fuzzy match, never a trivial exact one.

Run: python -m src.blocking {train,test}
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn

from src.manifest import write_manifest
from src.validate_local import blocking_recall, bulk_entity_metrics, macro_metrics

# A join key shared by more than this many rows within one country/source is a
# non-discriminative common value (a generic business name, a common postcode +
# first-token combo), not a real blocking signal -- drop it rather than join it.
# Same failure mode as experiments/experiment_log.md Exp-001 (211M-row OOM from
# an uncapped numeric-token key); C1 needs the same guard on its two keys.
def _load_blocking_config(path: str = "config/blocking.yaml") -> dict:
    """CONTRACTS.md layout puts blocking parameters in config/blocking.yaml.
    They were hardcoded here until E5-fast; the file is optional so that tests
    and any checkout without it keep the historical defaults."""
    try:
        import yaml

        with open(path) as fh:
            return yaml.safe_load(fh) or {}
    except (OSError, ImportError):
        return {}


_CFG = _load_blocking_config()
_TFIDF_CFG = _CFG.get("tfidf", {})
_CAPS_CFG = _CFG.get("caps", {})
_MATMUL_CFG = _CFG.get("matmul", {})

MAX_KEY_GROUP_SIZE = _CAPS_CFG.get("max_key_group_size", 3000)

TFIDF_TOP_K = _TFIDF_CFG.get("top_k", 25)
TFIDF_FLOOR = _TFIDF_CFG.get("floor", 0.2)
MAX_CANDIDATES_PER_S1 = _CAPS_CFG.get("max_candidates_per_s1", 60)
# See config/blocking.yaml for the measured speed/recall table behind this.
TFIDF_MAX_DF = _TFIDF_CFG.get("max_df", 0.5)
ENABLED_CHANNELS = set(_CFG.get("channels", ["c1", "c2", "c3"]))

# generate_c2_c3_for_country makes 4 sp_matmul_topn calls per country (C2/C3 x
# S2/S3); n_threads=-1 asked each call to use (core_count - 1) threads, but the
# library does not appear to tear down/reuse a pool between calls, so repeated
# calls stack thread pools rather than sharing one -- observed as 63 live
# threads on a 16-logical-core machine mid-run (~4x oversubscribed), which
# causes OS context-switch overhead. A first fix capped this at 4, which
# turned out to be the opposite mistake: 4 threads was too little for a single
# call on the largest partition (US) and made that one matmul the slowdown
# instead. The two calls in a channel run one at a time (not concurrently), so
# a single call using close to the full core count is safe -- the actual risk
# is only if a prior call's pool isn't released before the next one starts.
# 10 (close to the 10 physical cores) balances the two failure modes better
# than either extreme.
_MATMUL_THREADS = 10

CANDIDATE_CHANNEL_COLS = ["ch_c1", "ch_c2", "ch_c3", "ch_c4", "ch_c5"]
CANDIDATE_COLUMNS = [
    "s1_id", "cand_id", "target_source",
    "ch_c1", "ch_c2", "ch_c3", "ch_c4", "ch_c5",
    "rank_c2", "score_c2", "rank_c3", "score_c3",
    "best_rank",
]


# ---------------------------------------------------------------------------
# C1: exact key
# ---------------------------------------------------------------------------

def _drop_oversized_keys(df: pd.DataFrame, key_cols: list) -> pd.DataFrame:
    sizes = df.groupby(key_cols)[key_cols[0]].transform("size")
    return df[sizes <= MAX_KEY_GROUP_SIZE]


def _key1_pairs(s1_recs: pd.DataFrame, other_recs: pd.DataFrame) -> pd.DataFrame:
    left = s1_recs.loc[s1_recs["name_core"] != "", ["entity_id", "country", "name_core"]]
    right = other_recs.loc[other_recs["name_core"] != "", ["entity_id", "country", "name_core"]]
    right = _drop_oversized_keys(right, ["country", "name_core"])
    merged = left.merge(right, on=["country", "name_core"], how="inner", suffixes=("_s1", "_other"))
    return merged.rename(columns={"entity_id_s1": "s1_id", "entity_id_other": "cand_id"})[["s1_id", "cand_id"]]


def _first_token(name_core: pd.Series) -> pd.Series:
    return name_core.str.split(" ").str[0].fillna("")


def _key2_side(recs: pd.DataFrame) -> pd.DataFrame:
    r = recs[["entity_id", "country", "name_core", "postcode_like"]].copy()
    r["first_tok"] = _first_token(r["name_core"])
    r = r.loc[r["first_tok"] != "", ["entity_id", "country", "first_tok", "postcode_like"]]
    r = r.explode("postcode_like")
    r = r.dropna(subset=["postcode_like"])
    return r


def _key2_pairs(s1_recs: pd.DataFrame, other_recs: pd.DataFrame) -> pd.DataFrame:
    left = _key2_side(s1_recs)
    right = _key2_side(other_recs)
    right = _drop_oversized_keys(right, ["country", "first_tok", "postcode_like"])
    merged = left.merge(
        right, on=["country", "first_tok", "postcode_like"], how="inner", suffixes=("_s1", "_other")
    )
    return merged.rename(columns={"entity_id_s1": "s1_id", "entity_id_other": "cand_id"})[["s1_id", "cand_id"]]


def generate_c1_pairs(s1_recs: pd.DataFrame, other_recs: pd.DataFrame) -> pd.DataFrame:
    """Union of C1's two keys between s1_recs and one other source's records.
    Returns deduped raw pairs: ['s1_id', 'cand_id']."""
    k1 = _key1_pairs(s1_recs, other_recs)
    k2 = _key2_pairs(s1_recs, other_recs)
    return pd.concat([k1, k2], ignore_index=True).drop_duplicates(subset=["s1_id", "cand_id"])


# ---------------------------------------------------------------------------
# C2 / C3: char-trigram TF-IDF top-K
# ---------------------------------------------------------------------------

# Below this corpus size, max_df=0.5 can prune the entire vocabulary (with
# e.g. 2 documents, any trigram present in both has df=1.0 > 0.5) -- caught by
# tests/test_blocking.py's tiny synthetic fixtures raising sklearn's "After
# pruning, no terms remain" ValueError. Real country partitions are always
# far above this size, so the pruning is unconditional in production; this
# threshold only keeps the small-corpus (test) path from crashing.
_MAX_DF_MIN_CORPUS = 1000


def _tfidf_vectorizer(corpus_size: int = 10**9) -> TfidfVectorizer:
    # lowercase=False: name_norm/addr_norm are already casefolded (normalization.py);
    # re-lowercasing here would be redundant work at this row count.
    # max_df=0.5: a trigram appearing in over half the corpus already gets
    # near-zero IDF weight (log(N/df) -> ~log(2)), so dropping it from the
    # vocabulary changes the resulting cosine scores negligibly -- but it
    # measurably shrinks nnz/doc (confirmed: 20.16 -> 16.18 at the stricter
    # max_df=0.05 on the US name corpus), which is what the sparse matmul's
    # cost actually scales with, not row count alone.
    max_df = TFIDF_MAX_DF if corpus_size >= _MAX_DF_MIN_CORPUS else 1.0
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), lowercase=False, dtype=np.float32, max_df=max_df)


def _topk_pairs(s1_ids: np.ndarray, s1_vecs, other_ids: np.ndarray, other_vecs) -> pd.DataFrame:
    """sp_matmul_topn(s1_vecs, other_vecs.T, top_n, threshold) keeps only the
    top TFIDF_TOP_K scores >= TFIDF_FLOOR per s1 row, computed during the
    matmul (not after) -- this is what keeps memory bounded at this scale."""
    if s1_vecs.shape[0] == 0 or other_vecs.shape[0] == 0:
        return pd.DataFrame(columns=["s1_id", "cand_id", "score", "rank"])
    sim = sp_matmul_topn(
        s1_vecs, other_vecs.T.tocsr(), top_n=TFIDF_TOP_K, threshold=TFIDF_FLOOR, n_threads=_MATMUL_THREADS, sort=True
    ).tocsr()
    sim.eliminate_zeros()
    coo = sim.tocoo()
    if coo.nnz == 0:
        return pd.DataFrame(columns=["s1_id", "cand_id", "score", "rank"])
    out = pd.DataFrame(
        {
            "s1_id": np.asarray(s1_ids)[coo.row],
            "cand_id": np.asarray(other_ids)[coo.col],
            "score": coo.data.astype(np.float32),
        }
    )
    # `sort=True` guarantees each row's first nonzero is its largest score, so
    # a single per-row running counter over the already-grouped CSR order gives
    # rank 1..K without an extra full sort pass.
    row_start = sim.indptr[:-1]
    counts = np.diff(sim.indptr)
    within_row_idx = np.arange(sim.nnz) - np.repeat(row_start, counts)
    out["rank"] = (within_row_idx + 1).astype(np.int32)
    return out


# The S1 side of a country partition (up to 1.32M rows for US) was being
# passed to sp_matmul_topn as one atomic call -- observed to run for 20+
# minutes with zero intermediate output, making a genuinely slow step
# indistinguishable from a stuck one (see experiments/experiment_log.md E2
# runtime note). Batching the S1 side doesn't reduce total compute, but turns
# one opaque multi-minute call into many short ones with visible progress and
# a natural place to notice if throughput degrades partway through.
S1_MATMUL_BATCH = 150_000


def _topk_pairs_batched(s1_ids: np.ndarray, s1_vecs, other_ids: np.ndarray, other_vecs, label: str) -> pd.DataFrame:
    n = s1_vecs.shape[0]
    if n <= S1_MATMUL_BATCH:
        return _topk_pairs(s1_ids, s1_vecs, other_ids, other_vecs)
    parts = []
    n_batches = (n + S1_MATMUL_BATCH - 1) // S1_MATMUL_BATCH
    for bi, start in enumerate(range(0, n, S1_MATMUL_BATCH)):
        t0 = time.time()
        end = min(start + S1_MATMUL_BATCH, n)
        part = _topk_pairs(s1_ids[start:end], s1_vecs[start:end], other_ids, other_vecs)
        print(f"    [{label}] batch {bi+1}/{n_batches} ({end-start} rows) done in {time.time()-t0:.1f}s", flush=True)
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else _topk_pairs(s1_ids, s1_vecs, other_ids, other_vecs)


def generate_c2_c3_for_country(
    s1_c: pd.DataFrame, s2_c: pd.DataFrame, s3_c: pd.DataFrame, country_label: str = "?"
) -> pd.DataFrame:
    """C2 + C3 candidates for one country partition (or the global fallback
    for missing-country records), both target sources. One vectorizer fit per
    channel, reused for both S2 and S3 matmuls (label-free, per GUIDELINES.md sec.3
    rule 5). Returns the wide schema: s1_id, cand_id, target_source, score_c2,
    rank_c2, score_c3, rank_c3.

    Prints a flushed progress line after each of its 6 substeps (2 fit_transforms
    + 4 matmuls) -- a run at this row count takes minutes per country, and with
    no intermediate output a long run is indistinguishable from a stuck one
    (see experiments/experiment_log.md E2 runtime note)."""
    def _log(msg):
        print(f"  [{country_label}] {msg}", flush=True)

    if len(s1_c) == 0:
        return pd.DataFrame(columns=["s1_id", "cand_id", "target_source", "score_c2", "rank_c2", "score_c3", "rank_c3"])
    _log(f"start: s1={len(s1_c)} s2={len(s2_c)} s3={len(s3_c)}")

    def _c3_text(df):
        return (df["name_norm"] + " " + df["addr_norm"]).values

    n1, n2, n3 = len(s1_c), len(s2_c), len(s3_c)

    def _fit_transform_once(s1_texts, s2_texts, s3_texts):
        """`.fit(corpus)` alone still runs a full fit_transform internally and
        discards the matrix (sklearn implementation detail) -- calling
        `.transform()` again afterwards on the same rows reprocesses the whole
        corpus a second time through char-trigram extraction, the dominant
        cost at this row count. fit_transform once + row-slicing halves that
        cost for identical vectors (same vectorizer, same math)."""
        combined = pd.concat(
            [pd.Series(s1_texts), pd.Series(s2_texts), pd.Series(s3_texts)], ignore_index=True
        )
        vec = _tfidf_vectorizer(corpus_size=len(combined))
        mat = vec.fit_transform(combined)
        return mat[:n1], mat[n1 : n1 + n2], mat[n1 + n2 : n1 + n2 + n3]

    results = []
    # C2: name_norm only
    t0 = time.time()
    s1_name_vecs, s2_name_vecs, s3_name_vecs = _fit_transform_once(
        s1_c["name_norm"].values, s2_c["name_norm"].values, s3_c["name_norm"].values
    )
    _log(f"C2 fit_transform done in {time.time()-t0:.1f}s")
    for target_source, other_c, other_vecs in (("S2", s2_c, s2_name_vecs), ("S3", s3_c, s3_name_vecs)):
        t0 = time.time()
        pairs = _topk_pairs_batched(
            s1_c["entity_id"].values, s1_name_vecs, other_c["entity_id"].values, other_vecs,
            f"{country_label}/C2/{target_source}",
        )
        _log(f"C2 matmul vs {target_source} done in {time.time()-t0:.1f}s ({len(pairs)} pairs)")
        pairs["target_source"] = target_source
        pairs = pairs.rename(columns={"score": "score_c2", "rank": "rank_c2"})
        results.append(pairs)
    c2 = pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    # C3: name_norm + " " + addr_norm. Skippable via config/blocking.yaml's
    # `channels`: it costs about as much as C2 (same trigram space, one extra
    # fit_transform and two more matmuls) for a channel strongly correlated
    # with it, so when the budget only affords one TF-IDF channel, C2 is the
    # one that earns its place.
    results = []
    if "c3" in ENABLED_CHANNELS:
        t0 = time.time()
        s1_c3_vecs, s2_c3_vecs, s3_c3_vecs = _fit_transform_once(
            _c3_text(s1_c), _c3_text(s2_c), _c3_text(s3_c)
        )
        _log(f"C3 fit_transform done in {time.time()-t0:.1f}s")
        for target_source, other_c, other_vecs in (("S2", s2_c, s2_c3_vecs), ("S3", s3_c, s3_c3_vecs)):
            t0 = time.time()
            pairs = _topk_pairs_batched(
                s1_c["entity_id"].values, s1_c3_vecs, other_c["entity_id"].values, other_vecs,
                f"{country_label}/C3/{target_source}",
            )
            _log(f"C3 matmul vs {target_source} done in {time.time()-t0:.1f}s ({len(pairs)} pairs)")
            pairs["target_source"] = target_source
            pairs = pairs.rename(columns={"score": "score_c3", "rank": "rank_c3"})
            results.append(pairs)
    else:
        _log("C3 disabled in config/blocking.yaml -- skipping")
    c3 = pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    if len(c2) == 0 and len(c3) == 0:
        return pd.DataFrame(columns=["s1_id", "cand_id", "target_source", "score_c2", "rank_c2", "score_c3", "rank_c3"])
    if len(c2) == 0:
        c2 = pd.DataFrame(columns=["s1_id", "cand_id", "target_source", "score_c2", "rank_c2"])
    if len(c3) == 0:
        # Short-circuit: an outer merge of a 65M-row C2 frame against an EMPTY
        # C3 frame still runs the full merge machinery (hash both sides, build
        # an indexer, materialise a new frame), roughly doubling peak memory to
        # produce a result identical to C2 plus two all-null columns. With C3
        # disabled that is the common path, and on a 16GB machine already down
        # to ~1GB free it is a gratuitous OOM risk. Assign the columns instead.
        c2["score_c3"] = np.nan
        c2["rank_c3"] = np.nan
        return c2
    return c2.merge(c3, on=["s1_id", "cand_id", "target_source"], how="outer")


def generate_all_c2_c3(
    s1_recs: pd.DataFrame, s2_recs: pd.DataFrame, s3_recs: pd.DataFrame, checkpoint_dir: str | None = None
) -> pd.DataFrame:
    """Loop over country partitions (plus one global pass for missing-country
    rows, STRATEGY.md sec.3), concatenating each partition's C2/C3 candidates.

    If checkpoint_dir is given, each country's result is cached to
    <checkpoint_dir>/c2c3_checkpoint_<country>.parquet as soon as it finishes,
    and reused on a rerun instead of recomputing -- a single country's
    fit_transform+matmul set (the most expensive substep, minutes each) is the
    unit of work that must survive an interruption, not the whole multi-country
    run (see experiments/experiment_log.md E2 runtime note: a 30-minute
    external timeout killed an earlier run with no checkpoint, losing an
    in-progress US matmul entirely)."""
    def _ckpt_path(label):
        return None if checkpoint_dir is None else os.path.join(checkpoint_dir, f"c2c3_checkpoint_{label}.parquet")

    def _run_and_checkpoint(s1_c, s2_c, s3_c, label):
        path = _ckpt_path(label)
        if path and os.path.exists(path):
            print(f"  [{label}] checkpoint hit, skipping recompute: {path}", flush=True)
            return pd.read_parquet(path)
        result = generate_c2_c3_for_country(s1_c, s2_c, s3_c, country_label=label)
        if path:
            os.makedirs(checkpoint_dir, exist_ok=True)
            result.to_parquet(path, compression="snappy", index=False)
        return result

    countries = pd.unique(s1_recs["country"].dropna())
    parts = []
    for country in countries:
        parts.append(
            _run_and_checkpoint(
                s1_recs[s1_recs["country"] == country],
                s2_recs[s2_recs["country"] == country],
                s3_recs[s3_recs["country"] == country],
                str(country),
            )
        )
    missing = s1_recs[s1_recs["country"].isna()]
    if len(missing) > 0:
        parts.append(_run_and_checkpoint(missing, s2_recs, s3_recs, "missing"))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["s1_id", "cand_id", "target_source", "score_c2", "rank_c2", "score_c3", "rank_c3"]
    )


# ---------------------------------------------------------------------------
# Union, contract schema, cap
# ---------------------------------------------------------------------------

def generate_all_candidates(
    s1_recs: pd.DataFrame, s2_recs: pd.DataFrame, s3_recs: pd.DataFrame, checkpoint_dir: str | None = None
) -> pd.DataFrame:
    """C1 union C2 union C3, in the CONTRACTS.md sec.4 candidates schema,
    capped at MAX_CANDIDATES_PER_S1 by best_rank (C1 pairs get best_rank 0,
    so the cap can only drop a C2/C3 pair, never an exact-key one)."""
    t0 = time.time()
    c1_s2 = generate_c1_pairs(s1_recs, s2_recs).assign(target_source="S2")
    c1_s3 = generate_c1_pairs(s1_recs, s3_recs).assign(target_source="S3")
    c1 = pd.concat([c1_s2, c1_s3], ignore_index=True)
    c1["ch_c1"] = True
    print(f"C1 done in {time.time()-t0:.1f}s ({len(c1)} pairs)", flush=True)

    c2c3 = generate_all_c2_c3(s1_recs, s2_recs, s3_recs, checkpoint_dir=checkpoint_dir)

    combined = c1.merge(c2c3, on=["s1_id", "cand_id", "target_source"], how="outer")
    combined["ch_c1"] = combined["ch_c1"].fillna(False)
    combined["ch_c2"] = combined["rank_c2"].notna()
    combined["ch_c3"] = combined["rank_c3"].notna()
    for col in ("ch_c4", "ch_c5"):
        combined[col] = False

    best_rank = combined[["rank_c2", "rank_c3"]].min(axis=1, skipna=True)
    combined["best_rank"] = np.where(combined["ch_c1"], 0, best_rank).astype(float)

    combined = combined.sort_values(["s1_id", "best_rank"], kind="stable")
    combined["_cum"] = combined.groupby("s1_id").cumcount()
    combined = combined[combined["_cum"] < MAX_CANDIDATES_PER_S1].drop(columns="_cum")

    return combined[CANDIDATE_COLUMNS].reset_index(drop=True)


def build_blocking_report(candidates: pd.DataFrame, records: pd.DataFrame, labels: pd.DataFrame, s1_ids) -> dict:
    """Train-only diagnostics per CONTRACTS.md sec.4: pair recall by source and
    country, oracle macro F0.5 by country, candidates-per-S1 volume, unique
    pairs per channel.

    Fully vectorized (merge + groupby aggregation only, GUIDELINES.md sec.8): labels
    and candidates are kept as flat (s1_id, id) frames throughout, never
    converted into millions of per-entity Python set objects -- that conversion
    is what made this report the bottleneck before (see experiments/
    experiment_log.md E1 runtime note)."""
    s1_country = records.loc[records["source"] == "S1", ["entity_id", "country"]].set_index("entity_id")["country"]

    true_pairs = labels.rename(columns={"true_id": "id"})
    cand_pairs = candidates[["s1_id", "cand_id"]].rename(columns={"cand_id": "id"})

    overall_recall = blocking_recall(true_pairs, cand_pairs, s1_ids)

    recall_by_source = {}
    for src in ("S2", "S3"):
        cand_pairs_src = cand_pairs[candidates["target_source"].values == src]
        true_pairs_src = true_pairs[true_pairs["id"].str.startswith(src)]
        recall_by_source[src] = blocking_recall(true_pairs_src, cand_pairs_src, s1_ids)

    s1_ids_df = pd.DataFrame({"s1_id": list(s1_ids)})
    s1_ids_df["country"] = s1_ids_df["s1_id"].map(s1_country)

    recall_by_country = {}
    oracle_f0_5_by_country = {}
    for country, group in s1_ids_df.groupby("country"):
        ids = group["s1_id"].tolist()
        recall_by_country[str(country)] = blocking_recall(true_pairs, cand_pairs, ids)
        oracle_scores = bulk_entity_metrics(true_pairs, true_pairs.merge(cand_pairs, on=["s1_id", "id"]), ids)
        oracle_f0_5_by_country[str(country)] = macro_metrics(oracle_scores)["macro_f0_5"]

    oracle_pred_pairs_all = true_pairs.merge(cand_pairs, on=["s1_id", "id"])
    oracle_scores_all = bulk_entity_metrics(true_pairs, oracle_pred_pairs_all, s1_ids)
    oracle_macro_f0_5 = macro_metrics(oracle_scores_all)["macro_f0_5"]

    per_s1_counts = candidates.groupby("s1_id").size()
    per_s1_counts = per_s1_counts.reindex(s1_ids, fill_value=0)

    unique_pairs_per_channel = {
        ch: int(candidates[col].sum()) for ch, col in zip(["ch_c1", "ch_c2", "ch_c3"], CANDIDATE_CHANNEL_COLS[:3])
    }

    return {
        "pair_recall_overall": overall_recall,
        "pair_recall_by_source": recall_by_source,
        "pair_recall_by_country": recall_by_country,
        "oracle_macro_f0_5_overall": oracle_macro_f0_5,
        "oracle_macro_f0_5_by_country": oracle_f0_5_by_country,
        "candidates_per_s1": {
            "mean": float(per_s1_counts.mean()),
            "p95": float(per_s1_counts.quantile(0.95)),
            "max": int(per_s1_counts.max()),
        },
        "unique_pairs_per_channel": unique_pairs_per_channel,
        "n_s1_ids": len(s1_ids),
        "n_candidate_pairs": int(len(candidates)),
    }


def main():
    parser = argparse.ArgumentParser(description="Build cache/{split}/candidates_c1c3.parquet")
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument(
        "--sample-n", type=int, default=None,
        help="Stratified S1 sample size (train only; country x singleton, excludes lockbox). "
        "S2/S3 are never sampled -- true matches can be anywhere in them (GUIDELINES.md sec.8 "
        "speed rule: sample first, full data once believed correct).",
    )
    args = parser.parse_args()

    records = pd.read_parquet(f"cache/{args.split}/records.parquet")
    s1 = records[records["source"] == "S1"]
    s2 = records[records["source"] == "S2"]
    s3 = records[records["source"] == "S3"]

    if args.sample_n is not None:
        if args.split != "train":
            raise SystemExit("--sample-n is only supported for the train split")
        from src.folds import stratified_s1_sample

        folds = pd.read_parquet("cache/train/folds.parquet")
        sample_ids = set(stratified_s1_sample(folds, args.sample_n))
        s1 = s1[s1["entity_id"].isin(sample_ids)]
        print(f"stratified sample: {len(sample_ids)} S1 ids")

    # Checkpoints and outputs are tagged by scope (full vs. a specific sample
    # size): a sample run's per-country checkpoint only covers that sample's
    # S1 ids, so reusing it for the full run (or a different sample size)
    # would silently serve an incomplete result. Same reasoning for the
    # output/report file names.
    # Tag by the channels that ACTUALLY ran, not a fixed "c1c3": with C3
    # disabled in config/blocking.yaml a file named candidates_c1c3 would claim
    # a channel it does not contain, and every downstream --block-run would
    # inherit that lie.
    chan_tag = "".join(sorted(ENABLED_CHANNELS))
    run_tag = chan_tag if args.sample_n is None else f"{chan_tag}_sample{args.sample_n}"
    checkpoint_dir = f"cache/{args.split}/_c2c3_checkpoints_{run_tag}"
    t0 = time.time()
    candidates = generate_all_candidates(s1, s2, s3, checkpoint_dir=checkpoint_dir)
    runtime_s = time.time() - t0

    out_dir = f"cache/{args.split}"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/candidates_{run_tag}.parquet"
    candidates.to_parquet(out_path, compression="snappy", index=False)
    write_manifest(
        out_path, "blocking", len(candidates), runtime_s,
        {"split": args.split, "channels": sorted(ENABLED_CHANNELS), "top_k": TFIDF_TOP_K,
         "floor": TFIDF_FLOOR, "max_df": TFIDF_MAX_DF, "cap": MAX_CANDIDATES_PER_S1,
         "sample_n": args.sample_n},
    )
    print(f"{out_path}: {len(candidates)} pairs in {runtime_s:.1f}s")

    if args.split == "train":
        labels = pd.read_parquet("cache/train/labels.parquet")
        s1_ids = s1["entity_id"].tolist()
        t1 = time.time()
        report = build_blocking_report(candidates, records, labels, s1_ids)
        print(f"blocking_report built in {time.time()-t1:.1f}s")
        report_path = f"{out_dir}/blocking_report_{run_tag}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"{report_path}: {json.dumps(report, indent=2)}")


if __name__ == "__main__":
    main()
