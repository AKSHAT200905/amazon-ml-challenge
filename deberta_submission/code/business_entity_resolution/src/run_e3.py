"""E3 (TASKS.md): features -> standardized logistic regression -> t1 threshold
sweep, on the current best candidate set (cache/train/candidates_{block_run}.parquet).

Run against E1's C1-only candidates first (already validated at full scale) so
E3 does not block on E2's richer C1+C2+C3 candidates finishing -- rerun with
--block-run c1c3 once those are ready for a stronger number.

Run: python -u -m src.run_e3 [--block-run c1]
"""
import argparse
import os
import time
from multiprocessing import Pool

import pandas as pd

from src.decide import sweep_t1
from src.features import build_chain_density, build_word_idf, compute_features
from src.folds import stratified_s1_sample
from src.model import label_pairs, oof_scores
from src.validate_local import macro_metrics

# 8,307 pairs/sec single-threaded (measured) x 60.9M pairs = ~2h -- GUIDELINES.md
# sec.8 calls for multiprocessing on feature chunks at this scale. Columns are
# trimmed to only what compute_features touches before slicing into chunks.
# N_JOBS=4 hit MemoryError spawning the 3rd/4th worker on this machine (16GB
# RAM, observed as low as ~2.4GB free system-wide during E2's runs) -- each
# worker holds its own full in-memory copy of s1/other regardless of transfer
# mechanism, so worker count directly sets peak memory. 2 is a safer trade of
# ~2x speedup (not 4x) for not crashing.
N_JOBS = 2
CHUNK_SIZE = 500_000
_FEATURE_COLS = [
    "entity_id", "country", "name_norm", "addr_norm", "name_ascii", "name_core",
    "housenum_like", "postcode_like", "name_missing", "addr_missing",
]
_TMP_DIR = "cache/_tmp_features_mp"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# Populated once per worker process by _init_worker (runs once when the
# worker starts, not once per task). Two attempts at this failed on this
# machine's limited RAM before landing here:
#  1. Passing s1/other/chain_density inside each task's argument tuple made
#     Pool.imap re-pickle and re-send them from the main process for every
#     chunk -- workers sat at ~0% CPU while the main process's memory
#     ballooned past 9GB doing nothing but repeated serialization.
#  2. Moving them to a Pool initializer (once per worker, not per task) fixed
#     that, but still failed with MemoryError while spawning the 3rd/4th
#     worker: each worker gets its OWN pickled, deserialized copy of s1/other
#     in its private heap, so N_JOBS copies of multi-million-row DataFrames
#     were being held in memory simultaneously.
# The fix: write s1_slim/other_slim to disk ONCE and have each worker read
# them from the OS file cache in its initializer -- pandas read_parquet from
# a file the OS already has cached is fast and, critically, the page cache is
# shared across processes rather than duplicated N_JOBS times.
_worker_state = {}


def _init_worker(s1_path, other_path, word_idf, chain_density):
    _worker_state["s1"] = pd.read_parquet(s1_path).set_index("entity_id", drop=False)
    _worker_state["other"] = pd.read_parquet(other_path).set_index("entity_id", drop=False)
    _worker_state["word_idf"] = word_idf
    _worker_state["chain_density"] = chain_density


def _compute_chunk_to_disk(args):
    idx, chunk, out_dir, tag = args
    result = compute_features(
        chunk, _worker_state["s1"], _worker_state["other"], _worker_state["word_idf"], _worker_state["chain_density"]
    )
    out_path = f"{out_dir}/{tag}_chunk_{idx:04d}.parquet"
    result.to_parquet(out_path, compression="snappy", index=False)
    return out_path, len(result)


def compute_features_parallel(candidates: pd.DataFrame, s1: pd.DataFrame, other: pd.DataFrame, word_idf: dict, chain_density, tag: str = "x") -> pd.DataFrame:
    """Each worker writes its own chunk's result straight to its own parquet
    file and returns only a (path, row_count) tuple -- NOT the DataFrame
    itself. The first version of this function had every worker return its
    full chunk result through the pool back to the main process, which
    accumulated them in a plain Python list until all chunks were done, then
    concatenated: memory grew without bound across all 60+ chunks before ever
    releasing anything, and crashed with MemoryError on a run with nothing
    else competing for RAM. Writing straight to disk keeps the main process's
    memory flat regardless of how many chunks have completed."""
    if len(candidates) == 0:
        return compute_features(candidates, s1, other, word_idf, chain_density)
    os.makedirs(_TMP_DIR, exist_ok=True)
    s1_path = f"{_TMP_DIR}/s1_slim_{tag}.parquet"
    other_path = f"{_TMP_DIR}/other_slim_{tag}.parquet"
    s1[_FEATURE_COLS].reset_index(drop=True).to_parquet(s1_path, compression="snappy", index=False)
    other[_FEATURE_COLS].reset_index(drop=True).to_parquet(other_path, compression="snappy", index=False)

    chunk_dir = f"{_TMP_DIR}/{tag}_chunks"
    os.makedirs(chunk_dir, exist_ok=True)
    chunks = [candidates.iloc[i : i + CHUNK_SIZE] for i in range(0, len(candidates), CHUNK_SIZE)]
    tasks = [(i, c, chunk_dir, tag) for i, c in enumerate(chunks)]
    log(f"  {len(chunks)} chunks of <= {CHUNK_SIZE} across {N_JOBS} workers")
    with Pool(N_JOBS, initializer=_init_worker, initargs=(s1_path, other_path, word_idf, chain_density)) as pool:
        for i, (path, n) in enumerate(pool.imap(_compute_chunk_to_disk, tasks)):
            log(f"  chunk {i+1}/{len(chunks)} done ({n} rows) -> {path}")
    os.remove(s1_path)
    os.remove(other_path)

    result = pd.read_parquet(chunk_dir)
    for f in os.listdir(chunk_dir):
        os.remove(os.path.join(chunk_dir, f))
    os.rmdir(chunk_dir)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block-run", default="c1")
    parser.add_argument(
        "--sample-n", type=int, default=None,
        help="Stratified S1 sample size (country x singleton), excluding lockbox. "
        "Default: full non-lockbox set. GUIDELINES.md sec.8: sample first, full data "
        "once believed correct -- three MemoryError crashes on this machine's 16GB "
        "RAM at full (60.9M-row) scale is the evidence for using this by default "
        "right now (see experiments/experiment_log.md E3 runtime note).",
    )
    args = parser.parse_args()

    t_start = time.time()
    records = pd.read_parquet("cache/train/records.parquet")
    candidates = pd.read_parquet(f"cache/train/candidates_{args.block_run}.parquet")
    labels = pd.read_parquet("cache/train/labels.parquet")
    folds = pd.read_parquet("cache/train/folds.parquet")
    log(f"loaded records={len(records)} candidates={len(candidates)} labels={len(labels)} folds={len(folds)}")

    if args.sample_n is not None:
        sample_ids = set(stratified_s1_sample(folds, args.sample_n))
        candidates = candidates[candidates["s1_id"].isin(sample_ids)]
        labels = labels[labels["s1_id"].isin(sample_ids)]
        folds = folds[folds["s1_id"].isin(sample_ids) | (folds["fold"] == "lockbox")]
        log(f"stratified sample: {len(sample_ids)} S1 ids -> {len(candidates)} candidates")

    s1 = records[records["source"] == "S1"].set_index("entity_id", drop=False)
    s2 = records[records["source"] == "S2"].set_index("entity_id", drop=False)
    s3 = records[records["source"] == "S3"].set_index("entity_id", drop=False)

    t0 = time.time()
    word_idf = build_word_idf(records)
    chain_density = build_chain_density(records)
    log(f"word_idf ({len(word_idf)} tokens) + chain_density built in {time.time()-t0:.1f}s")

    t0 = time.time()
    cand_s2 = candidates[candidates["target_source"] == "S2"]
    cand_s3 = candidates[candidates["target_source"] == "S3"]
    feat_s2 = compute_features_parallel(cand_s2, s1, s2, word_idf, chain_density, tag="s2")
    log(f"features vs S2 done in {time.time()-t0:.1f}s ({len(feat_s2)} pairs)")
    t0 = time.time()
    feat_s3 = compute_features_parallel(cand_s3, s1, s3, word_idf, chain_density, tag="s3")
    log(f"features vs S3 done in {time.time()-t0:.1f}s ({len(feat_s3)} pairs)")
    features = pd.concat([feat_s2, feat_s3], ignore_index=True)

    out_path = f"cache/train/features_e3_{args.block_run}.parquet"
    features.to_parquet(out_path, compression="snappy", index=False)
    log(f"wrote {out_path}")

    true_map = labels.groupby("s1_id")["true_id"].apply(set).to_dict()
    labeled = label_pairs(features, true_map)
    log(f"labeled: positives={labeled['label'].sum()} of {len(labeled)}")

    results_by_C = {}
    true_pairs = labels.rename(columns={"true_id": "id"})
    non_lockbox_ids = folds.loc[folds["fold"] != "lockbox", "s1_id"].tolist()
    for C in (0.1, 1, 10):
        t0 = time.time()
        oof = oof_scores(labeled, folds, C=C)
        sweep = sweep_t1(oof, true_pairs, non_lockbox_ids)
        results_by_C[C] = {"best_t1": sweep["best_t1"], "best_macro_f0_5": sweep["best_macro_f0_5"]}
        log(f"C={C}: best_t1={sweep['best_t1']:.3f} best_macro_f0_5={sweep['best_macro_f0_5']:.4f} ({time.time()-t0:.1f}s)")

    best_C = max(results_by_C, key=lambda c: results_by_C[c]["best_macro_f0_5"])
    log(f"BEST: C={best_C} {results_by_C[best_C]}")
    log(f"TOTAL RUNTIME: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
