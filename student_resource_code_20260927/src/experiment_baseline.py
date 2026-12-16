"""Baseline experiment driver: normalization -> blocking -> features -> logistic
scoring -> threshold tuning -> entity-level macro F_0.5 evaluation.

Uses a stratified (country x singleton) subsample of train_source1 as the
experimental population, split 70/15/15 into fit/thresh/test, per GUIDELINES.md
sec.13 default working order. Candidates are always generated against the
FULL source2/source3 corpora (true matches can be anywhere in them) --
only the source1 side is subsampled, purely to keep this iteration fast.

Normalized source frames are cached to disk (cache/) keyed by source file
mtime, since normalizing the full 12.5M-row corpus is the single most
expensive fixed step (~10+ min) and is identical across every experiment
run until the raw data or normalization code changes.

Run: python -m src.experiment_baseline [subsample_n]
"""
import hashlib
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import normalization, blocking, features as features_mod
from src.normalization import annotate
from src.blocking import add_block_keys, generate_candidates, prepare_other_source
from src.features import compute_features, build_shared_binary_matrices, build_source_bundle
from src.model import fit_model, score_pairs, predictions_at_threshold
from src.validate_local import entity_level_scores, macro_metrics, blocking_recall

DATA_DIR = "dataset/train"
CACHE_DIR = "cache"
SUBSAMPLE_N = int(sys.argv[1]) if len(sys.argv) > 1 else 300_000
RANDOM_STATE = 42


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _cache_path(name: str) -> str:
    return os.path.join(CACHE_DIR, f"{name}.pkl")


def _code_version(mods) -> str:
    """Hash of exactly the modules that shape a given cached artifact, so editing
    one module only invalidates the caches that actually depend on it (e.g.
    changing features.py must not invalidate the normalization cache)."""
    h = hashlib.sha256()
    for mod in mods:
        with open(mod.__file__, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _load_or_compute(name: str, source_paths, compute_fn, code_mods):
    """Cache keyed on the source file(s) mtime AND a hash of `code_mods` (only the
    modules this specific artifact actually depends on), so either a refreshed
    dataset or a relevant logic change auto-invalidates the cache rather than
    silently serving stale data -- and an irrelevant change (e.g. to a module
    this artifact doesn't use) does NOT force an unnecessary recompute.
    source_paths may be a single path or a list (for artifacts that depend on
    more than one source file, e.g. a shared-vocabulary sparse matrix built
    across s1+s2+s3 jointly).

    Pickle is safe here: cache/ is a local, git-ignored scratch directory this
    process both writes and reads on the same machine -- never data from an
    external/untrusted source, so no arbitrary-deserialization risk applies.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_path = _cache_path(name)
    paths = [source_paths] if isinstance(source_paths, str) else list(source_paths)
    source_mtime = tuple(os.path.getmtime(p) for p in paths)
    code_version = _code_version(code_mods)
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        cached_mtime = cached.get("source_mtime")
        if not isinstance(cached_mtime, tuple):  # older cache entries stored a bare float
            cached_mtime = (cached_mtime,)
        if cached_mtime == source_mtime and cached.get("code_version") == code_version:
            log(f"  cache hit: {name}")
            return cached["df"]
        log(f"  cache stale (source or normalization code changed): {name}")
    log(f"  cache miss, computing: {name}")
    df = compute_fn()
    with open(cache_path, "wb") as f:
        pickle.dump(
            {"source_mtime": source_mtime, "code_version": code_version, "df": df},
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return df


def load_and_annotate():
    log("Loading + normalizing s1/s2/s3 (cached per source file mtime)...")

    def _load_raw(path):
        return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)

    s1_path = f"{DATA_DIR}/train_source1.tsv"
    s2_path = f"{DATA_DIR}/train_source2.tsv"
    s3_path = f"{DATA_DIR}/train_source3.tsv"

    norm_mods = (normalization, blocking)  # add_block_keys lives in blocking.py
    s1 = _load_or_compute("train_s1_norm", s1_path, lambda: add_block_keys(annotate(_load_raw(s1_path))), norm_mods)
    s2 = _load_or_compute("train_s2_norm", s2_path, lambda: add_block_keys(annotate(_load_raw(s2_path))), norm_mods)
    s3 = _load_or_compute("train_s3_norm", s3_path, lambda: add_block_keys(annotate(_load_raw(s3_path))), norm_mods)
    gt = _load_raw(f"{DATA_DIR}/train_ground_truth.tsv")

    return s1, s2, s3, gt


def build_gt_map(gt: pd.DataFrame) -> dict:
    gt_map = {}
    for row in gt.itertuples(index=False):
        ids = row.matched_entity_ids.strip()
        gt_map[row.source1_entity_id] = set(ids.split(",")) if ids else set()
    return gt_map


def stratified_subsample(s1: pd.DataFrame, gt_map: dict, n: int, random_state: int) -> pd.DataFrame:
    s1 = s1.copy()
    s1["is_singleton"] = s1["entity_id"].map(lambda e: len(gt_map.get(e, set())) == 0)
    s1["strata"] = s1["country"] + "_" + s1["is_singleton"].astype(str)
    frac = n / len(s1)
    sampled, _ = train_test_split(
        s1, train_size=frac, stratify=s1["strata"], random_state=random_state
    )
    return sampled.reset_index(drop=True)


def split_fit_thresh_test(sample: pd.DataFrame, random_state: int):
    fit, rest = train_test_split(
        sample, train_size=0.70, stratify=sample["strata"], random_state=random_state
    )
    thresh, test = train_test_split(
        rest, train_size=0.5, stratify=rest["strata"], random_state=random_state
    )
    return fit.reset_index(drop=True), thresh.reset_index(drop=True), test.reset_index(drop=True)


def generate_all_candidates(s1_subset: pd.DataFrame, s2_prepped: dict, s3_prepped: dict) -> pd.DataFrame:
    cand_s2 = generate_candidates(s1_subset, s2_prepped)
    cand_s3 = generate_candidates(s1_subset, s3_prepped)
    return pd.concat([cand_s2, cand_s3], ignore_index=True)


def build_bundles(s1: pd.DataFrame, s2: pd.DataFrame, s3: pd.DataFrame) -> tuple:
    """Build the sparse binary token matrices (shared vocab across s1/s2/s3, one
    per token column) ONCE, then wrap each source's matrices + attrs into a bundle
    for compute_features. This replaces a per-pair Python Jaccard loop
    (~1.3ms/pair) with batched sparse matrix ops."""
    dfs = {"s1": s1, "s2": s2, "s3": s3}
    name_mats, name_sums = build_shared_binary_matrices(dfs, "name_tokens")
    addr_mats, addr_sums = build_shared_binary_matrices(dfs, "address_tokens")
    num_mats, num_sums = build_shared_binary_matrices(dfs, "numeric_tokens")

    bundles = {}
    for key, df in dfs.items():
        bundles[key] = build_source_bundle(
            df,
            name_mats[key], name_sums[key],
            addr_mats[key], addr_sums[key],
            num_mats[key], num_sums[key],
        )
    return bundles["s1"], bundles["s2"], bundles["s3"]


def features_for_candidates(cands: pd.DataFrame, s1_bundle: dict, s2_bundle: dict, s3_bundle: dict) -> pd.DataFrame:
    is_s2 = cands["candidate_entity_id"].str.startswith("S2-")
    feat_s2 = compute_features(cands[is_s2], s1_bundle, s2_bundle)
    feat_s3 = compute_features(cands[~is_s2], s1_bundle, s3_bundle)
    return pd.concat([feat_s2, feat_s3], ignore_index=True)


def label_pairs(feat_df: pd.DataFrame, gt_map: dict) -> pd.DataFrame:
    out = feat_df.copy()
    true_sets = out["source1_entity_id"].map(lambda e: gt_map.get(e, set()))
    out["label"] = [
        1 if cid in ts else 0 for cid, ts in zip(out["candidate_entity_id"], true_sets)
    ]
    return out


def main():
    t0 = time.time()
    s1, s2, s3, gt = load_and_annotate()
    gt_map = build_gt_map(gt)
    log(f"Loaded+normalized in {time.time()-t0:.1f}s. s1={len(s1)} s2={len(s2)} s3={len(s3)}")

    sample = stratified_subsample(s1, gt_map, SUBSAMPLE_N, RANDOM_STATE)
    fit_df, thresh_df, test_df = split_fit_thresh_test(sample, RANDOM_STATE)
    log(f"Sample={len(sample)} -> fit={len(fit_df)} thresh={len(thresh_df)} test={len(test_df)}")

    s1_idx = s1.set_index("entity_id", drop=False)
    s2_idx = s2.set_index("entity_id", drop=False)
    s3_idx = s3.set_index("entity_id", drop=False)

    t1 = time.time()
    # Depends only on s2/s3 + blocking.py logic (covered by code_version), never on
    # the s1 subsample -- cached so re-running with a different sample/model/threshold
    # doesn't redo this every time.
    s2_prepped = _load_or_compute(
        "train_s2_prepped", f"{DATA_DIR}/train_source2.tsv", lambda: prepare_other_source(s2), (blocking,)
    )
    s3_prepped = _load_or_compute(
        "train_s3_prepped", f"{DATA_DIR}/train_source3.tsv", lambda: prepare_other_source(s3), (blocking,)
    )
    log(f"Prepped s2/s3 blocking tables (oversized-key drop + numeric explode, done once) in {time.time()-t1:.1f}s")

    t1 = time.time()
    # Sparse binary token matrices (shared vocab across s1/s2/s3) for vectorized
    # Jaccard features -- depends on all three sources jointly, cached on all three
    # source paths together, never on the s1 subsample.
    s1_bundle, s2_bundle, s3_bundle = _load_or_compute(
        "train_feature_bundles",
        [f"{DATA_DIR}/train_source1.tsv", f"{DATA_DIR}/train_source2.tsv", f"{DATA_DIR}/train_source3.tsv"],
        lambda: build_bundles(s1, s2, s3),
        (features_mod,),
    )
    log(f"Built sparse feature bundles (shared-vocab Jaccard matrices) in {time.time()-t1:.1f}s")

    results = {}
    cand_maps = {}
    for split_name, split_df in [("fit", fit_df), ("thresh", thresh_df), ("test", test_df)]:
        t1 = time.time()
        cands = generate_all_candidates(split_df, s2_prepped, s3_prepped)
        log(f"[{split_name}] candidates generated: {len(cands)} pairs in {time.time()-t1:.1f}s")
        feat = features_for_candidates(cands, s1_bundle, s2_bundle, s3_bundle)
        feat = label_pairs(feat, gt_map)
        results[split_name] = feat
        cand_maps[split_name] = feat.groupby("source1_entity_id")["candidate_entity_id"].apply(set).to_dict()
        log(f"[{split_name}] features+labels done in {time.time()-t1:.1f}s, positives={feat['label'].sum()}")

    # blocking recall check (ceiling), on test split
    br = blocking_recall(gt_map, cand_maps["test"], test_df["entity_id"])
    log(f"Blocking recall (test split): {br}")

    # fit model
    t1 = time.time()
    clf = fit_model(results["fit"])
    log(f"Model fit in {time.time()-t1:.1f}s. Coeffs: {dict(zip(['country_match','name_exact','name_jaccard','addr_exact','addr_jaccard','numeric_jaccard'], clf.coef_[0]))}")

    # score thresh split, sweep threshold for best macro F0.5
    results["thresh"]["score"] = score_pairs(clf, results["thresh"])
    thresh_entity_ids = thresh_df["entity_id"].tolist()
    best_t, best_f = None, -1
    for t in np.arange(0.05, 0.96, 0.05):
        pred_map = predictions_at_threshold(results["thresh"], t)
        scores_df = entity_level_scores(gt_map, pred_map, thresh_entity_ids)
        m = macro_metrics(scores_df)
        if m["macro_f0_5"] > best_f:
            best_f = m["macro_f0_5"]
            best_t = t
    log(f"Best threshold on thresh split: {best_t:.2f} (macro F0.5={best_f:.4f})")

    # evaluate on test split at chosen threshold
    results["test"]["score"] = score_pairs(clf, results["test"])
    test_entity_ids = test_df["entity_id"].tolist()
    pred_map_test = predictions_at_threshold(results["test"], best_t)
    scores_df_test = entity_level_scores(gt_map, pred_map_test, test_entity_ids)
    m_test = macro_metrics(scores_df_test)
    log(f"TEST SPLIT METRICS: {m_test}")

    candidate_volume = results["test"].groupby("source1_entity_id").size()
    log(f"Candidate volume (test split): mean={candidate_volume.mean():.2f} median={candidate_volume.median()} max={candidate_volume.max()} total_pairs={len(results['test'])}")

    # error analysis: false negatives from blocking (true matches never in candidate set)
    fn_transliteration_flags = 0
    fn_total = 0
    devanagari_lo, devanagari_hi = 0x0900, 0x097F

    def has_devanagari(text):
        return any(devanagari_lo <= ord(c) <= devanagari_hi for c in str(text))

    for eid in test_entity_ids:
        true_set = gt_map.get(eid, set())
        if not true_set:
            continue
        cand_set = cand_maps["test"].get(eid, set())
        missed = true_set - cand_set
        for mid in missed:
            fn_total += 1
            s1_name = s1_idx.loc[eid, "business_name"]
            other_idx = s2_idx if mid.startswith("S2-") else s3_idx
            other_name = other_idx.loc[mid, "business_name"]
            if has_devanagari(s1_name) != has_devanagari(other_name):
                fn_transliteration_flags += 1

    log(f"Blocking false negatives (test split, pair-level): {fn_total}, of which script-mismatch(likely transliteration): {fn_transliteration_flags}")

    log(f"TOTAL RUNTIME: {time.time()-t0:.1f}s")

    return {
        "best_threshold": best_t,
        "test_metrics": m_test,
        "blocking_recall": br,
        "candidate_volume_mean": candidate_volume.mean(),
        "candidate_volume_total": len(results["test"]),
        "fn_total": fn_total,
        "fn_transliteration_flags": fn_transliteration_flags,
        "coef": dict(zip(["country_match", "name_exact", "name_jaccard", "addr_exact", "addr_jaccard", "numeric_jaccard"], clf.coef_[0].tolist())),
    }


if __name__ == "__main__":
    main()
