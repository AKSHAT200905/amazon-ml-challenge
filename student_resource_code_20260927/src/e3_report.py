"""Full GUIDELINES.md sec.7 report for E3's best config (C=1, from src/run_e3.py's
sweep), including per-fold breakdown -- reuses the already-cached
features_e3_c1.parquet (the expensive step) and only refits the cheap part
(logistic regression + threshold sweep) to get the metrics run_e3.py's summary
line didn't keep (precision, recall, singleton accuracy, per-fold detail).

Run: python -u -m src.e3_report
"""
import time

import pandas as pd

from src.decide import predictions_at_threshold
from src.folds import stratified_s1_sample
from src.model import label_pairs, oof_scores
from src.validate_local import bulk_entity_metrics, macro_metrics


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    t0 = time.time()
    features = pd.read_parquet("cache/train/features_e3_c1.parquet")
    labels = pd.read_parquet("cache/train/labels.parquet")
    folds = pd.read_parquet("cache/train/folds.parquet")
    log(f"loaded cached features={len(features)}")

    sample_ids = set(stratified_s1_sample(folds, 300_000))
    labels = labels[labels["s1_id"].isin(sample_ids)]
    folds = folds[folds["s1_id"].isin(sample_ids) | (folds["fold"] == "lockbox")]
    log(f"reproduced sample: {len(sample_ids)} S1 ids (deterministic, same seed as run_e3.py)")

    true_map = labels.groupby("s1_id")["true_id"].apply(set).to_dict()
    labeled = label_pairs(features, true_map)

    t1 = time.time()
    oof = oof_scores(labeled, folds, C=1.0)
    log(f"oof_scores (C=1) done in {time.time()-t1:.1f}s")

    true_pairs = labels.rename(columns={"true_id": "id"})
    non_lockbox_ids = folds.loc[folds["fold"] != "lockbox", "s1_id"].tolist()

    BEST_T1 = 0.95  # from run_e3.py's sweep
    pred_pairs = predictions_at_threshold(oof, BEST_T1)
    scores = bulk_entity_metrics(true_pairs, pred_pairs, non_lockbox_ids)
    overall = macro_metrics(scores)
    log(f"OVERALL @ t1={BEST_T1}: {overall}")

    scores_with_fold = scores.merge(folds[["s1_id", "fold"]], on="s1_id")
    fold_f0_5 = {}
    for fold_id, group in scores_with_fold.groupby("fold"):
        m = macro_metrics(group)
        fold_f0_5[fold_id] = m["macro_f0_5"]
        log(f"  fold {fold_id}: n={m['n_entities']} macro_f0_5={m['macro_f0_5']:.4f}")

    vals = list(fold_f0_5.values())
    mean_f0_5 = sum(vals) / len(vals)
    std_f0_5 = (sum((x - mean_f0_5) ** 2 for x in vals) / len(vals)) ** 0.5
    log(f"5-fold: mean={mean_f0_5:.4f} std={std_f0_5:.4f}")
    log(f"E1 baseline macro_f0_5 was 0.4311 (predict-all-C1-candidates on FULL train). "
        f"Gain vs baseline: {overall['macro_f0_5'] - 0.4311:.4f} "
        f"({(overall['macro_f0_5'] - 0.4311) / (2 * std_f0_5) if std_f0_5 > 0 else float('inf'):.1f}x the fold std)")

    log(f"TOTAL RUNTIME: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
