"""E1 measure (TASKS.md): macro F_0.5 / precision / recall / singleton accuracy
of the "predict every C1 candidate as a match" rule, on train, broken out per
fold and per country. No model is fit for this rule, so there is nothing to
overfit across folds; the per-fold breakdown here is a sanity check that no
single fold's entity composition skews the rule's score, not a generalization
test in the usual sense.

Fully vectorized (GUIDELINES.md sec.8): uses bulk_entity_metrics, never a
per-entity Python loop over the full 2.2M-row train S1 set.

Run: python -m src.evaluate_e1
"""
import json
import time

import pandas as pd

from src.validate_local import blocking_recall, bulk_entity_metrics, macro_metrics


def main():
    t0 = time.time()
    folds = pd.read_parquet("cache/train/folds.parquet")
    labels = pd.read_parquet("cache/train/labels.parquet")
    candidates = pd.read_parquet("cache/train/candidates_c1.parquet")

    true_pairs = labels.rename(columns={"true_id": "id"})
    pred_pairs = candidates[["s1_id", "cand_id"]].rename(columns={"cand_id": "id"})

    all_ids = folds["s1_id"].tolist()
    scores = bulk_entity_metrics(true_pairs, pred_pairs, all_ids)
    scores = scores.merge(folds[["s1_id", "fold", "country"]], on="s1_id")

    overall = macro_metrics(scores)
    br = blocking_recall(true_pairs, pred_pairs, all_ids)
    print(f"OVERALL (all train S1, folds 0-4 + lockbox): {json.dumps(overall, indent=2)}")
    print(f"Blocking recall (== achieved recall here, since we predict every candidate): {br}")

    fold_metrics = {}
    for fold_id, group in scores.groupby("fold"):
        fold_metrics[fold_id] = macro_metrics(group)
    print(f"PER-FOLD: {json.dumps(fold_metrics, indent=2)}")

    cv_f0_5 = [fold_metrics[f]["macro_f0_5"] for f in "01234"]
    mean_f0_5 = sum(cv_f0_5) / len(cv_f0_5)
    std_f0_5 = (sum((x - mean_f0_5) ** 2 for x in cv_f0_5) / len(cv_f0_5)) ** 0.5
    print(f"5-fold macro F0.5: mean={mean_f0_5:.4f} std={std_f0_5:.4f} per-fold={[round(x,4) for x in cv_f0_5]}")

    country_metrics = {}
    for country, group in scores.groupby("country"):
        country_metrics[country] = macro_metrics(group)
    print(f"PER-COUNTRY: {json.dumps(country_metrics, indent=2)}")

    print(f"TOTAL RUNTIME: {time.time()-t0:.1f}s")

    return {"overall": overall, "blocking_recall": br, "fold_metrics": fold_metrics, "country_metrics": country_metrics}


if __name__ == "__main__":
    main()
