"""Entity-level macro F_0.5 scoring and diagnostics (CLAUDE.md sec.2, sec.9)."""
import numpy as np
import pandas as pd


def f_beta(precision: float, recall: float, beta: float = 0.5) -> float:
    if precision == 0 and recall == 0:
        return 0.0
    b2 = beta ** 2
    denom = b2 * precision + recall
    if denom == 0:
        return 0.0
    return (1 + b2) * precision * recall / denom


def entity_level_scores(gt_map: dict, pred_map: dict, entity_ids) -> pd.DataFrame:
    """gt_map / pred_map: {source1_entity_id: set(matched_ids)}. Missing key == empty set.
    Returns a per-entity dataframe with precision, recall, f0.5, is_singleton_true, singleton_correct.
    """
    rows = []
    for eid in entity_ids:
        true_set = gt_map.get(eid, set())
        pred_set = pred_map.get(eid, set())
        tp = len(true_set & pred_set)
        fp = len(pred_set - true_set)
        fn = len(true_set - pred_set)
        precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(true_set) == 0 else 0.0)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0  # true singleton: recall trivially 1
        f0_5 = f_beta(precision, recall, beta=0.5)
        is_singleton_true = len(true_set) == 0
        singleton_correct = is_singleton_true and len(pred_set) == 0
        rows.append(
            {
                "source1_entity_id": eid,
                "precision": precision,
                "recall": recall,
                "f0_5": f0_5,
                "is_singleton_true": is_singleton_true,
                "singleton_correct": singleton_correct,
                "n_true": len(true_set),
                "n_pred": len(pred_set),
            }
        )
    return pd.DataFrame(rows)


def macro_metrics(scores_df: pd.DataFrame) -> dict:
    singleton_mask = scores_df["is_singleton_true"]
    non_singleton = scores_df[~singleton_mask]
    return {
        "macro_f0_5": scores_df["f0_5"].mean(),
        "macro_precision": scores_df["precision"].mean(),
        "macro_recall": scores_df["recall"].mean(),
        "singleton_accuracy": scores_df.loc[singleton_mask, "singleton_correct"].mean()
        if singleton_mask.any()
        else float("nan"),
        "n_entities": len(scores_df),
        "n_singleton_true": int(singleton_mask.sum()),
    }


def blocking_recall(gt_map: dict, candidate_map: dict, entity_ids) -> dict:
    """Fraction of true (non-singleton) matches that survive into the candidate set,
    computed at the pair level (not entity level) -- this is the ceiling check."""
    total_true = 0
    found_true = 0
    entities_with_full_recall = 0
    entities_with_any_true = 0
    for eid in entity_ids:
        true_set = gt_map.get(eid, set())
        if not true_set:
            continue
        entities_with_any_true += 1
        cand_set = candidate_map.get(eid, set())
        found = true_set & cand_set
        total_true += len(true_set)
        found_true += len(found)
        if len(found) == len(true_set):
            entities_with_full_recall += 1
    return {
        "pair_level_blocking_recall": found_true / total_true if total_true else float("nan"),
        "entity_full_recall_rate": entities_with_full_recall / entities_with_any_true
        if entities_with_any_true
        else float("nan"),
    }
