"""Entity-level macro F_0.5 scoring and blocking diagnostics.

This is the official-metric implementation (GUIDELINES.md sec.2, STRATEGY.md sec.1):
every reported number in the experiment ledger must come from this module.
Verified by tests/test_scorer.py against every row of STRATEGY.md sec.1's
entity-score table before being trusted anywhere else.

`entity_scores` is the reference implementation (one Python loop per S1 id) --
correct and readable, but too slow to call at millions of entities/candidates
(GUIDELINES.md sec.8: no per-pair Python loops at this scale). `bulk_entity_metrics`
and `blocking_recall` are vectorized equivalents for that scale; their
equivalence with `entity_scores` is checked in tests/test_scorer.py.
"""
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


def entity_scores(true_map: dict, pred_map: dict, s1_ids) -> pd.DataFrame:
    """true_map / pred_map: {s1_id: set(true_id)}. Missing key == empty set.
    Returns a per-entity dataframe with precision, recall, f0_5, and singleton bookkeeping.
    """
    rows = []
    for s1_id in s1_ids:
        true_set = true_map.get(s1_id, set())
        pred_set = pred_map.get(s1_id, set())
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
                "s1_id": s1_id,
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


def macro_f0_5_report(true_map: dict, pred_map: dict, s1_ids) -> dict:
    """Convenience one-shot: entity_scores + macro_metrics in one call."""
    return macro_metrics(entity_scores(true_map, pred_map, s1_ids))


def blocking_recall(true_pairs: pd.DataFrame, candidate_pairs: pd.DataFrame, s1_ids) -> dict:
    """Fraction of true (non-singleton) matches that survive into the candidate set --
    the ceiling check (GUIDELINES.md sec.6 / STRATEGY.md sec.3): computed at the pair
    level, plus the share of entities where ALL true matches survived.

    true_pairs / candidate_pairs: flat frames with columns ['s1_id', 'id'] (e.g.
    labels.parquet / candidates_*.parquet with their second column renamed to
    'id'). Restricted to s1_ids internally. Fully vectorized via merge + groupby
    aggregation -- GUIDELINES.md sec.8 rules out looping over millions of per-entity
    Python set objects, which is what made this call the bottleneck before."""
    s1_id_set = set(s1_ids)
    true_pairs = true_pairs[true_pairs["s1_id"].isin(s1_id_set)]
    if len(true_pairs) == 0:
        return {"pair_level_blocking_recall": float("nan"), "entity_full_recall_rate": float("nan")}

    relevant_s1 = true_pairs["s1_id"].unique()
    candidate_pairs = candidate_pairs[candidate_pairs["s1_id"].isin(relevant_s1)]

    merged = true_pairs.merge(candidate_pairs.assign(_found=True), on=["s1_id", "id"], how="left")
    merged["_found"] = merged["_found"].fillna(False)

    total_true = len(merged)
    found_true = int(merged["_found"].sum())
    per_entity_all_found = merged.groupby("s1_id")["_found"].all()

    return {
        "pair_level_blocking_recall": found_true / total_true if total_true else float("nan"),
        "entity_full_recall_rate": float(per_entity_all_found.mean()) if len(per_entity_all_found) else float("nan"),
    }


def bulk_entity_metrics(true_pairs: pd.DataFrame, pred_pairs: pd.DataFrame, s1_ids) -> pd.DataFrame:
    """Vectorized equivalent of `entity_scores` for millions of S1 ids (GUIDELINES.md
    sec.8): merge + groupby-count instead of a Python loop building a dict of
    sets per entity. Returns the same per-entity schema as `entity_scores`;
    equivalence on random inputs is checked in tests/test_scorer.py -- treat
    that test, not eyeballing, as what makes this trustworthy at scale.

    true_pairs / pred_pairs: flat frames with columns ['s1_id', 'id'].
    """
    s1_index = pd.Index(pd.unique(pd.Series(list(s1_ids))), name="s1_id")

    true_counts = true_pairs.groupby("s1_id").size().reindex(s1_index, fill_value=0)
    pred_counts = pred_pairs.groupby("s1_id").size().reindex(s1_index, fill_value=0)
    tp_pairs = true_pairs.merge(pred_pairs, on=["s1_id", "id"], how="inner")
    tp_counts = tp_pairs.groupby("s1_id").size().reindex(s1_index, fill_value=0)

    n_true = true_counts.to_numpy()
    n_pred = pred_counts.to_numpy()
    tp = tp_counts.to_numpy()

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(n_pred > 0, tp / np.where(n_pred > 0, n_pred, 1), np.where(n_true == 0, 1.0, 0.0))
        recall = np.where(n_true > 0, tp / np.where(n_true > 0, n_true, 1), 1.0)
        denom = 0.25 * precision + recall
        f0_5 = np.where(denom > 0, 1.25 * precision * recall / np.where(denom > 0, denom, 1), 0.0)

    is_singleton_true = n_true == 0
    singleton_correct = is_singleton_true & (n_pred == 0)

    return pd.DataFrame(
        {
            "s1_id": s1_index,
            "precision": precision,
            "recall": recall,
            "f0_5": f0_5,
            "is_singleton_true": is_singleton_true,
            "singleton_correct": singleton_correct,
            "n_true": n_true,
            "n_pred": n_pred,
        }
    )
