"""Baseline candidate scorer: logistic regression over the minimal feature set,
plus entity-level aggregation under a tunable score threshold.

Deliberately simple (CLAUDE.md sec.13: measure the simple baseline before
adding complexity). Fit only on the 'fit' split; the threshold is tuned on a
separate 'thresh' split so the reported test-split F_0.5 is not chosen against
itself.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.features import FEATURE_COLUMNS


def fit_model(pairs_with_features: pd.DataFrame, label_col: str = "label") -> LogisticRegression:
    X = pairs_with_features[FEATURE_COLUMNS].values
    y = pairs_with_features[label_col].values
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X, y)
    return clf


def score_pairs(clf: LogisticRegression, pairs_with_features: pd.DataFrame) -> np.ndarray:
    X = pairs_with_features[FEATURE_COLUMNS].values
    return clf.predict_proba(X)[:, 1]


def predictions_at_threshold(pairs_scored: pd.DataFrame, threshold: float) -> dict:
    """Return {source1_entity_id: set(candidate_entity_id)} for candidates scoring >= threshold."""
    kept = pairs_scored[pairs_scored["score"] >= threshold]
    grouped = kept.groupby("source1_entity_id")["candidate_entity_id"].apply(set)
    return grouped.to_dict()
