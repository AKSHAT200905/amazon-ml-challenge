"""Fast, in-memory correctness tests for src/model.py and src/decide.py
(TASKS.md E3). Synthetic features/labels -- these check the mechanics (schema,
fold exclusion, threshold semantics), not real-data accuracy."""
import sys

sys.path.insert(0, ".")

import numpy as np
import pandas as pd
import pytest

from src.decide import predictions_at_threshold, sweep_t1
from src.features import FEATURE_COLUMNS
from src.model import fit_logreg, label_pairs, oof_scores, predict_proba


@pytest.fixture
def synthetic_features_and_labels():
    rng = np.random.RandomState(0)
    n = 400
    s1_ids = [f"S1-{i // 4}" for i in range(n)]  # 100 S1 entities, ~4 candidates each
    cand_ids = [f"S2-{i}" for i in range(n)]
    # label = 1 for the first candidate of each S1 (a clean separable signal so
    # the fitted model has something real to learn, not pure noise)
    is_true = np.array([i % 4 == 0 for i in range(n)])

    feat = pd.DataFrame({"s1_id": s1_ids, "cand_id": cand_ids})
    signal = is_true.astype(float) + rng.normal(0, 0.1, n)
    for col in FEATURE_COLUMNS:
        feat[col] = signal + rng.normal(0, 0.3, n)
    # leave some NaNs, like a channel that didn't fire
    feat.loc[feat.index % 17 == 0, "rank_c2"] = np.nan

    labels_map = {s1: {cid} for s1, cid, t in zip(s1_ids, cand_ids, is_true) if t}

    folds = pd.DataFrame({"s1_id": sorted(set(s1_ids))})
    folds["fold"] = [str(i % 5) for i in range(len(folds))]
    return feat, labels_map, folds


def test_fit_logreg_handles_nan_features(synthetic_features_and_labels):
    feat, labels_map, folds = synthetic_features_and_labels
    labeled = label_pairs(feat, labels_map)
    clf = fit_logreg(labeled, labeled["label"].values)
    p = predict_proba(clf, labeled)
    assert len(p) == len(labeled)
    assert ((p >= 0) & (p <= 1)).all()


def test_oof_scores_excludes_lockbox_and_covers_every_non_lockbox_pair(synthetic_features_and_labels):
    feat, labels_map, folds = synthetic_features_and_labels
    folds = folds.copy()
    folds.loc[folds.index[:5], "fold"] = "lockbox"
    labeled = label_pairs(feat, labels_map)
    oof = oof_scores(labeled, folds)

    assert set(oof.columns) == {"s1_id", "cand_id", "fold", "p_raw", "p_cal"}
    assert not oof["fold"].eq("lockbox").any()
    lockbox_s1 = set(folds.loc[folds["fold"] == "lockbox", "s1_id"])
    assert not (set(oof["s1_id"]) & lockbox_s1)
    # every non-lockbox pair got exactly one oof score
    non_lockbox_pairs = set(zip(feat["s1_id"], feat["cand_id"])) - {
        (s1, c) for s1, c in zip(feat["s1_id"], feat["cand_id"]) if s1 in lockbox_s1
    }
    assert set(zip(oof["s1_id"], oof["cand_id"])) == non_lockbox_pairs


def test_oof_model_learns_the_synthetic_signal(synthetic_features_and_labels):
    """Sanity check that the pipeline isn't silently broken: with a clearly
    separable synthetic signal, true pairs should score higher on average than
    false pairs out-of-fold."""
    feat, labels_map, folds = synthetic_features_and_labels
    labeled = label_pairs(feat, labels_map)
    oof = oof_scores(labeled, folds)
    oof = oof.merge(labeled[["s1_id", "cand_id", "label"]], on=["s1_id", "cand_id"])
    assert oof.loc[oof["label"] == 1, "p_cal"].mean() > oof.loc[oof["label"] == 0, "p_cal"].mean()


def test_predictions_at_threshold_first_vs_additional_match():
    oof = pd.DataFrame(
        {
            "s1_id": ["A", "A", "A", "B"],
            "cand_id": ["a1", "a2", "a3", "b1"],
            "p_cal": [0.9, 0.6, 0.3, 0.55],
        }
    )
    # t1=0.5 (first match), t2=0.8 (further matches): A keeps only a1 (a2 is a
    # 2nd match but 0.6 < t2=0.8); B's single candidate at 0.55 clears t1.
    pred = predictions_at_threshold(oof, t1=0.5, t2=0.8)
    pred_set = set(zip(pred["s1_id"], pred["id"]))
    assert pred_set == {("A", "a1"), ("B", "b1")}


def test_predictions_at_threshold_t2_defaults_to_t1():
    oof = pd.DataFrame({"s1_id": ["A", "A"], "cand_id": ["a1", "a2"], "p_cal": [0.6, 0.55]})
    pred = predictions_at_threshold(oof, t1=0.5)
    assert set(zip(pred["s1_id"], pred["id"])) == {("A", "a1"), ("A", "a2")}


def test_sweep_t1_returns_grid_and_best(synthetic_features_and_labels):
    feat, labels_map, folds = synthetic_features_and_labels
    labeled = label_pairs(feat, labels_map)
    oof = oof_scores(labeled, folds)
    true_pairs = pd.DataFrame(
        [(s1, t) for s1, ts in labels_map.items() for t in ts], columns=["s1_id", "id"]
    )
    s1_ids = folds["s1_id"].tolist()
    result = sweep_t1(oof, true_pairs, s1_ids, t1_grid=np.arange(0.1, 0.95, 0.1))
    assert 0.0 <= result["best_t1"] <= 1.0
    assert 0.0 <= result["best_macro_f0_5"] <= 1.0
    assert len(result["grid"]) == len(np.arange(0.1, 0.95, 0.1))
