"""DecisionSweeper (E4 joint t1/t2 sweep) must agree exactly with the official
scorer in src/validate_local.py.

GUIDELINES.md sec.3 rule 9: every reported number comes from validate_local. The
sweeper exists only because calling validate_local once per grid point is too
slow for a 500-point joint sweep -- so its right to be trusted rests entirely
on this equivalence test, not on reading the decomposition and believing it.

The synthetic fixture deliberately includes the three cases the fast
decomposition could get wrong:
  - S1 entities with NO candidates at all (must score as predicted-empty),
  - true pairs that blocking never retrieved (must still count against recall),
  - true singletons (empty prediction scores 1.0, any prediction scores 0.0).
"""
import numpy as np
import pandas as pd
import pytest

from src.decide import DecisionSweeper, predictions_at_threshold
from src.validate_local import bulk_entity_metrics, macro_metrics


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    n_s1 = 400
    s1_ids = [f"S1-{i}" for i in range(n_s1)]
    rows, truth_rows = [], []
    for i, s in enumerate(s1_ids):
        n_cand = int(rng.integers(0, 8))  # 0 is intentional: S1 with no candidates
        cands = [f"S2-{i}-{j}" for j in range(n_cand)]
        for c in cands:
            rows.append((s, c, float(rng.random())))
        n_true = int(rng.integers(0, 5))  # 0 is intentional: true singleton
        if cands and n_true:
            for t in rng.choice(cands, size=min(n_true, len(cands)), replace=False):
                truth_rows.append((s, str(t)))
        if rng.random() < 0.3:
            truth_rows.append((s, f"S2-{i}-ghost"))  # true pair blocking never found

    oof = pd.DataFrame(rows, columns=["s1_id", "cand_id", "p_cal"])
    true_pairs = pd.DataFrame(truth_rows, columns=["s1_id", "id"]).drop_duplicates()
    truth_set = set(map(tuple, true_pairs.to_numpy()))
    oof["label"] = [1 if (s, c) in truth_set else 0 for s, c in zip(oof["s1_id"], oof["cand_id"])]
    folds = pd.DataFrame({"s1_id": s1_ids, "fold": [str(i % 5) for i in range(n_s1)]})
    return oof, true_pairs, s1_ids, folds


@pytest.mark.parametrize("t1", [0.2, 0.35, 0.5, 0.65, 0.8, 0.95])
@pytest.mark.parametrize("t2", [0.5, 0.75, 0.9, 0.975])
def test_sweeper_matches_official_scorer(synthetic, t1, t2):
    if t2 < t1:
        pytest.skip("policy requires t2 >= t1")
    oof, true_pairs, s1_ids, folds = synthetic
    sweeper = DecisionSweeper(oof, true_pairs, s1_ids, folds=folds)
    ref = macro_metrics(bulk_entity_metrics(true_pairs, predictions_at_threshold(oof, t1, t2), s1_ids))
    fast = sweeper.metrics(t1, t2)
    for key in ["macro_f0_5", "macro_precision", "macro_recall", "singleton_accuracy"]:
        assert fast[key] == pytest.approx(ref[key], abs=1e-12, nan_ok=True), key


def test_sweeper_t2_equals_t1_matches_single_threshold(synthetic):
    """With t2 = t1 the policy degenerates to a plain threshold, which is what
    E3 swept -- so E4 vs E3 stays a like-for-like comparison."""
    oof, true_pairs, s1_ids, folds = synthetic
    sweeper = DecisionSweeper(oof, true_pairs, s1_ids, folds=folds)
    plain = oof[oof["p_cal"] >= 0.6][["s1_id", "cand_id"]].rename(columns={"cand_id": "id"})
    ref = macro_metrics(bulk_entity_metrics(true_pairs, plain, s1_ids))
    assert sweeper.metrics(0.6, 0.6)["macro_f0_5"] == pytest.approx(ref["macro_f0_5"], abs=1e-12)


def test_sweep_grid_respects_t2_ge_t1(synthetic):
    oof, true_pairs, s1_ids, folds = synthetic
    grid = DecisionSweeper(oof, true_pairs, s1_ids, folds=folds).sweep()
    assert len(grid) > 0
    assert (grid["t2"] >= grid["t1"] - 1e-12).all()


def test_per_fold_mean_equals_overall(synthetic):
    """Folds partition the evaluation set, so the fold-size-weighted mean of
    per-fold macro F0.5 must reproduce the overall number."""
    oof, true_pairs, s1_ids, folds = synthetic
    sweeper = DecisionSweeper(oof, true_pairs, s1_ids, folds=folds)
    per_fold = sweeper.per_fold_f0_5(0.5, 0.7)
    sizes = pd.Series(sweeper.fold_of_s1).value_counts().reindex(per_fold.index)
    weighted = float((per_fold * sizes).sum() / sizes.sum())
    assert weighted == pytest.approx(sweeper.metrics(0.5, 0.7)["macro_f0_5"], abs=1e-12)
