"""Verify src/validate_local.py's entity scoring against every row of
STRATEGY.md sec.1's entity-score table. No number from validate_local.py should
be trusted anywhere else until this passes (STRATEGY.md sec.8)."""
import math
import sys

sys.path.insert(0, ".")

import random

import pandas as pd
import pytest

from src.validate_local import bulk_entity_metrics, entity_scores, f_beta, macro_f0_5_report, macro_metrics

# (true_set, pred_set, expected_entity_f0_5) -- exactly STRATEGY.md sec.1's table.
STRATEGY_TABLE = [
    (set(), set(), 1.0),
    (set(), {"x"}, 0.0),
    ({"a"}, {"a"}, 1.0),
    ({"a"}, set(), 0.0),
    ({"a"}, {"a", "x"}, 0.556),
    ({"a", "b"}, {"a"}, 0.833),
    ({"a", "b"}, {"a", "b", "x"}, 0.714),
    ({"a"}, {"x"}, 0.0),
]


@pytest.mark.parametrize("true_set,pred_set,expected", STRATEGY_TABLE)
def test_entity_score_matches_strategy_table(true_set, pred_set, expected):
    df = entity_scores({"e": true_set}, {"e": pred_set}, ["e"])
    assert math.isclose(df.loc[0, "f0_5"], expected, abs_tol=0.001)


def test_singleton_correct_and_wrong():
    df = entity_scores({"s": set()}, {"s": set()}, ["s"])
    assert df.loc[0, "is_singleton_true"]
    assert df.loc[0, "singleton_correct"]

    df2 = entity_scores({"s": set()}, {"s": {"x"}}, ["s"])
    assert df2.loc[0, "is_singleton_true"]
    assert not df2.loc[0, "singleton_correct"]


def test_missing_prediction_treated_as_empty_set():
    # An s1_id with no entry in pred_map must score as if predicted empty, not error.
    df = entity_scores({"e": {"a"}}, {}, ["e"])
    assert df.loc[0, "f0_5"] == 0.0


def test_macro_metrics_averages_across_entities():
    true_map = {"e1": set(), "e2": {"a", "b"}}
    pred_map = {"e1": set(), "e2": {"a"}}
    scores = entity_scores(true_map, pred_map, ["e1", "e2"])
    m = macro_metrics(scores)
    assert m["n_entities"] == 2
    assert m["n_singleton_true"] == 1
    assert m["singleton_accuracy"] == 1.0
    assert math.isclose(m["macro_f0_5"], (1.0 + 0.833) / 2, abs_tol=0.01)


def test_macro_f0_5_report_matches_manual_pipeline():
    true_map = {"e1": {"a"}}
    pred_map = {"e1": {"a", "x"}}
    report = macro_f0_5_report(true_map, pred_map, ["e1"])
    manual = macro_metrics(entity_scores(true_map, pred_map, ["e1"]))
    assert report.keys() == manual.keys()
    for key in report:
        r, m = report[key], manual[key]
        if isinstance(r, float) and math.isnan(r):
            assert isinstance(m, float) and math.isnan(m)
        else:
            assert r == m


def test_bulk_entity_metrics_matches_entity_scores_on_random_data():
    """bulk_entity_metrics (merge/groupby, used at millions of rows) must agree
    exactly with entity_scores (the per-entity Python-loop reference) -- this is
    what makes the vectorized path trustworthy, not eyeballing it (module docstring)."""
    rng = random.Random(42)
    s1_ids = [f"S1-{i}" for i in range(200)]
    true_map, pred_map = {}, {}
    true_rows, pred_rows = [], []
    universe = [f"S2-{i}" for i in range(50)]
    for s1 in s1_ids:
        true_set = set(rng.sample(universe, rng.choice([0, 0, 0, 1, 1, 2, 3])))
        pred_set = set(rng.sample(universe, rng.choice([0, 0, 1, 1, 2, 3, 5])))
        true_map[s1] = true_set
        pred_map[s1] = pred_set
        true_rows += [(s1, t) for t in true_set]
        pred_rows += [(s1, p) for p in pred_set]

    reference = entity_scores(true_map, pred_map, s1_ids).set_index("s1_id").sort_index()
    true_pairs = pd.DataFrame(true_rows, columns=["s1_id", "id"])
    pred_pairs = pd.DataFrame(pred_rows, columns=["s1_id", "id"])
    bulk = bulk_entity_metrics(true_pairs, pred_pairs, s1_ids).set_index("s1_id").sort_index()

    for col in ["precision", "recall", "f0_5", "n_true", "n_pred"]:
        assert (reference[col].astype(float) - bulk[col].astype(float)).abs().max() < 1e-9, col
    assert (reference["is_singleton_true"] == bulk["is_singleton_true"]).all()
    assert (reference["singleton_correct"] == bulk["singleton_correct"]).all()


@pytest.mark.parametrize(
    "p,r,expected",
    [
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        (0.5, 1.0, 1.25 * 0.5 / (0.25 * 0.5 + 1)),
        (1.0, 0.5, 1.25 * 0.5 / (0.25 * 1 + 0.5)),
    ],
)
def test_f_beta_formula(p, r, expected):
    assert math.isclose(f_beta(p, r, beta=0.5), expected, abs_tol=1e-9)
