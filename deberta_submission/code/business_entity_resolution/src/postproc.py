"""Decision-layer levers evaluated on cached OOF scores (GUIDELINES.md sec.8: never
retrain to test a decision rule).

1. Per-target exclusivity. Label fact (2026-09-26): 0 of 7.64M train targets
   belong to more than one S1. So when two S1 both accept target t, only the
   one with the higher p keeps it (optionally only if it wins by `margin`).
   This is per TARGET, not the banned one-winner-per-S1 rule: an S1 still
   keeps all of its (uncontested) targets in S2 and S3.
2. Expected-F0.5 set selection. Per S1, with calibrated p sorted desc, choose
   k in {0..K} maximizing E[F0.5] ~= 1.25 * sum_{i<=k} p_i / (0.25 * sum_all p + k)
   (ratio of expectations), with E[F0.5 | k=0] = prod(1 - p_i) exactly
   (empty prediction scores 1.0 only on a true singleton). Replaces t1/t2
   when it wins out of fold.

  python -u -m src.postproc eval --exp e5         (train OOF; prints per-fold keep-rule deltas)
"""
import argparse

import numpy as np
import pandas as pd

from src.decide import DecisionSweeper, predictions_at_threshold
from src.validate_local import bulk_entity_metrics, macro_metrics

MIN_P = 0.01       # candidates below this never enter a set / the sums


def exclusivity(acc: pd.DataFrame, scores: pd.DataFrame, margin: float = 0.0) -> pd.DataFrame:
    """acc: accepted (s1_id, id). scores: s1_id, cand_id, p_cal for ALL scored
    pairs. Drops (s1, t) when another S1 has p(t) > p(s1, t) + margin, among
    the S1 that accepted t."""
    a = acc.merge(scores.rename(columns={"cand_id": "id"})[["s1_id", "id", "p_cal"]], on=["s1_id", "id"])
    best = a.groupby("id")["p_cal"].transform("max")
    n = a.groupby("id")["s1_id"].transform("size")
    # margin 0: only the top claimant keeps t. margin m: a claimant within m of
    # the top also keeps it (softer; lets real near-ties through).
    keep = (n == 1) | (a["p_cal"] + margin >= best)
    return a.loc[keep, ["s1_id", "id"]]


def expected_f_sets(scores: pd.DataFrame, k_max: int = 8, singleton_bias: float = 0.0) -> pd.DataFrame:
    s = scores.loc[scores["p_cal"] >= MIN_P, ["s1_id", "cand_id", "p_cal"]].sort_values(
        ["s1_id", "p_cal"], ascending=[True, False], kind="stable")
    g = s.groupby("s1_id", sort=False)
    s["k"] = g.cumcount() + 1
    s["cum_p"] = g["p_cal"].cumsum()
    tot = g["p_cal"].transform("sum")
    s["ef"] = 1.25 * s["cum_p"] / (0.25 * tot + s["k"])
    s.loc[s["k"] > k_max, "ef"] = -1
    p_empty = np.exp(g["p_cal"].transform(lambda x: np.log1p(-x.clip(upper=1 - 1e-9)).sum()))
    best_k_ef = s.groupby("s1_id", sort=False)["ef"].max()
    best_k = s.loc[s["ef"] == s.groupby("s1_id", sort=False)["ef"].transform("max")].groupby("s1_id")["k"].min()
    pe = p_empty.groupby(s["s1_id"]).first() + singleton_bias
    k_choice = best_k.where(best_k_ef > pe, 0)
    s = s.merge(k_choice.rename("k_star"), left_on="s1_id", right_index=True)
    return s.loc[s["k"] <= s["k_star"], ["s1_id", "cand_id"]].rename(columns={"cand_id": "id"})


def _score(true_pairs, pred, eval_ids, folds):
    m = bulk_entity_metrics(true_pairs, pred, eval_ids)
    tot = macro_metrics(m)
    fm = m.merge(folds[["s1_id", "fold"]], on="s1_id")
    return tot, fm.groupby("fold")["f0_5"].mean()


def cmd_eval(a):
    oof = pd.read_parquet(f"cache/train/oof_{a.exp}.parquet")
    sample_ids = pd.read_parquet(f"cache/train/cand_{a.tag}/_s1_ids.parquet")["s1_id"]
    folds = pd.read_parquet("cache/train/folds.parquet")
    folds = folds[folds["s1_id"].isin(set(sample_ids)) & (folds["fold"] != "lockbox")]
    eval_ids = folds["s1_id"].tolist()
    labels = pd.read_parquet("cache/train/labels.parquet")
    true_pairs = labels[labels["s1_id"].isin(set(eval_ids))].rename(columns={"true_id": "id"})
    sw = DecisionSweeper(oof, true_pairs, eval_ids, folds=folds)
    grid = sw.sweep()
    b = grid.loc[grid["macro_f0_5"].idxmax()]
    base_pred = predictions_at_threshold(oof, float(b["t1"]), float(b["t2"]))
    base, base_f = _score(true_pairs, base_pred, eval_ids, folds)
    print(f"base t1/t2 ({b['t1']:.3f},{b['t2']:.3f}): F0.5 {base['macro_f0_5']:.5f}  fold std {base_f.std(ddof=1):.5f}")

    def report(name, pred):
        r, f = _score(true_pairs, pred, eval_ids, folds)
        d = f - base_f
        verdict = "PASS" if d.mean() > 2 * base_f.std(ddof=1) and (d > 0).sum() >= 4 else "fail"
        print(f"{name:38s} F0.5 {r['macro_f0_5']:.5f} (P {r['macro_precision']:.4f} R {r['macro_recall']:.4f}) "
              f"delta {d.mean():+.5f} pos folds {(d > 0).sum()}/5 keep-rule {verdict}")

    for m in (0.0, 0.1, 0.3):
        report(f"exclusivity margin {m}", exclusivity(base_pred, oof, m))
    for bias in (0.0, 0.05, -0.05):
        ef = expected_f_sets(oof, singleton_bias=bias)
        report(f"expected-F sets bias {bias:+.2f}", ef)
        report(f"expected-F sets bias {bias:+.2f} + excl", exclusivity(ef, oof, 0.0))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval"); e.add_argument("--exp", required=True); e.add_argument("--tag", default="e5s")
    a = ap.parse_args()
    {"eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
