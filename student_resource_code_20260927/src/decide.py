"""Decision layer: turn per-pair calibrated probabilities into per-S1
predicted sets (STRATEGY.md sec.7 / CONTRACTS.md sec.7).

E3 sweeps t1 only, with t2 = t1 (TASKS.md E3); E4 adds the true t1 <= t2
joint sweep once isotonic calibration exists (STRATEGY.md sec.2: accept the
top candidate if p >= t1, further ones only if p >= t2 >= t1).

Threshold tuning runs on cached out-of-fold probabilities only -- never
retrains to test a threshold (GUIDELINES.md sec.8).
"""
import numpy as np
import pandas as pd

from src.validate_local import bulk_entity_metrics, macro_metrics


def predictions_at_threshold(oof: pd.DataFrame, t1: float, t2: float | None = None) -> pd.DataFrame:
    """oof: s1_id, cand_id, p_cal (+ any other columns). Returns predicted pairs
    as a flat frame with columns ['s1_id', 'id'] (matches validate_local's
    blocking_recall/bulk_entity_metrics pair-frame convention): accept the
    top-scoring candidate per S1 if p_cal >= t1, further ones only if
    p_cal >= t2 >= t1 (STRATEGY.md sec.2). t2 defaults to t1."""
    if t2 is None:
        t2 = t1
    if len(oof) == 0:
        return pd.DataFrame(columns=["s1_id", "id"])
    scored = oof.sort_values(["s1_id", "p_cal"], ascending=[True, False]).copy()
    rank = scored.groupby("s1_id").cumcount() + 1
    threshold = np.where(rank == 1, t1, t2)
    kept = scored[scored["p_cal"].values >= threshold]
    return kept[["s1_id", "cand_id"]].rename(columns={"cand_id": "id"})


def sweep_t1(oof: pd.DataFrame, true_pairs: pd.DataFrame, s1_ids, t1_grid=None) -> dict:
    """Sweep t1 (t2 = t1) on cached out-of-fold p_cal; return the best t1 by
    macro F0.5, plus the full grid for inspection/plotting."""
    if t1_grid is None:
        t1_grid = np.arange(0.05, 0.96, 0.025)
    rows = []
    for t1 in t1_grid:
        pred_pairs = predictions_at_threshold(oof, float(t1))
        scores = bulk_entity_metrics(true_pairs, pred_pairs, s1_ids)
        m = macro_metrics(scores)
        rows.append({"t1": float(t1), **m})
    grid = pd.DataFrame(rows)
    best = grid.loc[grid["macro_f0_5"].idxmax()]
    return {"best_t1": float(best["t1"]), "best_macro_f0_5": float(best["macro_f0_5"]), "grid": grid}


# ---------------------------------------------------------------------------
# E4: joint (t1, t2) sweep
# ---------------------------------------------------------------------------

def _f0_5(precision: np.ndarray, recall: np.ndarray) -> np.ndarray:
    denom = 0.25 * precision + recall
    return np.where(denom > 0, 1.25 * precision * recall / np.where(denom > 0, denom, 1.0), 0.0)


class DecisionSweeper:
    """Pre-indexes out-of-fold scores once so a whole (t1, t2) grid costs pure
    array arithmetic instead of one merge+groupby per grid point.

    The naive loop (predictions_at_threshold -> bulk_entity_metrics per point)
    is ~1-2s at 300K S1; a 31x32 joint grid would be 20+ minutes of re-doing
    the same sort and merge ~500 times. GUIDELINES.md sec.8 requires threshold
    tuning to run off cached out-of-fold probabilities, and that only pays off
    if the sweep itself is vectorized.

    Correctness note: because candidates are sorted by p_cal descending and the
    policy requires t2 >= t1, an accepted set is always a PREFIX of that order
    -- a rank-k candidate can clear t2 only if every higher-ranked one did too,
    and if the top candidate misses t1 then no lower one can clear t2 >= t1.
    That is what makes the count-above-threshold decomposition below exact
    rather than an approximation. It is asserted against bulk_entity_metrics at
    the selected optimum in src/run_e4.py before any number is reported.
    """

    def __init__(self, oof: pd.DataFrame, true_pairs: pd.DataFrame, s1_ids, folds: pd.DataFrame | None = None):
        s1_index = pd.Index(pd.unique(pd.Series(list(s1_ids))), name="s1_id")
        self.s1_index = s1_index
        self.n_s1 = len(s1_index)
        pos = pd.Series(np.arange(self.n_s1, dtype=np.int64), index=s1_index)

        # --- truth side: every true pair, including those blocking never retrieved
        tp_in = true_pairs[true_pairs["s1_id"].isin(s1_index)]
        self.n_true = np.bincount(
            tp_in["s1_id"].map(pos).to_numpy(dtype=np.int64), minlength=self.n_s1
        ).astype(np.int64)

        # --- prediction side: candidates sorted by p_cal descending within S1
        scored = oof[oof["s1_id"].isin(s1_index)].copy()
        scored["_i"] = scored["s1_id"].map(pos).to_numpy(dtype=np.int64)
        scored = scored.sort_values(["_i", "p_cal"], ascending=[True, False], kind="mergesort")
        idx = scored["_i"].to_numpy()
        p = scored["p_cal"].to_numpy(dtype=np.float64)
        lab = scored["label"].to_numpy(dtype=np.float64)
        rank = np.arange(len(idx)) - np.repeat(
            np.searchsorted(idx, np.arange(self.n_s1), side="left"), np.bincount(idx, minlength=self.n_s1)
        )

        top = rank == 0
        self.p1 = np.full(self.n_s1, -np.inf)
        self.lab1 = np.zeros(self.n_s1)
        self.p1[idx[top]] = p[top]
        self.lab1[idx[top]] = lab[top]

        rest = ~top
        self._rest_idx = idx[rest]
        self._rest_p = p[rest]
        self._rest_lab = lab[rest]

        self.fold_of_s1 = None
        if folds is not None:
            self.fold_of_s1 = folds.set_index("s1_id")["fold"].reindex(s1_index).to_numpy()

    def _rest_counts(self, t2: float):
        m = self._rest_p >= t2
        sub = self._rest_idx[m]
        cnt = np.bincount(sub, minlength=self.n_s1)
        tp = np.bincount(sub, weights=self._rest_lab[m], minlength=self.n_s1)
        return cnt, tp

    def per_entity_f0_5(self, t1: float, t2: float) -> np.ndarray:
        cnt2, tp2 = self._rest_counts(t2)
        accept1 = (self.p1 >= t1).astype(np.float64)
        n_pred = accept1 * (1.0 + cnt2)
        tp = accept1 * (self.lab1 + tp2)
        precision = np.where(n_pred > 0, tp / np.where(n_pred > 0, n_pred, 1.0),
                             np.where(self.n_true == 0, 1.0, 0.0))
        recall = np.where(self.n_true > 0, tp / np.where(self.n_true > 0, self.n_true, 1.0), 1.0)
        return _f0_5(precision, recall), precision, recall, n_pred

    def metrics(self, t1: float, t2: float) -> dict:
        f, precision, recall, n_pred = self.per_entity_f0_5(t1, t2)
        singleton = self.n_true == 0
        return {
            "t1": float(t1),
            "t2": float(t2),
            "macro_f0_5": float(f.mean()),
            "macro_precision": float(precision.mean()),
            "macro_recall": float(recall.mean()),
            "singleton_accuracy": float((n_pred[singleton] == 0).mean()) if singleton.any() else float("nan"),
            "pred_singleton_rate": float((n_pred == 0).mean()),
            "mean_pred_set_size": float(n_pred.mean()),
        }

    def sweep(self, t1_grid=None, t2_grid=None) -> pd.DataFrame:
        """STRATEGY.md sec.6 grids: t1 0.20-0.95 step 0.025, t2 from t1 to 0.975."""
        if t1_grid is None:
            t1_grid = np.round(np.arange(0.20, 0.951, 0.025), 4)
        if t2_grid is None:
            t2_grid = np.round(np.arange(0.20, 0.976, 0.025), 4)
        singleton = self.n_true == 0
        rows = []
        for t2 in t2_grid:
            cnt2, tp2 = self._rest_counts(float(t2))
            for t1 in t1_grid:
                if t1 > t2:
                    continue
                accept1 = (self.p1 >= t1).astype(np.float64)
                n_pred = accept1 * (1.0 + cnt2)
                tp = accept1 * (self.lab1 + tp2)
                precision = np.where(n_pred > 0, tp / np.where(n_pred > 0, n_pred, 1.0),
                                     np.where(self.n_true == 0, 1.0, 0.0))
                recall = np.where(self.n_true > 0, tp / np.where(self.n_true > 0, self.n_true, 1.0), 1.0)
                f = _f0_5(precision, recall)
                rows.append({
                    "t1": float(t1), "t2": float(t2),
                    "macro_f0_5": float(f.mean()),
                    "macro_precision": float(precision.mean()),
                    "macro_recall": float(recall.mean()),
                    "singleton_accuracy": float((n_pred[singleton] == 0).mean()) if singleton.any() else float("nan"),
                })
        return pd.DataFrame(rows)

    def per_fold_f0_5(self, t1: float, t2: float) -> pd.Series:
        if self.fold_of_s1 is None:
            raise ValueError("folds were not supplied to DecisionSweeper")
        f, _, _, _ = self.per_entity_f0_5(t1, t2)
        return pd.Series(f).groupby(pd.Series(self.fold_of_s1)).mean()


def apply_decision(scores: pd.DataFrame, t1: float, t2: float) -> pd.DataFrame:
    """Inference-time decision: scores has s1_id, cand_id, p_cal. Returns the
    accepted pairs. Same rule as predictions_at_threshold, kept separate so the
    tuning path and the inference path cannot drift apart in signature."""
    return predictions_at_threshold(scores, t1, t2).rename(columns={"id": "cand_id"})
