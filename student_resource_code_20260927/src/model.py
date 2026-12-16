"""Pair-probability model (STRATEGY.md sec.5 "Logistic regression, same
features" challenger row / TASKS.md E3): standardized logistic regression over
FEATURE_COLUMNS, trained on the full blocked candidate set for each fold
(GUIDELINES.md sec.3 rule 7 -- no random out-of-block negatives), scored
out-of-fold across the 5 GroupKFold folds from cache/train/folds.parquet.

E3 has no calibration step (that begins at E4 with isotonic regression) --
p_cal is set equal to p_raw here as a placeholder that keeps the
CONTRACTS.md sec.6 schema stable across experiments.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import CPU_BUDGET
from src.features import FEATURE_COLUMNS

# Sentinel for a feature that is NaN because its channel didn't fire on this
# pair (e.g. rank_c2/score_c2 when C2 never proposed it) -- a fixed value
# below the observed range, not an imputation derived from labels.
_NA_FILL = -1.0


def fit_logreg(X: pd.DataFrame, y: np.ndarray, C: float = 1.0):
    X_filled = X[FEATURE_COLUMNS].fillna(_NA_FILL)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=C, class_weight="balanced"))
    clf.fit(X_filled, y)
    return clf


def predict_proba(clf, X: pd.DataFrame) -> np.ndarray:
    X_filled = X[FEATURE_COLUMNS].fillna(_NA_FILL)
    return clf.predict_proba(X_filled)[:, 1]


def label_pairs(features: pd.DataFrame, labels_map: dict) -> pd.DataFrame:
    """features: s1_id, cand_id, FEATURE_COLUMNS. labels_map: {s1_id: set(true_id)}.
    Adds a 'label' column; join happens only here (CONTRACTS.md global rules)."""
    out = features.copy()
    out["label"] = [
        1 if cid in labels_map.get(s1, ()) else 0 for s1, cid in zip(out["s1_id"], out["cand_id"])
    ]
    return out


def oof_scores(labeled_features: pd.DataFrame, folds: pd.DataFrame, C: float = 1.0) -> pd.DataFrame:
    """labeled_features: output of label_pairs (has 'label'). folds:
    cache/train/folds.parquet (s1_id, fold) -- lockbox rows are excluded from
    oof training/scoring (untouched until final selection, GUIDELINES.md sec.3).
    Returns CONTRACTS.md sec.6 schema: s1_id, cand_id, fold, p_raw, p_cal."""
    fold_map = folds.set_index("s1_id")["fold"]
    feat = labeled_features.copy()
    feat["fold"] = feat["s1_id"].map(fold_map)
    feat = feat[feat["fold"].notna() & (feat["fold"] != "lockbox")]

    out_frames = []
    for fold_id in sorted(feat["fold"].unique()):
        train_mask = feat["fold"] != fold_id
        val_mask = feat["fold"] == fold_id
        clf = fit_logreg(feat.loc[train_mask], feat.loc[train_mask, "label"].values, C=C)
        p = predict_proba(clf, feat.loc[val_mask])
        out_frames.append(
            pd.DataFrame(
                {
                    "s1_id": feat.loc[val_mask, "s1_id"].values,
                    "cand_id": feat.loc[val_mask, "cand_id"].values,
                    "fold": fold_id,
                    "p_raw": p,
                    "p_cal": p,
                }
            )
        )
    return pd.concat(out_frames, ignore_index=True) if out_frames else pd.DataFrame(
        columns=["s1_id", "cand_id", "fold", "p_raw", "p_cal"]
    )


# ---------------------------------------------------------------------------
# E4: LightGBM primary model + cross-fitted isotonic calibration
# ---------------------------------------------------------------------------

# STRATEGY.md sec.6 search space, fixed to the single configuration the user
# specified for E4 (no 12-config random search -- the plan was compressed to
# 2 days). scale_pos_weight stays at 1 (STRATEGY sec.6 "1 fixed"): the decision
# layer, not the loss weighting, is where precision is bought here, and
# reweighting would distort the probability scale isotonic then has to undo.
LGB_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "num_leaves": 63,
    "min_child_samples": 200,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 0.0,
    "scale_pos_weight": 1.0,
    "num_threads": CPU_BUDGET,
    "verbosity": -1,
    "force_row_wise": True,
}
NUM_BOOST_ROUND = 2000
EARLY_STOPPING_ROUNDS = 50
# Fraction of each outer fold's TRAINING S1 groups held out purely to pick the
# boosting round. Split by S1 group, never by row: two candidate pairs of the
# same S1 in different sides of the split would let the early-stopping set see
# a near-duplicate of a training row (GUIDELINES.md sec.3 rule 1).
INNER_VALID_FRAC = 0.1
RANDOM_STATE = 42


def _as_matrix(X: pd.DataFrame, feature_cols=None) -> np.ndarray:
    """LightGBM handles NaN natively (STRATEGY sec.5), so -- unlike the logistic
    path above -- missing values are NOT filled with a sentinel here. A missing
    score_c2 means "C2 never proposed this pair", which the tree learns as its
    own branch."""
    return X[feature_cols or FEATURE_COLUMNS].to_numpy(dtype=np.float32, copy=False)


def fit_lgbm(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, params: dict | None = None, feature_cols=None):
    """One LightGBM fit with early stopping on a group-disjoint inner split."""
    params = {**LGB_PARAMS, **(params or {})}
    splitter = GroupShuffleSplit(n_splits=1, test_size=INNER_VALID_FRAC, random_state=RANDOM_STATE)
    tr_idx, va_idx = next(splitter.split(X, y, groups))
    feature_cols = feature_cols or FEATURE_COLUMNS
    mat = _as_matrix(X, feature_cols)
    dtrain = lgb.Dataset(mat[tr_idx], label=y[tr_idx], feature_name=list(feature_cols), free_raw_data=True)
    dvalid = lgb.Dataset(mat[va_idx], label=y[va_idx], reference=dtrain, free_raw_data=True)
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return booster


def predict_lgbm(booster, X: pd.DataFrame) -> np.ndarray:
    """Scores with the booster's OWN stored feature list, so a model trained on
    an older feature set keeps working when new columns are added."""
    return booster.predict(_as_matrix(X, booster.feature_name()), num_iteration=booster.best_iteration)


def oof_scores_lgbm(labeled_features: pd.DataFrame, folds: pd.DataFrame, params: dict | None = None,
                    log=print, feature_cols=None):
    """5-fold out-of-fold LightGBM scores + cross-fitted isotonic calibration.

    Returns (oof_frame, boosters, final_calibrator).

    Calibration is CROSS-FITTED, not fit once on everything: the isotonic map
    applied to fold f's raw scores is fit on the out-of-fold raw scores and
    labels of the OTHER four folds only. Fitting one isotonic map on all OOF
    scores and applying it back to those same scores would make the calibrator
    a supervised artifact that has seen its own fold's labels -- exactly what
    GUIDELINES.md sec.3 rule 5 forbids, and it would bias every threshold tuned on
    the result optimistically.

    `final_calibrator` (fit on ALL out-of-fold scores, train labels only) is the
    one used at inference on the mean of the 5 fold models -- test rows are not
    in any fold, so there is nothing to cross-fit against there.
    """
    fold_map = folds.set_index("s1_id")["fold"]
    feat = labeled_features.copy()
    feat["fold"] = feat["s1_id"].map(fold_map)
    feat = feat[feat["fold"].notna() & (feat["fold"] != "lockbox")].reset_index(drop=True)

    y = feat["label"].to_numpy(dtype=np.int8)
    fold_vals = feat["fold"].to_numpy()
    p_raw = np.full(len(feat), np.nan, dtype=np.float64)
    boosters = {}

    for fold_id in sorted(pd.unique(fold_vals)):
        train_mask = fold_vals != fold_id
        val_mask = ~train_mask
        booster = fit_lgbm(
            feat.loc[train_mask], y[train_mask], feat.loc[train_mask, "s1_id"].to_numpy(), params, feature_cols
        )
        boosters[fold_id] = booster
        p_raw[val_mask] = predict_lgbm(booster, feat.loc[val_mask])
        log(f"  fold {fold_id}: best_iter={booster.best_iteration} "
            f"train_rows={int(train_mask.sum())} val_rows={int(val_mask.sum())}")

    # Cross-fitted isotonic: fold f is calibrated by a map that never saw fold f.
    p_cal = np.full(len(feat), np.nan, dtype=np.float64)
    for fold_id in sorted(pd.unique(fold_vals)):
        other = fold_vals != fold_id
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p_raw[other], y[other])
        p_cal[~other] = iso.predict(p_raw[~other])

    final_calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    final_calibrator.fit(p_raw, y)

    oof = pd.DataFrame(
        {
            "s1_id": feat["s1_id"].values,
            "cand_id": feat["cand_id"].values,
            "fold": fold_vals,
            "p_raw": p_raw,
            "p_cal": p_cal,
            "label": y,
        }
    )
    return oof, boosters, final_calibrator


def oof_scores_lgbm_lean(X: np.ndarray, y: np.ndarray, s1_ids: np.ndarray, cand_ids: np.ndarray,
                         fold_vals: np.ndarray, feature_cols: list, params: dict | None = None, log=print):
    """Memory-lean twin of `oof_scores_lgbm` for ~40M-row training sets.

    The DataFrame version copies the frame, then each fold's rows, then each
    fold's float matrix (~40 GB peak at 39M x 75 on 26 Sep -- over this box's
    budget). Here the caller passes ONE float32 matrix (lockbox rows already
    removed); a single binned lgb.Dataset is built once and every fold /
    early-stopping split is a zero-copy `subset` of it. Same semantics:
    GroupKFold by S1 via `fold_vals`, group-disjoint inner early-stopping split,
    cross-fitted isotonic, final isotonic on all OOF. Bin boundaries come from
    feature values of all train rows (label-free, GUIDELINES.md sec.3 rule 5).
    """
    params = {**LGB_PARAMS, **(params or {})}
    full = lgb.Dataset(X, label=y, feature_name=list(feature_cols), free_raw_data=False,
                       params={"max_bin": params.get("max_bin", 255), "verbosity": -1})
    full.construct()
    p_raw = np.full(len(y), np.nan, dtype=np.float64)
    boosters = {}
    for fold_id in sorted(pd.unique(fold_vals)):
        tr = np.flatnonzero(fold_vals != fold_id)
        va = np.flatnonzero(fold_vals == fold_id)
        splitter = GroupShuffleSplit(n_splits=1, test_size=INNER_VALID_FRAC, random_state=RANDOM_STATE)
        itr, iva = next(splitter.split(tr, groups=s1_ids[tr]))
        dtrain = full.subset(tr[itr])
        dvalid = full.subset(tr[iva])
        booster = lgb.train(params, dtrain, num_boost_round=NUM_BOOST_ROUND, valid_sets=[dvalid],
                            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        boosters[fold_id] = booster
        p_raw[va] = booster.predict(X[va], num_iteration=booster.best_iteration)
        log(f"  fold {fold_id}: best_iter={booster.best_iteration} train_rows={len(tr)} val_rows={len(va)}")
    p_cal = np.full(len(y), np.nan, dtype=np.float64)
    for fold_id in sorted(pd.unique(fold_vals)):
        other = fold_vals != fold_id
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p_raw[other], y[other])
        p_cal[~other] = iso.predict(p_raw[~other])
    final_calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    final_calibrator.fit(p_raw, y)
    oof = pd.DataFrame({"s1_id": s1_ids, "cand_id": cand_ids, "fold": fold_vals,
                        "p_raw": p_raw, "p_cal": p_cal, "label": y})
    return oof, boosters, final_calibrator
