"""E4 (TASKS.md / STRATEGY.md sec.5-sec.7): LightGBM primary model over the
cached E3 feature set -> 5-fold out-of-fold scores -> cross-fitted isotonic
calibration -> joint (t1, t2) decision sweep -> config/decision.yaml.

Reuses cache/train/features_e3_{block_run}.parquet as-is (no feature
recomputation) and the frozen C1 candidate set. Blocking is FROZEN for this
run by explicit instruction -- the 0.4607 pair-level blocking recall and
0.6731 oracle macro F0.5 from cache/train/blocking_report_c1.json are the
ceiling every number below sits under, and E4 cannot move them.

Run: python -u -m src.run_e4 [--block-run c1] [--sample-n 300000]
"""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import yaml

from src.decide import DecisionSweeper, predictions_at_threshold
from src.features import FEATURE_COLUMNS
from src.folds import stratified_s1_sample
from src.manifest import write_manifest
from src.model import LGB_PARAMS, oof_scores_lgbm
from src.validate_local import bulk_entity_metrics, macro_metrics

MODEL_DIR = "cache/models_e4"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def label_features(features: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    """Vectorized replacement for model.label_pairs' per-row Python loop
    (GUIDELINES.md sec.8: no per-pair Python loops at this scale). Label = 1 iff
    the (s1_id, cand_id) pair is in ground truth."""
    lab = labels.rename(columns={"true_id": "cand_id"})[["s1_id", "cand_id"]].drop_duplicates()
    lab["_lab"] = np.int8(1)
    merged = features[["s1_id", "cand_id"]].merge(lab, on=["s1_id", "cand_id"], how="left")
    assert len(merged) == len(features), "label merge changed row count -- duplicate ground-truth pairs"
    return merged["_lab"].fillna(0).to_numpy(dtype=np.int8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block-run", default="c1")
    parser.add_argument("--sample-n", type=int, default=300_000,
                        help="Same stratified S1 sample E3 was measured on, so E4 vs E3 is a "
                             "like-for-like comparison. The cached feature file only covers "
                             "this sample.")
    parser.add_argument("--exp", default="e4")
    args = parser.parse_args()

    t_start = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs("config", exist_ok=True)

    labels = pd.read_parquet("cache/train/labels.parquet")
    folds_all = pd.read_parquet("cache/train/folds.parquet")
    log(f"labels={len(labels)} folds={len(folds_all)}")

    sample_ids = stratified_s1_sample(folds_all, args.sample_n)
    sample_set = set(sample_ids)
    folds = folds_all[folds_all["s1_id"].isin(sample_set)]
    labels = labels[labels["s1_id"].isin(sample_set)]
    eval_ids = folds.loc[folds["fold"] != "lockbox", "s1_id"].tolist()
    log(f"stratified sample: {len(sample_set)} S1 ids, {len(eval_ids)} non-lockbox (evaluation denominator)")

    feat_path = f"cache/train/features_e3_{args.block_run}.parquet"
    features = pd.read_parquet(feat_path)
    for c in FEATURE_COLUMNS:
        features[c] = features[c].astype(np.float32)
    features = features[features["s1_id"].isin(sample_set)].reset_index(drop=True)
    log(f"features: {len(features)} rows, {len(FEATURE_COLUMNS)} cols, {features.s1_id.nunique()} S1 with >=1 candidate")

    features["label"] = label_features(features, labels)
    n_pos = int(features["label"].sum())
    log(f"labeled: positives={n_pos} ({n_pos/len(features):.4%} of candidate pairs)")

    # --- 5-fold OOF LightGBM + cross-fitted isotonic -----------------------
    t0 = time.time()
    log(f"training LightGBM: {LGB_PARAMS}")
    oof, boosters, final_cal = oof_scores_lgbm(features, folds, log=log)
    train_s = time.time() - t0
    log(f"OOF scoring done in {train_s:.1f}s ({len(oof)} scored pairs)")

    oof_path = f"cache/train/oof_{args.exp}.parquet"
    oof[["s1_id", "cand_id", "fold", "p_raw", "p_cal"]].to_parquet(oof_path, compression="snappy", index=False)
    write_manifest(oof_path, "model", len(oof), train_s,
                   {"model": "lightgbm", "params": LGB_PARAMS, "block_run": args.block_run,
                    "sample_n": args.sample_n, "calibration": "isotonic_cross_fitted"})
    log(f"wrote {oof_path}")

    for fold_id, booster in boosters.items():
        booster.save_model(f"{MODEL_DIR}/lgbm_fold{fold_id}.txt", num_iteration=booster.best_iteration)
    with open(f"{MODEL_DIR}/isotonic_final.pkl", "wb") as fh:
        pickle.dump(final_cal, fh)
    log(f"saved 5 fold models + final calibrator to {MODEL_DIR}/")

    # --- calibration quality ------------------------------------------------
    y = oof["label"].to_numpy(dtype=np.float64)
    brier_raw = float(np.mean((oof["p_raw"].to_numpy() - y) ** 2))
    brier_cal = float(np.mean((oof["p_cal"].to_numpy() - y) ** 2))
    log(f"Brier: raw={brier_raw:.6f} -> calibrated={brier_cal:.6f}")

    # --- joint (t1, t2) sweep on cached OOF p_cal ---------------------------
    t0 = time.time()
    true_pairs = labels.rename(columns={"true_id": "id"})
    sweeper = DecisionSweeper(oof, true_pairs, eval_ids, folds=folds)
    grid = sweeper.sweep()
    best = grid.loc[grid["macro_f0_5"].idxmax()]
    t1, t2 = float(best["t1"]), float(best["t2"])
    log(f"joint sweep over {len(grid)} (t1,t2) points in {time.time()-t0:.1f}s")
    log(f"BEST t1={t1:.3f} t2={t2:.3f} macro_f0_5={best['macro_f0_5']:.4f}")

    # t2 = t1 reference point, so the joint sweep's own contribution is visible
    same = grid[np.isclose(grid["t1"], grid["t2"])]
    best_same = same.loc[same["macro_f0_5"].idxmax()]
    log(f"  reference (t2 forced = t1): t1={best_same['t1']:.3f} macro_f0_5={best_same['macro_f0_5']:.4f} "
        f"-> joint sweep adds {best['macro_f0_5'] - best_same['macro_f0_5']:+.4f}")

    # --- independent check: fast sweep vs the reference scorer --------------
    pred_pairs = predictions_at_threshold(oof, t1, t2)
    ref = macro_metrics(bulk_entity_metrics(true_pairs, pred_pairs, eval_ids))
    fast = sweeper.metrics(t1, t2)
    assert abs(ref["macro_f0_5"] - fast["macro_f0_5"]) < 1e-9, (
        f"fast sweep disagrees with validate_local: {fast['macro_f0_5']} vs {ref['macro_f0_5']}")
    log(f"CHECK ok: DecisionSweeper == validate_local.bulk_entity_metrics at the optimum")
    log(f"  macro_f0_5={ref['macro_f0_5']:.4f} P={ref['macro_precision']:.4f} R={ref['macro_recall']:.4f} "
        f"singleton_acc={ref['singleton_accuracy']:.4f}")
    log(f"  predicted singleton rate={fast['pred_singleton_rate']:.4f} "
        f"(true {float((sweeper.n_true == 0).mean()):.4f}); "
        f"mean predicted set size={fast['mean_pred_set_size']:.3f} "
        f"(true {float(sweeper.n_true.mean()):.3f})")

    per_fold = sweeper.per_fold_f0_5(t1, t2)
    log(f"per-fold macro F0.5: {per_fold.round(4).to_dict()}  std={per_fold.std(ddof=1):.4f}")

    # --- decision config ----------------------------------------------------
    cfg = {
        "exp": args.exp.upper(),
        "t1": round(t1, 4),
        "t2": round(t2, 4),
        "gate_enabled": False,
        "g": None,
        "exclusivity_enabled": False,
        "block_run": args.block_run,
        "tuned_on": {
            "sample_n": args.sample_n,
            "n_eval_s1": len(eval_ids),
            "oof_file": oof_path,
            "macro_f0_5": round(float(ref["macro_f0_5"]), 6),
        },
    }
    with open("config/decision.yaml", "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    log("wrote config/decision.yaml")

    grid.to_csv(f"cache/train/t1t2_grid_{args.exp}.csv", index=False)
    log(f"TOTAL RUNTIME: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
