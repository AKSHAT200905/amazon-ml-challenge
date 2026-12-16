"""E5 driver: features -> 5-fold LightGBM + cross-fitted isotonic + (t1, t2)
sweep -> test inference and outputs.

  python -u -m src.run_e5 features --split train --tag e5s
  python -u -m src.run_e5 train --tag e5s --exp e5
  python -u -m src.run_e5 features --split test --tag e5
  python -u -m src.run_e5 infer --tag e5 --exp e5 [--output-dir output]

Features are written per candidate part file (cache/{split}/feat_{tag}/), so an
interrupted run resumes at the next part. Test predictions = mean of the 5
fold models, calibrated with the all-OOF isotonic map, thresholds from
config/decision_{exp}.yaml (GUIDELINES.md sec.3 rule 8).
"""
import argparse
import glob
import os
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.block import read_candidates
from src.decide import DecisionSweeper, predictions_at_threshold
from src.features_v2 import FEATURE_COLUMNS_V2, FeatureContext, compute_features_v2
from src.manifest import write_manifest
from src.model import LGB_PARAMS, oof_scores_lgbm_lean
from src.run_e4 import label_features
from src.run_e4_infer import write_outputs
from src.validate_local import bulk_entity_metrics, macro_metrics

FEAT_CHUNK = 1_000_000   # 2M hit the 38 GB virtual cap on train (26 Sep); RSS peak was 27 GB
# E5x additive channels (src/block_extra.py). Base pairs get False/NaN here;
# extra pairs get False/NaN for the base-channel columns. Same at train and test.
X_FLAG_COLS = ["ch_c1b", "ch_c6x", "ch_c7", "is_extra"]
X_NUM_COLS = ["rank_c6x", "score_c6x", "rank_c7", "score_c7"]
FEATURE_COLUMNS_X = FEATURE_COLUMNS_V2 + X_FLAG_COLS + X_NUM_COLS
BASE_CAND_FLAGS = ["ch_c1", "ch_c2", "ch_c3", "ch_c4", "ch_c5", "ch_c6"]
BASE_CAND_NUMS = ["rank_c2", "score_c2", "rank_c3", "score_c3", "rank_c4", "rank_c5", "score_c5", "rank_c6", "score_c6"]


def _fill_x(d: pd.DataFrame, is_extra: bool) -> pd.DataFrame:
    for c in X_FLAG_COLS:
        if c not in d:
            d[c] = np.float32(1.0 if (c == "is_extra" and is_extra) else 0.0)
        d[c] = d[c].astype(np.float32)
    for c in X_NUM_COLS:
        if c not in d:
            d[c] = np.float32(np.nan)
    return d


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cmd_features(args):
    cdir, fdir = ("candx", "featx") if args.extra else ("cand", "feat")
    parts = sorted(glob.glob(f"cache/{args.split}/{cdir}_{args.tag}/part-*.parquet"))
    out_dir = f"cache/{args.split}/{fdir}_{args.tag}"
    os.makedirs(out_dir, exist_ok=True)
    todo = [p for p in parts if not os.path.exists(f"{out_dir}/{os.path.basename(p)}")]
    log(f"{len(todo)}/{len(parts)} candidate parts to featurize")
    if not todo:
        return
    ctx = FeatureContext(args.split, log=log)
    for p in todo:
        t0 = time.time()
        c = pd.read_parquet(p)
        if args.extra:   # extra pairs: no base-channel evidence
            for col in BASE_CAND_FLAGS:
                c[col] = False
            for col in BASE_CAND_NUMS:
                c[col] = np.float32(np.nan)
        out = [compute_features_v2(c.iloc[i: i + FEAT_CHUNK], ctx) for i in range(0, len(c), FEAT_CHUNK)]
        out = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["s1_id", "cand_id"] + FEATURE_COLUMNS_V2)
        if args.extra:
            xc = c[["s1_id", "cand_id"] + [k for k in X_FLAG_COLS + X_NUM_COLS if k in c]]
            out = out.merge(xc, on=["s1_id", "cand_id"], how="left")
            out = _fill_x(out, is_extra=True)
        out.to_parquet(f"{out_dir}/{os.path.basename(p)}.tmp", compression="snappy", index=False)
        os.replace(f"{out_dir}/{os.path.basename(p)}.tmp", f"{out_dir}/{os.path.basename(p)}")
        log(f"  {os.path.basename(p)}: {len(c)} pairs in {time.time()-t0:.0f}s ({len(c)/(time.time()-t0):.0f}/s)")


def read_features(split, tag, ids=None, with_extra=False):
    files = [(f, False) for f in sorted(glob.glob(f"cache/{split}/feat_{tag}/part-*.parquet"))]
    if with_extra:
        files += [(f, True) for f in sorted(glob.glob(f"cache/{split}/featx_{tag}/part-*.parquet"))]
    out = []
    for f, is_x in files:
        d = pd.read_parquet(f)
        if ids is not None:
            d = d[d["s1_id"].isin(ids)]
        out.append(_fill_x(d, is_x) if with_extra else d)
    return pd.concat(out, ignore_index=True)


def cmd_train(args):
    t_start = time.time()
    model_dir = f"cache/models_{args.exp}"
    os.makedirs(model_dir, exist_ok=True)
    folds_all = pd.read_parquet("cache/train/folds.parquet")
    labels = pd.read_parquet("cache/train/labels.parquet")
    feats = read_features("train", args.tag, with_extra=args.with_extra)
    blocked = set(pd.unique(feats["s1_id"]))
    # Evaluation denominator = every S1 the blocker ran on (non-lockbox),
    # INCLUDING those with zero candidates (they still score).
    sample = set(pd.read_parquet(f"cache/train/cand_{args.tag}/_s1_ids.parquet")["s1_id"])
    sample_n = len(sample)
    assert blocked <= sample, "features contain S1 outside the blocked set"
    folds = folds_all[folds_all["s1_id"].isin(sample)]
    labels = labels[labels["s1_id"].isin(sample)]
    eval_ids = folds.loc[folds["fold"] != "lockbox", "s1_id"].tolist()
    feats["label"] = label_features(feats, labels)
    base_cols = FEATURE_COLUMNS_X if args.with_extra else FEATURE_COLUMNS_V2
    feature_cols = [c for c in base_cols if c not in set(args.drop or [])]
    log(f"train: {len(feats)} pairs, {len(blocked)} S1 blocked of {len(sample)} sampled; "
        f"{int(feats['label'].sum())} positives; {len(feature_cols)} features")

    # Lean path (26 Sep): one float32 matrix, lockbox rows dropped, DataFrame freed.
    fold_vals = feats["s1_id"].map(folds.set_index("s1_id")["fold"]).to_numpy()
    use = pd.notna(fold_vals) & (fold_vals != "lockbox")
    X = feats.loc[use, feature_cols].to_numpy(np.float32)
    y = feats.loc[use, "label"].to_numpy(np.int8)
    s1_arr, cand_arr = feats.loc[use, "s1_id"].to_numpy(), feats.loc[use, "cand_id"].to_numpy()
    del feats
    log(f"matrix {X.shape} ({X.nbytes/2**30:.1f} GiB)")
    oof, boosters, final_cal = oof_scores_lgbm_lean(X, y, s1_arr, cand_arr, fold_vals[use].astype(str),
                                                    feature_cols, log=log)
    del X
    oof_path = f"cache/train/oof_{args.exp}.parquet"
    oof.to_parquet(oof_path, compression="snappy", index=False)
    for fid, b in boosters.items():
        b.save_model(f"{model_dir}/lgbm_fold{fid}.txt", num_iteration=b.best_iteration)
    with open(f"{model_dir}/isotonic_final.pkl", "wb") as fh:
        pickle.dump(final_cal, fh)
    imp = pd.Series(np.mean([b.feature_importance("gain") for b in boosters.values()], axis=0),
                    index=boosters[next(iter(boosters))].feature_name()).sort_values(ascending=False)
    imp.to_csv(f"{model_dir}/importance_gain.csv")
    log(f"top features: {imp.head(12).round(0).to_dict()}")

    true_pairs = labels.rename(columns={"true_id": "id"})
    sw = DecisionSweeper(oof, true_pairs, eval_ids, folds=folds)
    grid = sw.sweep()
    best = grid.loc[grid["macro_f0_5"].idxmax()]
    t1, t2 = float(best["t1"]), float(best["t2"])
    ref = macro_metrics(bulk_entity_metrics(true_pairs, predictions_at_threshold(oof, t1, t2), eval_ids))
    assert abs(ref["macro_f0_5"] - sw.metrics(t1, t2)["macro_f0_5"]) < 1e-9
    per_fold = sw.per_fold_f0_5(t1, t2)
    oracle = macro_metrics(bulk_entity_metrics(
        true_pairs, true_pairs.merge(oof[["s1_id", "cand_id"]].rename(columns={"cand_id": "id"})), eval_ids))
    log(f"RESULT {args.exp}: F0.5={ref['macro_f0_5']:.4f} P={ref['macro_precision']:.4f} "
        f"R={ref['macro_recall']:.4f} singleton_acc={ref['singleton_accuracy']:.4f} "
        f"oracle={oracle['macro_f0_5']:.4f} t1={t1:.3f} t2={t2:.3f}")
    log(f"per-fold: {per_fold.round(4).to_dict()} std={per_fold.std(ddof=1):.4f}")
    per_fold.to_csv(f"{model_dir}/per_fold_f0_5.csv")

    cfg = {"exp": args.exp.upper(), "t1": round(t1, 4), "t2": round(t2, 4), "gate_enabled": False, "g": None,
           "exclusivity_enabled": False, "block_run": args.tag, "feature_cols": feature_cols,
           "tuned_on": {"sample_n": sample_n, "n_eval_s1": len(eval_ids), "oof_file": oof_path,
                        "macro_f0_5": round(float(ref["macro_f0_5"]), 6),
                        "fold_std": round(float(per_fold.std(ddof=1)), 6),
                        "oracle_f0_5": round(float(oracle["macro_f0_5"]), 6)}}
    with open(f"config/decision_{args.exp}.yaml", "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    write_manifest(oof_path, "model", len(oof), time.time() - t_start, cfg)
    log(f"wrote config/decision_{args.exp}.yaml; total {time.time()-t_start:.0f}s")


def score_test(tag, exp, log=log, with_extra=False):
    """Mean of the 5 fold models over every test candidate -> isotonic."""
    model_dir = f"cache/models_{exp}"
    boosters = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f"{model_dir}/lgbm_fold*.txt"))]
    cal = pickle.load(open(f"{model_dir}/isotonic_final.pkl", "rb"))
    out = []
    files = [(f, False) for f in sorted(glob.glob(f"cache/test/feat_{tag}/part-*.parquet"))]
    if with_extra:
        files += [(f, True) for f in sorted(glob.glob(f"cache/test/featx_{tag}/part-*.parquet"))]
    for f, is_x in files:
        d = pd.read_parquet(f)
        if with_extra:
            d = _fill_x(d, is_x)
        p = np.mean([b.predict(d[b.feature_name()].to_numpy(np.float32)) for b in boosters], axis=0)
        out.append(pd.DataFrame({"s1_id": d["s1_id"].to_numpy(), "cand_id": d["cand_id"].to_numpy(),
                                 "p_raw": p, "p_cal": cal.predict(p)}))
        log(f"  scored {os.path.basename(f)}: {len(d)}")
    return pd.concat(out, ignore_index=True)


def cmd_infer(args):
    t_start = time.time()
    cfg = yaml.safe_load(open(f"config/decision_{args.exp}.yaml"))
    t1, t2 = cfg["t1"], cfg["t2"]
    scores_path = f"cache/test/scores_{args.exp}.parquet"
    if os.path.exists(scores_path) and not args.rescore:
        scores = pd.read_parquet(scores_path)
    else:
        scores = score_test(args.tag, args.exp, with_extra=args.with_extra)
        scores.to_parquet(scores_path, compression="snappy", index=False)
    accepted = predictions_at_threshold(scores, t1, t2).rename(columns={"id": "cand_id"})
    cands = read_candidates("test", args.tag, ["s1_id", "cand_id"])
    if args.with_extra:   # candidate_pairs.tsv must be the exact final candidate set (GUIDELINES.md sec.5)
        xf = sorted(glob.glob(f"cache/test/candx_{args.tag}/part-*.parquet"))
        cands = pd.concat([cands] + [pd.read_parquet(f, columns=["s1_id", "cand_id"]) for f in xf], ignore_index=True)
    s1_ids = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str,
                         keep_default_na=False)["entity_id"].tolist()
    write_outputs(s1_ids, accepted, cands, args.output_dir)
    n_m = accepted["s1_id"].nunique()
    log(f"{args.output_dir}: {len(s1_ids)} S1, t1={t1} t2={t2}; predicted singleton rate "
        f"{1-n_m/len(s1_ids):.4f}, mean set size {len(accepted)/len(s1_ids):.3f}; {time.time()-t_start:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features"); f.add_argument("--split", required=True); f.add_argument("--tag", required=True)
    f.add_argument("--extra", action="store_true", help="featurize candx_<tag> (E5x) into featx_<tag>")
    t = sub.add_parser("train"); t.add_argument("--tag", required=True); t.add_argument("--exp", required=True)
    t.add_argument("--drop", nargs="*"); t.add_argument("--with-extra", action="store_true")
    i = sub.add_parser("infer"); i.add_argument("--tag", required=True); i.add_argument("--exp", required=True)
    i.add_argument("--output-dir", default="output"); i.add_argument("--rescore", action="store_true")
    i.add_argument("--with-extra", action="store_true")
    a = ap.parse_args()
    {"features": cmd_features, "train": cmd_train, "infer": cmd_infer}[a.cmd](a)


if __name__ == "__main__":
    main()
