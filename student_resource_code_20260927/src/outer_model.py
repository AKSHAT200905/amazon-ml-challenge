"""Outer-band model: second look at pairs stage 1 is CONFIDENT about, which the
band model (p1 in [0.02, 0.98]) never revisits.

OOF evidence (e5xce, 26 Sep): ~1.5K false positives sit at p1 > 0.98 and ~4.0K
false negatives at p1 in [0.005, 0.02). The new signals that stage 1 never had:
target-side competition (src/target_comp.py: does this record fit ANOTHER S1
better?) and sibling context (how many confident copies the S1 already has).
No cross-encoder here, so the test side needs no extra GPU time.

Rows: p1 in [LO_OUT, 0.02) or p1 > 0.98. LightGBM on [60 stage-1 features,
logit p1, sibling context, TC features], cross-fitted by S1 fold. Evaluated
jointly with the band model's saved OOF predictions
(cache/train/oof_band_<band>.parquet) and checked with the keep rule against
the band model alone.

  python -u -m src.outer_model eval --exp e5x --band e5xband2t --tag e5s
  python -u -m src.outer_model fit  --exp e5x --band e5xband2t --tag e5s
  python -u -m src.outer_model apply --exp e5x --band e5xband2t --tag e5 --output-dir output_outer
"""
import argparse
import glob
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.band_model import HI, LO, PARAMS, ROUNDS, SIB_COLS, _logit, sibling_context
from src.decide import DecisionSweeper, predictions_at_threshold
from src.run_e5 import FEATURE_COLUMNS_X, _fill_x
from src.target_comp import TC_COLS, pair_features

LO_OUT = 0.005
COLS = FEATURE_COLUMNS_X + ["logit_p1"] + SIB_COLS + TC_COLS


def build_outer(split, tag, exp):
    if split == "train":
        sc = pd.read_parquet(f"cache/train/oof_{exp}.parquet", columns=["s1_id", "cand_id", "p_cal", "label", "fold"])
    else:
        sc = pd.read_parquet(f"cache/test/scores_{exp}.parquet", columns=["s1_id", "cand_id", "p_cal"])
    sc = sc.rename(columns={"p_cal": "p1"})
    p = sc["p1"].to_numpy()
    omask = ((p >= LO_OUT) & (p < LO)) | (p > HI)
    sub = sc.loc[sc["s1_id"].isin(set(sc.loc[omask, "s1_id"])), ["s1_id", "cand_id", "p1"]]
    sib = sibling_context(sub)[SIB_COLS]
    del sub
    o = sc[omask].copy()
    del sc
    o["row"] = o.index.to_numpy()
    o = o.join(sib, how="left").reset_index(drop=True)
    del sib
    keys = pd.MultiIndex.from_frame(o[["s1_id", "cand_id"]])
    feats = []
    for d, is_x in (("feat", False), ("featx", True)):
        for f in sorted(glob.glob(f"cache/{split}/{d}_{tag}/part-*.parquet")):
            x = pd.read_parquet(f)
            x = x[pd.MultiIndex.from_frame(x[["s1_id", "cand_id"]]).isin(keys)]
            feats.append(_fill_x(x, is_x))
    o = o.merge(pd.concat(feats, ignore_index=True), on=["s1_id", "cand_id"], how="left")
    o["logit_p1"] = _logit(o["p1"])
    tc = pair_features(split, o["s1_id"].to_numpy(), o["cand_id"].to_numpy())
    for c in tc.columns:
        o[c] = tc[c].to_numpy()
    return o


def _eval_frames(tag):
    folds = pd.read_parquet("cache/train/folds.parquet")
    ids = set(pd.read_parquet(f"cache/train/cand_{tag}/_s1_ids.parquet")["s1_id"])
    folds = folds[folds["s1_id"].isin(ids) & (folds["fold"] != "lockbox")]
    lab = pd.read_parquet("cache/train/labels.parquet")
    lab = lab[lab["s1_id"].isin(set(folds["s1_id"]))].rename(columns={"true_id": "id"})
    return folds, lab


def _combined_oof(exp, band, outer_rows=None, outer_p=None):
    m = pd.read_parquet(f"cache/train/oof_{exp}.parquet")
    p = m["p_cal"].to_numpy().copy()
    b = pd.read_parquet(f"cache/train/oof_band_{band}.parquet")
    p[b["row"].to_numpy()] = b["p"].to_numpy()
    if outer_rows is not None:
        p[outer_rows] = outer_p
    m["p_cal"] = p
    return m


def _sweep(m, tag):
    folds, lab = _eval_frames(tag)
    sw = DecisionSweeper(m, lab, folds["s1_id"].tolist(), folds=folds)
    g = sw.sweep()
    b = g.loc[g["macro_f0_5"].idxmax()]
    return float(b["t1"]), float(b["t2"]), sw.metrics(b["t1"], b["t2"]), sw.per_fold_f0_5(b["t1"], b["t2"])


def _crossfit(o):
    X, y, f = o[COLS].to_numpy(np.float32), o["label"].to_numpy(), o["fold"].to_numpy()
    p = np.empty(len(y))
    for k in np.unique(f):
        p[f == k] = lgb.train(PARAMS, lgb.Dataset(X[f != k], y[f != k]), ROUNDS).predict(X[f == k])
    return X, y, p


def cmd_eval(a, save=False):
    o = build_outer("train", a.tag, a.exp)
    print(f"outer rows {len(o)}: below-band {int((o.p1 < LO).sum())}, above-band {int((o.p1 > HI).sum())}; "
          f"positives {int(o.label.sum())}", flush=True)
    X, y, p = _crossfit(o)
    t1b, t2b, rb, pfb = _sweep(_combined_oof(a.exp, a.band), a.tag)
    t1, t2, r, pf = _sweep(_combined_oof(a.exp, a.band, o["row"].to_numpy(), p), a.tag)
    d = pf - pfb
    bar = 2 * pfb.std(ddof=1)
    verdict = "PASS" if d.mean() > bar and (d > 0).sum() >= 4 else "FAIL"
    print(f"band only ({a.band}): F0.5 {rb['macro_f0_5']:.5f} P {rb['macro_precision']:.4f} R {rb['macro_recall']:.4f} "
          f"singleton {rb['singleton_accuracy']:.4f}", flush=True)
    print(f"band + outer:        F0.5 {r['macro_f0_5']:.5f} P {r['macro_precision']:.4f} R {r['macro_recall']:.4f} "
          f"singleton {r['singleton_accuracy']:.4f} t1 {t1:.3f} t2 {t2:.3f}", flush=True)
    print(f"per-fold: {pf.round(5).to_dict()}", flush=True)
    print(f"KEEP-RULE vs {a.band}: delta {d.mean():+.5f}, positive folds {(d > 0).sum()}/5, bar {bar:.5f} -> {verdict}",
          flush=True)
    if save:
        name = f"{a.band}_o"
        os.makedirs(f"cache/models_{name}", exist_ok=True)
        lgb.train(PARAMS, lgb.Dataset(X, y), ROUNDS).save_model(f"cache/models_{name}/outer_lgbm.txt")
        yaml.safe_dump({"exp": name.upper(), "stage1_exp": a.exp, "band_model": a.band, "outer": [LO_OUT, LO, HI],
                        "cols": COLS, "t1": round(t1, 4), "t2": round(t2, 4),
                        "tuned_on": {"macro_f0_5": round(float(r["macro_f0_5"]), 6),
                                     "per_fold": {str(k): round(float(v), 6) for k, v in pf.items()},
                                     "keep_rule_vs_band": verdict}},
                       open(f"config/decision_{name}.yaml", "w"), sort_keys=False)
        print(f"wrote cache/models_{name}/outer_lgbm.txt, config/decision_{name}.yaml", flush=True)


def cmd_apply(a):
    """Test: start from the band model's test scores (scores_<band>.parquet, same row order as
    scores_<exp>), replace outer rows by the outer model, decide, write, (validate separately)."""
    name = f"{a.band}_o"
    cfg = yaml.safe_load(open(f"config/decision_{name}.yaml"))
    bst = lgb.Booster(model_file=f"cache/models_{name}/outer_lgbm.txt")
    o = build_outer("test", a.tag, a.exp)
    sc = pd.read_parquet(f"cache/test/scores_{a.band}.parquet", columns=["s1_id", "cand_id", "p_cal"])
    p = sc["p_cal"].to_numpy().copy()
    p[o["row"].to_numpy()] = bst.predict(o[cfg["cols"]].to_numpy(np.float32))
    sc["p_cal"] = p
    sc.to_parquet(f"cache/test/scores_{name}.parquet", index=False)
    accepted = predictions_at_threshold(sc, cfg["t1"], cfg["t2"]).rename(columns={"id": "cand_id"})
    from src.block import read_candidates
    from src.run_e4_infer import write_outputs
    cands = read_candidates("test", a.tag, ["s1_id", "cand_id"])
    xf = sorted(glob.glob(f"cache/test/candx_{a.tag}/part-*.parquet"))
    cands = pd.concat([cands] + [pd.read_parquet(f, columns=["s1_id", "cand_id"]) for f in xf], ignore_index=True)
    s1_ids = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False)["entity_id"].tolist()
    write_outputs(s1_ids, accepted, cands, a.output_dir)
    print(f"{a.output_dir}: outer rows {len(o)}; t1={cfg['t1']} t2={cfg['t2']}; predicted singleton rate "
          f"{1 - accepted['s1_id'].nunique() / len(s1_ids):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("eval", "fit", "apply"):
        p = sub.add_parser(n)
        p.add_argument("--exp", required=True); p.add_argument("--band", required=True); p.add_argument("--tag", required=True)
        if n == "apply":
            p.add_argument("--output-dir", default="output_outer")
    a = ap.parse_args()
    {"eval": lambda x: cmd_eval(x, save=False), "fit": lambda x: cmd_eval(x, save=True), "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
