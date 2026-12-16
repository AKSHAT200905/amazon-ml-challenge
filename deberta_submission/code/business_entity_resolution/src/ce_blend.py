"""Cross-encoder blend on the stage-1 uncertain band (exp e5x -> e5xce).

OOF evidence (26 Sep, 300K S1 / 552K band pairs): inside p1 in [0.02, 0.98]
the mDeBERTa cross-encoder has AUC 0.9724 vs 0.9236 for stage-1 p; replacing
p1 by a cross-fitted logistic blend of [logit(p1), ce_logit] in the band lifts
macro F0.5 0.9586 -> 0.9750 (5/5 folds, +0.0153..+0.0172).

Leakage: train CE logits are out-of-fold (group A scores folds 3,4; B scores
0,1,2); the OOF blend here is cross-fitted by fold; the FINAL blend is fit on
all OOF band pairs (train labels only) and applied to test, where the CE logit
is the mean of models A and B (GUIDELINES.md sec.3 rules 5, 8).

  python -u -m src.ce_blend fit --exp e5x --tag e5s            # OOF check + final blend + thresholds
  python -u -m src.ce_blend apply --exp e5x --tag e5 [--output-dir output]
     (needs cache/test/scores_e5x.parquet and cache/test/ce_scores_e5_{A,B}.parquet)
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from src.decide import DecisionSweeper, predictions_at_threshold

LO, HI = 0.02, 0.98


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cmd_fit(a):
    exp2 = f"{a.exp}ce"
    oof = pd.read_parquet(f"cache/train/oof_{a.exp}.parquet")
    ce = pd.concat([pd.read_parquet(f"cache/train/ce_scores_{a.tag}_{g}.parquet") for g in "AB"])
    m = oof.merge(ce, on=["s1_id", "cand_id"], how="left")
    band = m["ce_logit"].notna().to_numpy()
    X = np.c_[_logit(m.loc[band, "p_cal"]), m.loc[band, "ce_logit"]]
    y = m.loc[band, "label"].to_numpy()
    f = m.loc[band, "fold"].to_numpy()
    pb = np.empty(len(y))
    for k in np.unique(f):
        pb[f == k] = LogisticRegression(C=1.0).fit(X[f != k], y[f != k]).predict_proba(X[f == k])[:, 1]
    final = LogisticRegression(C=1.0).fit(X, y)
    new = m[["s1_id", "cand_id", "fold", "label"]].copy()
    new["p_cal"] = m["p_cal"].to_numpy()
    new.loc[band, "p_cal"] = pb

    folds = pd.read_parquet("cache/train/folds.parquet")
    ids = set(pd.read_parquet(f"cache/train/cand_{a.tag}/_s1_ids.parquet")["s1_id"])
    folds = folds[folds["s1_id"].isin(ids) & (folds["fold"] != "lockbox")]
    lab = pd.read_parquet("cache/train/labels.parquet")
    lab = lab[lab["s1_id"].isin(set(folds["s1_id"]))].rename(columns={"true_id": "id"})
    res = {}
    for name, d in (("base", m), ("blend", new)):
        sw = DecisionSweeper(d, lab, folds["s1_id"].tolist(), folds=folds)
        g = sw.sweep()
        b = g.loc[g["macro_f0_5"].idxmax()]
        res[name] = (float(b["t1"]), float(b["t2"]), sw.metrics(b["t1"], b["t2"]), sw.per_fold_f0_5(b["t1"], b["t2"]))
        r = res[name][2]
        print(f"{name:6s} F0.5 {r['macro_f0_5']:.5f} P {r['macro_precision']:.4f} R {r['macro_recall']:.4f} "
              f"singleton {r['singleton_accuracy']:.4f} t1 {b['t1']:.3f} t2 {b['t2']:.3f}", flush=True)
    d = res["blend"][3] - res["base"][3]
    bar = 2 * res["base"][3].std(ddof=1)
    verdict = "PASS" if d.mean() > bar and (d > 0).sum() >= 4 else "FAIL"
    print(f"KEEP-RULE: delta {d.mean():+.5f}, positive folds {(d > 0).sum()}/5, bar {bar:.5f} -> {verdict}", flush=True)

    os.makedirs(f"cache/models_{exp2}", exist_ok=True)
    pickle.dump(final, open(f"cache/models_{exp2}/blend_lr.pkl", "wb"))
    new.to_parquet(f"cache/train/oof_{exp2}.parquet", index=False)
    t1, t2, r, pf = res["blend"]
    cfg = {"exp": exp2.upper(), "stage1_exp": a.exp, "band": [LO, HI], "t1": round(t1, 4), "t2": round(t2, 4),
           "blend_coef": [float(x) for x in final.coef_.ravel()], "blend_intercept": float(final.intercept_[0]),
           "gate_enabled": False, "exclusivity_enabled": False,
           "tuned_on": {"oof_file": f"cache/train/oof_{exp2}.parquet", "macro_f0_5": round(float(r["macro_f0_5"]), 6),
                        "fold_std": round(float(pf.std(ddof=1)), 6), "keep_rule_vs_stage1": verdict}}
    yaml.safe_dump(cfg, open(f"config/decision_{exp2}.yaml", "w"), sort_keys=False)
    print(f"wrote config/decision_{exp2}.yaml and cache/models_{exp2}/blend_lr.pkl", flush=True)


def cmd_apply(a):
    exp2 = f"{a.exp}ce"
    cfg = yaml.safe_load(open(f"config/decision_{exp2}.yaml"))
    lr = pickle.load(open(f"cache/models_{exp2}/blend_lr.pkl", "rb"))
    sc = pd.read_parquet(f"cache/test/scores_{a.exp}.parquet", columns=["s1_id", "cand_id", "p_cal"])
    ce = [pd.read_parquet(f"cache/test/ce_scores_{a.tag}_{g}.parquet") for g in "AB"]
    ce = ce[0].merge(ce[1], on=["s1_id", "cand_id"], suffixes=("_a", "_b"))
    ce["ce_logit"] = (ce["ce_logit_a"] + ce["ce_logit_b"]) / 2
    m = sc.merge(ce[["s1_id", "cand_id", "ce_logit"]], on=["s1_id", "cand_id"], how="left")
    band = m["ce_logit"].notna().to_numpy()
    in_range = ((m["p_cal"] >= LO) & (m["p_cal"] <= HI)).to_numpy()
    if (in_range & ~band).any():
        raise SystemExit(f"{int((in_range & ~band).sum())} band pairs have no CE score -- rerun cross_encoder score")
    X = np.c_[_logit(m.loc[band, "p_cal"]), m.loc[band, "ce_logit"]]
    m.loc[band, "p_cal"] = lr.predict_proba(X)[:, 1]
    m[["s1_id", "cand_id", "p_cal"]].to_parquet(f"cache/test/scores_{exp2}.parquet", index=False)
    accepted = predictions_at_threshold(m, cfg["t1"], cfg["t2"]).rename(columns={"id": "cand_id"})
    from src.block import read_candidates
    from src.run_e4_infer import write_outputs
    cands = read_candidates("test", a.tag, ["s1_id", "cand_id"])
    xf = sorted(glob.glob(f"cache/test/candx_{a.tag}/part-*.parquet"))
    cands = pd.concat([cands] + [pd.read_parquet(f, columns=["s1_id", "cand_id"]) for f in xf], ignore_index=True)
    s1_ids = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False)["entity_id"].tolist()
    write_outputs(s1_ids, accepted, cands, a.output_dir)
    print(f"{a.output_dir}: {len(s1_ids)} S1, band pairs {int(band.sum())}, t1={cfg['t1']} t2={cfg['t2']}, "
          f"predicted singleton rate {1 - accepted['s1_id'].nunique() / len(s1_ids):.4f}, "
          f"mean set size {len(accepted) / len(s1_ids):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--exp", required=True); f.add_argument("--tag", required=True)
    p = sub.add_parser("apply"); p.add_argument("--exp", required=True); p.add_argument("--tag", required=True)
    p.add_argument("--output-dir", default="output")
    a = ap.parse_args()
    {"fit": cmd_fit, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
