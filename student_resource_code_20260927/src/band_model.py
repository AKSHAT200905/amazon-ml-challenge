"""Band model: re-score ONLY the stage-1 uncertain band (p1 in [0.02, 0.98])
with LightGBM on [60 stage-1 features, logit p1, cross-encoder logits,
cheap sibling context]. Replaces the 2-input logistic blend of src/ce_blend.py
when it wins out of fold.

Why (OOF, 26 Sep): with e5xCE, 31.6K of 37.0K false negatives and 9.1K of 10.7K
false positives are inside this band -- the band decision is the lever. A
2-number blend cannot learn WHEN to trust the CE (cross-script, garbled
names) vs the string features (typos, same address); a tree on all of them can.
Sibling context (from stage-1 OOF p of the SAME S1's other candidates):
several true copies per S1 are the norm (label fact), so a band pair whose S1
already has confident matches in that source is judged differently.

Leakage: stage-1 p and CE logits are out-of-fold; the band model is
cross-fitted by the same S1 folds; the final band model (fit on all OOF band
rows, train labels only) is applied to test band pairs (CE = mean of models).

  python -u -m src.band_model eval --tag e5s --exp e5x [--ce2]     # OOF keep-rule vs e5xce
  python -u -m src.band_model fit  --tag e5s --exp e5x [--ce2]     # final model + decision yaml
  python -u -m src.band_model apply --tag e5 --exp e5x [--ce2] --output-dir output_band
"""
import argparse
import glob
import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.decide import DecisionSweeper, predictions_at_threshold
from src.run_e5 import FEATURE_COLUMNS_X, _fill_x

LO, HI = 0.02, 0.98
SIB_COLS = ["n_conf_s1", "n_conf_src", "max_other_p1", "max_other_p1_src", "rank_p1_s1", "n_cands_s1"]
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 100,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "num_threads": 2, "verbosity": -1}
ROUNDS = 600


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def sibling_context(sc: pd.DataFrame) -> pd.DataFrame:
    """sc: s1_id, cand_id, p1 for ALL candidates. Cheap groupby features."""
    src = sc["cand_id"].str[:2].to_numpy()
    s1 = pd.factorize(sc["s1_id"])[0]
    ss = pd.factorize(pd.Series(s1).astype(str) + src)[0]
    p = sc["p1"].to_numpy()
    conf = (p > HI).astype(np.int32)
    ps = pd.Series(p)
    out = pd.DataFrame(index=sc.index)
    out["n_conf_s1"] = pd.Series(conf).groupby(s1).transform("sum").to_numpy() - conf
    out["n_conf_src"] = pd.Series(conf).groupby(ss).transform("sum").to_numpy() - conf
    for name, g in (("max_other_p1", s1), ("max_other_p1_src", ss)):
        top1 = ps.groupby(g).transform("max").to_numpy()
        # second best: max after masking one occurrence of the max
        is_top = p == top1
        first = is_top & (pd.Series(is_top.astype(int)).groupby(g).cumsum().to_numpy() == 1)
        top2 = ps.where(~first).groupby(g).transform("max").to_numpy()
        out[name] = np.where(first, top2, top1)
    out["rank_p1_s1"] = ps.groupby(s1).rank(ascending=False, method="min").to_numpy()
    out["n_cands_s1"] = pd.Series(np.ones(len(p))).groupby(s1).transform("sum").to_numpy()
    # best OTHER candidate of the same S1 (for sibling-similarity features)
    n = len(p)
    order = np.lexsort((-p, s1))
    first = np.r_[True, s1[order][1:] != s1[order][:-1]] if n else np.zeros(0, bool)
    starts = np.flatnonzero(first)
    gid = np.empty(n, np.int64); gid[order] = np.cumsum(first) - 1
    best = order[starts]
    has2 = np.r_[np.diff(starts) > 1, (n - starts[-1]) > 1] if n else np.zeros(0, bool)
    second = np.where(has2, order[np.minimum(starts + 1, n - 1)], -1)
    b, sec = best[gid], second[gid]
    sib = np.where(np.arange(n) == b, sec, b)
    ok = sib >= 0
    cand = sc["cand_id"].to_numpy()
    out["sib_cand"] = np.where(ok, cand[np.maximum(sib, 0)], None)
    out["sib_p1"] = np.where(ok, p[np.maximum(sib, 0)], np.nan)
    out["_s1code"] = s1
    return out


def build_band(split, tag, exp, ce2, ce3=False, sib2=False, tc=False):
    """Band rows with features, p1, CE logits and sibling context."""
    if split == "train":
        sc = pd.read_parquet(f"cache/train/oof_{exp}.parquet", columns=["s1_id", "cand_id", "p_cal", "label", "fold"])
    else:
        sc = pd.read_parquet(f"cache/test/scores_{exp}.parquet", columns=["s1_id", "cand_id", "p_cal"])
    sc = sc.rename(columns={"p_cal": "p1"})          # RangeIndex = row position in the scores file
    bmask = ((sc["p1"] >= LO) & (sc["p1"] <= HI)).to_numpy()
    sub = sc.loc[sc["s1_id"].isin(set(sc.loc[bmask, "s1_id"])), ["s1_id", "cand_id", "p1"]]
    sib = sibling_context(sub)                        # indexed like `sub` -> positional join, no key merge
    cent = _confident_centroids(split, sub, sib["_s1code"].to_numpy()) if sib2 else None
    del sub
    band = sc[bmask].copy()
    del sc
    band["row"] = band.index.to_numpy()
    band = band.join(sib, how="left").reset_index(drop=True)
    del sib
    groups = ([("ce_ab", ("A", "B"))] + ([("ce_ab2", ("A2", "B2"))] if ce2 else [])
              + ([("ce_ab3", ("A3", "B3"))] if ce3 else []))
    for col, gs in groups:
        parts = [pd.read_parquet(f"cache/{split}/ce_scores_{tag}_{g}.parquet") for g in gs]
        if split == "train":        # each pair scored by exactly one (out-of-fold) model
            ce = pd.concat(parts).rename(columns={"ce_logit": col})
        else:                       # test: mean of the two models
            ce = parts[0].merge(parts[1], on=["s1_id", "cand_id"], suffixes=("_a", "_b"))
            ce[col] = (ce["ce_logit_a"] + ce["ce_logit_b"]) / 2
            ce = ce[["s1_id", "cand_id", col]]
        band = band.merge(ce, on=["s1_id", "cand_id"], how="left")
    keys = pd.MultiIndex.from_frame(band[["s1_id", "cand_id"]])
    feats = []
    for d, is_x in (("feat", False), ("featx", True)):
        for f in sorted(glob.glob(f"cache/{split}/{d}_{tag}/part-*.parquet")):
            x = pd.read_parquet(f)
            x = x[pd.MultiIndex.from_frame(x[["s1_id", "cand_id"]]).isin(keys)]
            feats.append(_fill_x(x, is_x))
    band = band.merge(pd.concat(feats, ignore_index=True), on=["s1_id", "cand_id"], how="left")
    band["logit_p1"] = _logit(band["p1"])
    if sib2:
        band = _sibling_similarity(split, band, cent)
    if tc:   # target-side competition over the whole split (src/target_comp.py)
        from src.target_comp import pair_features
        f = pair_features(split, band["s1_id"].to_numpy(), band["cand_id"].to_numpy())
        for c in f.columns:
            band[c] = f[c].to_numpy()
    return band.drop(columns=["sib_cand", "_s1code"], errors="ignore")


SIB2_COLS = ["sib_p1", "sib_emb_name_cos", "sib_emb_addr_cos", "sib_name_tsr", "sib_addr_tsr",
             "cent_emb_name_cos", "cent_emb_addr_cos"]


def _rec_index(split):
    rec = pd.read_parquet(f"cache/{split}/records.parquet", columns=["entity_id", "name_ascii", "addr_ascii"])
    return pd.Index(rec["entity_id"].to_numpy()), rec["name_ascii"].fillna("").to_numpy(object), \
        rec["addr_ascii"].fillna("").to_numpy(object)


def _confident_centroids(split, sub, s1code):
    """Per S1: sum of name/addr embeddings of its CONFIDENT candidates
    (p1 > HI). Band rows are never confident, so no self-removal is needed."""
    conf = (sub["p1"].to_numpy() > HI)
    if not conf.any():
        return None
    idx, _, _ = _rec_index(split)
    r = idx.get_indexer(sub["cand_id"].to_numpy()[conf])
    en = np.load(f"cache/{split}/emb/name_pca128.npy", mmap_mode="r")
    ea = np.load(f"cache/{split}/emb/addr_pca128.npy", mmap_mode="r")
    k = s1code.max() + 1
    cn = np.zeros((k, en.shape[1]), np.float32); ca = np.zeros((k, ea.shape[1]), np.float32)
    np.add.at(cn, s1code[conf], np.asarray(en[r], np.float32))
    np.add.at(ca, s1code[conf], np.asarray(ea[r], np.float32))
    return cn, ca


def _sibling_similarity(split, band, cent):
    """Noise pattern: garbled / renamed / cross-script copy of an entity whose
    other copies are already confidently matched -- judge the candidate
    against those copies, not only against the S1 record."""
    from rapidfuzz import fuzz, process
    from src import CPU_BUDGET
    idx, names, addrs = _rec_index(split)
    en = np.load(f"cache/{split}/emb/name_pca128.npy", mmap_mode="r")
    ea = np.load(f"cache/{split}/emb/addr_pca128.npy", mmap_mode="r")
    ic = idx.get_indexer(band["cand_id"].to_numpy())
    ok = band["sib_cand"].notna().to_numpy().copy()   # to_numpy() can be a read-only view
    isb = np.full(len(band), -1)
    isb[ok] = idx.get_indexer(band.loc[ok, "sib_cand"].to_numpy())
    ok &= isb >= 0
    vn, va = np.asarray(en[ic], np.float32), np.asarray(ea[ic], np.float32)
    band["sib_emb_name_cos"] = np.where(ok, np.einsum("ij,ij->i", vn, np.asarray(en[np.maximum(isb, 0)], np.float32)), np.nan)
    band["sib_emb_addr_cos"] = np.where(ok, np.einsum("ij,ij->i", va, np.asarray(ea[np.maximum(isb, 0)], np.float32)), np.nan)
    j = np.maximum(isb, 0)
    band["sib_name_tsr"] = np.where(ok, process.cpdist(names[ic].tolist(), names[j].tolist(), scorer=fuzz.token_set_ratio,
                                                       workers=CPU_BUDGET, dtype=np.float32) / 100, np.nan)
    band["sib_addr_tsr"] = np.where(ok, process.cpdist(addrs[ic].tolist(), addrs[j].tolist(), scorer=fuzz.token_set_ratio,
                                                       workers=CPU_BUDGET, dtype=np.float32) / 100, np.nan)
    if cent is None:
        band["cent_emb_name_cos"] = np.nan; band["cent_emb_addr_cos"] = np.nan
    else:
        code = band["_s1code"].to_numpy().astype(np.int64)
        for nm, v, c in (("name", vn, cent[0]), ("addr", va, cent[1])):
            cc = c[code]
            nr = np.linalg.norm(cc, axis=1)
            band[f"cent_emb_{nm}_cos"] = np.where(nr > 0, np.einsum("ij,ij->i", v, cc) / np.maximum(nr, 1e-6), np.nan)
    return band


def _cols(ce2, ce3=False, sib2=False, tc=False):
    from src.target_comp import TC_COLS
    return (FEATURE_COLUMNS_X + ["logit_p1", "ce_ab"] + (["ce_ab2"] if ce2 else []) + (["ce_ab3"] if ce3 else [])
            + SIB_COLS + (SIB2_COLS if sib2 else []) + (TC_COLS if tc else []))


def _name(exp, a):
    return f"{exp}band{'2' if a.ce2 else ''}{'3' if getattr(a, 'ce3', False) else ''}{'s' if getattr(a, 'sib2', False) else ''}{'t' if getattr(a, 'tc', False) else ''}"


def _replace_and_sweep(exp, band_p, rows, tag):
    m = pd.read_parquet(f"cache/train/oof_{exp}.parquet")
    p = m["p_cal"].to_numpy().copy()
    p[rows] = band_p                                   # positional: rows are indices into this same file
    m["p_cal"] = p
    folds = pd.read_parquet("cache/train/folds.parquet")
    ids = set(pd.read_parquet(f"cache/train/cand_{tag}/_s1_ids.parquet")["s1_id"])
    folds = folds[folds["s1_id"].isin(ids) & (folds["fold"] != "lockbox")]
    lab = pd.read_parquet("cache/train/labels.parquet")
    lab = lab[lab["s1_id"].isin(set(folds["s1_id"]))].rename(columns={"true_id": "id"})
    sw = DecisionSweeper(m, lab, folds["s1_id"].tolist(), folds=folds)
    g = sw.sweep()
    b = g.loc[g["macro_f0_5"].idxmax()]
    return float(b["t1"]), float(b["t2"]), sw.metrics(b["t1"], b["t2"]), sw.per_fold_f0_5(b["t1"], b["t2"])


def cmd_eval(a):
    band = build_band("train", a.tag, a.exp, a.ce2, a.ce3, a.sib2, a.tc)
    cols = _cols(a.ce2, a.ce3, a.sib2, a.tc)
    X, y, f = band[cols].to_numpy(np.float32), band["label"].to_numpy(), band["fold"].to_numpy()
    p = np.empty(len(y))
    for k in np.unique(f):
        bst = lgb.train(PARAMS, lgb.Dataset(X[f != k], y[f != k]), ROUNDS)
        p[f == k] = bst.predict(X[f == k])
    from sklearn.metrics import roc_auc_score
    print(f"band rows {len(y)}; AUC band model {roc_auc_score(y, p):.4f} | CE {roc_auc_score(y, band['ce_ab']):.4f} "
          f"| p1 {roc_auc_score(y, band['p1']):.4f}", flush=True)
    t1, t2, r, pf = _replace_and_sweep(a.exp, p, band["row"].to_numpy(), a.tag)
    base = pd.read_parquet(f"cache/train/oof_{a.exp}ce.parquet")  # e5xce OOF (incumbent)
    cfg = yaml.safe_load(open(f"config/decision_{a.exp}ce.yaml"))
    folds = pd.read_parquet("cache/train/folds.parquet")
    ids = set(pd.read_parquet(f"cache/train/cand_{a.tag}/_s1_ids.parquet")["s1_id"])
    folds = folds[folds["s1_id"].isin(ids) & (folds["fold"] != "lockbox")]
    lab = pd.read_parquet("cache/train/labels.parquet")
    lab = lab[lab["s1_id"].isin(set(folds["s1_id"]))].rename(columns={"true_id": "id"})
    bpf = DecisionSweeper(base, lab, folds["s1_id"].tolist(), folds=folds).per_fold_f0_5(cfg["t1"], cfg["t2"])
    d = pf - bpf
    bar = 2 * bpf.std(ddof=1)
    print(f"band model{' +CE2' if a.ce2 else ''}: F0.5 {r['macro_f0_5']:.5f} P {r['macro_precision']:.4f} "
          f"R {r['macro_recall']:.4f} singleton {r['singleton_accuracy']:.4f} t1 {t1:.3f} t2 {t2:.3f}", flush=True)
    print(f"KEEP-RULE vs e5xce ({bpf.mean():.5f}): delta {d.mean():+.5f}, positive folds {(d > 0).sum()}/5, "
          f"bar {bar:.5f} -> {'PASS' if d.mean() > bar and (d > 0).sum() >= 4 else 'FAIL'}", flush=True)


def cmd_fit(a):
    band = build_band("train", a.tag, a.exp, a.ce2, a.ce3, a.sib2, a.tc)
    cols = _cols(a.ce2, a.ce3, a.sib2, a.tc)
    X, y, f = band[cols].to_numpy(np.float32), band["label"].to_numpy(), band["fold"].to_numpy()
    p = np.empty(len(y))
    for k in np.unique(f):
        p[f == k] = lgb.train(PARAMS, lgb.Dataset(X[f != k], y[f != k]), ROUNDS).predict(X[f == k])
    t1, t2, r, pf = _replace_and_sweep(a.exp, p, band["row"].to_numpy(), a.tag)
    print(f"per-fold F0.5: {pf.round(5).to_dict()}", flush=True)
    name = _name(a.exp, a)
    # cross-fitted band predictions by row of oof_<exp> (for combining with other rescoring layers)
    pd.DataFrame({"row": band["row"].to_numpy(), "p": p}).to_parquet(f"cache/train/oof_band_{name}.parquet", index=False)
    os.makedirs(f"cache/models_{name}", exist_ok=True)
    lgb.train(PARAMS, lgb.Dataset(X, y), ROUNDS).save_model(f"cache/models_{name}/band_lgbm.txt")
    yaml.safe_dump({"exp": name.upper(), "stage1_exp": a.exp, "band": [LO, HI], "ce2": bool(a.ce2),
                    "ce3": bool(a.ce3), "sib2": bool(a.sib2), "tc": bool(a.tc), "cols": cols,
                    "t1": round(t1, 4), "t2": round(t2, 4),
                    "tuned_on": {"macro_f0_5": round(float(r["macro_f0_5"]), 6),
                                 "fold_std": round(float(pf.std(ddof=1)), 6),
                                 "per_fold": {str(k): round(float(v), 6) for k, v in pf.items()}}},
                   open(f"config/decision_{name}.yaml", "w"), sort_keys=False)
    print(f"wrote cache/models_{name}/band_lgbm.txt, config/decision_{name}.yaml; OOF F0.5 {r['macro_f0_5']:.5f}", flush=True)


def cmd_apply(a):
    name = _name(a.exp, a)
    cfg = yaml.safe_load(open(f"config/decision_{name}.yaml"))
    bst = lgb.Booster(model_file=f"cache/models_{name}/band_lgbm.txt")
    band = build_band("test", a.tag, a.exp, a.ce2, a.ce3, a.sib2, a.tc)
    if band[[c for c in cfg["cols"] if c.startswith("ce_")]].isna().any().any():
        raise SystemExit("band pairs without CE scores -- rerun cross_encoder score")
    bp = bst.predict(band[cfg["cols"]].to_numpy(np.float32))
    sc = pd.read_parquet(f"cache/test/scores_{a.exp}.parquet", columns=["s1_id", "cand_id", "p_cal"])
    p = sc["p_cal"].to_numpy().copy()
    p[band["row"].to_numpy()] = bp
    sc["p_cal"] = p
    hit = np.zeros(len(sc), bool); hit[band["row"].to_numpy()] = True
    sc.to_parquet(f"cache/test/scores_{name}.parquet", index=False)
    accepted = predictions_at_threshold(sc, cfg["t1"], cfg["t2"]).rename(columns={"id": "cand_id"})
    from src.block import read_candidates
    from src.run_e4_infer import write_outputs
    cands = read_candidates("test", a.tag, ["s1_id", "cand_id"])
    xf = sorted(glob.glob(f"cache/test/candx_{a.tag}/part-*.parquet"))
    cands = pd.concat([cands] + [pd.read_parquet(f, columns=["s1_id", "cand_id"]) for f in xf], ignore_index=True)
    s1_ids = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False)["entity_id"].tolist()
    write_outputs(s1_ids, accepted, cands, a.output_dir)
    print(f"{a.output_dir}: band {int(hit.sum())} pairs; t1={cfg['t1']} t2={cfg['t2']}; predicted singleton rate "
          f"{1 - accepted['s1_id'].nunique() / len(s1_ids):.4f}; mean set {len(accepted) / len(s1_ids):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("eval", "fit", "apply"):
        p = sub.add_parser(n)
        p.add_argument("--tag", required=True); p.add_argument("--exp", required=True)
        p.add_argument("--ce2", action="store_true")
        p.add_argument("--ce3", action="store_true")
        p.add_argument("--sib2", action="store_true", help="sibling-similarity features")
        p.add_argument("--tc", action="store_true", help="target-side competition features")
        if n == "apply":
            p.add_argument("--output-dir", default="output_band")
    a = ap.parse_args()
    {"eval": cmd_eval, "fit": cmd_fit, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
