"""Stage 2: re-score every candidate with its SIBLINGS in view.

Data fact (labels, 2026-09-26): ~half of matched S1 have 2+ true targets in the
SAME source, 85% have targets in both S2 and S3 -- several noisy copies of one
business. Stage 1 judges each candidate against the S1 record alone, so a copy
with a garbled / DBA / cross-script name ('Zephtavo', 8134 Mccrory Ln) is weak
evidence on its own but clearly belongs with the confirmed copies. Stage 2 adds,
per candidate: stage-1 calibrated p, its rank / margin among the S1's
candidates, how many strong siblings exist, and its similarity (e5 name/addr
cosine, token-set ratios) to the strongest OTHER candidate and to the
p-weighted centroid of the strong siblings.

Leakage (GUIDELINES.md sec.3 rules 5, 8): train stage-1 p are the cross-fitted
out-of-fold p_cal from src.run_e5 train; stage 2 is trained 5-fold on the SAME
S1 folds, so every stage-2 OOF score comes from models that never saw that
S1's labels. Test stage-1 p = the final-calibrated mean of the 5 stage-1 fold
models, exactly what src.run_e5 infer uses.

  python -u -m src.stage2 features --split train --tag e5s --exp e5
  python -u -m src.stage2 train --tag e5s --exp e5 --exp2 e6
  python -u -m src.stage2 features --split test --tag e5 --exp e5
  python -u -m src.stage2 infer --tag e5 --exp e5 --exp2 e6 [--output-dir output_e6]

Per-part outputs in cache/{split}/sib_{tag}/ (resumable, crash-safe).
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
from rapidfuzz import fuzz, process

from src import CPU_BUDGET
from src.decide import DecisionSweeper, predictions_at_threshold
from src.features_v2 import FEATURE_COLUMNS_V2
from src.manifest import write_manifest
from src.model import oof_scores_lgbm_lean
from src.run_e4 import label_features
from src.run_e4_infer import write_outputs
from src.validate_local import bulk_entity_metrics, macro_metrics

STRONG = 0.5
SIB_COLUMNS = [
    "p1", "p1_rank_s1", "p1_rank_src", "p1_gap_to_best", "p1_max_other_same_src", "p1_max_other_src",
    "n_strong_same_src", "n_strong_other_src", "p1_sum_others",
    "top_sib_p", "top_sib_same_src", "top_sib_emb_name_cos", "top_sib_emb_addr_cos",
    "top_sib_name_tsr", "top_sib_addr_tsr",
    "cent_emb_name_cos", "cent_emb_addr_cos",
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class SibContext:
    def __init__(self, split):
        rec = pd.read_parquet(f"cache/{split}/records.parquet", columns=["entity_id", "name_ascii", "addr_ascii"])
        self.row = pd.Index(rec["entity_id"].to_numpy())
        self.name = rec["name_ascii"].fillna("").to_numpy(dtype=object)
        self.addr = rec["addr_ascii"].fillna("").to_numpy(dtype=object)
        self.emb_name = np.load(f"cache/{split}/emb/name_pca128.npy", mmap_mode="r")
        self.emb_addr = np.load(f"cache/{split}/emb/addr_pca128.npy", mmap_mode="r")


def _second_best_excl_self(p, grp):
    """Per row: max p among the OTHER rows of its group (NaN if none)."""
    s = pd.Series(p)
    g = s.groupby(grp)
    top1 = g.transform("max").to_numpy()
    # second best = max after removing ONE occurrence of the max
    is_top = (s.to_numpy() == top1)
    first_top = is_top & ~pd.Series(is_top).groupby(grp).cumsum().gt(1).to_numpy()
    s2 = s.where(~first_top)
    top2 = s2.groupby(grp).transform("max").to_numpy()
    return np.where(first_top, top2, top1)


def sibling_features(c: pd.DataFrame, ctx: SibContext) -> pd.DataFrame:
    """c: s1_id, cand_id, target_source, p1 -- whole S1 groups only."""
    c = c.reset_index(drop=True)
    p = c["p1"].to_numpy(np.float64)
    s1 = c["s1_id"].to_numpy()
    src = c["target_source"].to_numpy()
    g_s1 = pd.factorize(s1)[0]
    g_src = pd.factorize(pd.Series(s1).astype(str) + "|" + pd.Series(src).astype(str))[0]
    f = {"p1": p}
    ps = pd.Series(p)
    f["p1_rank_s1"] = ps.groupby(g_s1).rank(ascending=False, method="min").to_numpy()
    f["p1_rank_src"] = ps.groupby(g_src).rank(ascending=False, method="min").to_numpy()
    f["p1_gap_to_best"] = ps.groupby(g_s1).transform("max").to_numpy() - p
    f["p1_max_other_same_src"] = _second_best_excl_self(p, g_src)
    # max p in the other source of the same S1
    src_max = ps.groupby(g_src).max()
    key_of = pd.Series(g_src, index=pd.Series(s1).astype(str) + "|" + pd.Series(src).astype(str)).groupby(level=0).first()
    other_keys = (pd.Series(s1).astype(str) + "|" + pd.Series(np.where(src == "S2", "S3", "S2")).astype(str))
    f["p1_max_other_src"] = src_max.reindex(key_of.reindex(other_keys).to_numpy()).to_numpy()
    strong = (p >= STRONG).astype(np.float64)
    st = pd.Series(strong)
    f["n_strong_same_src"] = st.groupby(g_src).transform("sum").to_numpy() - strong
    n_strong_s1 = st.groupby(g_s1).transform("sum").to_numpy() - strong
    f["n_strong_other_src"] = n_strong_s1 - f["n_strong_same_src"]
    f["p1_sum_others"] = ps.groupby(g_s1).transform("sum").to_numpy() - p

    # Top OTHER candidate of the same S1 (the best sibling).
    order = np.lexsort((-p, g_s1))              # by S1, p desc
    first = np.ones(len(c), bool)
    first[1:] = g_s1[order][1:] != g_s1[order][:-1]
    best_row = np.empty(len(c), np.int64)
    second_row = np.full(len(c), -1, np.int64)
    grp_start = np.flatnonzero(first)
    grp_id = np.cumsum(first) - 1
    best_of_grp = order[grp_start]
    has2 = np.append(np.diff(grp_start) > 1, (len(c) - grp_start[-1]) > 1) if len(grp_start) else np.array([], bool)
    second_of_grp = np.where(has2, order[np.minimum(grp_start + 1, len(c) - 1)], -1)
    best_row[order] = best_of_grp[grp_id]
    second_row[order] = second_of_grp[grp_id]
    sib = np.where(np.arange(len(c)) == best_row, second_row, best_row)
    ok = sib >= 0
    f["top_sib_p"] = np.where(ok, p[np.maximum(sib, 0)], np.nan)
    f["top_sib_same_src"] = np.where(ok, (src[np.maximum(sib, 0)] == src).astype(float), np.nan)

    ic = ctx.row.get_indexer(c["cand_id"].to_numpy())
    if (ic < 0).any():
        raise ValueError("candidate id not in records")
    isib = ic[np.maximum(sib, 0)]
    en = np.asarray(ctx.emb_name[ic], dtype=np.float32)
    ea = np.asarray(ctx.emb_addr[ic], dtype=np.float32)
    f["top_sib_emb_name_cos"] = np.where(ok, np.einsum("ij,ij->i", en, np.asarray(ctx.emb_name[isib], np.float32)), np.nan)
    f["top_sib_emb_addr_cos"] = np.where(ok, np.einsum("ij,ij->i", ea, np.asarray(ctx.emb_addr[isib], np.float32)), np.nan)
    na, nb = ctx.name[ic].tolist(), ctx.name[isib].tolist()
    aa, ab = ctx.addr[ic].tolist(), ctx.addr[isib].tolist()
    f["top_sib_name_tsr"] = np.where(ok, process.cpdist(na, nb, scorer=fuzz.token_set_ratio, workers=CPU_BUDGET,
                                                        dtype=np.float32) / 100, np.nan)
    f["top_sib_addr_tsr"] = np.where(ok, process.cpdist(aa, ab, scorer=fuzz.token_set_ratio, workers=CPU_BUDGET,
                                                        dtype=np.float32) / 100, np.nan)

    # p-weighted centroid of the STRONG siblings (self removed).
    w = p * strong
    for nm, e in (("name", en), ("addr", ea)):
        tot = np.zeros((g_s1.max() + 1, e.shape[1]), np.float32)
        np.add.at(tot, g_s1, e * w[:, None].astype(np.float32))
        cen = tot[g_s1] - e * w[:, None].astype(np.float32)
        wsum = pd.Series(w).groupby(g_s1).transform("sum").to_numpy() - w
        norm = np.linalg.norm(cen, axis=1)
        f[f"cent_emb_{nm}_cos"] = np.where((wsum > 0) & (norm > 0), np.einsum("ij,ij->i", e, cen) / np.maximum(norm, 1e-6), np.nan)

    out = pd.DataFrame({"s1_id": s1, "cand_id": c["cand_id"].to_numpy()})
    for k in SIB_COLUMNS:
        out[k] = np.asarray(f[k], dtype=np.float32)
    return out


def _p1_train(exp):
    oof = pd.read_parquet(f"cache/train/oof_{exp}.parquet", columns=["s1_id", "cand_id", "p_cal"])
    return oof.rename(columns={"p_cal": "p1"})


def _p1_test(exp):
    sc = pd.read_parquet(f"cache/test/scores_{exp}.parquet", columns=["s1_id", "cand_id", "p_cal"])
    return sc.rename(columns={"p_cal": "p1"})


def cmd_features(a):
    parts = sorted(glob.glob(f"cache/{a.split}/cand_{a.tag}/part-*.parquet"))
    out_dir = f"cache/{a.split}/sib_{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    todo = [p for p in parts if not os.path.exists(f"{out_dir}/{os.path.basename(p)}")]
    log(f"{len(todo)}/{len(parts)} parts to do")
    if not todo:
        return
    p1 = _p1_train(a.exp) if a.split == "train" else _p1_test(a.exp)
    p1 = p1.set_index(["s1_id", "cand_id"])["p1"]
    ctx = SibContext(a.split)
    for path in todo:
        t0 = time.time()
        c = pd.read_parquet(path, columns=["s1_id", "cand_id", "target_source"])
        c["p1"] = p1.reindex(pd.MultiIndex.from_frame(c[["s1_id", "cand_id"]])).to_numpy()
        c = c[c["p1"].notna()]          # train: lockbox S1 have no OOF p -> not used
        outs = []
        # sub-chunks on S1 boundaries keep the float32 gathers small
        s1_codes = pd.factorize(c["s1_id"])[0]
        bounds = np.searchsorted(s1_codes, np.arange(0, s1_codes.max() + 2, 20000)) if len(c) else [0]
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            if hi > lo:
                outs.append(sibling_features(c.iloc[lo:hi], ctx))
        out = pd.concat(outs, ignore_index=True) if outs else pd.DataFrame(columns=["s1_id", "cand_id"] + SIB_COLUMNS)
        out.to_parquet(f"{out_dir}/{os.path.basename(path)}.tmp", index=False)
        os.replace(f"{out_dir}/{os.path.basename(path)}.tmp", f"{out_dir}/{os.path.basename(path)}")
        log(f"  {os.path.basename(path)}: {len(out)} rows in {time.time()-t0:.0f}s")


def _load_joined(split, tag, ids=None):
    out = []
    for f in sorted(glob.glob(f"cache/{split}/feat_{tag}/part-*.parquet")):
        a = pd.read_parquet(f)
        b = pd.read_parquet(f"cache/{split}/sib_{tag}/{os.path.basename(f)}")
        if ids is not None:
            a = a[a["s1_id"].isin(ids)]
        out.append(a.merge(b, on=["s1_id", "cand_id"], how="inner"))
    return pd.concat(out, ignore_index=True)


def cmd_train(a):
    t_start = time.time()
    model_dir = f"cache/models_{a.exp2}"
    os.makedirs(model_dir, exist_ok=True)
    folds_all = pd.read_parquet("cache/train/folds.parquet")
    sample = set(pd.read_parquet(f"cache/train/cand_{a.tag}/_s1_ids.parquet")["s1_id"])
    folds = folds_all[folds_all["s1_id"].isin(sample)]
    labels = pd.read_parquet("cache/train/labels.parquet")
    labels = labels[labels["s1_id"].isin(sample)]
    eval_ids = folds.loc[folds["fold"] != "lockbox", "s1_id"].tolist()
    feats = _load_joined("train", a.tag)
    feats["label"] = label_features(feats, labels)
    cols = FEATURE_COLUMNS_V2 + SIB_COLUMNS
    log(f"stage2 train: {len(feats)} pairs, {len(cols)} features")
    fold_vals = feats["s1_id"].map(folds.set_index("s1_id")["fold"]).to_numpy()
    use = pd.notna(fold_vals) & (fold_vals != "lockbox")
    X = feats.loc[use, cols].to_numpy(np.float32)
    y = feats.loc[use, "label"].to_numpy(np.int8)
    s1_arr, cand_arr = feats.loc[use, "s1_id"].to_numpy(), feats.loc[use, "cand_id"].to_numpy()
    del feats
    oof, boosters, final_cal = oof_scores_lgbm_lean(X, y, s1_arr, cand_arr, fold_vals[use].astype(str), cols, log=log)
    del X
    oof_path = f"cache/train/oof_{a.exp2}.parquet"
    oof.to_parquet(oof_path, index=False)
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
    ref = sw.metrics(t1, t2)
    per_fold = sw.per_fold_f0_5(t1, t2)
    log(f"RESULT {a.exp2}: F0.5={ref['macro_f0_5']:.4f} P={ref['macro_precision']:.4f} "
        f"R={ref['macro_recall']:.4f} singleton_acc={ref['singleton_accuracy']:.4f} t1={t1:.3f} t2={t2:.3f}")
    log(f"per-fold: {per_fold.round(4).to_dict()} std={per_fold.std(ddof=1):.4f}")
    per_fold.to_csv(f"{model_dir}/per_fold_f0_5.csv")
    base = pd.read_csv(f"cache/models_{a.exp}/per_fold_f0_5.csv", index_col=0).iloc[:, 0]
    d = (per_fold - base.reindex(per_fold.index))
    log(f"KEEP-RULE vs {a.exp}: mean delta {d.mean():+.4f}, positive folds {(d > 0).sum()}/5, "
        f"2x base fold std {2*base.std(ddof=1):.4f} -> {'PASS' if d.mean() > 2*base.std(ddof=1) and (d > 0).sum() >= 4 else 'FAIL'}")
    cfg = {"exp": a.exp2.upper(), "stage1_exp": a.exp, "t1": round(t1, 4), "t2": round(t2, 4),
           "gate_enabled": False, "g": None, "exclusivity_enabled": False, "block_run": a.tag,
           "feature_cols": cols,
           "tuned_on": {"n_eval_s1": len(eval_ids), "oof_file": oof_path,
                        "macro_f0_5": round(float(ref["macro_f0_5"]), 6),
                        "fold_std": round(float(per_fold.std(ddof=1)), 6)}}
    with open(f"config/decision_{a.exp2}.yaml", "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    write_manifest(oof_path, "model", len(oof), time.time() - t_start, cfg)


def cmd_infer(a):
    cfg = yaml.safe_load(open(f"config/decision_{a.exp2}.yaml"))
    model_dir = f"cache/models_{a.exp2}"
    boosters = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f"{model_dir}/lgbm_fold*.txt"))]
    cal = pickle.load(open(f"{model_dir}/isotonic_final.pkl", "rb"))
    scores_path = f"cache/test/scores_{a.exp2}.parquet"
    if os.path.exists(scores_path) and not a.rescore:
        scores = pd.read_parquet(scores_path)
    else:
        out = []
        for f in sorted(glob.glob(f"cache/test/feat_{a.tag}/part-*.parquet")):
            d = pd.read_parquet(f).merge(pd.read_parquet(f"cache/test/sib_{a.tag}/{os.path.basename(f)}"),
                                         on=["s1_id", "cand_id"], how="inner")
            p = np.mean([b.predict(d[b.feature_name()].to_numpy(np.float32)) for b in boosters], axis=0)
            out.append(pd.DataFrame({"s1_id": d["s1_id"].to_numpy(), "cand_id": d["cand_id"].to_numpy(),
                                     "p_raw": p, "p_cal": cal.predict(p)}))
            log(f"  scored {os.path.basename(f)}: {len(d)}")
        scores = pd.concat(out, ignore_index=True)
        scores.to_parquet(scores_path, index=False)
    accepted = predictions_at_threshold(scores, cfg["t1"], cfg["t2"]).rename(columns={"id": "cand_id"})
    from src.block import read_candidates
    cands = read_candidates("test", a.tag, ["s1_id", "cand_id"])
    s1_ids = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False)["entity_id"].tolist()
    write_outputs(s1_ids, accepted, cands, a.output_dir)
    log(f"{a.output_dir}: t1={cfg['t1']} t2={cfg['t2']}; predicted singleton rate "
        f"{1 - accepted['s1_id'].nunique()/len(s1_ids):.4f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features"); f.add_argument("--split", required=True); f.add_argument("--tag", required=True)
    f.add_argument("--exp", required=True)
    t = sub.add_parser("train"); t.add_argument("--tag", required=True); t.add_argument("--exp", required=True)
    t.add_argument("--exp2", required=True)
    i = sub.add_parser("infer"); i.add_argument("--tag", required=True); i.add_argument("--exp", required=True)
    i.add_argument("--exp2", required=True); i.add_argument("--output-dir", default="output_e6")
    i.add_argument("--rescore", action="store_true")
    a = ap.parse_args()
    {"features": cmd_features, "train": cmd_train, "infer": cmd_infer}[a.cmd](a)


if __name__ == "__main__":
    main()
