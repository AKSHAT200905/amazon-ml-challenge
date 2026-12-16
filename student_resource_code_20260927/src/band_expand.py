"""Band model with 3x training data (27 Sep, final-day push).

Remaining US/India loss = rejected EXTRA copies decided in the stage-1 band; the band model was trained on only
552K band pairs (300K S1). New, never-used train S1 (tag e5n, lockbox excluded) are blocked, featurized and
scored by the EXISTING 5 stage-1 fold models (mean + final isotonic, exactly like test: these S1 were never
trained on, so p1 is genuinely out-of-sample). Their band pairs get test-style features (CE = mean of A,B and of
A2,B2; sibling context and target competition from the same scores) plus labels, and join the band training set.
The band model is cross-fitted by S1 fold over old + new rows; evaluation stays on the ORIGINAL 300K OOF so the
keep rule compares like with like against e5xband2t.

  python -u -m src.band_expand rows  --tag e5n        # band rows (no CE) -> cache/train/band_rows_e5n.parquet
  python -u -m src.band_expand ce    --tag e5n        # CE A,B,A2,B2 on those pairs (GPU)
  python -u -m src.band_expand fit   --tag e5n --name e5xband2tN   # eval (keep rule) + final model + config
"""
import argparse
import glob
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.band_model import HI, LO, PARAMS, ROUNDS, SIB_COLS, _logit, _replace_and_sweep, build_band, sibling_context
from src.run_e5 import FEATURE_COLUMNS_X, _fill_x
from src.target_comp import TC_COLS, pair_features

COLS = FEATURE_COLUMNS_X + ["logit_p1", "ce_ab", "ce_ab2"] + SIB_COLS + TC_COLS   # = e5xband2t columns


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def groups(tag, exp="e5x"):
    base = sorted(glob.glob(f"cache/train/feat_{tag}/part-*.parquet"))
    extra = sorted(glob.glob(f"cache/train/featx_{tag}/part-*.parquet"))
    sdir = f"cache/train/_gpu_scores_{exp}_{tag}"
    idx = {("b", os.path.basename(f)): i for i, f in enumerate(base)}
    idx.update({("x", os.path.basename(f)): len(base) + i for i, f in enumerate(extra)})
    out = []
    for f in base:
        n = os.path.basename(f)
        g = {"name": n, "scores": [f"{sdir}/{idx[('b', n)]:03d}.parquet"], "feats": [(f, False)]}
        if ("x", n) in idx:
            g["scores"].append(f"{sdir}/{idx[('x', n)]:03d}.parquet")
            g["feats"].append((f"cache/train/featx_{tag}/{n}", True))
        out.append(g)
    return out


def cmd_rows(a):
    lab = pd.read_parquet("cache/train/labels.parquet").rename(columns={"true_id": "cand_id"}).assign(label=1)
    fold = pd.read_parquet("cache/train/folds.parquet").set_index("s1_id")["fold"]
    parts = []
    for g in groups(a.tag):
        sc = pd.concat([pd.read_parquet(f, columns=["s1_id", "cand_id", "p_cal"]) for f in g["scores"]], ignore_index=True)
        p1 = sc["p_cal"].to_numpy()
        bm = (p1 >= LO) & (p1 <= HI)
        if not bm.any():
            continue
        sib = sibling_context(sc.rename(columns={"p_cal": "p1"})[["s1_id", "cand_id", "p1"]])
        fe = pd.concat([_fill_x(pd.read_parquet(f), x) for f, x in g["feats"]], ignore_index=True)
        assert len(fe) == len(sc) and (fe["cand_id"].to_numpy() == sc["cand_id"].to_numpy()).all()
        b = fe.loc[bm].copy().reset_index(drop=True)
        b["p1"] = p1[bm]
        b["logit_p1"] = _logit(b["p1"])
        for c in SIB_COLS:
            b[c] = sib[c].to_numpy()[bm]
        tc = pair_features("train", b["s1_id"].to_numpy(), b["cand_id"].to_numpy())
        for c in tc.columns:
            b[c] = tc[c].to_numpy()
        b = b.merge(lab, on=["s1_id", "cand_id"], how="left")
        b["label"] = b["label"].fillna(0).astype(np.int8)
        b["fold"] = b["s1_id"].map(fold).to_numpy()
        b["grp"] = g["name"]                              # to map predictions back into full per-S1 decisions
        b["pos"] = np.flatnonzero(bm)
        parts.append(b)
        log(f"  {g['name']}: {int(bm.sum())} band rows")
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(f"cache/train/band_rows_{a.tag}.parquet", index=False)
    log(f"band rows {len(out)}, positives {int(out.label.sum())}")


def cmd_ce(a):
    import src.cross_encoder as CE
    rows = pd.read_parquet(f"cache/train/band_rows_{a.tag}.parquet", columns=["s1_id", "cand_id"])
    texts = CE._texts("train")
    vals = {}
    for g in ("A", "B", "A2", "B2"):
        vals[g] = CE.score_pairs(f"cache/ce_{g}", rows, texts, part_dir=f"cache/train/_ce_bandnew_{a.tag}_{g}")
        log(f"  CE {g} done")
    rows["ce_ab"] = (vals["A"] + vals["B"]) / 2
    rows["ce_ab2"] = (vals["A2"] + vals["B2"]) / 2
    rows.to_parquet(f"cache/train/band_ce_{a.tag}.parquet", index=False)


def _new_frame(tag, rows, pred, s1_new):
    """All new-S1 pairs with final p >= 0.3 (band rows replaced by `pred`) + labels, for DecisionSweeper."""
    lab = pd.read_parquet("cache/train/labels.parquet").rename(columns={"true_id": "cand_id"}).assign(label=1)
    lab = lab[lab["s1_id"].isin(s1_new)]
    out = []
    by_grp = {k: v for k, v in rows.assign(_p=pred).groupby("grp")[["pos", "_p"]]}
    for g in groups(tag):
        sc = pd.concat([pd.read_parquet(f, columns=["s1_id", "cand_id", "p_cal"]) for f in g["scores"]], ignore_index=True)
        p = sc["p_cal"].to_numpy().copy()
        if g["name"] in by_grp:
            r = by_grp[g["name"]]
            p[r["pos"].to_numpy()] = r["_p"].to_numpy()
        sc["p_cal"] = p
        out.append(sc[sc["p_cal"] >= 0.3])
    f = pd.concat(out, ignore_index=True).merge(lab, on=["s1_id", "cand_id"], how="left")
    f["label"] = f["label"].fillna(0).astype(np.int8)
    return f


def _new_eval(tag, rows, pred, t1, t2, sweep=False):
    from src.decide import DecisionSweeper
    folds = pd.read_parquet("cache/train/folds.parquet")
    s1_new = set(pd.read_parquet(f"cache/train/new_s1_{tag}.parquet")["s1_id"])
    folds = folds[folds["s1_id"].isin(s1_new)]
    lab = pd.read_parquet("cache/train/labels.parquet")
    lab = lab[lab["s1_id"].isin(s1_new)].rename(columns={"true_id": "id"})
    f = _new_frame(tag, rows, pred, s1_new)
    sw = DecisionSweeper(f, lab, folds["s1_id"].tolist(), folds=folds)
    res = {"fixed": (t1, t2, sw.metrics(t1, t2), sw.per_fold_f0_5(t1, t2))}
    if sweep:
        g = sw.sweep(); b = g.loc[g["macro_f0_5"].idxmax()]
        res["tuned"] = (float(b["t1"]), float(b["t2"]), sw.metrics(b["t1"], b["t2"]), sw.per_fold_f0_5(b["t1"], b["t2"]))
    return res


VARIANTS = {"N": (dict(PARAMS, num_threads=3), ROUNDS),
            "Nbig": (dict(PARAMS, num_threads=3, num_leaves=127, min_child_samples=200), 1000)}


def cmd_fit(a):
    old = build_band("train", "e5s", "e5x", True, False, False, True)          # e5xband2t training rows (OOF CE)
    new = pd.read_parquet(f"cache/train/band_rows_{a.tag}.parquet")
    new = new.merge(pd.read_parquet(f"cache/train/band_ce_{a.tag}.parquet"), on=["s1_id", "cand_id"], how="left")
    assert new[["ce_ab", "ce_ab2"]].notna().all().all()
    Xo, yo, fo = old[COLS].to_numpy(np.float32), old["label"].to_numpy(), old["fold"].to_numpy()
    Xn, yn, fn = new[COLS].to_numpy(np.float32), new["label"].to_numpy(), new["fold"].astype(str).to_numpy()
    # extra training-only batches (e.g. e5n2): appended to the OLD side so they train every fold's model but are
    # never evaluated (evaluation stays: old 300K OOF + the first new batch, test-like)
    for t in (a.extra_tags.split(",") if a.extra_tags else []):
        e = pd.read_parquet(f"cache/train/band_rows_{t}.parquet").merge(
            pd.read_parquet(f"cache/train/band_ce_{t}.parquet"), on=["s1_id", "cand_id"], how="left")
        Xe, ye, fe_ = e[COLS].to_numpy(np.float32), e["label"].to_numpy(), e["fold"].astype(str).to_numpy()
        Xn, yn, fn = np.vstack([Xn, Xe]), np.concatenate([yn, ye]), np.concatenate([fn, fe_])
        n_extra = len(ye)
        log(f"  + extra batch {t}: {len(ye)} rows (training only)")
    n_eval_new = len(new)
    log(f"old band rows {len(yo)} (+{int(yo.sum())}), new {len(yn)} (+{int(yn.sum())}); new rows evaluated: {n_eval_new}")
    cfg0 = yaml.safe_load(open("config/decision_e5xband2t.yaml"))
    base_pf = pd.Series(cfg0["tuned_on"]["per_fold"])
    # baseline on the new S1: the CURRENT band model never saw them -> clean test-like evaluation
    b0 = lgb.Booster(model_file="cache/models_e5xband2t/band_lgbm.txt").predict(Xn[:n_eval_new])
    ev0 = _new_eval(a.tag, new, b0, cfg0["t1"], cfg0["t2"], sweep=True)
    for k, (t1, t2, r, pf) in ev0.items():
        log(f"NEW-S1 baseline e5xband2t [{k} t1 {t1:.3f} t2 {t2:.3f}]: F0.5 {r['macro_f0_5']:.5f} P {r['macro_precision']:.4f} "
            f"R {r['macro_recall']:.4f} singleton {r['singleton_accuracy']:.4f}")
    new_base_pf = ev0["fixed"][3]
    best = None
    for name, (params, rounds) in VARIANTS.items():
        if a.only and name != a.only:
            continue
        po, pn = np.empty(len(yo)), np.empty(len(yn))
        for k in np.unique(fo):
            bst = lgb.train(params, lgb.Dataset(np.vstack([Xo[fo != k], Xn[fn != k]]), np.concatenate([yo[fo != k], yn[fn != k]])), rounds)
            po[fo == k] = bst.predict(Xo[fo == k]); pn[fn == k] = bst.predict(Xn[fn == k])
        t1, t2, r, pf = _replace_and_sweep("e5x", po, old["row"].to_numpy(), "e5s")
        d = pf - base_pf.reindex(pf.index); bar = 2 * base_pf.std(ddof=1)
        v_old = "PASS" if d.mean() > bar and (d > 0).sum() >= 4 else "FAIL"
        log(f"[{name}] OLD-OOF F0.5 {r['macro_f0_5']:.5f} (t1 {t1:.3f} t2 {t2:.3f}) delta {d.mean():+.5f} folds+ {(d > 0).sum()}/5 bar {bar:.5f} -> {v_old}")
        ev = _new_eval(a.tag, new, pn[:n_eval_new], cfg0["t1"], cfg0["t2"], sweep=True)
        for k, (u1, u2, rr, ppf) in ev.items():
            dd = ppf - new_base_pf.reindex(ppf.index)
            log(f"[{name}] NEW-S1 [{k} t1 {u1:.3f} t2 {u2:.3f}]: F0.5 {rr['macro_f0_5']:.5f} P {rr['macro_precision']:.4f} "
                f"R {rr['macro_recall']:.4f} delta vs baseline {dd.mean():+.5f} folds+ {(dd > 0).sum()}/5 (fold std {ppf.std(ddof=1):.5f})")
        score = ev["tuned"][2]["macro_f0_5"]
        if best is None or score > best[0]:
            best = (score, name, ev["tuned"][0], ev["tuned"][1], v_old, float(r["macro_f0_5"]))
    score, name, t1, t2, v_old, oof = best
    params, rounds = VARIANTS[name]
    out = f"{a.name}" if name == "N" else f"{a.name}big"
    os.makedirs(f"cache/models_{out}", exist_ok=True)
    lgb.train(params, lgb.Dataset(np.vstack([Xo, Xn]), np.concatenate([yo, yn])), rounds).save_model(f"cache/models_{out}/band_lgbm.txt")
    yaml.safe_dump({"exp": out.upper(), "stage1_exp": "e5x", "band": [LO, HI], "ce2": True, "ce3": False, "sib2": False, "tc": True,
                    "cols": COLS, "t1": round(t1, 4), "t2": round(t2, 4),
                    "tuned_on": {"new_s1_macro_f0_5": round(score, 6), "old_oof_macro_f0_5": round(oof, 6),
                                 "old_oof_keep_rule": v_old, "thresholds_tuned_on": "600K new S1 (test-like stage-1 p)"}},
                   open(f"config/decision_{out}.yaml", "w"), sort_keys=False)
    log(f"BEST {name}: new-S1 tuned F0.5 {score:.5f} (t1 {t1} t2 {t2}); wrote cache/models_{out}, config/decision_{out}.yaml")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("rows", "ce", "fit"):
        p = sub.add_parser(n); p.add_argument("--tag", required=True)
        if n == "fit":
            p.add_argument("--name", default="e5xband2tN")
            p.add_argument("--extra-tags", default="")
            p.add_argument("--only", default="", help="evaluate/fit only this variant (N or Nbig)")
    a = ap.parse_args()
    {"rows": cmd_rows, "ce": cmd_ce, "fit": cmd_fit}[a.cmd](a)


if __name__ == "__main__":
    main()
