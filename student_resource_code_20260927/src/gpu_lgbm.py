"""Exact LightGBM tree evaluation on the GPU (user rule 26 Sep: GPU where it saves
time without changing results). Stage-1 test scoring on 3 CPUs ran at ~13 min
per 12M-pair part (~3.5 h for 228M pairs); LightGBM's pred_early_stop changes
band membership (tested, rejected), so this evaluates every tree exactly.

Semantics mirror LightGBM numerical splits (all splits in our models are '<='):
  missing_type 'None': NaN -> 0.0, then x <= threshold -> left
  missing_type 'NaN' : NaN -> default direction (missing_direction), else x <= threshold
  (no 'Zero' missing type and no categorical splits in these models -- asserted)
Features and thresholds in float64; raw score = sum of leaf values; binary
objective (sigmoid 1) -> p = 1 / (1 + exp(-raw)). Mean of the fold models' p,
then the same final isotonic calibrator as src/run_e5.score_test.

  python -u -m src.gpu_lgbm verify --exp e5x                  # vs lgb.predict on a sample
  python -u -m src.gpu_lgbm score  --tag e5 --exp e5x --with-extra   # -> cache/test/scores_<exp>.parquet
"""
import argparse
import glob
import os
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from src.run_e5 import _fill_x

ROWS = 100_000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class GpuForest:
    def __init__(self, booster: lgb.Booster):
        self.features = booster.feature_name()
        fidx = {f: i for i, f in enumerate(self.features)}
        df = booster.trees_to_dataframe()
        splits = df[df["split_feature"].notna()]
        assert set(splits["decision_type"]) <= {"<="}, "non-numeric split"
        assert set(splits["missing_type"].astype(str)) <= {"None", "NaN"}, "unsupported missing_type"
        ids = {nid: i for i, nid in enumerate(df["node_index"])}
        n = len(df)
        is_leaf = df["split_feature"].isna().to_numpy()
        feat = np.zeros(n, np.int64); thr = np.zeros(n, np.float64)
        left = np.arange(n, dtype=np.int64); right = np.arange(n, dtype=np.int64)
        miss_nan = np.zeros(n, bool); dleft = np.zeros(n, bool)
        sp = ~is_leaf
        feat[sp] = df.loc[sp, "split_feature"].map(fidx).to_numpy()
        thr[sp] = df.loc[sp, "threshold"].to_numpy(np.float64)
        left[sp] = df.loc[sp, "left_child"].map(ids).to_numpy()
        right[sp] = df.loc[sp, "right_child"].map(ids).to_numpy()
        miss_nan[sp] = (df.loc[sp, "missing_type"].astype(str) == "NaN").to_numpy()
        dleft[sp] = (df.loc[sp, "missing_direction"] == "left").to_numpy()
        leafv = np.where(is_leaf, df["value"].to_numpy(np.float64), 0.0)
        roots = df.groupby("tree_index")["node_index"].first().map(ids).to_numpy()   # first row of a tree = root
        self.depth = int(df["node_depth"].max())
        dev = "cuda"
        self.t = {k: torch.from_numpy(v).to(dev) for k, v in dict(
            feat=feat, thr=thr, left=left, right=right, miss_nan=miss_nan, dleft=dleft,
            leaf=is_leaf, leafv=leafv, roots=roots).items()}

    @torch.inference_mode()
    def raw(self, X: torch.Tensor) -> torch.Tensor:
        t = self.t
        node = t["roots"].unsqueeze(0).expand(X.shape[0], -1).clone()          # [N, T]
        for _ in range(self.depth + 1):
            leaf = t["leaf"][node]
            if bool(leaf.all()):
                break
            x = torch.gather(X, 1, t["feat"][node])
            isn = torch.isnan(x)
            mn = t["miss_nan"][node]
            x0 = torch.where(isn & ~mn, torch.zeros_like(x), x)
            go_left = torch.where(isn & mn, t["dleft"][node], x0 <= t["thr"][node])
            nxt = torch.where(go_left, t["left"][node], t["right"][node])
            node = torch.where(leaf, node, nxt)
        return t["leafv"][node].sum(1)


def load(exp):
    model_dir = f"cache/models_{exp}"
    forests = [GpuForest(lgb.Booster(model_file=f)) for f in sorted(glob.glob(f"{model_dir}/lgbm_fold*.txt"))]
    cal = pickle.load(open(f"{model_dir}/isotonic_final.pkl", "rb"))
    return forests, cal


@torch.inference_mode()
def predict_mean(forests, d: pd.DataFrame) -> np.ndarray:
    """Mean over fold models of sigmoid(raw) -- same as np.mean([b.predict(X)])."""
    feats = forests[0].features
    assert all(f.features == feats for f in forests)
    Xall = d[feats].to_numpy(np.float64)
    out = np.empty(len(d), np.float64)
    for s in range(0, len(d), ROWS):
        X = torch.from_numpy(Xall[s: s + ROWS]).cuda()
        p = torch.stack([torch.sigmoid(f.raw(X)) for f in forests]).mean(0)
        out[s: s + len(X)] = p.cpu().numpy()
    return out


def cmd_verify(a):
    forests, cal = load(a.exp)
    bs = [lgb.Booster(model_file=f) for f in sorted(glob.glob(f"cache/models_{a.exp}/lgbm_fold*.txt"))]
    d = _fill_x(pd.read_parquet(sorted(glob.glob("cache/test/feat_e5/part-*.parquet"))[5]).sample(200_000, random_state=1), False)
    t = time.time(); pg = predict_mean(forests, d); tg = time.time() - t
    t = time.time(); pc = np.mean([b.predict(d[b.feature_name()].to_numpy(np.float32), num_threads=2) for b in bs], 0); tc = time.time() - t
    cg, cc = cal.predict(pg), cal.predict(pc)
    import yaml
    cfg = yaml.safe_load(open(f"config/decision_{a.exp}.yaml"))
    print(f"GPU {tg:.1f}s vs CPU {tc:.1f}s; max|dp_raw_mean| {np.abs(pg - pc).max():.2e}; max|dp_cal| {np.abs(cg - cc).max():.2e}; "
          f"band flips {int((((cg >= .02) & (cg <= .98)) != ((cc >= .02) & (cc <= .98))).sum())}; "
          f"t1 flips {int(((cg >= cfg['t1']) != (cc >= cfg['t1'])).sum())} of {len(d)}", flush=True)


def cmd_score(a):
    """Writes cache/test/scores_<exp>.parquet exactly like run_e5.score_test (same columns, part order)."""
    t0 = time.time()
    forests, cal = load(a.exp)
    sp = a.split
    files = [(f, False) for f in sorted(glob.glob(f"cache/{sp}/feat_{a.tag}/part-*.parquet"))]
    if a.with_extra:
        files += [(f, True) for f in sorted(glob.glob(f"cache/{sp}/featx_{a.tag}/part-*.parquet"))]
    part_dir = f"cache/{sp}/_gpu_scores_{a.exp}" if sp == "test" else f"cache/{sp}/_gpu_scores_{a.exp}_{a.tag}"
    os.makedirs(part_dir, exist_ok=True)
    for i, (f, is_x) in enumerate(files):
        dst = f"{part_dir}/{i:03d}.parquet"
        if os.path.exists(dst):
            continue
        d = pd.read_parquet(f)
        if a.with_extra:
            d = _fill_x(d, is_x)
        p = predict_mean(forests, d)
        pd.DataFrame({"s1_id": d["s1_id"].to_numpy(), "cand_id": d["cand_id"].to_numpy(), "p_raw": p,
                      "p_cal": cal.predict(p)}).to_parquet(dst + ".tmp", index=False)
        os.replace(dst + ".tmp", dst)
        log(f"  scored {os.path.basename(f)}{' (extra)' if is_x else ''}: {len(d)}")
    scores = pd.concat([pd.read_parquet(f"{part_dir}/{i:03d}.parquet") for i in range(len(files))], ignore_index=True)
    out = f"cache/{sp}/scores_{a.exp}.parquet" if sp == "test" else f"cache/{sp}/scores_{a.exp}_{a.tag}.parquet"
    scores.to_parquet(out + ".tmp", compression="snappy", index=False)
    os.replace(out + ".tmp", out)
    log(f"wrote {out}: {len(scores)} rows in {time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify"); v.add_argument("--exp", required=True)
    s = sub.add_parser("score"); s.add_argument("--exp", required=True); s.add_argument("--tag", required=True)
    s.add_argument("--with-extra", action="store_true"); s.add_argument("--split", default="test")
    a = ap.parse_args()
    {"verify": cmd_verify, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
