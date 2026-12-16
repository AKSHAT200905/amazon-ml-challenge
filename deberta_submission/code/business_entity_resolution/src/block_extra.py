"""E5x: additive blocking channels on top of an existing candidate run.

Gate A v3 left India at oracle 0.9884 (US 0.9975). Its misses:
  - cross-script targets with imperfect romanization + short addresses (~59%)
  - name decorations breaking the exact key (M/s, legal form in front, '5urya')
  - domain-style names ('iconconsulting.com'), typo'd names without address
Channels (all derived fields; raw/normalized fields untouched, invariant 10):
  C1b  exact join on name_keys() (sorted tokens, honorific/legal/domain/leet
       cleaned) and on the de-spaced key; key groups > C1B_MAX_GROUP targets
       per source are dropped (not selective).
  C7   char 2-3gram TF-IDF on skeleton() names, S1 vs NON-LATIN-script
       targets only, top-K per source (romanization variants).
  C6x  dense e5 top-K vs non-Latin targets (src/dense_block.py --nonlatin).

Only pairs NOT already in the base run are written (the base run is capped;
extra channels add their own small budget). Uses the base run's S1 set and
chunking (block.py CFG s1_chunk, same order), so extra part i matches base
part i. Rank/score columns are kept as features.

  python -u -m src.block_extra train --base-tag smoke3k_v3
  python -u -m src.block_extra test --base-tag e5

Output: cache/{split}/candx_{base}/part-<country>-<i>.parquet (resumable).
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn

from src import CPU_BUDGET, gpu_topk
from src.block import CFG
from src.normalization import name_keys, skeleton

C1B_MAX_GROUP = 20
C7_TOPK = 10
# Tuned on the Gate A v3 sample (3K S1, 2026-09-26): C7 floor 0.6 keeps 16/16
# new true pairs at 60% of the volume; C6x rank <= 5 keeps 66/70 at 48%.
C7_FLOOR = 0.6
C6X_MAX_RANK = 5
# Non-Latin channels only where non-Latin targets exist in bulk: US / France
# have ~10-230 per source, so their "top-K" was the same handful of records for
# every S1 (0 true of 36K pairs on the sample).
MIN_NONLATIN_TARGETS = 1000
X_COLS = ["s1_id", "cand_id", "target_source", "ch_c1b", "ch_c6x", "ch_c7", "rank_c6x", "score_c6x",
          "rank_c7", "score_c7"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _c1b(s1c, tgt, keycols):
    out = []
    for k in keycols:
        right = tgt.loc[tgt[k] != "", ["entity_id", k]]
        size = right.groupby(k)["entity_id"].transform("size")
        right = right[size <= C1B_MAX_GROUP]
        m = s1c.loc[s1c[k] != "", ["entity_id", k]].merge(right, on=k, suffixes=("_s1", "_t"))
        out.append(m.rename(columns={"entity_id_s1": "s1_id", "entity_id_t": "cand_id"})[["s1_id", "cand_id"]])
    return pd.concat(out).drop_duplicates()


def block_country(country, recs_c, keep, c6x, base_dir, out_dir):
    s1 = recs_c[recs_c["source"] == "S1"].reset_index(drop=True)
    tg = {s: recs_c[recs_c["source"] == s].reset_index(drop=True) for s in ("S2", "S3")}
    kmask = s1["entity_id"].isin(keep) if keep is not None else pd.Series(True, index=s1.index)
    s1_rows = np.flatnonzero(kmask.to_numpy())
    n_chunks = (len(s1_rows) + CFG["s1_chunk"] - 1) // CFG["s1_chunk"]
    todo = [i for i in range(n_chunks) if not os.path.exists(f"{out_dir}/part-{country}-{i:04d}.parquet")]
    log(f"[{country}] {len(s1_rows)} S1, {len(todo)}/{n_chunks} chunks to do")
    if not todo:
        return
    # C7 vocabulary: S1 + non-Latin targets of this country (label-free).
    nl = {s: tg[s][tg[s]["script_name"] != "latin"].reset_index(drop=True) for s in ("S2", "S3")}
    nl = {s: (d if len(d) >= MIN_NONLATIN_TARGETS else d.iloc[:0]) for s, d in nl.items()}
    log(f"[{country}] non-Latin targets used: S2 {len(nl['S2'])}, S3 {len(nl['S3'])}")
    if c6x is not None:
        c6x = c6x[c6x["target_source"].isin([s for s in nl if len(nl[s])]) & (c6x["rank_c6x"] <= C6X_MAX_RANK)]
    sk_s1 = s1["skel"]
    corpus = pd.concat([sk_s1, nl["S2"]["skel"], nl["S3"]["skel"]], ignore_index=True)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), lowercase=False, dtype=np.float32)
    m = vec.fit_transform(corpus.values)
    n1, n2 = len(s1), len(nl["S2"])
    a_mat, t_mat = m[:n1], {"S2": m[n1:n1 + n2].T.tocsr(), "S3": m[n1 + n2:].T.tocsr()}
    for ci in todo:
        t0 = time.time()
        rows = s1_rows[ci * CFG["s1_chunk"]: (ci + 1) * CFG["s1_chunk"]]
        s1c = s1.iloc[rows]
        ids = s1c["entity_id"].to_numpy()
        parts = []
        for s in ("S2", "S3"):
            p = _c1b(s1c, tg[s], ["key_sorted", "key_nospace"])
            parts.append(p.assign(target_source=s, ch_c1b=True))
            if len(nl[s]) and a_mat.shape[0]:
                sim = gpu_topk.topn(a_mat[rows], t_mat[s], C7_TOPK, C7_FLOOR, CPU_BUDGET).tocsr()
                sim.eliminate_zeros()
                cnt = np.diff(sim.indptr)
                r = np.repeat(np.arange(sim.shape[0]), cnt)
                rank = np.arange(sim.nnz) - np.repeat(sim.indptr[:-1], cnt) + 1
                parts.append(pd.DataFrame({"s1_id": ids[r], "cand_id": nl[s]["entity_id"].to_numpy()[sim.indices],
                                           "target_source": s, "score_c7": sim.data.astype(np.float32),
                                           "rank_c7": rank.astype(np.float32)}))
        if c6x is not None:
            parts.append(c6x[c6x["s1_id"].isin(set(ids))].assign(ch_c6x=True))
        u = pd.concat([p for p in parts if len(p)], ignore_index=True)
        agg = {"ch_c1b": "max", "ch_c6x": "max", "rank_c6x": "min", "score_c6x": "max", "rank_c7": "min",
               "score_c7": "max"}
        for c in agg:
            if c not in u:
                u[c] = np.nan
        u = u.groupby(["s1_id", "cand_id", "target_source"], sort=False).agg(agg).reset_index()
        u["ch_c1b"] = u["ch_c1b"].fillna(False).astype(bool)
        u["ch_c6x"] = u["ch_c6x"].fillna(False).astype(bool)
        u["ch_c7"] = u["rank_c7"].notna()
        # keep only pairs the base run does not already have
        bp = f"{base_dir}/part-{country}-{ci:04d}.parquet"
        base = pd.read_parquet(bp, columns=["s1_id", "cand_id"])
        if not base["s1_id"].isin(set(ids)).all():
            raise SystemExit(f"{bp}: S1 set does not match this chunk -- chunking differs from the base run")
        u = u.merge(base.assign(_in=True), on=["s1_id", "cand_id"], how="left")
        u = u[u["_in"].isna()][X_COLS]
        u.to_parquet(f"{out_dir}/part-{country}-{ci:04d}.parquet.tmp", index=False)
        os.replace(f"{out_dir}/part-{country}-{ci:04d}.parquet.tmp", f"{out_dir}/part-{country}-{ci:04d}.parquet")
        log(f"[{country}] chunk {ci+1}/{n_chunks}: +{len(u)} new pairs "
            f"(c1b {int(u.ch_c1b.sum())}, c7 {int(u.ch_c7.sum())}, c6x {int(u.ch_c6x.sum())}) in {time.time()-t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["train", "test"])
    ap.add_argument("--base-tag", required=True)
    a = ap.parse_args()
    t_all = time.time()
    base_dir = f"cache/{a.split}/cand_{a.base_tag}"
    out_dir = f"cache/{a.split}/candx_{a.base_tag}"
    os.makedirs(out_dir, exist_ok=True)
    keep = None
    if a.split == "train":
        keep = set(pd.read_parquet(f"{base_dir}/_s1_ids.parquet")["s1_id"])
    recs = pd.read_parquet(f"cache/{a.split}/records.parquet",
                           columns=["entity_id", "source", "country", "name_core", "script_name"])
    recs["country"] = recs["country"].fillna("__none__")
    t0 = time.time()
    recs["key_sorted"], recs["key_nospace"] = name_keys(recs["name_core"])
    need = (recs["source"] == "S1") | (recs["script_name"] != "latin")   # C7 uses only these
    recs["skel"] = ""
    recs.loc[need, "skel"] = recs.loc[need, "name_core"].fillna("").map(skeleton)
    log(f"{a.split}: {len(recs)} records; keys + skeletons in {time.time()-t0:.0f}s")
    c6x_path = f"cache/{a.split}/cand_c6x.parquet"
    c6x = pd.read_parquet(c6x_path) if os.path.exists(c6x_path) else None
    if c6x is None:
        log("C6x: cand_c6x.parquet not found -- running without it")
    elif keep is not None:
        c6x = c6x[c6x["s1_id"].isin(keep)]
    for country, rc in recs.groupby("country", sort=True):
        cx = None if c6x is None else c6x[c6x["s1_id"].isin(set(rc.loc[rc["source"] == "S1", "entity_id"]))]
        block_country(country, rc, keep, cx, base_dir, out_dir)
    n = sum(len(pd.read_parquet(f, columns=["s1_id"])) for f in glob.glob(f"{out_dir}/part-*.parquet"))
    log(f"{out_dir}: {n} extra pairs in {time.time()-t_all:.0f}s")
    if a.split == "train":
        rep = union_report(a.base_tag)
        json.dump(rep, open(f"cache/train/blocking_report_{a.base_tag}_x.json", "w"), indent=2)
        log(json.dumps(rep, indent=2))


def union_report(base_tag):
    from src.validate_local import bulk_entity_metrics, macro_metrics
    base_dir, x_dir = f"cache/train/cand_{base_tag}", f"cache/train/candx_{base_tag}"
    ids = pd.read_parquet(f"{base_dir}/_s1_ids.parquet")["s1_id"]
    lab = pd.read_parquet("cache/train/labels.parquet")
    lab = lab[lab["s1_id"].isin(set(ids))].rename(columns={"true_id": "id"})
    b = pd.concat([pd.read_parquet(f, columns=["s1_id", "cand_id"]) for f in glob.glob(f"{base_dir}/part-*.parquet")])
    x = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{x_dir}/part-*.parquet")])
    folds = pd.read_parquet("cache/train/folds.parquet").set_index("s1_id")["country"]
    rep = {"extra_pairs_per_s1": len(x) / len(ids)}
    for name, c in (("base", b), ("union", pd.concat([b, x[["s1_id", "cand_id"]]]))):
        h = lab.merge(c.rename(columns={"cand_id": "id"}), on=["s1_id", "id"])
        rep[f"{name}_pair_recall"] = len(h) / len(lab)
        rep[f"{name}_oracle"] = macro_metrics(bulk_entity_metrics(lab, h, ids))["macro_f0_5"]
        for ctry in ("India", "US"):
            cid = ids[ids.map(folds) == ctry]
            rep[f"{name}_{ctry}_oracle"] = macro_metrics(bulk_entity_metrics(
                lab[lab["s1_id"].isin(set(cid))], h[h["s1_id"].isin(set(cid))], cid))["macro_f0_5"]
    th = x.merge(lab.rename(columns={"id": "cand_id"}), on=["s1_id", "cand_id"])
    for ch in ("ch_c1b", "ch_c7", "ch_c6x"):
        rep[f"{ch}_new_true"] = int(th[ch].sum())
        rep[f"{ch}_new_pairs"] = int(x[ch].sum())
    return rep


if __name__ == "__main__":
    main()
