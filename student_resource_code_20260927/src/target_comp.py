"""Target-side competition: for every S2/S3 record, its top-K nearest S1
entities over the WHOLE split (e5 name+address vectors, per country, GPU).

Label fact (26 Sep): 0 of 7.64M train targets belong to more than one S1. So a
candidate record that fits ANOTHER S1 better than ours is probably a namesake /
lookalike, not our entity's copy (false merge -> precision, singletons). The
sampled exclusivity test only saw 14% of competing S1; this is computed over
every S1, identically for train and test, label-free (GUIDELINES.md sec.3 rule 5).

Output: cache/{split}/tc_top{K}_idx.npy (int32 [n_records, K], S1 record rows,
-1 for non-targets) and tc_top{K}_sc.npy (float16 cosines), aligned with
cache/{split}/emb/entity_id.npy row order.

  python -u -m src.target_comp train test
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

K = 5
T_BATCH = 1024


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _vectors(split):
    d = f"cache/{split}/emb"
    v = np.concatenate([np.load(f"{d}/name_pca128.npy"), np.load(f"{d}/addr_pca128.npy")], axis=1)
    return v


@torch.inference_mode()
def run_split(split):
    out_i, out_s = f"cache/{split}/tc_top{K}_idx.npy", f"cache/{split}/tc_top{K}_sc.npy"
    if os.path.exists(out_i) and os.path.exists(out_s):
        log(f"{split}: exists, skipping")
        return
    t_all = time.time()
    vec = _vectors(split)
    rec = pd.read_parquet(f"cache/{split}/records.parquet", columns=["entity_id", "source", "country"])
    ids = np.load(f"cache/{split}/emb/entity_id.npy", mmap_mode="r")
    if len(ids) != len(rec) or ids[0] != rec["entity_id"].iat[0] or ids[-1] != rec["entity_id"].iat[-1]:
        raise SystemExit("embeddings not aligned with records.parquet")
    rec["country"] = rec["country"].fillna("__none__")
    top_i = np.full((len(rec), K), -1, dtype=np.int32)
    top_s = np.zeros((len(rec), K), dtype=np.float16)
    for country, g in rec.groupby("country"):
        s1_rows = g.index[g["source"] == "S1"].to_numpy()
        t_rows = g.index[g["source"] != "S1"].to_numpy()
        if len(s1_rows) == 0 or len(t_rows) == 0:
            continue
        t0 = time.time()
        a = torch.nn.functional.normalize(torch.from_numpy(vec[s1_rows]).cuda().float(), dim=1).half()
        k = min(K, len(s1_rows))
        for i in range(0, len(t_rows), T_BATCH):
            tr = t_rows[i: i + T_BATCH]
            b = torch.nn.functional.normalize(torch.from_numpy(vec[tr]).cuda().float(), dim=1).half()
            s, c = torch.topk(b @ a.T, k, dim=1)
            top_i[tr, :k] = s1_rows[c.cpu().numpy()]
            top_s[tr, :k] = s.cpu().numpy()
        del a
        torch.cuda.empty_cache()
        log(f"{split}/{country}: {len(t_rows)} targets x {len(s1_rows)} S1 in {time.time()-t0:.0f}s")
    np.save(out_i + ".tmp.npy", top_i); os.replace(out_i + ".tmp.npy", out_i)
    np.save(out_s + ".tmp.npy", top_s); os.replace(out_s + ".tmp.npy", out_s)
    log(f"{split}: wrote {out_i}, {out_s} in {time.time()-t_all:.0f}s")


TC_COLS = ["tc_rank", "tc_best_other", "tc_own", "tc_margin", "tc_n_close", "tc_top1"]


def pair_features(split, s1_ids, cand_ids) -> pd.DataFrame:
    """Competition features for (s1, candidate) pairs.
    tc_rank: rank of our S1 among the candidate's top-K S1 neighbours (K+1 = not in top-K)
    tc_own: dense cosine(our S1, candidate); tc_best_other: best cosine of ANOTHER S1
    tc_margin = tc_own - tc_best_other (negative: the record fits another S1 better)
    tc_n_close: other S1 within 0.02 of the best; tc_top1: the candidate's best S1 cosine."""
    ids = np.load(f"cache/{split}/emb/entity_id.npy", mmap_mode="r")
    row = pd.Index(np.asarray(ids))
    i1 = row.get_indexer(np.asarray(s1_ids)); ic = row.get_indexer(np.asarray(cand_ids))
    if (i1 < 0).any() or (ic < 0).any():
        raise ValueError("ids not in embeddings")
    ti = np.load(f"cache/{split}/tc_top{K}_idx.npy", mmap_mode="r")[ic]
    ts = np.load(f"cache/{split}/tc_top{K}_sc.npy", mmap_mode="r")[ic].astype(np.float32)
    en = np.load(f"cache/{split}/emb/name_pca128.npy", mmap_mode="r")
    ea = np.load(f"cache/{split}/emb/addr_pca128.npy", mmap_mode="r")
    va = np.concatenate([np.asarray(en[i1], np.float32), np.asarray(ea[i1], np.float32)], axis=1)
    vb = np.concatenate([np.asarray(en[ic], np.float32), np.asarray(ea[ic], np.float32)], axis=1)
    own = np.einsum("ij,ij->i", va, vb) / np.maximum(np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1), 1e-6)
    is_self = ti == i1[:, None]
    valid = ti >= 0
    rank = np.where(is_self.any(1), is_self.argmax(1) + 1, K + 1)
    other = np.where(valid & ~is_self, ts, -np.inf)
    best_other = other.max(1)
    best_other = np.where(np.isfinite(best_other), best_other, np.nan)
    top1 = np.where(valid[:, 0], ts[:, 0], np.nan)
    n_close = ((other >= (np.nan_to_num(best_other, nan=9)[:, None] - 0.02)) & np.isfinite(other)).sum(1)
    return pd.DataFrame({"tc_rank": rank.astype(np.float32), "tc_best_other": best_other.astype(np.float32),
                         "tc_own": own.astype(np.float32), "tc_margin": (own - best_other).astype(np.float32),
                         "tc_n_close": n_close.astype(np.float32), "tc_top1": top1.astype(np.float32)})


if __name__ == "__main__":
    for sp in sys.argv[1:]:
        run_split(sp)
