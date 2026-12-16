"""C6 dense blocking channel (STRATEGY sec.3 C6 / sec.10, user-approved
2026-09-26): exact top-K cosine over the e5 PCA-128 name+address vectors from
src/embed.py, per country partition and per target source (GUIDELINES.md sec.3
rule 6), brute force on the GPU.

Noise patterns: transliteration/cross-script ('राम मार्केटिंग' / 'Ram
Marketing'), abbreviations and trade names where character n-grams overlap
too little for C2/C3 to reach the top 25.

Vector = [name_vec, addr_vec] / sqrt(2): cosine = mean of the name and address
cosines (a missing field is a zero half, so it contributes 0).

Output: cache/{split}/cand_c6.parquet (s1_id, cand_id, target_source,
score_c6, rank_c6) for EVERY S1 in the split -- the GPU makes that cheap, and
src/block.py filters it to whatever S1 subset it is blocking.

Run: python -u -m src.dense_block train test
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

TOP_K = yaml.safe_load(open("config/blocking_v2.yaml"))["c6"]["top_k"]
S1_BATCH = 1024


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _vectors(split):
    d = f"cache/{split}/emb"
    ids = np.load(f"{d}/entity_id.npy")
    v = np.concatenate([np.load(f"{d}/name_pca128.npy"), np.load(f"{d}/addr_pca128.npy")], axis=1)
    return ids, v


@torch.inference_mode()
def run_split(split, nonlatin=False):
    """nonlatin=True (C6x): targets restricted to records whose NAME is not in
    Latin script, so Indic-script copies get their own top-K instead of losing
    every slot to Latin namesakes (Gate A v3: 96 of 163 India misses were
    Devanagari/other-script targets). Output cand_c6x.parquet, columns *_c6x."""
    t_all = time.time()
    ids, vec = _vectors(split)
    rec = pd.read_parquet(f"cache/{split}/records.parquet", columns=["entity_id", "source", "country", "script_name"])
    if not np.array_equal(rec["entity_id"].to_numpy(dtype=str), ids):
        raise SystemExit(f"{split}: emb/entity_id.npy is not aligned with records.parquet -- rerun src.embed")
    rec["country"] = rec["country"].fillna("__none__")
    out = []
    for country, g in rec.groupby("country"):
        s1_rows = g.index[g["source"] == "S1"].to_numpy()
        a = torch.from_numpy(vec[s1_rows]).cuda()
        a = torch.nn.functional.normalize(a.float(), dim=1).half()
        for src in ("S2", "S3"):
            t0 = time.time()
            t_rows = g.index[(g["source"] == src) & ((g["script_name"] != "latin") if nonlatin else True)].to_numpy()
            if len(t_rows) == 0:
                continue
            b = torch.nn.functional.normalize(torch.from_numpy(vec[t_rows]).cuda().float(), dim=1).half()
            k = min(TOP_K, len(t_rows))
            scores = np.empty((len(s1_rows), k), dtype=np.float16)
            cols = np.empty((len(s1_rows), k), dtype=np.int64)
            for i in range(0, len(s1_rows), S1_BATCH):
                s, c = torch.topk(a[i: i + S1_BATCH] @ b.T, k, dim=1)
                scores[i: i + len(s)] = s.cpu().numpy()
                cols[i: i + len(s)] = c.cpu().numpy()
            del b
            out.append(pd.DataFrame({
                "s1_id": np.repeat(ids[s1_rows], k),
                "cand_id": ids[t_rows][cols.ravel()],
                "target_source": src,
                "score_c6": scores.ravel().astype(np.float32),
                "rank_c6": np.tile(np.arange(1, k + 1, dtype=np.float32), len(s1_rows)),
            }))
            log(f"{split}/{country}/{src}: {len(s1_rows)} S1 x {len(t_rows)} targets in {time.time()-t0:.0f}s")
        del a
        torch.cuda.empty_cache()
    res = pd.concat(out, ignore_index=True)
    name = "c6x" if nonlatin else "c6"
    if nonlatin:
        res = res.rename(columns={"score_c6": "score_c6x", "rank_c6": "rank_c6x"})
    res.to_parquet(f"cache/{split}/cand_{name}.parquet.tmp", compression="snappy", index=False)
    os.replace(f"cache/{split}/cand_{name}.parquet.tmp", f"cache/{split}/cand_{name}.parquet")
    log(f"{split}: cand_{name}.parquet {len(res)} pairs in {time.time()-t_all:.0f}s")


if __name__ == "__main__":
    nl = "--nonlatin" in sys.argv
    for sp in [a for a in sys.argv[1:] if not a.startswith("--")]:
        run_split(sp, nonlatin=nl)
