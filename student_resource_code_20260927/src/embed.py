"""GPU sentence embeddings of raw names and addresses (STRATEGY sec.10 branch,
user-approved 2026-09-26): intfloat/multilingual-e5-small (MIT, 118M params),
loaded from models/ -- no network at run time.

Noise patterns it targets: transliteration and cross-script variants
('राम मार्केटिंग' vs 'Ram Marketing'), abbreviations and DBA/trade names,
where character n-grams share little.

Output per split, aligned to cache/{split}/records.parquet row order:
  cache/{split}/emb/{field}_pca128.npy   float16 [n_records, 128], L2-normalized
  cache/{split}/emb/entity_id.npy
PCA is fit per split on that split's own embeddings (label-free, GUIDELINES.md
sec.3 rule 5). The lost E10 run measured 128-dim PCA cosine at 0.975 / 0.988
correlation with the full 384-dim cosine for names / addresses, with no AUC loss.

Texts are deduplicated and length-sorted before encoding (the same name
appears many times, and sorting keeps padding low). Shards are saved as they
finish, so an interrupted run resumes.

Run: python -u -m src.embed train test
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = "models/multilingual-e5-small"
FIELDS = {"name": ("name_raw", 32), "addr": ("addr_raw", 64)}
BATCH = 1024
SHARD = 500_000
PCA_DIM = 128
PCA_FIT_N = 300_000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.inference_mode()
def encode(texts, tok, model, max_len):
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    for i in range(0, len(texts), BATCH):
        batch = ["query: " + t for t in texts[i: i + BATCH]]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            h = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        v = (h * m).sum(1) / m.sum(1).clamp(min=1)
        v = torch.nn.functional.normalize(v.float(), dim=-1)
        out[i: i + len(batch)] = v.cpu().numpy().astype(np.float16)
    return out


def pca_project(shard_paths: list, seed: int = 0) -> np.ndarray:
    """PCA over the shards without ever holding all 384-dim vectors in RAM.

    Memory-lean on purpose: memory.oom.group=1 on this box, so one OOM kills the
    whole container. The previous all-in-RAM version (~3 copies of 7 GB) did so.
    """
    shards = [np.load(p, mmap_mode="r") for p in shard_paths]
    sizes = np.array([len(s) for s in shards])
    n = int(sizes.sum())
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, min(PCA_FIT_N, n), replace=False))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    sample = np.concatenate([s[idx[(idx >= a) & (idx < a + len(s))] - a] for s, a in zip(shards, starts)])
    x = torch.from_numpy(sample.astype(np.float32)).cuda()
    mean = x.mean(0, keepdim=True)
    _, _, v = torch.linalg.svd(x - mean, full_matrices=False)
    comp = v[:PCA_DIM].T.contiguous()
    out = np.zeros((n, PCA_DIM), dtype=np.float16)
    for s, a in zip(shards, starts):
        y = (torch.from_numpy(np.asarray(s, dtype=np.float32)).cuda() - mean) @ comp
        out[a: a + len(y)] = torch.nn.functional.normalize(y, dim=-1).cpu().numpy().astype(np.float16)
    return out


def run_split(split, tok, model):
    out_dir = f"cache/{split}/emb"
    os.makedirs(out_dir, exist_ok=True)
    rec = pd.read_parquet(f"cache/{split}/records.parquet", columns=["entity_id", "name_raw", "addr_raw"])
    np.save(f"{out_dir}/entity_id.npy", rec["entity_id"].to_numpy(dtype=str))
    for field, (col, max_len) in FIELDS.items():
        final = f"{out_dir}/{field}_pca128.npy"
        if os.path.exists(final):
            log(f"{split}/{field}: exists, skipping")
            continue
        text = rec[col].fillna("").astype(str).str.strip()
        codes, uniques = pd.factorize(text)
        uniques = np.asarray(uniques, dtype=object)
        order = np.argsort([len(u) for u in uniques], kind="stable")
        sorted_texts = uniques[order].tolist()
        log(f"{split}/{field}: {len(text)} records, {len(uniques)} unique texts")
        shard_dir = f"{out_dir}/_{field}_shards"
        os.makedirs(shard_dir, exist_ok=True)
        paths = []
        t0 = time.time()
        for si, start in enumerate(range(0, len(sorted_texts), SHARD)):
            path = f"{shard_dir}/{si:04d}.npy"
            paths.append(path)
            if os.path.exists(path):
                continue
            emb = encode(sorted_texts[start: start + SHARD], tok, model, max_len)
            np.save(path, emb)
            done = start + len(emb)
            log(f"  {split}/{field} shard {si}: {done}/{len(sorted_texts)} ({done/(time.time()-t0):.0f} texts/s this run)")
        del sorted_texts
        proj_sorted = pca_project(paths)
        proj = np.empty_like(proj_sorted)
        proj[order] = proj_sorted
        del proj_sorted
        empty = np.array([u == "" for u in uniques])
        proj[empty] = 0  # missing field -> zero vector -> cosine 0, flagged by *_missing features
        np.save(final, proj[codes])
        for f in os.listdir(shard_dir):
            os.remove(os.path.join(shard_dir, f))
        os.rmdir(shard_dir)
        log(f"{split}/{field}: wrote {final} in {time.time()-t0:.0f}s")


def main():
    torch.set_num_threads(1)  # leave the 3 CPUs to blocking/features
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModel.from_pretrained(MODEL_DIR, dtype=torch.float16).cuda().eval()
    for split in sys.argv[1:]:
        run_split(split, tok, model)
    log("EMBED DONE")


if __name__ == "__main__":
    main()
