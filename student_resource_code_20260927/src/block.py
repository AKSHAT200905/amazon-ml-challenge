"""E5 blocker: C1 exact keys + C2 name TF-IDF + C3 name+address TF-IDF + C4
rare-token-and-postcode + C5 address TF-IDF + C6 dense (GPU, merged from cand_c6.parquet).

Rebuild of the lost E5 blocking (see the experiment log), with the E5b cross-script
fix built in: C1/C2 use the romanized fields from src/translit.py.

Per country partition (0 of 7.6M true train pairs cross countries,
experiments/experiment_log.md Exp-000): fit each vectorizer ONCE on the
partition's full records (S1 + S2 + S3, label-free, GUIDELINES.md sec.3 rule 5),
then stream S1 in chunks. Each chunk's union is capped per S1 and written as
its own part file, so peak memory is one chunk and an interrupted run resumes
at the next unwritten part. Top-K is per target source (rule 6).

Output: cache/{split}/cand_{tag}/part-<country>-<i>.parquet (CONTRACTS.md
sec.4 schema plus ch_c4/ch_c6, rank_c4, rank_c6, score_c6). Train runs also
write cache/train/blocking_report_{tag}.json.

Run: python -u -m src.block train --sample-n 300000 --tag e5s
     python -u -m src.block test --tag e5
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn  # noqa: F401 (CPU reference path lives in gpu_topk)

from src import gpu_topk

from src import CPU_BUDGET
from src.blocking import MAX_KEY_GROUP_SIZE, generate_c1_pairs
from src.manifest import write_manifest

CFG = yaml.safe_load(open("config/blocking_v2.yaml"))
TF = CFG["tfidf"]
CHANNELS = set(CFG["channels"])
REC_COLS = ["entity_id", "source", "country", "name_ascii", "addr_ascii", "name_core", "postcode_like"]
OUT_COLS = [
    "s1_id", "cand_id", "target_source",
    "ch_c1", "ch_c2", "ch_c3", "ch_c4", "ch_c5", "ch_c6",
    "rank_c2", "score_c2", "rank_c3", "score_c3", "rank_c4", "rank_c5", "score_c5", "rank_c6", "score_c6",
    "best_rank",
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- TF-IDF (C2/C3)

def _c3_text(df: pd.DataFrame) -> pd.Series:
    if TF["c3"]["text"] == "addr":
        return df["addr_ascii"]
    return df["name_ascii"] + " " + df["addr_ascii"]


def _c5_text(df: pd.DataFrame) -> pd.Series:
    """Address only. Noise pattern: renamed / garbled / DBA / cross-script names
    at the same address (Gate A 2026-09-26: 'Great Consultancy' vs
    'Fayeciranyla', identical address). Lifted the 3K-S1 oracle 0.946 -> 0.981."""
    return df["addr_ascii"]


def _fit(texts: pd.Series):
    max_df = TF["max_df"] if len(texts) >= TF["max_df_min_corpus"] else 1.0
    vec = TfidfVectorizer(analyzer=TF["analyzer"], ngram_range=tuple(TF["ngram_range"]),
                          lowercase=False, dtype=np.float32, max_df=max_df)
    return vec.fit_transform(texts.fillna("").values)


def _topk(s1_ids, s1_mat, tgt_ids, tgt_mat_T, top_k, floor, ch) -> pd.DataFrame:
    if s1_mat.shape[0] == 0 or tgt_mat_T.shape[1] == 0:
        return pd.DataFrame(columns=["s1_id", "cand_id", f"score_{ch}", f"rank_{ch}"])
    sim = gpu_topk.topn(s1_mat, tgt_mat_T, top_k, floor, CPU_BUDGET).tocsr()   # ER_GPU_TOPK=1 -> GPU
    sim.eliminate_zeros()
    counts = np.diff(sim.indptr)
    rows = np.repeat(np.arange(sim.shape[0]), counts)
    rank = np.arange(sim.nnz) - np.repeat(sim.indptr[:-1], counts) + 1
    return pd.DataFrame({
        "s1_id": s1_ids[rows], "cand_id": tgt_ids[sim.indices],
        f"score_{ch}": sim.data.astype(np.float32), f"rank_{ch}": rank.astype(np.float32),
    })


# ---------------------------------------------------------------- C4

def _rare_tokens(df: pd.DataFrame, df_counts: pd.Series) -> pd.DataFrame:
    """(entity_id, tok): each record's `rare_tokens_per_record` rarest name
    tokens. Noise pattern: word reordering / heavy abbreviation / DBA, where
    char overlap is low but one distinctive word survives."""
    c4 = CFG["c4"]
    t = df[["entity_id", "name_ascii"]].copy()
    t["tok"] = t["name_ascii"].str.split(" ")
    t = t.explode("tok")
    t = t[t["tok"].str.len() >= c4["min_token_len"]].drop_duplicates(["entity_id", "tok"])
    t["df"] = t["tok"].map(df_counts).fillna(0)
    t = t.sort_values(["entity_id", "df"], kind="stable")
    t = t[t.groupby("entity_id").cumcount() < c4["rare_tokens_per_record"]]
    return t[["entity_id", "tok"]]


def _c4_side(df: pd.DataFrame, df_counts: pd.Series) -> pd.DataFrame:
    toks = _rare_tokens(df, df_counts)
    pc = df[["entity_id", "postcode_like"]].explode("postcode_like").dropna()
    return toks.merge(pc, on="entity_id")


def _c4_pairs(s1_side: pd.DataFrame, tgt_side: pd.DataFrame, df_counts: pd.Series) -> pd.DataFrame:
    m = s1_side.merge(tgt_side, on=["tok", "postcode_like"], suffixes=("_s1", "_t"))
    if len(m) == 0:
        return pd.DataFrame(columns=["s1_id", "cand_id", "rank_c4"])
    m = m.rename(columns={"entity_id_s1": "s1_id", "entity_id_t": "cand_id"})
    m["df"] = m["tok"].map(df_counts)
    m = m.sort_values(["s1_id", "df"]).drop_duplicates(["s1_id", "cand_id"])
    m["rank_c4"] = (m.groupby("s1_id").cumcount() + 1).astype(np.float32)
    return m[["s1_id", "cand_id", "rank_c4"]]


# ---------------------------------------------------------------- union + cap

def _union_cap(parts: list) -> pd.DataFrame:
    """Outer-join channel frames on the pair key, then keep each S1's
    `cap_per_s1` best pairs by best_rank (C1 = 0, so an exact key is never
    evicted), ties broken by the strongest channel score."""
    allp = pd.concat(parts, ignore_index=True)
    agg = {c: "min" for c in allp.columns if c.startswith("rank_")}
    agg.update({c: "max" for c in allp.columns if c.startswith("score_") or c == "ch_c1"})
    u = allp.groupby(["s1_id", "cand_id", "target_source"], sort=False).agg(agg).reset_index()
    for col in OUT_COLS:
        if col not in u:
            u[col] = np.nan if col.startswith(("rank_", "score_")) else False
    u["ch_c1"] = u["ch_c1"].fillna(False).astype(bool)
    for ch in ("c2", "c3", "c4", "c5", "c6"):
        u[f"ch_{ch}"] = u[f"rank_{ch}"].notna()
    ranks = u[["rank_c2", "rank_c3", "rank_c4", "rank_c5", "rank_c6"]].min(axis=1, skipna=True)
    # C1 = rank 0 only when the exact key is selective. Generic names ("Urban
    # Massage") hit dozens of namesakes; Gate A v2 found 5% of S1 with the
    # whole 130 cap filled by C1 namesakes, evicting rank-2 address matches
    # (214 of 437 misses). A big C1 group keeps its other-channel rank, and a
    # C1-only pair from it ranks after every channel's top-K.
    c1_n = u["ch_c1"].groupby([u["s1_id"], u["target_source"]]).transform("sum")
    c1_rank = np.where(c1_n <= CFG.get("c1_selective_max", 5), 0.0, ranks.fillna(CFG["cap_per_s1"]))
    u["best_rank"] = np.where(u["ch_c1"], np.minimum(c1_rank, ranks.fillna(np.inf)), ranks).astype(np.float32)
    u["_tie"] = -u[["score_c2", "score_c3", "score_c5", "score_c6"]].max(axis=1, skipna=True).fillna(0)
    u = u.sort_values(["s1_id", "best_rank", "_tie"], kind="stable")
    u = u[u.groupby("s1_id").cumcount() < CFG["cap_per_s1"]]
    return u[OUT_COLS].reset_index(drop=True)


# ---------------------------------------------------------------- driver

def block_country(country, recs_c, s1_ids_keep, c6, out_dir):
    s1 = recs_c[recs_c["source"] == "S1"].reset_index(drop=True)
    tg = {s: recs_c[recs_c["source"] == s].reset_index(drop=True) for s in ("S2", "S3")}
    keep = s1["entity_id"].isin(s1_ids_keep) if s1_ids_keep is not None else pd.Series(True, index=s1.index)
    s1_rows = np.flatnonzero(keep.to_numpy())
    n_chunks = (len(s1_rows) + CFG["s1_chunk"] - 1) // CFG["s1_chunk"]
    todo = [i for i in range(n_chunks) if not os.path.exists(f"{out_dir}/part-{country}-{i:04d}.parquet")]
    log(f"[{country}] s1={len(s1)} (blocking {len(s1_rows)}) s2={len(tg['S2'])} s3={len(tg['S3'])}; {len(todo)}/{n_chunks} chunks to do")
    if not todo:
        return

    # One fit per channel over the whole partition; slices share one vocabulary.
    order = pd.concat([s1, tg["S2"], tg["S3"]], ignore_index=True)
    n1, n2 = len(s1), len(tg["S2"])
    mats = {}
    if "c2" in CHANNELS:
        t0 = time.time()
        m = _fit(order[TF["c2"]["field"]])
        mats["c2"] = (m[:n1], m[n1:n1 + n2].T.tocsr(), m[n1 + n2:].T.tocsr())
        log(f"[{country}] C2 fit {time.time()-t0:.0f}s")
    if "c3" in CHANNELS:
        t0 = time.time()
        m = _fit(_c3_text(order))
        mats["c3"] = (m[:n1], m[n1:n1 + n2].T.tocsr(), m[n1 + n2:].T.tocsr())
        log(f"[{country}] C3 fit {time.time()-t0:.0f}s")
    if "c5" in CHANNELS:
        t0 = time.time()
        m = _fit(_c5_text(order))
        mats["c5"] = (m[:n1], m[n1:n1 + n2].T.tocsr(), m[n1 + n2:].T.tocsr())
        log(f"[{country}] C5 fit {time.time()-t0:.0f}s")
    del order
    if "c4" in CHANNELS:
        tok_df = pd.concat([s1, tg["S2"], tg["S3"]])["name_ascii"].str.split(" ").explode()
        df_counts = tok_df.value_counts()
        c4_tgt = {}
        for s in ("S2", "S3"):
            side = _c4_side(tg[s], df_counts)
            size = side.groupby(["tok", "postcode_like"])["entity_id"].transform("size")
            c4_tgt[s] = side[size <= CFG["c4"]["max_block"]]

    for ci in todo:
        t0 = time.time()
        rows = s1_rows[ci * CFG["s1_chunk"]: (ci + 1) * CFG["s1_chunk"]]
        s1c = s1.iloc[rows]
        ids = s1c["entity_id"].to_numpy()
        parts = []
        for s in ("S2", "S3"):
            tids = tg[s]["entity_id"].to_numpy()
            if "c1" in CHANNELS:
                p = generate_c1_pairs(s1c, tg[s])
                parts.append(p.assign(target_source=s, ch_c1=True))
            for ch in ("c2", "c3", "c5"):
                if ch in CHANNELS:
                    a, b2, b3 = mats[ch]
                    p = _topk(ids, a[rows], tids, b2 if s == "S2" else b3, TF[ch]["top_k"], TF[ch]["floor"], ch)
                    parts.append(p.assign(target_source=s))
            if "c4" in CHANNELS:
                p = _c4_pairs(_c4_side(s1c, df_counts), c4_tgt[s], df_counts)
                parts.append(p.assign(target_source=s))
        if c6 is not None:
            parts.append(c6[c6["s1_id"].isin(set(ids))])
        out = _union_cap([p for p in parts if len(p)])
        out.to_parquet(f"{out_dir}/part-{country}-{ci:04d}.parquet", compression="snappy", index=False)
        log(f"[{country}] chunk {ci+1}/{n_chunks}: {len(rows)} S1 -> {len(out)} pairs in {time.time()-t0:.0f}s")


def read_candidates(split: str, tag: str, columns=None) -> pd.DataFrame:
    files = sorted(glob.glob(f"cache/{split}/cand_{tag}/part-*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["train", "test"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sample-n", type=int, default=None)
    ap.add_argument("--s1-ids", default=None, help="parquet with an s1_id column (overrides --sample-n)")
    args = ap.parse_args()

    t_all = time.time()
    recs = pd.read_parquet(f"cache/{args.split}/records.parquet", columns=REC_COLS)
    recs["country"] = recs["country"].fillna("__none__")
    keep = None
    if args.s1_ids:
        keep = set(pd.read_parquet(args.s1_ids)["s1_id"])
    elif args.sample_n:
        from src.folds import stratified_s1_sample
        keep = set(stratified_s1_sample(pd.read_parquet("cache/train/folds.parquet"), args.sample_n))
    log(f"{args.split}: {len(recs)} records; S1 kept: {'all' if keep is None else len(keep)}")

    c6 = None
    c6_path = f"cache/{args.split}/cand_c6.parquet"
    if "c6" in CHANNELS:
        if os.path.exists(c6_path):
            c6 = pd.read_parquet(c6_path)
            if keep is not None:
                c6 = c6[c6["s1_id"].isin(keep)]
            log(f"C6: {len(c6)} dense pairs merged")
        else:
            log("C6: cand_c6.parquet not found -- running WITHOUT the dense channel")

    out_dir = f"cache/{args.split}/cand_{args.tag}"
    os.makedirs(out_dir, exist_ok=True)
    # The exact S1 set this run blocks, INCLUDING S1 that end up with zero
    # candidates -- they are still in the evaluation denominator.
    s1_all = recs.loc[recs["source"] == "S1", "entity_id"]
    s1_blocked = s1_all if keep is None else s1_all[s1_all.isin(keep)]
    pd.DataFrame({"s1_id": s1_blocked.to_numpy()}).to_parquet(f"{out_dir}/_s1_ids.parquet", index=False)
    for country, recs_c in recs.groupby("country", sort=True):
        c6_c = None if c6 is None else c6[c6["s1_id"].isin(set(recs_c.loc[recs_c["source"] == "S1", "entity_id"]))]
        block_country(country, recs_c, keep, c6_c, out_dir)
    del recs

    cands = read_candidates(args.split, args.tag, ["s1_id", "cand_id", "target_source", "ch_c1", "ch_c2", "ch_c3", "ch_c4", "ch_c5", "ch_c6"])
    runtime = time.time() - t_all
    write_manifest(f"{out_dir}/_all", "blocking", len(cands), runtime,
                   {"split": args.split, "tag": args.tag, "cfg": CFG, "sample_n": args.sample_n, "c6": c6 is not None})
    log(f"{out_dir}: {len(cands)} pairs, {cands['s1_id'].nunique()} S1, {runtime:.0f}s")

    if args.split == "train":
        report = blocking_report(cands, keep)
        with open(f"cache/train/blocking_report_{args.tag}.json", "w") as f:
            json.dump(report, f, indent=2)
        log(json.dumps(report, indent=2))


def blocking_report(cands: pd.DataFrame, keep) -> dict:
    from src.validate_local import bulk_entity_metrics, macro_metrics
    folds = pd.read_parquet("cache/train/folds.parquet")
    labels = pd.read_parquet("cache/train/labels.parquet")
    s1 = folds if keep is None else folds[folds["s1_id"].isin(keep)]
    true = labels[labels["s1_id"].isin(set(s1["s1_id"]))].rename(columns={"true_id": "id"})
    cp = cands[["s1_id", "cand_id"]].rename(columns={"cand_id": "id"})
    hit = true.merge(cp, on=["s1_id", "id"])
    rep = {"n_s1": len(s1), "n_pairs": len(cands), "pairs_per_s1": len(cands) / max(1, len(s1)),
           "pair_recall": len(hit) / max(1, len(true)),
           "oracle_f0_5": macro_metrics(bulk_entity_metrics(true, hit, s1["s1_id"]))["macro_f0_5"]}
    for c, g in s1.groupby("country"):
        ids = set(g["s1_id"])
        t, h = true[true["s1_id"].isin(ids)], hit[hit["s1_id"].isin(ids)]
        rep[f"{c}_pair_recall"] = len(h) / max(1, len(t))
        rep[f"{c}_oracle_f0_5"] = macro_metrics(bulk_entity_metrics(t, h, g["s1_id"]))["macro_f0_5"]
    # Unique contribution per channel: true pairs ONLY that channel found.
    th = cands.merge(true.rename(columns={"id": "cand_id"}), on=["s1_id", "cand_id"])
    chs = ["ch_c1", "ch_c2", "ch_c3", "ch_c4", "ch_c5", "ch_c6"]
    for ch in chs:
        others = th[[c for c in chs if c != ch]].any(axis=1)
        rep[f"{ch}_found"] = int(th[ch].sum())
        rep[f"{ch}_unique"] = int((th[ch] & ~others).sum())
    return rep


if __name__ == "__main__":
    main()
