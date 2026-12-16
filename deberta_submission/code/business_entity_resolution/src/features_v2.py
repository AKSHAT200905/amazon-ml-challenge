"""E5 pair features, fully vectorized (GUIDELINES.md sec.8).

Differences from src/features.py (E3/E4):
- String metrics use rapidfuzz.process.cpdist: aligned pairwise scoring in
  multithreaded C++, no per-pair Python loop. At ~140M test pairs on 3 CPUs,
  the old per-pair loop would take hours.
- Token-set features (Jaccard, IDF overlap, rare unshared token, cross-field,
  numeric agreement) are row-wise products of gathered sparse token matrices.
- Name metrics run on the ROMANIZED fields (src/translit.py), so cross-script
  pairs get real similarity instead of 0 (lost E5b fix).
- New groups: e5 embedding cosines (name, address), cross-script flag, C4/C6
  retrieval context, IDF-weighted overlaps, address partial ratio.

Every feature is a similarity/agreement measure, never token or country
identity (GUIDELINES.md sec.3 rules 3-4). Unsupervised stats (token IDF, chain
density, PCA embeddings) are fit on the split being matched, label-free (rule 5).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from rapidfuzz import distance, fuzz, process
from sklearn.feature_extraction.text import CountVectorizer

from src import CPU_BUDGET

FEATURE_SPEC_V2 = {
    # name strings (romanized + accent-folded)
    "name_ratio": "typos, minor edits (native-script name_norm)",
    "name_ratio_ascii": "typos after romanization / accent folding",
    "name_token_sort_ratio": "word reordering",
    "name_token_set_ratio": "extra/missing words (DBA, suffix)",
    "name_partial_ratio": "one name is a substring of the other",
    "name_jaro_winkler": "typos, prefix-weighted",
    "name_core_ratio": "similarity once legal suffixes are stripped",
    "name_core_exact": "legal-suffix-stripped exact match",
    # name tokens
    "name_token_jaccard": "word overlap regardless of order",
    "name_idf_overlap": "overlap weighted by token rarity (chains share common words)",
    "max_idf_unshared_token": "a rare token present on only one side",
    # address
    "addr_ratio": "address typos/abbreviations",
    "addr_token_set_ratio": "address component reordering/omission",
    "addr_partial_ratio": "truncated address on one side",
    "addr_token_jaccard": "address word overlap",
    "addr_idf_overlap": "address overlap weighted by rarity (landmarks, street names)",
    # numbers
    "housenum_state": "house-number match(1)/conflict(-1)/missing(0)",
    "postcode_state": "postcode match(1)/conflict(-1)/missing(0)",
    "numeric_jaccard": "overlap of all digit runs",
    # cross field
    "name_tokens_in_other_addr": "name/address swapped at entry",
    "other_name_tokens_in_s1_addr": "name/address swapped at entry (reverse)",
    # embeddings (e5, PCA-128)
    "emb_name_cos": "semantic/transliteration/abbreviation name similarity",
    "emb_addr_cos": "semantic address similarity (landmarks, transliteration)",
    # missingness / length / script
    "name_missing_s1": "asymmetric missingness",
    "name_missing_other": "asymmetric missingness",
    "addr_missing_s1": "asymmetric missingness",
    "addr_missing_other": "asymmetric missingness",
    "name_len_ratio": "truncated/abbreviated name",
    "addr_len_ratio": "truncated address",
    "cross_script": "names in different scripts: string metrics are less reliable",
    # source / country (never raw country)
    "target_is_s2": "S2/S3 noise profiles differ",
    "country_agree": "country field agreement",
    "country_missing": "country field missing",
    # retrieval context
    "ch_c1": "exact key fired", "ch_c2": "name TF-IDF fired", "ch_c3": "name+addr TF-IDF fired",
    "ch_c4": "rare token + postcode fired", "ch_c5": "address TF-IDF fired", "ch_c6": "dense channel fired",
    "rank_c2": "C2 slot contest", "score_c2": "C2 cosine",
    "rank_c3": "C3 slot contest", "score_c3": "C3 cosine",
    "rank_c4": "C4 slot contest", "rank_c5": "C5 slot contest", "score_c5": "C5 address cosine", "rank_c6": "C6 slot contest", "score_c6": "C6 cosine",
    "n_channels": "agreement across channels",
    "gap_to_best_same_source": "margin to strongest rival candidate for this S1/source",
    "candidates_for_s1": "how contested this S1 is",
    "chain_density": "franchise branches need address evidence",
}
FEATURE_COLUMNS_V2 = list(FEATURE_SPEC_V2)

_REC_COLS = ["entity_id", "source", "country", "name_norm", "addr_norm", "name_ascii", "addr_ascii",
             "name_core", "postcode_like", "housenum_like", "script_name", "name_missing", "addr_missing"]


def _tok(s):
    return s.split()


class FeatureContext:
    """Per-split, label-free lookup structures, built once and shared by every
    candidate chunk."""

    def __init__(self, split: str, log=print):
        rec = pd.read_parquet(f"cache/{split}/records.parquet", columns=_REC_COLS)
        self.rec = rec
        self.row = pd.Index(rec["entity_id"].to_numpy())
        n = len(rec)
        log(f"features[{split}]: {n} records")

        # Shared token vocabulary over names and addresses (cross-field needs one).
        cv = CountVectorizer(tokenizer=_tok, lowercase=False, token_pattern=None, binary=True, dtype=np.float32)
        cv.fit(pd.concat([rec["name_ascii"], rec["addr_ascii"]]).values)
        self.name_bin = cv.transform(rec["name_ascii"].values).tocsr()
        self.addr_bin = cv.transform(rec["addr_ascii"].values).tocsr()
        name_idf = np.log(n / np.maximum(np.asarray(self.name_bin.sum(0)).ravel(), 1)).astype(np.float32)
        addr_idf = np.log(n / np.maximum(np.asarray(self.addr_bin.sum(0)).ravel(), 1)).astype(np.float32)
        self.name_idf = (self.name_bin @ sp.diags(name_idf)).tocsr()
        self.addr_idf = (self.addr_bin @ sp.diags(addr_idf)).tocsr()
        log(f"  token vocab {len(cv.vocabulary_)}")

        num = CountVectorizer(tokenizer=lambda x: x, preprocessor=None, lowercase=False, token_pattern=None,
                              binary=True, dtype=np.float32)
        allnum = [list(p) + list(h) for p, h in zip(rec["postcode_like"], rec["housenum_like"])]
        num.fit(allnum)
        self.pc_bin = num.transform([list(p) for p in rec["postcode_like"]]).tocsr()
        self.hn_bin = num.transform([list(h) for h in rec["housenum_like"]]).tocsr()
        self.num_bin = num.transform(allnum).tocsr()

        other = rec[rec["source"] != "S1"]
        cd = other.groupby(["source", "country", "name_core"]).size()
        self.chain = cd[cd >= 2]

        self.emb_name = np.load(f"cache/{split}/emb/name_pca128.npy", mmap_mode="r")
        self.emb_addr = np.load(f"cache/{split}/emb/addr_pca128.npy", mmap_mode="r")
        ids = np.load(f"cache/{split}/emb/entity_id.npy", mmap_mode="r")
        if len(ids) != n or ids[0] != rec["entity_id"].iat[0] or ids[-1] != rec["entity_id"].iat[-1]:
            raise SystemExit("embeddings are not aligned with records.parquet")
        log("  context ready")


def _rowdot(a, b):
    return np.asarray(a.multiply(b).sum(1)).ravel()


def _rowsum(a):
    return np.asarray(a.sum(1)).ravel()


def _cp(a, b, scorer, **kw):
    return process.cpdist(a, b, scorer=scorer, workers=CPU_BUDGET, dtype=np.float32, **kw)


def compute_features_v2(c: pd.DataFrame, ctx: FeatureContext) -> pd.DataFrame:
    """c: candidate rows (block.py schema). Returns s1_id, cand_id + FEATURE_COLUMNS_V2 (float32)."""
    ia = ctx.row.get_indexer(c["s1_id"].to_numpy())
    ib = ctx.row.get_indexer(c["cand_id"].to_numpy())
    if (ia < 0).any() or (ib < 0).any():
        raise ValueError("candidate id not found in records")
    A = ctx.rec.iloc[ia]
    B = ctx.rec.iloc[ib]
    f = {}

    na, nb = A["name_norm"].tolist(), B["name_norm"].tolist()
    xa, xb = A["name_ascii"].tolist(), B["name_ascii"].tolist()
    f["name_ratio"] = _cp(na, nb, fuzz.ratio) / 100
    f["name_ratio_ascii"] = _cp(xa, xb, fuzz.ratio) / 100
    f["name_token_sort_ratio"] = _cp(xa, xb, fuzz.token_sort_ratio) / 100
    f["name_token_set_ratio"] = _cp(xa, xb, fuzz.token_set_ratio) / 100
    f["name_partial_ratio"] = _cp(xa, xb, fuzz.partial_ratio) / 100
    f["name_jaro_winkler"] = _cp(xa, xb, distance.JaroWinkler.normalized_similarity)
    ca, cb = A["name_core"].tolist(), B["name_core"].tolist()
    f["name_core_ratio"] = _cp(ca, cb, fuzz.ratio) / 100
    f["name_core_exact"] = (A["name_core"].to_numpy() == B["name_core"].to_numpy()).astype(np.float32)

    # token-set features via gathered sparse rows
    nba, nbb = ctx.name_bin[ia], ctx.name_bin[ib]
    shared = _rowdot(nba, nbb)
    na_cnt, nb_cnt = _rowsum(nba), _rowsum(nbb)
    union = na_cnt + nb_cnt - shared
    f["name_token_jaccard"] = np.where(union > 0, shared / np.maximum(union, 1), 0)
    wa, wb = ctx.name_idf[ia], ctx.name_idf[ib]
    w_shared = _rowdot(wa, nbb)
    w_union = _rowsum(wa) + _rowsum(wb) - w_shared
    f["name_idf_overlap"] = np.where(w_union > 0, w_shared / np.maximum(w_union, 1e-6), 0)
    ua = wa - wa.multiply(nbb)
    ub = wb - wb.multiply(nba)
    f["max_idf_unshared_token"] = np.maximum(ua.max(1).toarray().ravel(), ub.max(1).toarray().ravel())

    aa, ab = A["addr_ascii"].tolist(), B["addr_ascii"].tolist()
    f["addr_ratio"] = _cp(aa, ab, fuzz.ratio) / 100
    f["addr_token_set_ratio"] = _cp(aa, ab, fuzz.token_set_ratio) / 100
    f["addr_partial_ratio"] = _cp(aa, ab, fuzz.partial_ratio) / 100
    aba, abb = ctx.addr_bin[ia], ctx.addr_bin[ib]
    a_sh = _rowdot(aba, abb)
    a_un = _rowsum(aba) + _rowsum(abb) - a_sh
    f["addr_token_jaccard"] = np.where(a_un > 0, a_sh / np.maximum(a_un, 1), 0)
    awa, awb = ctx.addr_idf[ia], ctx.addr_idf[ib]
    aw_sh = _rowdot(awa, abb)
    aw_un = _rowsum(awa) + _rowsum(awb) - aw_sh
    f["addr_idf_overlap"] = np.where(aw_un > 0, aw_sh / np.maximum(aw_un, 1e-6), 0)

    def _state(m):
        ma, mb = m[ia], m[ib]
        s, ca_, cb_ = _rowdot(ma, mb), _rowsum(ma), _rowsum(mb)
        return np.where((ca_ == 0) | (cb_ == 0), 0, np.where(s > 0, 1, -1)).astype(np.float32)

    f["housenum_state"] = _state(ctx.hn_bin)
    f["postcode_state"] = _state(ctx.pc_bin)
    nma, nmb = ctx.num_bin[ia], ctx.num_bin[ib]
    n_sh = _rowdot(nma, nmb)
    n_un = _rowsum(nma) + _rowsum(nmb) - n_sh
    f["numeric_jaccard"] = np.where(n_un > 0, n_sh / np.maximum(n_un, 1), 0)

    f["name_tokens_in_other_addr"] = np.where(na_cnt > 0, _rowdot(nba, abb) / np.maximum(na_cnt, 1), 0)
    f["other_name_tokens_in_s1_addr"] = np.where(nb_cnt > 0, _rowdot(nbb, aba) / np.maximum(nb_cnt, 1), 0)

    f["emb_name_cos"] = np.einsum("ij,ij->i", ctx.emb_name[ia].astype(np.float32), ctx.emb_name[ib].astype(np.float32))
    f["emb_addr_cos"] = np.einsum("ij,ij->i", ctx.emb_addr[ia].astype(np.float32), ctx.emb_addr[ib].astype(np.float32))

    f["name_missing_s1"] = A["name_missing"].to_numpy(np.float32)
    f["name_missing_other"] = B["name_missing"].to_numpy(np.float32)
    f["addr_missing_s1"] = A["addr_missing"].to_numpy(np.float32)
    f["addr_missing_other"] = B["addr_missing"].to_numpy(np.float32)
    la, lb = A["name_norm"].str.len().to_numpy(np.float32), B["name_norm"].str.len().to_numpy(np.float32)
    f["name_len_ratio"] = np.where((la > 0) & (lb > 0), np.minimum(la, lb) / np.maximum(np.maximum(la, lb), 1), 0)
    la, lb = A["addr_norm"].str.len().to_numpy(np.float32), B["addr_norm"].str.len().to_numpy(np.float32)
    f["addr_len_ratio"] = np.where((la > 0) & (lb > 0), np.minimum(la, lb) / np.maximum(np.maximum(la, lb), 1), 0)
    f["cross_script"] = (A["script_name"].to_numpy() != B["script_name"].to_numpy()).astype(np.float32)

    f["target_is_s2"] = (c["target_source"].to_numpy() == "S2").astype(np.float32)
    ca_, cb_ = A["country"].to_numpy(), B["country"].to_numpy()
    miss = pd.isna(ca_) | pd.isna(cb_)
    f["country_missing"] = miss.astype(np.float32)
    f["country_agree"] = np.where(miss, 0, ca_ == cb_).astype(np.float32)

    for col in ("ch_c1", "ch_c2", "ch_c3", "ch_c4", "ch_c5", "ch_c6"):
        f[col] = c[col].to_numpy(np.float32)
    for col in ("rank_c2", "score_c2", "rank_c3", "score_c3", "rank_c4", "rank_c5", "score_c5", "rank_c6", "score_c6"):
        f[col] = c[col].to_numpy(np.float32)
    f["n_channels"] = sum(f[k] for k in ("ch_c1", "ch_c2", "ch_c3", "ch_c4", "ch_c5", "ch_c6"))
    combo = np.nanmax(np.vstack([c["score_c2"].to_numpy(np.float32), c["score_c3"].to_numpy(np.float32),
                                 c["score_c5"].to_numpy(np.float32), c["score_c6"].to_numpy(np.float32), np.zeros(len(c), np.float32)]), axis=0)
    key = [c["s1_id"].to_numpy(), c["target_source"].to_numpy()]
    best = pd.Series(combo).groupby(key).transform("max").to_numpy()
    f["gap_to_best_same_source"] = best - combo
    f["candidates_for_s1"] = c.groupby("s1_id")["cand_id"].transform("size").to_numpy(np.float32)
    ck = pd.MultiIndex.from_arrays([c["target_source"].to_numpy(), A["country"].to_numpy(), A["name_core"].to_numpy()])
    f["chain_density"] = ctx.chain.reindex(ck).fillna(0).to_numpy(np.float32)

    out = pd.DataFrame({"s1_id": c["s1_id"].to_numpy(), "cand_id": c["cand_id"].to_numpy()})
    for k in FEATURE_COLUMNS_V2:
        out[k] = np.asarray(f[k], dtype=np.float32)
    return out
