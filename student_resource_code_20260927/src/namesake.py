"""Namesake competition features (label-free; identical on train and test).

Finding (27 Sep, submission #1 = 0.9403): French S1 entities come in exact-name groups in the SAME city
('Lille Ecole', 'Pessac Club SAS', 'Nantes Conseil') that differ only by street, and stage 1 accepts the
wrong namesake at p 0.91-0.98. For a candidate pair (s, t) we compare t's address with EVERY S1 in s's
exact-name group (same country, same name_core) -- retrieved or not -- so a record that fits another
namesake better is flagged even when that namesake never retrieved it (exclusivity cannot catch this).

Features (NaN when s has no namesake):
  ns_group     : size of s's name group (incl. s)
  ns_sim_own   : address similarity(t, s)                       [rapidfuzz token_sort_ratio / 100]
  ns_best_other: max similarity(t, s') over the other namesakes s'
  ns_margin    : ns_sim_own - ns_best_other   (< 0: another namesake fits the address better)
  ns_rank      : rank of s among its group by similarity to t (1 = best)
  ns_num_other : 1 if some other namesake has the same house number as t's address
Groups larger than MAX_GROUP keep the MAX_GROUP members most similar in address length (cheap proxy).
"""
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from src import CPU_BUDGET

MAX_GROUP = 300
NS_COLS = ["ns_group", "ns_sim_own", "ns_best_other", "ns_margin", "ns_rank", "ns_num_other"]


class NamesakeIndex:
    def __init__(self, split):
        r = pd.read_parquet(f"cache/{split}/records.parquet",
                            columns=["entity_id", "source", "country", "name_core", "addr_ascii", "housenum_like"])
        r["country"] = r["country"].fillna("__none__")
        self.addr = pd.Series(r["addr_ascii"].fillna("").to_numpy(), index=r["entity_id"].to_numpy())
        self.hn = pd.Series(r["housenum_like"].map(lambda x: x[0] if len(x) else "").to_numpy(),
                            index=r["entity_id"].to_numpy())
        s1 = r[r["source"] == "S1"]
        key = s1["country"] + "|" + s1["name_core"].fillna("")
        self.key_of = pd.Series(key.to_numpy(), index=s1["entity_id"].to_numpy())
        g = pd.DataFrame({"key": key.to_numpy(), "s1": s1["entity_id"].to_numpy()})
        size = g.groupby("key")["s1"].transform("size")
        g = g[size > 1]
        self.members = g.groupby("key")["s1"].agg(lambda x: list(x)[:MAX_GROUP])
        self.size = g.groupby("key").size()


def features(idx: NamesakeIndex, s1_ids, cand_ids) -> pd.DataFrame:
    s1_ids, cand_ids = np.asarray(s1_ids), np.asarray(cand_ids)
    n = len(s1_ids)
    out = pd.DataFrame({c: np.full(n, np.nan, np.float32) for c in NS_COLS})
    keys = idx.key_of.reindex(s1_ids).to_numpy()
    grp = idx.members.reindex(keys)
    has = grp.notna().to_numpy()
    if not has.any():
        return out
    rows = np.flatnonzero(has)
    ta_all = idx.addr.reindex(cand_ids[rows]).fillna("").tolist()
    own = process.cpdist(ta_all, idx.addr.reindex(s1_ids[rows]).fillna("").tolist(),
                         scorer=fuzz.token_sort_ratio, workers=CPU_BUDGET, dtype=np.float32) / 100
    ex = pd.DataFrame({"row": rows, "s1": s1_ids[rows], "t": cand_ids[rows], "m": grp.to_numpy()[rows]}).explode("m")
    ex = ex[ex["m"].to_numpy() != ex["s1"].to_numpy()]          # other namesakes only
    ta = idx.addr.reindex(ex["t"].to_numpy()).fillna("").tolist()
    ma = idx.addr.reindex(ex["m"].to_numpy()).fillna("").tolist()
    ex["sim"] = process.cpdist(ta, ma, scorer=fuzz.token_sort_ratio, workers=CPU_BUDGET, dtype=np.float32) / 100
    th = idx.hn.reindex(ex["t"].to_numpy()).to_numpy()
    mh = idx.hn.reindex(ex["m"].to_numpy()).to_numpy()
    ex["numeq"] = (th != "") & (th == mh)
    own_s = pd.Series(own, index=rows)
    ex["beats"] = ex["sim"].to_numpy() > own_s.reindex(ex["row"].to_numpy()).to_numpy()
    g = ex.groupby("row")
    best_other = g["sim"].max().reindex(rows).to_numpy()
    n_beat = g["beats"].sum().reindex(rows).fillna(0).to_numpy()
    numo = g["numeq"].max().reindex(rows).fillna(False).astype(np.float32).to_numpy()
    out.loc[rows, "ns_group"] = idx.size.reindex(keys[rows]).to_numpy(np.float32)
    out.loc[rows, "ns_sim_own"] = own
    out.loc[rows, "ns_best_other"] = best_other
    out.loc[rows, "ns_margin"] = own - best_other
    out.loc[rows, "ns_rank"] = (1 + n_beat).astype(np.float32)
    out.loc[rows, "ns_num_other"] = numo
    return out
