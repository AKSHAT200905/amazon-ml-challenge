"""Same-city namesake veto (27 Sep).

Rule: drop an accepted pair (s, t) when another S1 s' with the SAME name_core, SAME country and the SAME
locality (the digit-free comma segments of the S1 address: city / district / state) fits t's address better:
    sim(t, s') > sim(t, s) + DELTA          sim = rapidfuzz token_sort_ratio on addr_ascii / 100
Evidence:
  * French S1 come in same-name same-city groups differing only by street; stage 1 accepts the wrong one at
    p 0.91-0.98. Accepted pairs with a same-city namesake: train 3.6% vs French test 35%; the model cannot
    learn this from train (64 such cases per 120K accepted pairs).
  * Synthetic same-city twins built from train (same name + city, other street; also same house number):
    at DELTA 0.05 the veto hits the TRUE owner 0.27-0.52% of the time and catches 88-90% of wrong twins.
Label-free, global (no country rule), identical on train and test.
"""
import re

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from src import CPU_BUDGET

DELTA = 0.05


def _locality(a: str) -> str:
    toks = sorted({t for seg in str(a).lower().split(",") if not re.search(r"\d", seg)
                   for t in re.findall(r"[a-z]+", seg)})
    return " ".join(toks)


class VetoIndex:
    def __init__(self, split):
        r = pd.read_parquet(f"cache/{split}/records.parquet",
                            columns=["entity_id", "source", "country", "name_core", "addr_raw", "addr_ascii"])
        self.addr = pd.Series(r["addr_ascii"].fillna("").to_numpy(), index=r["entity_id"].to_numpy())
        s1 = r[r["source"] == "S1"]
        loc = s1["addr_raw"].fillna("").map(_locality)
        key = s1["country"].fillna("__none__") + "|" + s1["name_core"].fillna("") + "|" + loc
        key = key.where(loc != "", None)
        self.key_of = pd.Series(key.to_numpy(), index=s1["entity_id"].to_numpy())
        g = pd.DataFrame({"key": key.to_numpy(), "s1": s1["entity_id"].to_numpy()}).dropna()
        g = g[g.groupby("key")["s1"].transform("size") > 1]
        self.members = g.groupby("key")["s1"].agg(list)


def veto_mask(idx: VetoIndex, s1_ids, cand_ids, delta=DELTA) -> np.ndarray:
    """True where the pair should be DROPPED."""
    s1_ids, cand_ids = np.asarray(s1_ids), np.asarray(cand_ids)
    drop = np.zeros(len(s1_ids), bool)
    grp = idx.members.reindex(idx.key_of.reindex(s1_ids).to_numpy())
    rows = np.flatnonzero(grp.notna().to_numpy())
    if len(rows) == 0:
        return drop
    own = process.cpdist(idx.addr.reindex(cand_ids[rows]).fillna("").tolist(),
                         idx.addr.reindex(s1_ids[rows]).fillna("").tolist(),
                         scorer=fuzz.token_sort_ratio, workers=CPU_BUDGET, dtype=np.float32) / 100
    ex = pd.DataFrame({"row": rows, "s1": s1_ids[rows], "t": cand_ids[rows], "m": grp.to_numpy()[rows]}).explode("m")
    ex = ex[ex["m"].to_numpy() != ex["s1"].to_numpy()]
    sim = process.cpdist(idx.addr.reindex(ex["t"].to_numpy()).fillna("").tolist(),
                         idx.addr.reindex(ex["m"].to_numpy()).fillna("").tolist(),
                         scorer=fuzz.token_sort_ratio, workers=CPU_BUDGET, dtype=np.float32) / 100
    best = pd.Series(sim, index=ex["row"].to_numpy()).groupby(level=0).max()
    b = best.reindex(rows).to_numpy()
    drop[rows] = np.nan_to_num(b, nan=-1) > own + delta
    return drop
