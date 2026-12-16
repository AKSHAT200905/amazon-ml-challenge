import numpy as np
import pandas as pd

from src.stage2 import SIB_COLUMNS, sibling_features


class _Ctx:
    def __init__(self, ids, names, addrs, vecs):
        self.row = pd.Index(ids)
        self.name = np.array(names, dtype=object)
        self.addr = np.array(addrs, dtype=object)
        self.emb_name = np.asarray(vecs, dtype=np.float16)
        self.emb_addr = np.asarray(vecs, dtype=np.float16)


def test_sibling_features_small_case():
    ids = ["S2-a", "S2-b", "S3-c", "S2-d"]
    v = np.eye(4)[[0, 0, 1, 2]]          # a and b identical vectors
    ctx = _Ctx(ids, ["acme", "acme co", "zzz", "solo"], ["1 main st"] * 3 + ["9 elm"], v)
    c = pd.DataFrame({"s1_id": ["S1-x", "S1-x", "S1-x", "S1-y"], "cand_id": ids,
                      "target_source": ["S2", "S2", "S3", "S2"], "p1": [0.9, 0.3, 0.6, 0.4]})
    f = sibling_features(c, ctx).set_index("cand_id")
    assert list(f.columns[1:]) == SIB_COLUMNS
    assert f.loc["S2-a", "p1_rank_s1"] == 1 and f.loc["S2-b", "p1_rank_s1"] == 3
    assert f.loc["S2-a", "p1_max_other_same_src"] == np.float32(0.3)
    assert f.loc["S2-b", "p1_max_other_same_src"] == np.float32(0.9)
    assert f.loc["S2-b", "p1_max_other_src"] == np.float32(0.6)
    assert f.loc["S2-a", "top_sib_p"] == np.float32(0.6)      # best OTHER = c
    assert f.loc["S2-b", "top_sib_p"] == np.float32(0.9)      # best other = a
    assert f.loc["S2-b", "top_sib_emb_name_cos"] == 1.0       # b vs a identical
    assert f.loc["S2-b", "n_strong_same_src"] == 1 and f.loc["S2-b", "n_strong_other_src"] == 1
    assert np.isnan(f.loc["S2-d", "top_sib_p"])               # lone candidate
    assert np.isnan(f.loc["S2-d", "p1_max_other_src"])
