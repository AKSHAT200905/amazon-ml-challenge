"""Compare two matching_results.tsv (never uploads): per country, matches only in A, only in B, S1 changed.
  python scripts/diff_outputs.py output_s2 output_s2v"""
import sys
import pandas as pd
a_dir, b_dir = sys.argv[1], sys.argv[2]
s1 = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False).set_index("entity_id")["country"]
def pairs(d):
    m = pd.read_csv(f"{d}/matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
    x = m.assign(t=m.matched_entity_ids.str.split(",")).explode("t")
    x = x[x.t != ""][["source1_entity_id", "t"]]
    return x
A, B = pairs(a_dir), pairs(b_dir)
j = A.merge(B, how="outer", indicator=True)
j["country"] = s1.reindex(j.source1_entity_id).to_numpy()
r = j.groupby(["country", "_merge"]).size().unstack(fill_value=0).rename(
    columns={"left_only": f"only_{a_dir}", "right_only": f"only_{b_dir}", "both": "both"})
r["S1_changed"] = j[j._merge != "both"].groupby("country").source1_entity_id.nunique()
print(r.fillna(0).astype(int).to_string())
