"""Pre-upload sanity report for a matching_results.tsv (never uploads anything).
  python scripts/sanity_output.py output_e5x"""
import sys
import pandas as pd
d = sys.argv[1] if len(sys.argv) > 1 else "output"
m = pd.read_csv(f"{d}/matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
s1 = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False)
print(f"{d}: rows {len(m)} | test S1 {len(s1)} | unique S1 {m.source1_entity_id.nunique()} | "
      f"all test S1 present {set(m.source1_entity_id) == set(s1.entity_id)}")
m["n"] = m.matched_entity_ids.map(lambda x: 0 if x == "" else len(x.split(",")))
m = m.merge(s1[["entity_id", "country"]].rename(columns={"entity_id": "source1_entity_id"}), how="left")
g = m.groupby(m.country.fillna("?")).agg(S1=("n", "size"), singleton_rate=("n", lambda x: (x == 0).mean()),
                                         mean_matches=("n", "mean"))
print(g.round(4).to_string())
ids = m.matched_entity_ids.str.split(",").explode()
ids = ids[ids != ""]
print(f"total matches {len(ids)} | duplicate target ids across S1 {int(ids.duplicated().sum())} | "
      f"S2 {int(ids.str.startswith('S2-').sum())} S3 {int(ids.str.startswith('S3-').sum())}")
print("train reference: singleton rate 0.0558; mean true matches per S1 ~3.46")
