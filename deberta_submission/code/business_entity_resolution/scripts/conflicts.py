"""Label-free false-merge proxy for test outputs (never uploads anything).
Each S2/S3 record belongs to <= 1 S1 (train labels: 0 of 7.64M), so a record accepted by 2+ S1 is
a guaranteed false merge on at least one side. Prints, per country: S1, singleton rate, matches/S1,
share of matches on multiply-claimed records, S1 touched.
  python scripts/conflicts.py output_e5x output_band output_band_excl ..."""
import sys
import pandas as pd
s1 = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False)[["entity_id", "country"]]
s1 = s1.rename(columns={"entity_id": "source1_entity_id"})
rows = []
for d in sys.argv[1:]:
    m = pd.read_csv(f"{d}/matching_results.tsv", sep="\t", dtype=str, keep_default_na=False).merge(s1)
    x = m.assign(t=m.matched_entity_ids.str.split(",")).explode("t")
    x = x[x.t != ""]
    dup = x.t.duplicated(keep=False)
    for c, g in m.groupby("country"):
        xc, dc = x[x.country == c], dup[x.country == c]
        rows.append({"file": d, "country": c, "S1": len(g),
                     "singleton_rate": round((g.matched_entity_ids == "").mean(), 4),
                     "matches_per_S1": round(len(xc) / len(g), 3),
                     "shared_rate": round(dc.mean(), 4) if len(xc) else 0.0,
                     "S1_touched": int(xc[dc].source1_entity_id.nunique())})
print(pd.DataFrame(rows).to_string(index=False))
