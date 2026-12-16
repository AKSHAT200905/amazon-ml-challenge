"""Extra train S1 for the band-model data expansion (27 Sep). Non-lockbox train S1 never used by the e5s
stage-1 sample, drawn at random (seeded); batch 2 also excludes batch 1. Label-free selection.

  python -u -m src.sample_new_s1 e5n     # 600K -> cache/train/new_s1_e5n.parquet
  python -u -m src.sample_new_s1 e5n2    # 500K -> cache/train/new_s1_e5n2.parquet
"""
import sys

import pandas as pd

BATCHES = {"e5n": (600_000, 2027, []), "e5n2": (500_000, 2028, ["e5n"])}


def main(tag):
    n, seed, prev = BATCHES[tag]
    f = pd.read_parquet("cache/train/folds.parquet")
    used = set(pd.read_parquet("cache/train/cand_e5s/_s1_ids.parquet").s1_id)
    for p in prev:
        used |= set(pd.read_parquet(f"cache/train/new_s1_{p}.parquet").s1_id)
    pool = f[(f.fold != "lockbox") & ~f.s1_id.isin(used)]
    new = pool.sample(n, random_state=seed)
    new[["s1_id"]].to_parquet(f"cache/train/new_s1_{tag}.parquet", index=False)
    print(tag, "pool", len(pool), "new", len(new), new.country.value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1])
