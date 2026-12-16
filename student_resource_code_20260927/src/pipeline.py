"""Write output/matching_results.tsv and output/candidate_pairs.tsv (GUIDELINES.md
sec.5 / CONTRACTS.md sec.8) from a candidate set and a per-S1 prediction.

E1 has no model yet, so the only prediction rule available is "predict every
blocked candidate as a match" (TASKS.md E1). Later experiments (E3+) will add
a scored mode that reads cache/test/scores_{exp}.parquet + config/decision.yaml
and applies the t1/t2 decision policy (STRATEGY.md sec.7) instead of this rule.

Run: python -m src.pipeline --block-run c1
"""
import argparse
import os

import pandas as pd


def load_candidates(split: str, block_run: str) -> pd.DataFrame:
    return pd.read_parquet(f"cache/{split}/candidates_{block_run}.parquet")


def predict_all_candidates(candidates: pd.DataFrame) -> dict:
    """E1 rule: every blocked candidate is predicted a match. {s1_id: set(cand_id)}."""
    return candidates.groupby("s1_id")["cand_id"].apply(set).to_dict()


def write_outputs(s1_ids: list, matched_map: dict, candidates: pd.DataFrame, output_dir: str = "output"):
    os.makedirs(output_dir, exist_ok=True)

    matching_rows = [(s1, ",".join(sorted(matched_map.get(s1, set())))) for s1 in s1_ids]
    matching = pd.DataFrame(matching_rows, columns=["source1_entity_id", "matched_entity_ids"])
    matching.to_csv(f"{output_dir}/matching_results.tsv", sep="\t", index=False)

    cand_map = candidates.groupby("s1_id")["cand_id"].apply(set).to_dict()
    candidate_rows = [(s1, ",".join(sorted(cand_map.get(s1, set())))) for s1 in s1_ids]
    candidate_df = pd.DataFrame(candidate_rows, columns=["source1_entity_id", "candidate_entity_ids"])
    candidate_df.to_csv(f"{output_dir}/candidate_pairs.tsv", sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser(description="Write output/ from candidates (E1: predict-all rule)")
    parser.add_argument("--block-run", default="c1")
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()

    s1_test = pd.read_csv(
        "dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False
    )
    s1_ids = s1_test["entity_id"].tolist()

    candidates = load_candidates("test", args.block_run)
    matched_map = predict_all_candidates(candidates)
    write_outputs(s1_ids, matched_map, candidates, args.output_dir)

    n_matched = sum(1 for s1 in s1_ids if matched_map.get(s1))
    print(
        f"Wrote {args.output_dir}/matching_results.tsv and candidate_pairs.tsv for "
        f"{len(s1_ids)} test S1 entities ({n_matched} with >=1 predicted match)."
    )


if __name__ == "__main__":
    main()
