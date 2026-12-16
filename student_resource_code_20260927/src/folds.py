"""Build cache/train/folds.parquet and cache/train/labels.parquet (CONTRACTS.md sec.2/3).

Fixed seed; written once and never regenerated during the challenge (CONTRACTS.md).
Split unit is the S1 entity (STRATEGY.md sec.8): a 10% lockbox is carved out first,
then the remaining 90% is divided into 5 folds, both stratified on
cardinality_bucket x country so no fold/lockbox is skewed toward singletons,
heavy multi-match entities, or one country.

Run: python -m src.folds
"""
import os
import time

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.manifest import write_manifest

DATA_DIR = "dataset/train"
OUT_DIR = "cache/train"
RANDOM_STATE = 42
N_FOLDS = 5
LOCKBOX_FRAC = 0.10


def _cardinality_bucket(n: int) -> str:
    if n >= 3:
        return "3+"
    return str(n)


def build_folds_and_labels(s1_path: str, gt_path: str):
    s1 = pd.read_csv(s1_path, sep="\t", dtype=str, keep_default_na=False)
    gt = pd.read_csv(gt_path, sep="\t", dtype=str, keep_default_na=False)

    def _matched_ids(s: str):
        s = s.strip()
        return s.split(",") if s else []

    gt["matched_list"] = gt["matched_entity_ids"].map(_matched_ids)
    gt["cardinality"] = gt["matched_list"].map(len)

    meta = s1[["entity_id", "country"]].rename(columns={"entity_id": "s1_id"})
    meta = meta.merge(
        gt[["source1_entity_id", "cardinality"]].rename(columns={"source1_entity_id": "s1_id"}),
        on="s1_id",
        how="left",
    )
    assert meta["cardinality"].notna().all(), "every S1 id must have a ground-truth row"
    meta["cardinality"] = meta["cardinality"].astype(int)
    meta["strata"] = meta["cardinality"].map(_cardinality_bucket) + "_" + meta["country"]

    rest_meta, lockbox_meta = train_test_split(
        meta, test_size=LOCKBOX_FRAC, stratify=meta["strata"], random_state=RANDOM_STATE
    )
    lockbox_meta = lockbox_meta.copy()
    lockbox_meta["fold"] = "lockbox"

    rest_meta = rest_meta.reset_index(drop=True)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rest_meta["fold"] = ""
    for fold_idx, (_, val_idx) in enumerate(skf.split(rest_meta, rest_meta["strata"])):
        rest_meta.loc[val_idx, "fold"] = str(fold_idx)
    assert (rest_meta["fold"] != "").all()

    folds = pd.concat([rest_meta, lockbox_meta], ignore_index=True)[
        ["s1_id", "fold", "cardinality", "country"]
    ]

    labels_rows = []
    for row in gt.itertuples(index=False):
        for true_id in row.matched_list:
            labels_rows.append((row.source1_entity_id, true_id))
    labels = pd.DataFrame(labels_rows, columns=["s1_id", "true_id"])

    return folds, labels


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    folds, labels = build_folds_and_labels(
        f"{DATA_DIR}/train_source1.tsv", f"{DATA_DIR}/train_ground_truth.tsv"
    )
    runtime_s = time.time() - t0

    folds_path = f"{OUT_DIR}/folds.parquet"
    labels_path = f"{OUT_DIR}/labels.parquet"
    folds.to_parquet(folds_path, compression="snappy", index=False)
    labels.to_parquet(labels_path, compression="snappy", index=False)

    config = {"random_state": RANDOM_STATE, "n_folds": N_FOLDS, "lockbox_frac": LOCKBOX_FRAC}
    write_manifest(folds_path, "folds", len(folds), runtime_s, config)
    write_manifest(labels_path, "labels", len(labels), runtime_s, config)

    print(f"folds.parquet: {len(folds)} rows")
    print(folds["fold"].value_counts())
    print(f"\nlabels.parquet: {len(labels)} rows")


def stratified_s1_sample(folds: pd.DataFrame, n: int, random_state: int = RANDOM_STATE) -> list:
    """Stratified (country x singleton) S1 sample from cache/train/folds.parquet,
    excluding the lockbox (untouched until final selection, GUIDELINES.md sec.3).
    Same pattern the project's earlier baseline (src/experiment_baseline.py)
    used, and what GUIDELINES.md sec.8 calls for: develop/measure on a sample,
    full data only once an approach is believed correct. Shared by src/blocking.py
    and src/run_e3.py so both stages sample the same way with the same seed."""
    pool = folds[folds["fold"] != "lockbox"].copy()
    pool["is_singleton"] = pool["cardinality"] == 0
    pool["strata"] = pool["country"] + "_" + pool["is_singleton"].astype(str)
    frac = min(n / len(pool), 1.0)
    sample, _ = train_test_split(pool, train_size=frac, stratify=pool["strata"], random_state=random_state)
    return sample["s1_id"].tolist()


if __name__ == "__main__":
    main()
