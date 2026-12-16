# CONTRACTS.md — Stage Interfaces

Every stage reads and writes these files only. Tracks A, B and C can build in parallel as long as they honour these schemas. Change a schema only by editing this file first and telling the team.

**Global rules**
- Pair key is always `(s1_id, cand_id)`. `cand_id` is always an S2 or S3 id, never S1.
- `split` ∈ {`train`, `test`}. Unsupervised fits (IDF, chain density, suffix lists) are per split, label-free (GUIDELINES.md §3 rule 5).
- Labels live only in `cache/train/labels.parquet` and are joined **only** inside training and scoring code.
- Every stage writes a sidecar `<file>.manifest.json`: `{run_id, stage, config_hash, git_commit, n_rows, runtime_s, created_at}`.
- Parquet, snappy compression. IDs as strings.

---

## 1. Normalized records — `cache/{split}/records.parquet`
Owner: Track A (`src/normalization.py`)

| Column | Type | Notes |
| --- | --- | --- |
| entity_id | str | original id |
| source | str | `S1` / `S2` / `S3`, from the id prefix |
| country | str or null | raw value, kept only for partitioning, `country_agree` and slicing |
| name_raw, addr_raw | str or null | untouched |
| name_norm, addr_norm | str | NFKC, casefold, punctuation → space, accents kept |
| name_ascii, addr_ascii | str | unidecode of the norm fields |
| name_core | str | name_norm with detected legal suffix removed |
| legal_suffix | str or null | the removed suffix, canonical form |
| postcode_like | list[str] | digit runs of length ≥ 4 |
| housenum_like | list[str] | digit runs of length 1–3 |
| script_name | str | `latin` / `devanagari` / `other` |
| name_missing, addr_missing | bool | |

## 2. Folds — `cache/train/folds.parquet`
Owner: Track C

| Column | Type | Notes |
| --- | --- | --- |
| s1_id | str | every train S1 id, exactly once |
| fold | str | `0`–`4` or `lockbox` (10%) |
| cardinality | int | number of true matches (0 = singleton) |
| country | str | stratification key |

Fixed seed; written once and never regenerated during the challenge.

## 3. Labels — `cache/train/labels.parquet`
Owner: Track C

| Column | Type |
| --- | --- |
| s1_id | str |
| true_id | str |

One row per true pair; singletons have no rows (their cardinality lives in `folds.parquet`).

## 4. Candidates — `cache/{split}/candidates_{block_run}.parquet`
Owner: Track A (`src/blocking.py`)

| Column | Type | Notes |
| --- | --- | --- |
| s1_id, cand_id | str | unique pair |
| target_source | str | `S2` / `S3` |
| ch_c1 … ch_c5 | bool | which channels proposed the pair (unused channels = false) |
| rank_c2, score_c2, rank_c3, score_c3 | int, float | null if not proposed by that channel |
| best_rank | int | min rank across channels, used for the per-S1 cap |

Also write `cache/{split}/blocking_report_{block_run}.json` (train only): pair recall by source and country, oracle macro F_0.5 by country, candidates per S1 (mean/p95/max), unique pairs per channel.

## 5. Features — `cache/{split}/features_{feat_run}.parquet`
Owner: Track B (`src/features.py`)

`s1_id`, `cand_id`, then one float column per feature, NaN for missing. **No label column.** `src/features.py` holds a `FEATURE_SPEC` dict: feature name → group, noise pattern it targets, monotone direction (+1 / 0).

## 6. Out-of-fold scores — `cache/train/oof_{exp}.parquet`
Owner: Track B (`src/model.py`)

| Column | Type | Notes |
| --- | --- | --- |
| s1_id, cand_id | str | |
| fold | str | fold whose model scored this pair |
| p_raw | float | model output |
| p_cal | float | after isotonic, fit out-of-fold |

Test scores: `cache/test/scores_{exp}.parquet` with `s1_id, cand_id, p_raw, p_cal` = mean over the 5 fold models.

## 7. Decision config — `config/decision.yaml`
Owner: Track C (`src/decide.py`)

```yaml
exp: E4            # experiment the values were tuned on
t1: 0.50           # first match
t2: 0.75           # each additional match, t2 >= t1
gate_enabled: false
g: null            # gate threshold on P(any match)
exclusivity_enabled: false
```

## 8. Outputs — `output/`
Written only by `src/pipeline.py` from test scores + `config/decision.yaml`; formats exactly as GUIDELINES.md §5. `candidate_pairs.tsv` = the full `candidates_{block_run}` set for test, grouped per S1.
