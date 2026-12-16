# TASKS.md — Work Queue (Day 1)

One card per work session. Start each in plan mode, fill in PREDICTED before running, then report in the GUIDELINES.md §7 format and append to `experiments/experiment_log.md`. Cards T0–E4 are pre-approved (GUIDELINES.md §6) except any leaderboard upload.

---

## T0 — Reconcile rules with STRATEGY §0 (Track C, ~20 min)
**Do:** Compare the STRATEGY §0 "PS fact to confirm" table with GUIDELINES.md §1–5 and the official guidelines. Mark each item confirmed / corrected / still unknown.
**Known already:** empty-vs-empty scores 1.0; false match on a singleton scores 0; empty string for no match; candidate_pairs.tsv is audited, not scored; public/private split is organizer-side. We submit predictions, not code, so inference runtime is limited only by our own time.
**Still to settle:** score when truth is non-empty and prediction empty (assume 0); whether one S2/S3 record may belong to several S1 (answer from train labels in T1).
**Done when:** STRATEGY §0 table updated; any correction that changes a design choice is flagged to the user.

## T1 — EDA gates (Track A, ~60 min)
**Do:** Compute the STRATEGY §8 EDA table on train, plus the script mix per source and country for train and test.
**Output:** `experiments/eda.md` with: cardinality histogram (by S2/S3), singleton rate, S2/S3 reuse rate, cross-country true-pair rate, missingness by matched vs singleton, script mix train vs test, a 50-pair noise audit summary, a 100-candidate label-exhaustiveness read (after E2 exists; leave a placeholder).
**Decisions it unlocks:** country partitioning in blocking; target-side exclusivity; whether Devanagari exists in train (if not, it is unmeasurable like France).

## E0 — Scorer, leakage test, validator wrapper (Track C, ~45 min)
**Do:** `src/validate_local.py` (entity-level macro F_0.5, precision, recall, singleton accuracy) + `tests/test_scorer.py` using every row of the STRATEGY §1 entity-score table + `tests/test_folds.py` (no S1 id in two folds; lockbox disjoint) + write `cache/train/folds.parquet` and `labels.parquet` per CONTRACTS.md.
**Done when:** all tests pass; `validate_submission.py` wrapped in a one-line make/just target.
**Predicted:** n/a (infrastructure).

## E1 — Exact-key baseline end to end (Track C, ~60 min)
**Do:** Minimal `normalization.py` (CONTRACTS §1 fields), C1 exact-key blocking only, predict every C1 pair as a match, write both output files for test, run the validator.
**Measure:** out-of-fold macro F_0.5, precision, recall, singleton accuracy on train folds (no model, so all folds score the same rule).
**Then:** propose submission #1 using the GUIDELINES.md §6 template. Purpose: format check and a public-LB anchor, not score.
**Predicted:** high precision, low recall; write the F_0.5 guess before running.

## E2 — Blocking union C1–C3 (Track A, ~2 h)
**Do:** C2 and C3 with sparse_dot_topn, K = 25 per channel per source, floor 0.2, per-split IDF, ASCII-folded pass for non-Latin names, cap ~60 per S1, country partitioning if T1 allows. Write candidates + blocking report per CONTRACTS §4.
**Measure:** pair recall by source and country, oracle macro F_0.5, candidates per S1, unique pairs per channel, runtime per channel.
**Done when:** pair recall ≥ 0.97 or the gap is explained by a named miss bucket (sample 50 missed pairs).
**Predicted:** write recall and oracle F_0.5 guesses first.

## E3 — Logistic regression + tuned t1 (Track B, ~60 min)
**Do:** Core feature groups from STRATEGY §4 (skip phonetic and embeddings) → `features_*.parquet`. Standardized logistic regression, C ∈ {0.1, 1, 10}, out-of-fold over 5 folds. `src/decide.py` sweeps t1 (t2 = t1 for now) on out-of-fold scores.
**Measure:** the full GUIDELINES.md §7 metric set; runtime for feature computation on full train.
**Predicted:** write before running.

## E4 — LightGBM + isotonic + t1/t2 (Track B + C, ~90 min)
**Do:** LightGBM (num_leaves 63, min_child_samples 200, lr 0.05, feature_fraction 0.8, early stopping on logloss, scale_pos_weight 1) on the same features, 5-fold out-of-fold, isotonic on out-of-fold scores, joint t1/t2 sweep. Plot F_0.5 vs t1 separately for US and India.
**Keep rule:** becomes primary if it beats E3 by ≥ 1 point; if not, check features and leakage before tuning trees.
**Then:** error analysis (50 FP, 50 FN, bucketed per STRATEGY §11), write test scores and outputs, validator, then propose submission #2 via the GUIDELINES.md §6 template.
**Predicted:** write before running, including expected tuned t1 and t2.
