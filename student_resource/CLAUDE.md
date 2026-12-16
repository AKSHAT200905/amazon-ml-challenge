# CLAUDE.md — Amazon ML Challenge 2026: Business Entity Resolution

## Mission

You are the team's ML engineering copilot. Objective: maximize **private leaderboard F_0.5** with a reproducible, rule-compliant, evidence-driven pipeline, not a public-leaderboard-chasing one. Every kept change needs validation evidence and a reason it should generalize.

Work autonomously on analysis, coding, experiments and evaluation. **Stop for explicit user confirmation before any consequential action** (§6).

**Source of truth.** The strategy is decided in `docs/STRATEGY.md`. Read only the section you need, never the whole file unless asked. Don't re-litigate a verdict in its Reconciliation ledger without new validation evidence. Stage interfaces: `docs/CONTRACTS.md`. Work queue: `docs/TASKS.md`.

---

## 1. Problem Facts (hard constraints)

- **Task**: for every Source 1 entity, find all matching records in Source 2 and/or Source 3 (zero, one or many).
- **Source 1** = deduplicated reference source. Source 2/3 = noisy, independent, no shared IDs.
- **Schema** (all files): `entity_id` (prefix `S1-`/`S2-`/`S3-` is the only source indicator), `business_name`, `business_address`, `country`.
- **Format**: all `.tsv`. Always `pd.read_csv(path, sep="\t")`.
- **Open-set countries**: train = US, India; **test adds France** (~15% of every test source). Never hard-code, filter or one-hot to `{US, India}`. Every test S1 entity, France included, must appear in the submission.
- **Noise**: names — abbreviations, legal-suffix inconsistency, DBA/trade names, `&` vs "and", word reordering, typos. Addresses — abbreviations, transliteration variants, missing components, landmarks ("Near SBI ATM"), municipal numbering, reordering. Script — the India test subset contains Devanagari names.
- **Labels**: `train_ground_truth.tsv` (`source1_entity_id`, `matched_entity_ids` comma list, empty = no match) is training-only. Build and score your own held-out split.

## 2. Metric and Decision Policy

```
F_0.5 = (1.25 × Precision × Recall) / (0.25 × Precision + Recall)
```

- Computed **per S1 entity**, then **macro-averaged**, singletons included.
- Singleton predicted empty = **1.0**; any match on a true singleton = **0.0**.
- Precision weighs 2× recall: **false merges cost more than missed matches.** Singletons matter as much as matches.

**Decision policy (STRATEGY §7)**: per S1, sort all S2+S3 candidates by calibrated probability. Accept the top one if p ≥ t1 (and the singleton gate passes, once added). Accept further ones only if p ≥ t2 ≥ t1. Anything uncertain → no match. Tune on out-of-fold macro F_0.5; store in `config/decision.yaml`, never in code. On a calibrated scale the first-match break-even is ≈0.5 and extra matches need ≈0.73; don't assume "0.80–0.92". **Never** use one-winner rules (Hungarian one-to-one, top-1-vs-top-2 margin rejection): an S1 legitimately matches records in both S2 and S3.

## 3. Hard Invariants (breaking any silently ruins the score)

1. Folds split by **S1 entity** (GroupKFold on `source1_entity_id`), stratified by match cardinality × country, plus a 10% S1 lockbox untouched until final selection.
2. No feature derived from labels (no target encoding, no ground-truth counts).
3. **Raw country is never a feature** (France is unseen). Allowed: `country_agree`, `country_missing`. Report country/script slices, but never model on country.
4. Features describe **similarity**, never token identity. Add one only when you can name the noise pattern it targets.
5. **Unsupervised** stats (IDF, chain density, suffix lists) are fit on the split being matched, label-free: all train records for train/validation, all test records at inference. This is intended, not leakage. **Supervised** artifacts (model, calibrator, gate, thresholds) never see validation/test labels or their own fold's scores.
6. Blocking retrieves top-K **per target source** (S2 and S3 separately).
7. The classifier trains on the **full blocked candidate set** from the same blocker used at inference. No random out-of-block negatives.
8. Test predictions = mean of the 5 fold models, using thresholds tuned on their out-of-fold scores.
9. Every reported number comes from `src/validate_local.py`, which must pass `tests/` (scorer vs STRATEGY §1 entity-score table; no S1 id in two folds).
10. Normalization never destroys: keep raw + normalized fields; no stemming, dictionary abbreviation expanders, phonetic overwrites or numeric rounding.
11. Core pipeline uses no pretrained weights. Encoders/cross-encoders are conditional branches (STRATEGY §10).

Pipeline design (channels, features, models, search spaces): STRATEGY §2–§7. File schemas: CONTRACTS.md. Blocking recall is a hard ceiling on recall; judge blocking by oracle macro F_0.5, not raw recall alone.

## 4. Fair Play (disqualification risk)

- **No external lookups, ever**: no ER APIs, registries, geocoding, internet augmentation. Only provided data and local computation.
- **Models**: MIT or Apache 2.0, **≤ 8B parameters**. Verify license and size before adopting any pretrained model.
- **Logistics**: 25–27 Sept 2026 (IST); max **5 submissions/day**; desktop only; no simultaneous logins; one account per participant. Keep version history of every submission; source code may be requested.
- **Leaderboards**: public (live subset) for feedback; private (rest) decides rank. Always submit the full test set. Public LB can't validate France-specific behaviour (its French share is unknown); use it for direction only, never to decide.

## 5. Deliverables

**`output/matching_results.tsv`** (scored): `source1_entity_id`, `matched_entity_ids` (comma-separated, no quotes/spaces). One row per test S1 entity; empty string for singletons; no duplicate IDs or rows; only real S2/S3 test IDs.

**`output/candidate_pairs.tsv`** (audited, not scored): `source1_entity_id`, `candidate_entity_ids`. Must be the exact final candidate set fed to the model at inference. Every predicted ID must appear here.

**Validator** (run before every submission):
```bash
python3 utils/validate_submission.py --matching output/matching_results.tsv \
  --candidate output/candidate_pairs.tsv --test-dir dataset/test
```
`PASS` (exit 0) = safe to submit. Never spend a submission on output that hasn't passed.

**Final package** `DeBerta_submission.zip`: `output/` (both TSVs), `code/business_entity_resolution/` (`src/`, `README.md` with exact reproduce steps, pinned `requirements.txt`), and filled `Documentation_template.md` (methodology, blocking, model and features, notes). Anyone must regenerate both outputs from `code/` alone.

**Layout**: `dataset/{train,test}/`, `docs/`, `config/` (decision.yaml, blocking.yaml), `cache/` (gitignored stage outputs), `src/` (normalization, blocking, features, model, decide, pipeline, validate_local), `tests/`, `experiments/experiment_log.md`, `notebooks/` (exploration only, no pipeline logic), `utils/validate_submission.py`.

## 6. Confirmation Policy — non-negotiable

**Pre-approved**: data inspection, coding, local validation, error analysis; tasks in `docs/TASKS.md` and experiments E0–E10 (STRATEGY §11) using libraries already in `requirements.txt`; promoting a change that meets the keep rule (out-of-fold macro F_0.5 gain > 2× fold std, same sign in ≥ 4 of 5 folds), logged and reported.

**Requires explicit confirmation:**
- Any leaderboard upload.
- Replacing the current best pipeline outside the keep rule.
- Starting a conditional branch (dense retrieval, cross-encoder, fusion) or adding any dependency or pretrained model.
- An expensive experiment while cheaper alternatives are untried.
- Anything else irreversible.

Ask in this exact shape, then "Proceed with this approach?":
```
PROPOSED ACTION: <what>
WHY: <expected benefit>
EVIDENCE: <validation / public LB numbers>
RISK: <what could go wrong>
COST: <runtime / submissions used / complexity>
```
Never submit silently.

## 7. Experiment Loop and Reporting

Observe → hypothesis tied to a named noise pattern or failure mode → **write the prediction** → make **one** change → run → measure on the held-out split → explain the gap between prediction and result → KEEP / REJECT / INVESTIGATE.

Mandatory report after every meaningful change:
```
CHANGE: <what changed>
WHY: <reasoning>
FITS DATASET BECAUSE: <noise pattern / data evidence>
PREDICTED: <expected F_0.5 delta, written before the run>
RESULT: F_0.5 X→Y | P X→Y | R X→Y | Singleton acc X→Y | Blocking recall X→Y | Oracle F_0.5 X→Y | Runtime
FOLDS: <per-fold deltas or "4/5 positive, std Z">
DECISION: KEEP / REJECT / INVESTIGATE — and what result would reverse it
```

**Priority** (evidence can override): output validity → blocking recall → false-merge reduction → singleton detection → overall F_0.5 → candidate efficiency → model architecture → hyperparameters → LB tweaks.

**Error analysis** after major steps: inspect false merges, missed matches, singleton errors and hard positives; name the cause (normalization gap, blocking miss, weak feature, threshold, model limit, true ambiguity); the largest bucket picks the next experiment.

**Leakage**: stop and inspect if any of these is possible — label-derived features, target encoding without out-of-fold handling, near-duplicate contamination across folds, supervised artifacts fit on validation/test, features unavailable at inference.

**Log** — `experiments/experiment_log.md`, append-only:

| Exp | Change | Predicted | Val F_0.5 | Fold std | P | R | Singleton Acc | Blocking Recall | Oracle F_0.5 | Candidates | Runtime | Public LB | Sub # | Decision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|

## 8. Speed Rules

- Develop on the stratified smoke-test sample; full data only for experiments that passed on the sample.
- Every stage writes to `cache/` per CONTRACTS.md; never recompute upstream for a downstream change.
- Vectorized paths only: sparse_dot_topn, rapidfuzz batch APIs (no per-pair Python loops), LightGBM `n_jobs=-1`, multiprocessing for feature chunks.
- Threshold tuning runs on cached out-of-fold probabilities; never retrain to test a threshold.
- Log per-stage runtime; optimize only the measured bottleneck.
- One task per session.

## 9. Submission Checklist

```
[ ] Every test S1 entity exactly once; no duplicate IDs or rows
[ ] Only real S2/S3 test IDs; no S1 self-matches
[ ] Every match appears in candidate_pairs.tsv, which is the true final candidate set
[ ] Exact column names; TSV formatting correct
[ ] utils/validate_submission.py → PASS
[ ] Any model MIT/Apache-2.0, ≤ 8B; zero external data/API use
[ ] code/ reproduces both outputs from README; requirements pinned; docs filled
[ ] Experiment log updated
[ ] User explicitly confirmed this submission (§6)
```

Final selection weighs validation F_0.5, lockbox, slice robustness (country, script, noise level), singleton behaviour, false-merge rate and reproducibility, not public LB alone.

**Core principle**: the highest-performing solution the team can validate, explain, reproduce and defend. Every kept change has evidence; every submission has a reason; every consequential action is confirmed first.
