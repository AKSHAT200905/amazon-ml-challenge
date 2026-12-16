# PROMPTS.md — Claude Code Kickoff and Task Prompts

Copy-paste prompts, one per session. Each prompt points Claude Code at a card in `docs/TASKS.md` or a row in STRATEGY §11 rather than restating it, so sessions stay short and consistent.

---

## 1. One-time setup (you, ~15 min)

1. Put `CLAUDE.md` at the repo root; `STRATEGY.md`, `CONTRACTS.md`, `TASKS.md` and this file in `docs/`.
2. Create `config/`, `cache/`, `tests/`, `experiments/experiment_log.md` (header row from CLAUDE.md §7). Add `cache/` to `.gitignore`. Commit.
3. **Parallel tracks.**
    - One machine, several sessions: one git worktree per track (`git worktree add ../amlc-A -b trackA`, same for B and C). Symlink a shared cache into each worktree (`ln -s ~/amlc-cache cache`) so tracks read each other's outputs. Keep the experiment log in the main worktree only.
    - Teammates on separate machines: each clones the repo and owns one track; merge via small PRs; share cache files only for full-data runs.
4. Open a session in each worktree and run `/context` once to confirm CLAUDE.md is listed under memory files.

## 2. How to run every session

1. `claude` in the track's worktree.
2. Set model and effort from the table below: `/model claude-opus-5-5` (or `claude-sonnet-5`, `claude-fable-5-1`), then `/effort medium` or `/effort high`. Or launch with `claude --model claude-opus-5-5 --effort high`.
3. Switch to plan mode (Shift+Tab), paste the prompt, review the plan, then let it run.
4. When the card is done: check the §7 report and the log row, commit, then start a fresh session for the next card. Don't change model or effort mid-session.

**Escalation rule.** Wrong because it skipped a file or didn't run tests → rerun with higher effort. Wrong with full context after a real attempt → next model up (Sonnet → Opus → Fable).

## 3. Model and effort per task

| Task | Track | Model | Effort | Why |
| --- | --- | --- | --- | --- |
| T0 Rules reconciliation | C | Opus 5.5 | medium | Short, needs judgment on design impact |
| T1 EDA gates | A | Opus 5.5 | medium | Data inspection plus interpretation |
| E0 Scorer, tests, folds | C | Opus 5.5 | high | Every later number depends on it |
| E1 Exact-key baseline | C | Opus 5.5 | medium | Well-specified end to end |
| E2 Blocking union | A | Opus 5.5 | medium | Scale engineering; raise to high if recall analysis stalls |
| E3 Features + logistic regression | B | Opus 5.5 | medium | Well-specified; lots of code |
| E4 LightGBM + calibration + t1/t2 | B + C | Opus 5.5 | high | Decision layer; precision is won here |
| E5 Blocking sweep + C4/C5 | A | Opus 5.5 | medium | Measured, rule-driven |
| E6 Singleton gate + E7 exclusivity | C | Opus 5.5 | high | Supervised abstention; leakage-prone |
| E8 Ablations, monotone, cross-country | B | Opus 5.5 | medium | Systematic runs |
| E9 LightGBM search | B | Sonnet 5 | default | Mechanical grid over cached features |
| E10 Expected-F0.5 set selection | C | Opus 5.5 | high | Subtle math; easy to get wrong |
| Error analysis session | any | Opus 5.5 | high | Diagnosis needs thoroughness |
| Runtime rehearsal | C | Sonnet 5 | default | Mechanical end-to-end run |
| Submission prep | C | Sonnet 5 | default | Mechanical; the §6 confirmation guards it |
| Conditional branch (Section 10) | any | Opus 5.5 | high | Only after a trigger fires and you confirm |
| Lockbox + final selection | C | Opus 5.5 | high | Final decision |
| Package, README | C | Sonnet 5 | default | Mechanical |
| Methodology doc | any | Sonnet 5 | default | Writing from STRATEGY + log |
| Stuck after Opus tried with full context | any | Fable 5.1 | default (high) | Hardest problems only; check plan quota first |

---

## 4. Day 1 prompts

### T0 — Rules reconciliation
```
Task T0 from docs/TASKS.md. Read CLAUDE.md, docs/STRATEGY.md §0 only, and the official problem statement/guidelines in this repo.
For each item in the §0 "PS fact to confirm" table, mark it confirmed / corrected / still unknown, quoting the line that settles it. Update that table in STRATEGY.md.
Then list every correction that changes a design decision elsewhere in STRATEGY.md, with the section number and the proposed edit, and stop for my confirmation before editing those sections.
No pipeline code in this session.
```

### T1 — EDA gates
```
Task T1 from docs/TASKS.md. Read docs/STRATEGY.md §8 (EDA gates) and CONTRACTS.md §1.
Compute every EDA gate on train, plus script mix (Latin / Devanagari / other) per source and country for train AND test. Write experiments/eda.md with one short table per gate and a one-line "decision it unlocks" under each.
Explicitly answer: (1) can blocking be partitioned by country, (2) can target-side exclusivity be used, (3) does train contain any Devanagari.
For the 50-pair noise audit, show 10 representative pairs and a tally of noise types. Leave the label-exhaustiveness audit as a placeholder until E2 exists.
```

### E0 — Scorer, tests, folds
```
Task E0 from docs/TASKS.md. Read CLAUDE.md §3, docs/STRATEGY.md §1 (entity-score table) and §8, and CONTRACTS.md §2–3.
Build src/validate_local.py (entity-level macro F_0.5, precision, recall, singleton accuracy, with per-country and per-fold breakdowns), tests/test_scorer.py covering every row of the §1 entity-score table, and tests/test_folds.py.
Write cache/train/folds.parquet (5 folds + 10% lockbox, stratified by cardinality × country, fixed seed) and labels.parquet exactly per CONTRACTS.md, with manifests.
Add a one-command target for tests and for utils/validate_submission.py. Done when all tests pass; show me the test output.
```

### E1 — Exact-key baseline
```
Task E1 from docs/TASKS.md. Read CONTRACTS.md §1, §4, §8 and CLAUDE.md §5.
Write PREDICTED (F_0.5, precision, recall, singleton accuracy) in the log before running.
Implement minimal src/normalization.py producing CONTRACTS §1 fields, C1 exact-key blocking only, "every C1 pair is a match", and src/pipeline.py writing both output files for test. Develop on the smoke sample first, then run full.
Score out-of-fold with src/validate_local.py, run the validator, report in the CLAUDE.md §7 format and log it.
Then draft submission #1 in the §6 confirmation format and stop. Do not upload.
```

### E2 — Blocking union C1–C3
```
Task E2 from docs/TASKS.md. Read docs/STRATEGY.md §3, CONTRACTS.md §4, and experiments/eda.md (use its answer on country partitioning).
Write PREDICTED pair recall and oracle macro F_0.5 before running.
Implement C2 and C3 with sparse_dot_topn: char_wb 3-grams, per-split IDF, K = 25 per channel per target source, floor 0.2, an extra pass on ASCII-folded fields for non-Latin names, cap ~60 per S1 by best_rank. Settings go in config/blocking.yaml.
Build on the smoke sample, profile per-channel runtime, then run full train and test. Write candidates + blocking_report per CONTRACTS §4.
Report recall by source and country, oracle macro F_0.5, candidates per S1, and unique pairs per channel. If recall < 0.97, sample 50 missed pairs, bucket them, and name the channel that would catch each bucket. Don't add channels in this session.
```

### E3 — Features + logistic regression
```
Task E3 from docs/TASKS.md. Read docs/STRATEGY.md §4 and §5, CONTRACTS.md §5–6, and the latest blocking_report.
Write PREDICTED metrics before running.
Implement src/features.py with FEATURE_SPEC (group, noise pattern, monotone direction) for the core groups only (no phonetic, no embeddings). Use rapidfuzz batch APIs and multiprocessing; no per-pair Python loops. Build and time it on the smoke sample, then full train and test.
Train standardized logistic regression (C in {0.1, 1, 10}) out-of-fold over the 5 folds; write oof per CONTRACTS §6. Build src/decide.py and sweep t1 (t2 = t1 for now) on out-of-fold scores.
Report in the §7 format, including feature runtime; log it.
```

### E4 — LightGBM + isotonic + t1/t2
```
Task E4 from docs/TASKS.md. Read docs/STRATEGY.md §5–§7 and CONTRACTS.md §6–7.
Write PREDICTED metrics and your expected tuned t1 and t2 before running.
On the E3 features: LightGBM (num_leaves 63, min_child_samples 200, lr 0.05, feature_fraction 0.8, early stopping on logloss, scale_pos_weight 1), 5-fold out-of-fold; isotonic calibration fit out-of-fold; joint t1/t2 sweep in src/decide.py; write config/decision.yaml.
Plot macro F_0.5 vs t1 separately for US and India and report where each peaks and how flat the plateau is.
Keep rule: primary only if it beats E3 by ≥ 1 point; if not, check features and leakage before any tuning.
Then error analysis (50 FP, 50 FN, bucketed per STRATEGY §11), test scores as the mean of 5 fold models, outputs, validator, a §7 report, a log row, and a submission #2 draft in the §6 format. Stop before uploading.
```

## 5. Day 2 prompts

### E5 — Blocking sweep and conditional channels
```
Experiment E5 (STRATEGY §11). Read STRATEGY §3 "How to judge blocking" and the latest blocking_report and error analysis.
Write PREDICTED deltas first. Sweep K in {10, 25, 50} and floor in {0.1, 0.2, 0.3} on the smoke sample; take the 2 best to full data. Then test C4 (rare token + postcode) and C5 (phonetic) one at a time.
For each change, report oracle macro F_0.5, candidates per S1, and unique recoverable recall (pairs only that channel finds AND the current model accepts at the tuned thresholds). Apply the STRATEGY §3 keep/reject rule after retraining the E4 model on the new candidates.
```

### E6 + E7 — Singleton gate and target exclusivity
```
Experiments E6 and E7 (STRATEGY §7, §11), one at a time. Read STRATEGY §7 fully and experiments/eda.md.
Write PREDICTED deltas first.
E6: build the entity-level gate on per-S1 aggregates of OUT-OF-FOLD pair probabilities only (list the inputs from §7). Tune g jointly with t1/t2. Also test the variant "accept top only if p1 > 1 − q". Report singleton FP rate and multi-match recall alongside F_0.5.
E7: only if eda.md shows S2/S3 reuse ≈ 0. Greedy pass: a target predicted for several S1 goes to the highest-probability S1.
Before reporting, state explicitly how you verified the gate never saw in-fold scores.
```

### E8 — Ablations, monotone constraints, cross-country
```
Experiment E8 (STRATEGY §4 and §5). Write PREDICTED deltas first.
(1) Feature-group ablations, one group removed at a time, out-of-fold macro F_0.5 each.
(2) LightGBM with monotone constraints from FEATURE_SPEC (similarity features only).
(3) Cross-country diagnostic: train US → score India, and the reverse, for the base and monotone models; report how far the best t1 moves.
Recommend which groups to drop and whether monotone becomes default, using the STRATEGY §4/§5 keep rules.
```

### E9 — LightGBM search
```
Experiment E9 (STRATEGY §6). Run 12 random LightGBM configs from the §6 search space on a 25% S1 subsample using cached features, re-tuning decision thresholds for each on out-of-fold scores. Take the top 2 to full data. Report a table of configs vs out-of-fold macro F_0.5 and fold std, and log each. Change nothing else.
```

### Error analysis session (after E4, E6, E8)
```
Error analysis on the current best model (see experiment_log.md). Sample 50 false merges, 50 missed matches, 30 singleton errors and 20 hard positives from out-of-fold predictions, split by country and script.
Bucket each per STRATEGY §11 (chain/branch, same-address tenant, numeric conflict, missing field, abbreviation/DBA, transliteration, blocking miss) and show 3 raw examples per bucket.
Rank buckets by F_0.5 impact and propose the single next experiment for the top bucket, naming the feature or channel and the noise pattern it targets. Check the STRATEGY §10 triggers and say whether any has fired.
```

### Runtime rehearsal (Day 2 evening)
```
Run the full test inference path end to end from raw TSVs to both output files using the current best config, exactly as the final package would. Time every stage, run the validator, and list anything that needed a manual step. Fix only the manual steps; don't change the model.
```

## 6. Day 3 prompts

### Conditional branch proposal (only if error analysis shows a fired trigger)
```
Error analysis shows the STRATEGY §10 trigger for Branch <A/B/C/D>. Read STRATEGY §10 only.
Don't implement yet. Draft the §6 confirmation: which model (verify license and parameter count from its model card files in the pinned checkpoint), scope (which pairs or records), expected gain, GPU/runtime estimate, and the keep rule. Stop and ask.
```

### Lockbox and final selection
```
Final selection. Score the top 2–3 finalists from experiment_log.md on the lockbox, never touched until now. Report out-of-fold vs lockbox macro F_0.5, per-country and per-script slices, singleton FP rate, false-merge rate, and public LB where available.
Recommend one final model using CLAUDE.md §9 criteria (not public LB alone), and draft the final submission in the §6 format. Stop before uploading.
```

### Final package
```
Build the final package per CLAUDE.md §5: regenerate both outputs from code/ alone in a clean environment, pin requirements.txt, write README.md with exact reproduce steps and runtimes, run the validator, and tick the CLAUDE.md §9 checklist line by line with evidence. Don't change any model or threshold.
```

### Methodology document
```
Fill Documentation_template.md from docs/STRATEGY.md and experiments/experiment_log.md: methodology, blocking strategy with measured recall and oracle F_0.5, features and model, decision policy and thresholds, ablation results table, and known limitations (France and Devanagari unmeasured; how the design addresses them). Use only numbers present in the log.
```

## 7. Utility prompts

### Submission prep (any time)
```
Prepare a submission of <exp id>. Regenerate outputs from cached test scores and config/decision.yaml, run the validator, confirm every CLAUDE.md §9 checklist line, and draft the §6 confirmation with validation numbers and what this submission is meant to tell us. Stop before uploading.
```

### Escalation (Fable 5.1, when Opus is stuck)
```
Opus has failed on this with full context: <problem, what was tried, current evidence>. Read only the relevant files: <list>. Diagnose the root cause before proposing any change, and say whether this is a measurement problem (validation doesn't mimic test) or a model problem. Propose the smallest experiment that separates the two.
```
