# AMLC 2026 — Final Entity Resolution Strategy
<p class="byline">Sep 25, 2026 · Aryan Patil</p>

## 0. How to read this doc

This doc replaces the four research reports as the team's single source of truth. Its core bet: a lexical blocker plus a gradient-boosted pair classifier plus a per-entity F0.5 decision rule, with neural components added only when a measured gap justifies them.

**Evidence labels used throughout**

| Tag | Meaning |
| --- | --- |
| [R1]–[R4] | Supported by an uploaded report (R1 = bge-m3/XGBoost/Hungarian architecture report; R2 = Solution Design; R3 = Elicit model-selection deep dive; R4 = Strategic Research & Validation review) |
| [D] | Derived here from the metric or task structure (math or direct reasoning), not from any report |
| [E] | Proposed experiment: keep or drop based on the stated evidence |
| [A] | Assumption: verify against the PS or the data before relying on it |

**The PS/guidelines PDF was not among the uploads.** Rules below are taken from how R1–R4 quote it. Verify these before Day 1 ends:

| # | PS fact to confirm | Current belief | Why it matters |
| --- | --- | --- | --- |
| 1 | Score when truth = empty and prediction = empty | 1.0 [R3] | Defines the value of abstention |
| 2 | Score when truth non-empty and prediction empty | 0 [A] | Sets the cost of a missed match |
| 3 | Train countries / test countries | US + India train; France added in test [R1, R4] | Drives open-set design |
| 4 | Whether candidate_pairs.tsv is scored or size-capped | Must be a superset of predictions [R1, R2]; scoring unknown | Decides how large K can be |
| 5 | Pretrained weights allowed if MIT/Apache and ≤8B | Implied by the license gate [R1]; R3 flags ambiguity | Core pipeline must not depend on it |
| 6 | Submissions per day; public vs private LB split; whether public LB contains France | 5/day, private decides [R3]; split is done by organizers, French share unknowable (team, Sep 25) | Sets the probe budget |
| 7 | Output conventions: empty string vs omitted row, separators, ID format | Every S1 row present, empty string for none [R2] | Format errors score 0 |
| 8 | Can one S2/S3 record belong to more than one S1 | Unknown [A] | Decides target-side exclusivity post-processing |
| 9 | Runtime/hardware limits for inference | Unknown [A] | Caps dense and cross-encoder use |

## 1. Problem and metric implications

The task is set prediction per S1 entity, not pair classification: for each S1 id, output a subset of S2 ∪ S3 records that may be empty, one record, or several. A pair classifier is only the scoring engine; the score is decided by how pair probabilities become per-entity sets. [R2, R3]

### The metric

<div class="formula">F<sub>0.5</sub> = (1.25 · P · R) / (0.25 · P + R)</div>

Computed per S1 entity, then averaged, so every S1 counts once regardless of how many matches it has. [R1, R2, R3]

**Reconciling "2×" vs "4×" [D].** β = 0.5 means recall is treated as half as important as precision, so precision is "2× as important". Written as a weighted harmonic mean, the weights on 1/P and 1/R are 0.8 and 0.2, which is where "4:1" comes from. Same metric, two descriptions; R2's "β²+1 vs 1" wording is garbled but its conclusion holds.

### What one entity scores [D]

| True set | Predicted set | Entity score |
| --- | --- | --- |
| ∅ (singleton) | ∅ | 1.0 |
| ∅ (singleton) | {x} | 0 |
| {a} | {a} | 1.0 |
| {a} | ∅ | 0 [A] |
| {a} | {a, x} | 0.556 |
| {a, b} | {a} | 0.833 |
| {a, b} | {a, b, x} | 0.714 |
| {a} | {x} | 0 |

Two things jump out. A single wrong extra costs far more (1.0 → 0.556) than a single missed extra (1.0 → 0.833). And for single-match entities, a blocking miss zeroes the entity no matter what the classifier does.

### Decision consequences [D]

Let p = calibrated probability that the top candidate is a true match, and q = probability the entity has any match at all.

1. **First match.** Predicting {c} earns p in expectation; predicting ∅ earns 1 − q. Predict iff p > 1 − q. When the top candidate is the only plausible match (p ≈ q), the break-even is p ≈ 0.5 on a calibrated scale. R1's "optimal threshold will land at 0.80–0.92" is not a law of this metric.
2. **Additional matches.** Given one correct match already predicted, adding a second with probability r pays off only if r > 0.73 (from the table: gain 0.167·r vs loss 0.444·(1 − r)). Later matches need more confidence than the first.
3. **Near-twins.** Two mutually exclusive candidates at 0.45 each (q ≈ 0.9): {c1} earns 0.45, {c1, c2} earns 0.50, ∅ earns 0.10. Rejecting both because their margin is small (R1's margin rule) is the worst option.

These are reference points that assume calibrated probabilities; the operating point is still tuned empirically (Section 7). The structural lesson is firm: thresholds should be rank-aware, and "does this entity have any match" deserves its own signal.

### Other structural implications

- **Singletons.** Any false positive on a singleton zeroes that entity. The singleton rate in train is the first number to compute. [R1, R2, R3]
- **Multi-match.** An S1 entity's S2 and S3 matches will score similarly by design. Any rule that assumes one winner per S1 (Hungarian one-to-one, top-1 margin rejection) destroys these entities. [R4, D]
- **Open-set France.** Train is US + India; France appears only in test, at ~15% of every test source, and test India records include Devanagari-script names. Features must describe similarity, never token identity or country identity. [R1, R4]
- **Scale.** With millions of records, anything quadratic is out; per-pair cost × pair count is the budget to watch. A 25-candidate cap over 1M S1 records is already 25M pairs. [D]
- **Hard constraints.** No external business lookup, geocoding or registries; any pretrained model must be MIT/Apache-2.0 and ≤8B parameters. [R1, R3] The core pipeline uses no pretrained weights, so it is compliant under any reading of the rules.

## Reconciliation ledger

The reports agree on the skeleton (block → pairwise features → GBDT → F0.5-tuned decision) and disagree on nearly every detail. Verdicts below override the individual reports.

| Claim | Source | Verdict | Reason and what we do instead |
| --- | --- | --- | --- |
| Hungarian one-to-one final assignment | R1 | Reject | Task is one-to-many; it suppresses true S2+S3 multi-matches [R4]. Use per-S1 set selection (Section 7), plus target-side exclusivity only if EDA shows each S2/S3 record belongs to ≤1 S1. |
| Connected-components clustering as decision layer | R4 | Reject | Imported from dirty-dedup ER. S1 is already a deduplicated hub and S2/S3 are never linked to each other; components chain errors and merge S1 entities. [D] |
| Reject top-1 if margin over top-2 < 0.05 | R1 | Reject as rule; keep as feature | Zeroes multi-match entities and near-twins, where predicting both beats predicting none (Section 1). |
| Optimal threshold "mathematically" 0.80–0.92 | R1 | Reject | Data-dependent [R4]; calibrated first-match break-even is near 0.5 [D]. Tune on out-of-fold macro F0.5. |
| Candidate recall > 98.5% with < 25 candidates | R1 | Target, not fact | Measure it [R4]. Judge blocking by oracle macro F0.5 and recoverable recall (Section 3). |
| Keep 10% random negatives | R1 | Reject | Out-of-block negatives are never scored at inference. Train on the full blocked candidate set: that is the inference distribution. [D] |
| Keep 30–50% random negatives for calibration | R4 | Reject | Same reason; calibration must match the blocked distribution, not the random one. [D] |
| LOCO CV as France proxy | R1 | Diagnostic only | Two countries give two single-country folds; weak estimator [R4]. |
| Fit TF-IDF on the train fold only | R2 | Modify | IDF is unsupervised. Fit it on the corpus being matched (each fold's own records; test records at inference) so frequent French tokens like "rue" or "sarl" are down-weighted. Labels are never used. [D] |
| bge-m3 as primary model feature; "needs GPU" | R1 / R4 disagree | Conditional (Section 10) | R4's own 30–100 ms/text CPU figure implies ~8–28 CPU-hours per 1M records single-threaded; at our scale GPU is effectively required. Not in the core path. [R4, D] |
| English-only models (bge-small-en, all-MiniLM-L6-v2, ms-marco-MiniLM) | R3, R4 | Poor fit | France is in test. If any encoder is used, pick a multilingual small one. [D] |
| Country as a categorical feature (CatBoost rationale) | R3 | Reject | France is an unseen category at test; tree routing on it is arbitrary. Use only country_agree and country_missing. [D] |
| Tune scale_pos_weight | R1, R3 | Default 1 | The threshold handles the P/R trade-off; reweighting distorts calibration used by the decision rule. [D] |
| unidecode "significantly outperforms" unicodedata | R1 | Unsupported | Keep an accent-preserved and an ASCII-folded field side by side [R2]. |
| Double Metaphone as the transliteration fix | R1 | Downgrade | English phonetic rules; modest lift [R4]. Conditional blocking pass only if missed-pair analysis shows phonetic misses. |
| Per-country blocking vs country as soft signal only | R4 vs R2 | Conditional | Partition by country if EDA shows ~0 cross-country true matches (big compute win); add a global pass for rows with missing country. [D] |
| Bayesian (Optuna) hyperparameter search | R1 | Downgrade | A small grid suffices; decision policy moves the score more than tree hyperparameters [R3]. |
| Entity-level split, stratified by match cardinality | R2, R3 | Adopt | Prevents same-entity leakage across folds. |

## 2. Recommended end-to-end workflow

Ten stages, each with a cached artifact, so any stage can be rerun without redoing the ones before it. Every stage is CPU-only in the core path.

<div class="flow"><span>Load + schema checks</span> → <span>Normalize (raw + norm fields)</span> → <span>EDA gates (singleton rate, topology)</span> → <span>Entity-level folds</span> → <span>Union blocking (per channel top-K)</span> → <span>Pair features (cached parquet)</span> → <span>GBDT, out-of-fold</span> → <span>Isotonic calibration</span> → <span>Per-S1 set selection + singleton gate</span> → <span>Write TSVs + validator</span></div>

The classifier and the decision rule are deliberately separate stages: the model outputs a probability per pair, and Section 7's policy turns those into per-entity sets. Most score movement should come from the blocking and decision stages, not the GBDT.

| Stage | Output artifact | Section |
| --- | --- | --- |
| Normalize | name_raw, name_norm, name_ascii, addr_raw, addr_norm, numeric tokens | 4 |
| EDA gates | singleton rate, cardinality histogram, cross-country and target-reuse rates | 8 |
| Blocking | candidate table with channel flags and per-channel rank/score | 3 |
| Features | one row per (s1_id, cand_id) | 4 |
| GBDT | out-of-fold pair probabilities for all train S1 | 5, 6 |
| Decision | thresholds t1, t2, gate config (stored as config, not code) | 7 |
| Outputs | matching_results.tsv, candidate_pairs.tsv, validator log | 14 |

## 3. Candidate generation and blocking

Start with a union of three cheap lexical channels, retrieved separately against S2 and S3, top-K per channel per source. Add channels only when a measured recall gap exists and the classifier can actually use what the new channel finds. [R2, R3, R4, D]

### Channels

| Channel | Rule | Problem it solves | Status | Cost |
| --- | --- | --- | --- | --- |
| C1 Exact key | Normalized name with legal suffix stripped (+ country); second key: postcode-like token + first name token | Trivial matches at zero cost | Core | Hash join, O(n) |
| C2 Name char TF-IDF | char_wb 3-grams on name_norm; cosine top-K via sparse_dot_topn; floor 0.2 | Typos, spacing, suffix variants, light transliteration | Core, main recall engine | Sparse matmul, chunked; minutes per million rows [A] |
| C3 Name+address TF-IDF | char_wb 3-grams on name_norm + addr_norm concatenated; top-K | Chain saturation (see below); DBA names at the same address | Core | Same as C2 |
| C4 Rare-token + postcode | Share a high-IDF name token AND a postcode-like token; cap block size at ~200 | Word reorder, heavy abbreviation, DBA names where char overlap is low | Conditional [E] | Inverted index, cheap |
| C5 Phonetic | Double Metaphone of first 1–2 name tokens, same postcode or city token | Spelling-by-sound variants | Conditional [E] | Cheap, but big blocks on common codes |
| C6 Dense | Multilingual small encoder, ANN top-K | Variants with no character overlap | Conditional (Section 10) | GPU encode at this scale |

**Chain saturation [D].** For a franchise name with 40 branches in a city, name-only top-25 fills with same-name records and the true branch can sit at rank 40. C3 exists for exactly this; measure recall separately for S1 entities whose name appears ≥5 times in the target source.

**Retrieve per source [D].** Run top-K against S2 and S3 separately. A shared top-K across S2 ∪ S3 lets one source crowd out the other and silently kills multi-match recall.

**Country partitioning [D, E].** If EDA shows cross-country true matches ≈ 0, run C2–C4 inside each country partition. This cuts matmul cost roughly by the number of countries and removes cross-country false candidates. Rows with a missing or unparseable country go through a global pass.

**IDF fitting [D].** Fit each vectorizer on the corpus being matched, never using labels. In validation, fit on the held-out fold's own records; at test, fit on the test records. This is what lets French high-frequency tokens get down-weighted without any French rules.

**Cross-script [D].** Test India records include Devanagari names. Run C2 and C3 on the ASCII-folded fields as well as the native ones, so a Devanagari name can meet its Latin spelling; native-script n-grams never overlap Latin ones.

### How to judge blocking

| Metric | Definition | Use |
| --- | --- | --- |
| Pair recall | True pairs in candidates / all true pairs, by source and country | Sanity; R4's ≥ 0.97 as the Day-1 target |
| Oracle macro F0.5 | Score if the classifier picked exactly the true pairs present in the candidates | The real ceiling; singletons count as 1.0 |
| Candidates per S1 | Mean, p95, max; total pairs | Compute budget and false-positive exposure |
| Unique recoverable recall | True pairs found only by channel X that the tuned classifier then accepts | Keep/drop rule for every added channel |

**Keep/reject rule [E].** A channel stays if removing it lowers out-of-fold macro F0.5 after the classifier is retrained. Pairs recovered only by an expensive channel often score low and get rejected by an F0.5 threshold anyway, so raw recall gains alone do not justify a channel.

**Sweep [E].** K ∈ {10, 25, 50} per channel per source; cosine floor ∈ {0.1, 0.2, 0.3}. R1 proposed 0.3 and K = 15, R3 25/50, R2 20–50; start at K = 25, floor 0.2. After the union, cap each S1 at ~60 candidates by best channel rank.

**Trade-off.** Each doubling of K roughly doubles feature and inference cost and adds mostly easy negatives. Stop increasing K once oracle macro F0.5 gains fall below ~0.2 points.

## 4. Feature engineering

Every feature describes how similar two records are, never which tokens or which country they contain. That single rule is what makes the model transferable to France. [R1, R4, D]

### Normalization (shared by blocking and features)

- Keep parallel fields: raw, normalized (NFKC, casefold, punctuation → space, whitespace collapsed, accents kept), ASCII-folded (unidecode), and name_core (legal suffix removed). [R2]
- **Legal suffixes and filler tokens, data-driven [D].** Per country, list tokens most frequent in the last one or two name positions and review the top 30 by eye. Run the same unsupervised detector on test records so French forms are found without hand rules. A small curated mapping table from the EDA noise audit sits on top. [R2]
- **Numbers, generic [D].** Extract every digit run; runs of 4+ digits are "postcode-like", shorter runs "house-number-like". No US, Indian or French format rules. [R1, R2]
- **Never:** stemming, phonetic codes overwriting text, dictionary abbreviation expansion, numeric rounding. Each manufactures false merges. [R2]

**Mixed scripts [D].** Add a script flag per field and a same-script feature. For cross-script pairs, edit-distance and token features run on the ASCII-folded field. unidecode's Devanagari output is rough, so cross-script pairs are a reporting slice and a trigger for Branch A (Section 10).

### Feature groups

| Group | Features | Why it fits this data | Status |
| --- | --- | --- | --- |
| Name string | rapidfuzz ratio, token_sort, token_set, partial_ratio; Jaro-Winkler; each on norm and ASCII fields; name_core exact | Typos, reorders, suffix noise [R1, R2] | Core |
| Name weighted | char TF-IDF cosine (reuse blocker score), word TF-IDF cosine, IDF-weighted token Jaccard | Down-weights generic words like "traders" or "services" [R1, R2] | Core |
| Unmatched rare token | Max IDF of a token present on one side only | "Acme Corp" vs "Acme Logistics": a rare unshared token is strong evidence of different businesses [D] | Core |
| Address | token_set, char cosine, sorted-token Jaccard | Order varies a lot across sources [R2] | Core |
| Numeric agreement | House-number and postcode-like: match / conflict / missing (tri-state); numeric token Jaccard | Conflicting numbers are the cheapest precision signal; 12 vs 120 must read as a conflict [R2] | Core |
| Cross-field | Share of one side's name tokens appearing in the other side's address | Name/address swapped at entry [R1] | Core |
| Missingness and length | Missing flags per side and field; length ratios | Asymmetric missingness is common and may correlate with singletons [R1, R2] | Core |
| Source and country | Target source (S2/S3); country_agree; country_missing | Source noise differs; raw country value is excluded (Section 1) | Core |
| Retrieval context | Which channels found the pair; per-channel rank and score; gap to the best score for the same S1 and source; candidates per S1 | Tells the model how contested the entity is [R1, R2, R3] | Core |
| Chain density | How many target records share this name_core in the same country | Franchise branches need address evidence, not name evidence [D] | Core |
| Phonetic | Double Metaphone primary/secondary match | Sound-alike spellings [R1, R4] | Test in ablation [E] |
| Embedding cosine | Multilingual small encoder, name and full record | Variants with no shared characters | Conditional (Section 10) |

**Raw vs normalized [R2].** Compute edit-style scores on both and let the tree choose; compute token and cosine scores on normalized text only.

**Leakage guard.** No feature may be derived from labels (no target encoding, no "entity prevalence in ground truth"). [R1] Retrieval context comes from blocker scores only.

**Keep/reject evidence [E].** Group ablation on out-of-fold macro F0.5. Drop a group that moves the score by < 0.1 points and costs noticeable time. Also drop any group that helps both in-country folds but hurts the cross-country diagnostic fold (Section 8).

**Cost [A].** Around 30 features over ~25M pairs is tens of CPU-minutes with rapidfuzz batched and parallel across cores. Compute once, cache to parquet keyed by (s1_id, cand_id), and never recompute for model changes.

## 5. Primary model and challengers

Primary: a LightGBM binary classifier (MIT license) over the Section 4 features, trained on every blocked candidate pair of the training S1 entities, scored out-of-fold. All four reports converge on a GBDT here; LightGBM vs XGBoost is a tooling choice with no task evidence either way, so pick one and do not run both. [R1–R4]

**Why it fits.** The inputs are ~30 tabular similarity scores with missing values and strong interactions: a weak name score overridden by an exact postcode plus house number, a strong name score vetoed by a numeric conflict. Trees learn these without hand-built interaction terms, handle NaN natively, and train on tens of millions of rows on CPU in minutes. [R1, R2, R3]

**Training set [D].** Label = 1 if the pair is in ground truth, else 0, over the full candidate set from the same blocker used at inference. No random out-of-block negatives (Section 9).

### Models in play

| Model | Role | Test when | Keep if | Cost |
| --- | --- | --- | --- | --- |
| Exact-key rule | Anchor floor; also an override feature | Day 1, first | Always kept as the baseline row in the ledger | Seconds |
| Logistic regression, same features | Fallback and leakage check | Day 1, with the first GBDT | If GBDT does not beat it by ≥ 1 point macro F0.5, suspect features or leakage before tuning trees [R2] | Seconds to minutes |
| LightGBM (primary) | Pair probability | Day 1 | Default | Minutes |
| LightGBM + monotone constraints | Robustness to unseen-country shift [D] | Day 2 [E] | OOF macro F0.5 within 0.2 points of unconstrained AND cross-country fold improves | Same as primary |
| Entity-level gate | P(S1 has any match) | Day 2 (Section 7) | Singleton false-positive rate falls with no multi-match recall loss | Seconds |
| CatBoost | Not planned | Only if Day 3 has idle CPU | Its main edge (raw categorical country) is excluded here [D] | Minutes to an hour |
| Cross-encoder / dense encoder | Conditional (Section 10) | After the core is frozen | Section 10 gates | GPU hours |

**Monotone constraints [D, E].** Force "higher similarity → higher match probability" on the pure similarity features (not on context or missingness features). Trees otherwise learn non-monotone quirks of US and Indian data that have no reason to hold in France; the constraint removes them at small in-distribution cost.

## 6. Hyperparameter search spaces

Keep the search small: about 12 random LightGBM configurations on a 25% S1 subsample, then the top 2 on full data. Select by out-of-fold macro F0.5 after decision tuning, not by AUC or logloss. The decision policy and blocking K are worth more than tree settings. [R3, D]

| Component | Parameter | Values | Source | Note |
| --- | --- | --- | --- | --- |
| LightGBM | num_leaves | 31, 63, 127 | R3 used 7–31 [D] | R3's range suits small data; tens of millions of pairs support larger trees |
| LightGBM | min_child_samples | 50, 200, 1000 | R3 used 20–50 [D] | Larger leaves resist memorizing noisy tokens |
| LightGBM | learning_rate | 0.05 search; 0.03 final refit | R3 | With early stopping (50 rounds), up to 2,000 trees |
| LightGBM | feature_fraction | 0.7, 0.9 | [D] | Stops one dominant name score from carrying everything |
| LightGBM | bagging_fraction / freq | 0.8 / 1 fixed | [D] | Speed at scale |
| LightGBM | lambda_l2 | 0, 10 | R3 (CatBoost L2) | |
| LightGBM | scale_pos_weight | 1 fixed | R1, R3 proposed tuning | Try the class ratio once; keep only if PR-AUC rises, then recalibrate |
| LightGBM | early-stopping metric | binary_logloss | [D] | Logloss rewards calibration, which the decision rule needs |
| Logistic regression | C | 0.1, 1, 10 on standardized features | R2 | |
| Blocking | K per channel per source | 10, 25, 50 | R1–R3 | Section 3 |
| Blocking | cosine floor | 0.1, 0.2, 0.3 | R1 | Section 3 |
| Decision | t1 (first match) | 0.20–0.95, step 0.025 | R3 | Section 7 |
| Decision | t2 (additional matches) | t1 to 0.975, step 0.025 | [D] | Section 7 |
| Decision | gate threshold on P(any match) | 0.20–0.80, step 0.05 | R3 (gate idea) | Section 7 |
| Cross-encoder (conditional) | max_len; LR; batch; epochs | 128; 1e-5, 2e-5; 16, 32; 1–2 | R3, proposed, not sourced | R3 labels these as budget guesses, not literature defaults |

**Trade-off.** One full-data LightGBM fit is minutes; one decision sweep over cached out-of-fold probabilities is seconds. Spend search effort accordingly.

## 7. Thresholding, calibration and the empty-match decision

The decision layer is two tuned thresholds over calibrated probabilities, a stricter one for every match after the first, plus a supervised entity-level gate that decides whether an S1 gets any match at all. Section 1's math says this is where precision is won or lost. [R2, R3, D]

### Primary policy: rank-aware thresholds

1. For each S1, pool its S2 and S3 candidates and sort by calibrated probability.
2. Accept the top candidate if p1 ≥ t1 and the gate passes.
3. Accept each further candidate if p ≥ t2, with t2 ≥ t1.
4. Otherwise emit an empty string for that S1 (never omit the row).

Tune (t1, t2, gate) jointly on out-of-fold probabilities against macro F0.5, the official metric, never F1 or accuracy. [R2, R3] Section 1 gives rough anchors on a calibrated scale: t1 near 0.5, t2 near 0.73; the tuned values will differ, but a t1 far above 0.8 suggests miscalibration, not a precision need.

### Calibration

- **Isotonic regression** fit on cross-fitted out-of-fold probabilities for all training pairs; Platt scaling as the challenger if isotonic looks stair-stepped on thin slices. [R2, R3]
- **Why it matters here.** The thresholds, the gate and any later blend all operate in probability space, so the scale has to mean something.
- **Evidence to keep:** reliability curve closer to the diagonal and Brier score lower on the held-out fold. If tuned macro F0.5 is identical with and without it, keep it anyway for the gate and blends.

### Singleton gate (supervised abstention)

A small LightGBM or logistic model predicts q = P(this S1 has any match), trained on per-S1 aggregates of out-of-fold pair probabilities (never in-fold scores). [R3 P2, D]

- **Inputs:** p1, p2, p1 − p2, count of candidates above 0.5, best per-channel blocker scores, candidate count, chain density of the S1 name, S1 missingness, best numeric agreement.
- **Rule:** emit empty if q < g; tune g with t1. Variant [E]: accept the top candidate only if p1 > 1 − q, the exact break-even from Section 1.
- **Keep if** out-of-fold macro F0.5 rises, the singleton false-positive rate falls, and recall on multi-match S1s does not drop.

### Target-side exclusivity (conditional) [E]

If EDA shows each S2/S3 record belongs to at most one S1 (check the rate), then when one target is predicted for several S1s, keep it only for the S1 with the highest probability. This is the one useful piece of R1's Hungarian idea: a greedy pass, O(pairs), with no one-to-one constraint on the S1 side. Keep only if out-of-fold macro F0.5 improves.

### Challenger: expected-F0.5 set selection [D, E]

For each S1, evaluate the empty set and each prefix of its probability-sorted candidates (up to 5), estimate expected F0.5 by sampling truth from the calibrated probabilities and q, and pick the best prefix. Under independent probabilities the optimal F-measure set is such a prefix (known result from F-measure optimization work, e.g. Ye et al., ICML 2012; not from the uploaded reports). Candidates within one source are closer to mutually exclusive than independent, so this is approximate. Test only if the threshold policy plateaus; keep if it adds ≥ 0.3 points out-of-fold on both country folds.

### France-robust operating point [D]

- Plot macro F0.5 against t1 separately for US and India. Choose the value that maximizes the lower of the two, and check the curve is flat within ±0.05 around it.
- If the two countries' best thresholds differ by more than 0.1, the France threshold is genuinely uncertain: handle it with robustness (monotone constraints, t1 at the plateau center), not leaderboard probes. Probes would be only useful if the public test set contains France, and the organizer-controlled public/private split makes that unknowable.
- **Sanity checks every run:** predicted vs true singleton rate, and predicted vs true mean set size, on out-of-fold data.

## 8. Validation and leakage prevention

Validation is 5-fold, split by S1 entity, plus a 10% lockbox of S1 entities that nothing touches until final model selection. Every number in the experiment ledger is out-of-fold macro F0.5 from the official-metric scorer. [R2, R3, D]

### EDA gates: numbers to compute before any modeling

| Number | Decides |
| --- | --- |
| Match cardinality histogram (0 / 1 / 2 / 3+), by S2 and S3 | Singleton rate; how much t2 matters |
| Share of S2/S3 records linked to more than one S1 | Whether target-side exclusivity is allowed (Section 7) |
| Share of true pairs whose countries differ | Whether blocking can be partitioned by country (Section 3) |
| Missingness per field, split by matched vs singleton S1 | Whether missingness is signal [R2] |
| Noise audit: 50–100 true pairs read side by side | Which normalization rules are actually needed [R2] |
| Label exhaustiveness: 100 high-scoring non-labeled candidates read by eye | Whether "negatives" include unlabeled true matches [R3] |

### Leakage rules

- **Split unit = S1 entity.** GroupKFold on S1 id, stratified by cardinality bucket × country; all candidates of an S1 stay in one fold. Pair-level splits leak each entity's surface form. [R2, R3]
- **Unsupervised artifacts are fit per corpus being matched** (IDF, chain density, suffix lists), identically for validation folds and test. This mirrors test conditions instead of leaking labels. [D]
- **Supervised artifacts use train folds only.** The GBDT, calibrator, gate and thresholds are fit on out-of-fold outputs; the gate never sees in-fold pair scores. [D]
- **No label-derived features.** No target encoding, no ground-truth prevalence counts. [R1]
- **Lockbox.** Thresholds are tuned on the same out-of-fold scores they are reported on, which is mildly optimistic. The lockbox gives one honest number per finalist. [D]

### Cross-country diagnostic

Train on US and score India, then the reverse. Use it to flag features that do not transfer and to measure how far the best threshold moves between countries. With two countries it is a diagnostic, not a France estimate. [R1, R4]

**Script and France slices [D].** Report out-of-fold metrics separately for S1 entities or candidates in non-Latin script, if train contains any. France has no labels anywhere, so no split we control can measure it; French robustness rests on design choices (similarity-only features, per-corpus IDF, monotone constraints) rather than validation. The same holds for Devanagari if train has none.

### Scorer and leaderboard

- Implement the official per-entity macro F0.5 exactly and unit-test it against the entity-score table in Section 1 before trusting any number.
- The public leaderboard is a noisy aggregate probe; its French share is unknown, so it cannot validate France-specific behavior. The final pick is the best out-of-fold plus lockbox model; the leaderboard breaks ties. The private leaderboard decides the ranking. [R1, R3]
- **When out-of-fold and leaderboard disagree,** first check that validation mimics test (same blocker, same per-corpus IDF, same country handling) before changing the model. A measurement gap looks exactly like a model gap.

## 9. Hard-negative strategy

For the GBDT, the blocker is the hard-negative miner: train on every blocked candidate, because that is exactly the distribution scored at inference. Explicit mining with chosen ratios only matters for neural fine-tuning. [D, R3]

**Why R1's and R4's ratios both miss [D].** R1 keeps 10% random negatives and R4 wants 30–50%, both "for calibration". Random pairs from outside the candidate set are never scored at test time, so they teach the model nothing it will use and skew calibration toward an easy distribution it will never see.

**If compute forces subsampling.** Drop low-rank negatives (e.g. rank > 15 in every channel) at a fixed rate, weight the kept ones by the inverse rate, and recalibrate on unsubsampled out-of-fold data. Never drop negatives above the blocker's median score.

**When a confusion keeps recurring, add a feature, not negatives [D].** If error analysis shows franchise branches or same-address tenants being merged, the fix for a tree is a separating signal (numeric conflict, unmatched rare token, chain density), since those pairs are already in its training set.

### For neural fine-tuning only (conditional, Section 10)

| Setting | Value | Source |
| --- | --- | --- |
| Pool | In-fold blocker candidates only | R3 |
| Hard : random ratio | 1:1 vs 3:1 | R3, proposed |
| Cap per S1 | 10 | R3 |
| Must include | Same name + different address; same address + different name | R1, R3 |
| Exclude | Unlabeled pairs with exact name_core and matching numbers, until the label audit clears them | R3, R4 |
| Iteration | One re-mine from out-of-fold false positives at most | R4 |

**Keep if** false positives on the hard slice fall and macro F0.5 rises with no recall collapse; drop if only pairwise AUC improves. [R3]

**Label-noise risk.** If the Section 8 audit finds unlabeled true matches among high-scoring candidates, hard negatives teach the model to reject real matches. In that case lower the weight of the top-scoring unlabeled negatives rather than mining harder. [R3, R4]

## 10. Conditional: dense retrieval, cross-encoders, ensembles

None of these enter the pipeline by default. Each has a trigger that must be observed in error analysis, a narrow scope, and a keep rule measured on out-of-fold macro F0.5 plus the lockbox. [R3, R4]

| Branch | Trigger | What to run | Keep if | Cost at our scale |
| --- | --- | --- | --- | --- |
| A. Dense retrieval channel | Oracle macro F0.5 gap ≥ 1 point after C1–C4, and missed pairs show low character overlap (abbreviations, translations, transliterations) | Multilingual small encoder, top-K per source per country via FAISS inner product | Adds unique recoverable pairs and out-of-fold macro F0.5 rises after retraining the GBDT [R3 P5] | One encode of every record; GPU needed at millions of rows |
| B. Embedding cosine as a feature | Branch A ran, so embeddings exist | Name and full-record cosine as two extra features | ≥ 0.2 points and the cross-country fold is not worse | Near zero once encoded |
| C. Cross-encoder on the ambiguous band | Core frozen; remaining errors cluster at calibrated p ≈ 0.3–0.8 | Inference-only first on that band (≤ ~10% of pairs); fine-tune only if inference-only shows signal [R3 P3, P4] | ≥ 0.3 points out-of-fold, confirmed on the lockbox, within the runtime budget | Scales with pairs scored; band-only keeps it to GPU-hours |
| D. Late fusion / stacking | Two components with different error profiles (e.g. GBDT and cross-encoder) | Logistic stacking on out-of-fold scores, recalibrate, re-tune thresholds [R3 P7] | Beats the best single component out-of-fold and on the lockbox | Negligible once scores are cached |

### Model choices when a branch triggers

| Need | First choice | Why | Rejected option |
| --- | --- | --- | --- |
| Encoder | multilingual-e5-small or paraphrase-multilingual-MiniLM-L12-v2 (~118M) [A: verify license and size in the pinned config] | Multilingual, fast; France is in test | bge-small-en-v1.5, all-MiniLM-L6-v2: English-only [R3, R4] |
| Heavier encoder | bge-m3 (~568M, MIT) [R1, R4] | Only if the small encoder misses and a GPU is free | Using it as the default [R4] |
| Cross-encoder | Multilingual reranker ≤ 600M (e.g. bge-reranker-v2-m3) [A: verify license] | Cross-attention on the hard pairs, multilingual | ms-marco-MiniLM-L6-v2 as final choice: English, trained for passage relevance, not identity [R3] |

**Evidence caveats from the reports.** Transformer matchers lose accuracy on character-level noise, and sentence-similarity pretraining did not clearly beat task-trained models; treat embeddings as retrieval aids, not superior matchers. [R3, citing Lima 2023 and Paganelli 2023]

**Compliance.** Pin weights offline; record license and parameter count in the README; call no hosted API. If organizers rule pretrained weights out, every branch here drops and the core is unaffected. [R3]

## 11. Experiment priority and decision criteria

Run experiments in the order below; each one changes one thing against the current best. A change is kept only if out-of-fold macro F0.5 improves by more than twice the fold-to-fold standard deviation, with the same sign in at least 4 of 5 folds. [R3, D]

| ID | Change | Depends on | Keep / move-on rule |
| --- | --- | --- | --- |
| E0 | Official scorer + submission validator, unit-tested on Section 1's table | — | Must pass before any number is trusted |
| E1 | Exact-key rule end to end; first submission | E0 | Anchor row; proves format and LB-vs-local agreement [R1, R3] |
| E2 | Blocking union C1–C3, K = 25, floor 0.2 | E1 | Pair recall ≥ 0.97 and oracle macro F0.5 logged per country and source [R4] |
| E3 | Logistic regression + tuned t1 | E2 | Baseline for learned weighting [R2] |
| E4 | LightGBM + isotonic + tuned t1, t2 | E3 | Becomes primary if it beats E3 by ≥ 1 point [R2, R3] |
| E5 | K and floor sweep; C4 and C5 unique recoverable recall | E4 | Section 3 keep/reject rule |
| E6 | Singleton gate | E4 | Section 7 keep rule |
| E7 | Target-side exclusivity | EDA reuse rate ≈ 0 | Section 7 keep rule |
| E8 | Feature-group ablations, monotone constraints, cross-country diagnostic | E4 | Sections 4 and 5 keep rules |
| E9 | LightGBM 12-config search | E8 | Only the top 2 go to full data |
| E10 | Expected-F0.5 set selection | E6 | ≥ 0.3 points on both country folds |
| E11 | Branches A/B: dense channel and embedding features | Trigger in Section 10 | Section 10 keep rule |
| E12 | Branch C: cross-encoder on the ambiguous band | Core frozen + trigger | Section 10 keep rule |
| E13 | Branch D: late fusion | Two viable components | Section 10 keep rule |

### Ledger protocol for every run

- Write the predicted result before running (expected macro F0.5, precision, recall, singleton false-positive rate).
- Log: blocking config, feature set, model, calibration, (t1, t2, g), pair recall, oracle macro F0.5, macro P / R / F0.5 per country, singleton FP rate, runtime.
- Record what was chosen, what was rejected, why, and what result would reverse the decision.
- Error analysis after E4, E6 and E8: 50 false positives and 50 false negatives, bucketed as chain/branch, same-address tenant, numeric conflict, missing field, abbreviation or DBA, transliteration, blocking miss. The biggest bucket picks the next experiment.

### Stop rules

- If blocking loses more than 2 points of oracle macro F0.5, fix blocking before touching the model.
- If E4's tuned t1 lands above 0.85, check calibration and label noise before accepting it.
- If a neural branch is not showing signal after half a day, stop it and harden the core.

## 12. Three-day execution roadmap

Day 1 ends with a validated LightGBM submission; Day 2 is decision policy and blocking; Day 3 allows at most one conditional branch before a midday freeze. Three parallel tracks: Track A blocking and data, Track B features and model, Track C scorer, decision layer and submission tooling. [R3, D]

| Day | Block | Track A | Track B | Track C | Submissions (of 5) |
| --- | --- | --- | --- | --- | --- |
| Day 1, Sep 25 | Morning | Load, schema checks, EDA gates (Section 8) | Normalization fields, suffix detector | PS verification list (Section 0); E0 scorer + validator | — |
| Day 1 | Afternoon | E2 blocking union, recall and oracle metrics | Feature cache on E2 candidates | E1 exact-key end to end | 1: exact-key (format + LB anchor) |
| Day 1 | Evening | Missed-pair audit | E3 logistic, E4 LightGBM + isotonic | t1/t2 tuning on out-of-fold | 2: E4 core; 3: optional E3 for LB-vs-local calibration |
| Day 2, Sep 26 | Morning | E5 K/floor sweep, C4/C5 test | E8 ablations, monotone constraints | E6 gate, E7 exclusivity | — |
| Day 2 | Afternoon | Cross-country diagnostic | E9 search (subsample, then top 2) | Error analysis, branch trigger check | 1: best core + gate |
| Day 2 | Evening | Prepare branch A if triggered | Prepare branch C if triggered | E10 set-selection challenger | 2: best core with gate on vs off (aggregate check only) |
| Day 3, Sep 27 | Morning | One conditional branch, if triggered | Same | Lockbox evaluation of finalists | 1: branch result, only if it passed out-of-fold |
| Day 3 | Midday | **Freeze.** No new features or models after this point | | | — |
| Day 3 | Afternoon | Test inference | README, methodology, license table | Validator as the last step before zipping | 1 final + keep 1–2 in reserve |

**Final model for test [D].** Score test with the average of the five fold models rather than one refit on all data. The out-of-fold calibration and thresholds were tuned on exactly those models, so they transfer without re-guessing.

**Runtime rehearsal.** Run the full test inference path end to end on Day 2 evening, even with a non-final model, so Day 3 has no first-time failures.

## 13. Fallbacks and future research

Fallbacks are ordered so each step down still produces a valid, precision-biased submission; research items are out of scope for this hackathon unless the core is frozen early.

### Fallback ladder

| If this happens | Do this |
| --- | --- |
| LightGBM path breaks or runs too slow | Logistic regression on the same features and thresholds; then weighted similarity + tuned threshold; then the exact-key rule [R2] |
| Feature computation too slow | K = 10 per channel; keep the top 15 features by gain; drop partial_ratio and ASCII duplicates first |
| Blocking runs out of memory | Partition by country, chunk S1 rows, raise the n-gram min_df |
| Leaderboard much worse than out-of-fold | Check validation mimics test first (Section 8); then raise t1 to the upper edge of the plateau, switch on monotone constraints, lean on numeric agreement features |
| A neural branch stalls | Stop it; the Day-3 core submission stands |

### Future research

| Idea | Why it might help | Why not now |
| --- | --- | --- |
| Cross-candidate consistency: similarity between an S1's best S2 and best S3 candidates as a feature | Two independent sources agreeing on one business is strong evidence [D] | Extra pairwise pass; untested |
| Second-stage stacking with model-score context (rank and gap by model probability) | Sharper entity-level competition features [D] | Needs nested out-of-fold to avoid leakage |
| Supervised contrastive blocking (SC-Block) | Learned blocker; reported 99.5% pair completeness on benchmarks [R3] | Only if lexical recall is the ceiling |
| Fine-tuned cross-encoder over all candidates (Ditto-style) | Highest ceiling on benchmark ER [R1, R3] | Cost at tens of millions of pairs |
| ≤8B open LLM as judge on a tiny ambiguous band | Strong zero-shot matching reported in the literature [R1 refs] | Latency and calibration at this scale |
| Self-training on confident test predictions | Adapts to French formats without external data [D] | Needs rule confirmation; risk of confirmation bias |
| Fellegi–Sunter / Splink | Unsupervised weights [R1] | Superseded here by supervised GBDT with labels |

## 14. Final canonical workflow

Build exactly this first; everything else is a branch that must earn its place.

1. **Ingest and check:** schema, ID uniqueness, null counts; compute the Section 8 EDA gates.
2. **Normalize:** raw, normalized, ASCII-folded and suffix-stripped fields; generic numeric extraction; data-driven suffix detection per country.
3. **Split:** 5 entity-level folds stratified by cardinality × country, plus a 10% S1 lockbox.
4. **Block:** C1 exact key + C2 name char TF-IDF + C3 name+address char TF-IDF, top-25 per channel per source, floor 0.2, inside country partitions if EDA allows; IDF fit per corpus being matched; cap ~60 candidates per S1.
5. **Features:** the Section 4 core groups, similarity-only, cached per pair.
6. **Model:** LightGBM on all blocked pairs, logloss, scale_pos_weight 1, out-of-fold across 5 folds.
7. **Calibrate:** isotonic on cross-fitted out-of-fold probabilities.
8. **Decide:** per S1, top candidate if p ≥ t1, further candidates if p ≥ t2; t1 and t2 tuned on out-of-fold macro F0.5 at the France-robust plateau; empty string otherwise.
9. **Predict test:** average of the five fold models, same blocker, same thresholds.
10. **Validate and ship:** automated checks below, then zip.

### Conditional branches

| If you observe | Then add | Section |
| --- | --- | --- |
| Singleton false positives are the largest error bucket | Entity-level gate on P(any match) | 7 |
| EDA shows each S2/S3 record maps to ≤ 1 S1 | Target-side exclusivity pass | 7 |
| Oracle macro F0.5 gap ≥ 1 point from word-order or abbreviation misses | C4 rare-token + postcode channel | 3 |
| Same gap from sound-alike spellings | C5 phonetic channel | 3 |
| Same gap from misses with no shared characters | Branch A dense channel, then B embedding features | 10 |
| US and India thresholds differ by > 0.1 | Monotone constraints; t1 at the plateau center | 5, 7 |
| Residual errors cluster at p ≈ 0.3–0.8 and a GPU is free | Branch C cross-encoder on that band | 10 |
| Threshold policy plateaus | Expected-F0.5 set selection | 7 |
| Two components with different errors | Branch D late fusion | 10 |

### Submission safeguards (automated, run last) [R2]

- ☐ Every S1 id appears exactly once in matching_results.tsv, with an empty string for no match
- ☐ Every predicted id exists in the test S2/S3 id set
- ☐ No duplicate ids within one S1's list
- ☐ Every predicted (s1_id, cand_id) pair is present in candidate_pairs.tsv
- ☐ No duplicate rows in candidate_pairs.tsv
- ☐ requirements.txt pinned; seeds fixed; README with run order and runtime; methodology with the ledger and ablations
- ☐ License and parameter count recorded for any pretrained weights used (none in the core path)
