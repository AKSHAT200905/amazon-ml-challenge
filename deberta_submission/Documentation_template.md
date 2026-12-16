# ML Challenge 2026: Business Entity Resolution — Solution

**Team Name:** DeBerta  
**Team Members:** Aryan Patil, Aman Gupta, Nakul Dagade, Akshat Jain  
**Submission Date:** 27 September 2026

---

## 1. Executive Summary
A blocking + ranking pipeline: six complementary candidate channels (exact keys, character TF-IDF on names,
names+addresses and addresses, rare-token+postcode, multilingual dense embeddings) plus India-specific
channels for cross-script / romanization noise retrieve ~131 candidates per Source-1 entity (candidate-set
ceiling macro F0.5 0.995). A LightGBM pair model scores every candidate; the ~1.4% uncertain pairs are
re-judged by a band model that combines fine-tuned multilingual cross-encoders (mDeBERTa-v3-base),
sibling context and target-side competition features. Out-of-fold macro F0.5 on a 300K-entity
S1-grouped validation: **0.9847** (validation precision 0.993, recall 0.964); on 600K further train S1 never used
for training (a test-like hold-out) the final pipeline scores **0.9853**.

---

## 2. Methodology

### 2.1 Problem Analysis
- **Many copies per entity.** Matched S1 entities have on average ~3.5 true targets; ~half have 2+ copies in
  the *same* source, 85% have copies in both S2 and S3. Singletons: 5.6%.
- **Each target belongs to at most one S1** (0 violations in 7.64M labelled pairs) — a hard structural fact
  we exploit through target-side competition features.
- **Name noise:** typos and letter swaps, digit-for-letter substitutions (`5urya`, `Pr0ject`), legal-form
  inconsistency incl. dotted acronyms (`L.L.C.`, `S.A.R.L.`), legal form moved to the front
  (`LIMITED CLASSIC INDUSTRIES`), honorific prefixes (`M/s`, `Mr`), DBA/aka and garbled names
  (`Zephtavo doing business as …`), domain-style names (`iconconsulting.com`), and **cross-script names**
  (Devanagari, Bengali, Tamil, Kannada, Telugu, Gujarati) for Indian records.
- **Address noise:** abbreviations (`Rd`/`Road`, `MH`/`Maharashtra`, native-script state names), truncation to
  house number + city, reordering, landmarks, and ~20–40% missing addresses among hard cases.
- **Normalization bug found and fixed:** a generic punctuation regex deleted Indic vowel signs
  (`राम मार्केटिंग` → `र म म र क ट ग`) and left the ASCII name empty for ~20% of Indian targets.
- **France (test only, ~15%)**: French legal forms (SARL, SAS, EURL, SASU, SCI…) and French address styles;
  handled by language-agnostic normalization (no country-specific model features).

### 2.2 Solution Strategy
**Approach Type:** Blocking + classifier cascade (LightGBM → cross-encoder band re-ranking) — hybrid.  
**Core Innovation:** (1) channel union with a *selective* exact-key rank so generic namesakes cannot flood the
per-entity cap; (2) additive cross-script channels (romanization skeleton TF-IDF and dense retrieval restricted
to non-Latin targets); (3) re-judging only the uncertain band with band-specialised cross-encoders plus
target-side competition ("does this record fit another S1 better?") computed over the whole population.

---

## 3. Candidate Generation (Blocking)
All channels run per country and **per target source** (S2 and S3 separately); vectorizers and statistics are
fit label-free on the split being matched.
- **Blocking keys / channels:**
  - C1 exact keys on the legal-form-stripped name (rank 0 only when ≤5 exact matches per source — prevents
    generic-name flooding);
  - C2 char-3-gram TF-IDF on romanized names (top 25), C3 on name+address (top 10), **C5 on address only**
    (top 25) — catches renamed / garbled / cross-script copies at the same address;
  - C4 rare name token + postcode;
  - C6 dense retrieval with multilingual-e5-small (MIT, 118M) name+address embeddings (top 10);
  - India extras: C1b cleaned exact keys (sorted tokens, de-spaced, honorific/legal/domain/leet cleaned),
    C7 consonant-skeleton TF-IDF and C6x dense top-5 against non-Latin-script targets.
  - Union capped at 130 per S1, ordered by best channel rank.
- **Candidate pairs generated:** test ≈ 211M base + 17M India-extra pairs (≈131 per S1 entity).
- **How true matches were kept:** every channel change was gated on the candidate-set oracle macro F0.5 of a
  fixed validation sample (3K → 300K S1): 0.946 → 0.982 → 0.9939 → 0.9952 (300K, with India extras);
  pair recall 0.985. Remaining misses are mostly garbled names with no address.

---

## 4. Matching Model
**Features used (60 pair features, all similarities — never token or country identity):**
- Name: ratio / token-sort / token-set / partial ratio, Jaro-Winkler, legal-stripped core ratio and exact flag,
  token Jaccard, IDF-weighted overlap, rarest unshared token, length ratio, cross-script flag.
- Address: ratio, token-set, partial ratio, Jaccard, IDF overlap, house-number / postcode agree-conflict-missing,
  numeric Jaccard, length ratio; cross-field name↔address overlap.
- Semantic: multilingual-e5 name and address cosines.
- Retrieval context: channel flags, ranks, scores, number of channels, gap to best, candidates per S1, chain density.
- Band model extras: cross-encoder logits (two cross-fitted mDeBERTa-v3-base pairs: general and
  band-specialised), sibling context (confident copies of the same S1, best competing probability) and
  target-side competition (rank of this S1 among the record's 5 nearest S1 entities over the whole split,
  margin to the best other S1).

**Model type:** LightGBM (5-fold, S1-grouped, cross-fitted isotonic calibration) → band LightGBM on the
stage-1 uncertain band p ∈ [0.02, 0.98] with cross-encoder / sibling / competition features.  
**Threshold selection method:** per-S1 decision rule (accept best candidate if p ≥ t1, further ones if
p ≥ t2), (t1, t2) tuned on the 600K-S1 test-like hold-out; final t1 = 0.625, t2 = 0.725.
**Final band model:** refit on 3× training data — 600K extra train S1 blocked, featurized and scored by the
existing stage-1 models (out-of-sample, like test), adding 1.11M labelled band pairs to the original 552K.

---

## 5. Results & Error Analysis
Out-of-fold macro F0.5 (300K S1, 5 S1-grouped folds, per-fold std ≤ 0.0006):

| Stage | F0.5 | Precision | Recall | Singleton acc |
|---|---:|---:|---:|---:|
| Stage-1 LightGBM | 0.9586 | 0.978 | 0.921 | 0.927 |
| + cross-encoder blend on band | 0.9750 | 0.986 | 0.953 | 0.956 |
| + band LightGBM | 0.9801 | 0.990 | 0.959 | 0.978 |
| + band-specialised cross-encoders | 0.9822 | 0.992 | 0.961 | 0.976 |
| + target-side competition | 0.9845 | 0.993 | 0.964 | 0.986 |
| **+ band model on 3× data (final)** | **0.9847** | **0.993** | **0.964** | – |

Test-like hold-out (600K fresh train S1): band model on original data 0.98505 → 3× data **0.98528** (P 0.9935, R 0.9661),
better in 5/5 folds.

- **F_0.5 Score (macro):** 0.9847 (validation), 0.9853 (600K test-like hold-out); public leaderboard: stage-1 0.9403 (#1) → band model + namesake veto + exclusivity 0.9791 (#2) →
  + CE veto 0.9800 (#3) → **final: band model on 3× data 0.9805 (#4)**
- **France (unseen country, ~15% of test):** French S1 come in same-name same-city groups that differ only by street
  (e.g. many "Lille Ecole" entities). Stage 1 (trained on US/India, where namesakes differ by city) accepted the wrong
  namesake at p 0.91–0.98 — 12.1% of French matches were on records claimed by 2+ entities. Fixed label-free by
  (1) target-side competition features (12.1% → 2.5%), (2) a same-city namesake veto validated on synthetic
  same-city twins built from train (true owner vetoed ≤0.5%, wrong namesake caught 88–90%), (3) per-record exclusivity
  with the cross-encoder choosing the owner (0.77 → 0.95 correct on confident train conflicts), and (4) a cross-encoder
  veto on accepted pairs (validation +0.0006; removes 2.3% of French matches, 0.08% elsewhere).
- **Common false positives:** namesakes / chains with similar addresses in the same city; mitigated by
  target-side competition (the lookalike usually fits another S1 better).
- **Common false negatives:** garbled or DBA names with the address missing, and cross-script copies with
  address truncated to house number + city; ~30% of missed pairs are never retrieved (candidate ceiling 0.995).
- Rejected with evidence (keep rule: gain > 2× fold std, ≥4/5 folds, or manual test sample): expected-F0.5 set
  selection, sibling-similarity features, outer-band re-scoring (removed true French matches), second-hop retrieval,
  rank/source-aware thresholds, CE rescue of rejected pairs, twin-trained cross-encoders, global street rule.

---

## 6. Conclusion
Recall was the bottleneck throughout: most gains came from retrieval fixes (address channel, namesake-flood fix,
legal-form and Indic-script normalization) and from spending the heavy model only where the cheap one is
uncertain. Precision stays at 0.993 because every accepted pair must beat both the S1-side threshold and
target-side competition. Main lesson: gate every change on validation evidence (oracle for retrieval,
out-of-fold F0.5 with a keep rule for modelling).

---

## Appendix

### A. Code Artefacts
`code/business_entity_resolution/` — see its README for exact reproduce steps. Entry points:
`src/normalization.py` (+ `src/recore.py`), `src/embed.py`, `src/dense_block.py`, `src/block.py`,
`src/block_extra.py`, `src/run_e5.py` (features / train / infer), `src/cross_encoder.py`, `src/target_comp.py`,
`src/band_model.py`, drivers `scripts/run_sub1x.sh` → `scripts/run_final.sh`.

### B. Additional Results
Blocking oracle progression (3K-S1 gate): 0.946 (C1–C4) → 0.982 (+C5 address) → 0.9939 (C1-flood fix + legal-form
fix) → 0.9965 (+ India extras). Cross-encoder band AUC 0.972 vs stage-1 0.924; band model AUC 0.992.
