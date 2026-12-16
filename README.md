# Business Entity Resolution — Team DeBerta

Team DeBerta's solution for the **Amazon ML Challenge 2026**: given business records from three independent, noisy data sources with no shared IDs, find every Source 2 and Source 3 record that refers to the same real-world business as each Source 1 entity.

| Metric | Score |
|---|---:|
| Out-of-fold macro F0.5 (300K entities) | **0.9847** |
| Test-like hold-out (600K unseen entities) | **0.9853** |
| Public leaderboard (final submission) | **0.9805** |
| Validation precision / recall | 0.993 / 0.964 |

## The problem

- **Sources:** Source 1 is a deduplicated reference list. Each of its entities can match zero, one or many records in Sources 2 and 3.
- **Countries:** training data covers the US and India. The test set adds **France**, which never appears in training.
- **Name noise:** typos, digit-for-letter swaps (`5urya`), legal-suffix variants (`Pvt Ltd`, `L.L.C.`, `SARL`), DBA names, domain-style names, and Indian names written in Devanagari, Bengali, Tamil and other scripts.
- **Address noise:** abbreviations, reordering, landmarks (`Near SBI ATM`), missing PIN codes and truncated addresses.
- **Metric:** macro F0.5, which weights precision above recall.

## Approach

```
3 sources ──► Normalization ──► Blocking (union of channels, ≤130 candidates per entity)
                                     │
                                     ▼
                         Stage 1: LightGBM pair model (60 similarity features)
                                     │
                       uncertain band (p between 0.02 and 0.98, ~1.4% of pairs)
                                     ▼
                Stage 2: band model + mDeBERTa cross-encoders
                         + sibling context + target-side competition
                                     │
                                     ▼
          Post-processing: namesake veto, one-owner-per-record, cross-encoder veto
                                     │
                                     ▼
                  matching_results.tsv  +  candidate_pairs.tsv
```

**1. Normalization.** Strips legal forms and honorifics and cleans leetspeak. Romanizes Indic scripts without dropping vowel signs (an early bug blanked about 20% of Indian names). Works the same for any language, so France is handled with no country-specific features.

**2. Candidate generation (blocking).** Six channels are run per country and per target source, and their results are combined:
- C1: exact keys on the name without its legal form. Only used when there are at most 5 exact hits, so generic names can't flood the candidate list.
- C2, C3, C5: character 3-gram TF-IDF on the name, on name + address, and on address alone.
- C4: rare name token + postcode.
- C6: dense retrieval with `multilingual-e5-small`.
- India only: cleaned exact keys, a consonant-skeleton TF-IDF and dense retrieval against non-Latin-script records.

Even a perfect matcher on top of these candidates could reach only **0.995** macro F0.5 (the candidate-set ceiling).

**3. Stage-1 matcher.** LightGBM over 60 pair features: fuzzy name and address similarities, Jaro-Winkler, IDF-weighted token overlap, house-number and postcode agreement, embedding cosines and retrieval-rank context. It is trained with 5 folds grouped by Source 1 entity and calibrated with isotonic regression.

**4. Stage-2 band model.** Only uncertain pairs are re-scored. It adds:
- logits from fine-tuned `mdeberta-v3-base` cross-encoders
- sibling context (other confident matches of the same entity)
- target-side competition, which asks whether a record fits a different Source 1 entity better

It is trained on 3× data by adding 600K extra entities scored out-of-sample.

**5. Decision rule.** Accept the best candidate if p ≥ 0.625 and further candidates if p ≥ 0.725.

**6. France fixes (no labels needed).** French entities often share a name and a city and differ only by street. The first three fixes below cut "record claimed by two entities" errors from 12.1% to 2.5% of French matches:
- target-side competition
- a same-city namesake veto
- per-record exclusivity, with the cross-encoder picking the owner
- a final cross-encoder veto on accepted pairs

## Results by stage

| Stage | F0.5 | Precision | Recall |
|---|---:|---:|---:|
| Stage-1 LightGBM | 0.9586 | 0.978 | 0.921 |
| + cross-encoder blend on band | 0.9750 | 0.986 | 0.953 |
| + band LightGBM | 0.9801 | 0.990 | 0.959 |
| + band-specialised cross-encoders | 0.9822 | 0.992 | 0.961 |
| + target-side competition | 0.9845 | 0.993 | 0.964 |
| **+ band model on 3× data (final)** | **0.9847** | **0.993** | **0.964** |

## Repository layout

| Folder | Contents |
|---|---|
| `deberta_submission/` | Final submitted package: `code/business_entity_resolution/` (src, scripts, tests, configs) and the filled documentation |
| `student_resource_code_20260927/` | Full working codebase on the final day, with experiment configs, run scripts, strategy and handoff notes, and the experiment log |
| `student_resource/` | Earlier working copy of the project |
| `student_resource_package/` | Original starter package (baseline code and docs) |
| `docs/` | `DeBerta_Technical_Document.html`, the technical write-up |

The datasets, caches and output files (about 19 GB) are not included because of GitHub's file size limits.

## Reproducing

Full step-by-step commands with runtimes are in [`deberta_submission/code/business_entity_resolution/README.md`](deberta_submission/code/business_entity_resolution/README.md). In short:

```bash
cd deberta_submission/code/business_entity_resolution
pip install -r requirements.txt
hf download intfloat/multilingual-e5-small --local-dir models/multilingual-e5-small
hf download microsoft/mdeberta-v3-base --local-dir models/mdeberta-v3-base
pytest tests/ -q
```

Put the challenge data in `dataset/train/` and `dataset/test/`, then run the stages in the order the README gives. Check the outputs with:

```bash
python3 utils/validate_submission.py --matching output/matching_results.tsv \
        --candidate output/candidate_pairs.tsv --test-dir dataset/test
```

Reference hardware: 3 CPU cores, 53 GB RAM, one 20 GB GPU slice. The end-to-end run takes about 11 hours.

## Tech stack

Python · pandas · scikit-learn · LightGBM · RapidFuzz · sparse_dot_topn · PyTorch · Hugging Face Transformers

Pretrained models (both MIT-licensed, as the challenge rules require): `intfloat/multilingual-e5-small` (118M) and `microsoft/mdeberta-v3-base` (278M).

## Team

**Team DeBerta**: Amazon ML Challenge 2026
