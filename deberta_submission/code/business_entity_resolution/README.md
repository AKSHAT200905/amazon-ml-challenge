# Business Entity Resolution — reproduce `output/` from code alone

Reference box: 3 CPU cores (cgroup quota), 53 GiB RAM, 1× H100 MIG 2g.20gb (20 GB VRAM), Linux, Python 3.13.
Runtimes below were measured on that box (26–27 Sep 2026). All stages checkpoint to `cache/` and resume on rerun.

## 0. Setup
```bash
pip install -r requirements.txt            # pinned; torch 2.11.0 with CUDA 12.8 wheels
# pretrained weights (both MIT licence, downloaded once, no network needed afterwards):
hf download intfloat/multilingual-e5-small --local-dir models/multilingual-e5-small   # older hub: huggingface-cli download
hf download microsoft/mdeberta-v3-base --local-dir models/mdeberta-v3-base
# data: dataset/train/{train_source1,2,3.tsv, train_ground_truth.tsv}, dataset/test/{test_source1,2,3.tsv}
source scripts/env.sh                      # thread limits (3), HF offline
pytest tests/ -q                           # scorer, folds, normalization, stage-2 / name-key unit tests
```
Memory rule: heavy CPU stages run one at a time under `ulimit -v`; a cgroup OOM kills the whole container.

## 1. Normalization, folds, embeddings (≈ 45 min)
```bash
python -u -m src.normalization train && python -u -m src.normalization test   # ~10 min each
python -u -m src.folds                                                          # S1-grouped 5 folds + 10% lockbox
python -u -m src.embed train test                                               # GPU, ~20 min per split
python -u -m src.dense_block train test && python -u -m src.dense_block train test --nonlatin   # GPU, ~20 min
python -u -m src.target_comp train test                                         # GPU, ~20 min
```

## 2. Train side (300K-S1 stratified sample, tag `e5s`) (≈ 3 h)
```bash
ER_GPU_TOPK=1 python -u -m src.block train --sample-n 300000 --tag e5s          # 62 min on CPU; ~2x faster on GPU
python -u -m src.block_extra train --base-tag e5s                               # India channels, 14 min
python -u -m src.run_e5 features --split train --tag e5s                        # 17 min
python -u -m src.run_e5 features --split train --tag e5s --extra
python -u -m src.run_e5 train --tag e5s --exp e5x --with-extra                  # 5-fold LightGBM, 82 min
python -u -m src.cross_encoder band --split train --tag e5s --exp e5x
for g in A B; do python -u -m src.cross_encoder train --tag e5s --group $g; done                 # GPU ~37 min each
for g in A2 B2; do python -u -m src.cross_encoder train --tag e5s --group $g --band; done        # GPU ~13 min each
for g in A B A2 B2; do python -u -m src.cross_encoder score --split train --tag e5s --group $g; done
python -u -m src.band_model fit --tag e5s --exp e5x --ce2 --tc                  # final band model e5xband2t
```
Result: out-of-fold macro F0.5 0.98447 (config/decision_e5xband2t.yaml).

## 3. Test side (≈ 5 h on this box)
```bash
ER_GPU_TOPK=1 bash scripts/run_sub1x.sh      # (re)runs any missing train stage, then test blocking, India
#   channels, features, GPU stage-1 scoring (src/gpu_lgbm.py, 67 min) and the stage-1 file (lean writer)
python -u -m src.lean_output band --exp e5x --tag e5                            # uncertain band (4.84M pairs)
for g in A B A2 B2; do python -u -m src.cross_encoder score --split test --tag e5 --group $g; done   # GPU
python -u -m src.lean_output final --exp e5x --tag e5 --band e5xband2t --out output_band   # band model, group-wise
python -u -m src.lean_output veto --src output_band --out output_bv --delta 0.05           # same-city namesake veto
python -u -m src.lean_output exclusive --src output_bv --out output_s2v --ce-weight 2      # record -> 1 S1 (CE owner)
python -u -m src.lean_output ceveto --src output_s2v --out output --threshold 4 --models A,A2   # CE veto on accepted
python3 utils/validate_submission.py --matching output/matching_results.tsv \
        --candidate output/candidate_pairs.tsv --test-dir dataset/test          # must print PASS
```
`scripts/orchestrate.sh` runs the band/veto/exclusivity steps with parallel CPU/GPU lanes.

## 4. Final band model with 3× training data (`e5xband2tNbig`) (≈ 2.5 h)
Run after sections 2–3. 600K extra non-lockbox train S1 (never used by stage 1) are blocked, featurized and scored by
the **existing** stage-1 fold models (out-of-sample, exactly like test); their uncertain-band pairs get the same
CE / sibling / competition features plus labels and join the band training set (cross-fitted by S1 fold).
The fit also evaluates on those 600K S1 as a test-like hold-out and tunes (t1, t2) there.
```bash
ER_GPU_TOPK=1 bash scripts/run_band_expand.sh e5xband2tN
#   = src.sample_new_s1 e5n -> block / block_extra -> run_e5 features (+extra) -> gpu_lgbm score (train)
#     -> band_expand rows / ce / fit (picks N or Nbig; Nbig won) -> lean_output final --band e5xband2tNbig
#     -> veto -> exclusive --ce-weight 2 -> ceveto --threshold 4 --models A,A2 -> output/ -> validator
```
Result: 600K new-S1 macro F0.5 0.98528 (t1 0.625, t2 0.725) vs 0.98505 for `e5xband2t`; old 300K OOF 0.98465 vs 0.98447.

## Module map
| Stage | Module |
|---|---|
| normalization (Indic-safe, legal forms, transliteration) | `src/normalization.py`, `src/translit.py`, `src/recore.py` |
| blocking C1–C6 (+GPU top-K backend) | `src/block.py`, `src/blocking.py`, `src/gpu_topk.py`, `src/dense_block.py` |
| India channels C1b / C7 / C6x | `src/block_extra.py` |
| pair features | `src/features_v2.py`, `src/run_e5.py` |
| stage-1 LightGBM (lean trainer) | `src/model.py`, `src/run_e5.py`, GPU scoring `src/gpu_lgbm.py` |
| cross-encoders | `src/cross_encoder.py` |
| target-side competition | `src/target_comp.py` |
| band / outer models | `src/band_model.py`, `src/outer_model.py` |
| band model with 3× data | `src/sample_new_s1.py`, `src/band_expand.py`, `scripts/run_band_expand.sh` |
| decisions + outputs (memory-lean) | `src/decide.py`, `src/lean_output.py` |
| same-city namesake veto | `src/namesake_veto.py` (`lean_output veto`) |
| CE veto / CE-owner exclusivity | `src/lean_output.py` (`ceveto`, `exclusive --ce-weight`) |
| metric | `src/validate_local.py` (tests in `tests/`) |
