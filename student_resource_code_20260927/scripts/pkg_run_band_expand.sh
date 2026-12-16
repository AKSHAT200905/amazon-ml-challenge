#!/bin/bash
# Band-model data expansion (final model): extra non-lockbox train S1 are blocked, featurized and scored by the
# EXISTING stage-1 fold models (out-of-sample, like test), their uncertain-band pairs get CE / sibling /
# competition features and labels, and the band model is refit on old + new band rows (cross-fitted by S1 fold).
# Then the test apply chain. Run after sections 1-3 of README.md. Usage:
#   ER_GPU_TOPK=1 bash scripts/run_band_expand.sh <band_model_name> [extra batch tags...]
# e.g.  bash scripts/run_band_expand.sh e5xband2tN          (batch e5n only)
#       bash scripts/run_band_expand.sh e5xband2tM e5n2     (batches e5n + e5n2)
cd "$(dirname "$0")/.." || exit 1
source scripts/env.sh; export PYTHONPATH=$PWD:$PYTHONPATH
set -e
NAME=$1; shift; TAGS="e5n $*"
for t in $TAGS; do
  [ -f cache/train/new_s1_$t.parquet ] || python -u -m src.sample_new_s1 $t
  python -u -m src.block train --s1-ids cache/train/new_s1_$t.parquet --tag $t
  python -u -m src.block_extra train --base-tag $t
  python -u -m src.run_e5 features --split train --tag $t
  python -u -m src.run_e5 features --split train --tag $t --extra
  python -u -m src.gpu_lgbm score --split train --tag $t --exp e5x --with-extra
  python -u -m src.band_expand rows --tag $t
  python -u -m src.band_expand ce --tag $t
done
EXTRA=""; [ $# -gt 0 ] && EXTRA="--extra-tags $*"
mkdir -p logs
python -u -m src.band_expand fit --tag e5n $EXTRA --name $NAME | tee logs/band_expand_fit.log   # models + config/decision_$NAME*.yaml
M=$NAME; grep -q "BEST Nbig" logs/band_expand_fit.log && M=${NAME}big   # the fit picks the variant on the new-S1 eval
python -u -m src.lean_output final --exp e5x --tag e5 --band $M --out output_band
python -u -m src.lean_output veto --src output_band --out output_bv --delta 0.05
python -u -m src.lean_output exclusive --src output_bv --out output_x --ce-weight 2
python -u -m src.lean_output ceveto --src output_x --out output --threshold 4 --models A,A2
python3 utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv \
  --test-dir dataset/test
