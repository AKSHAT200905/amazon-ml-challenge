#!/bin/bash
# Final test chain for exp e5xce (stage-1 e5x + cross-encoder blend in the band).
# Waits for run_sub1x.sh to finish (logs/sub1/validate_x.done), then:
# CE band on test -> score with A and B (GPU, checkpointed parts) -> blend ->
# output_e5xce/ -> validator -> promote to output/ only on PASS. NEVER uploads.
#   bash scripts/run_final_ce.sh    (from the project root, as its own command)
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh
D=logs/sub1
stage() {  # same contract as run_sub1x.sh
  local name=$1 gb=$2; shift 2
  if [ -f $D/$name.done ]; then echo "$(date -u +%H:%M:%S) skip $name (done)" >> $D/driver.log; return 0; fi
  echo "$(date -u +%H:%M:%S) START $name: $*" >> $D/driver.log
  local t0=$(date +%s)
  if [ "$gb" = "gpu" ]; then "$@" > $D/$name.log 2>&1; else (ulimit -v $((gb*1024*1024)); "$@") > $D/$name.log 2>&1; fi
  local rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -u +%H:%M:%S) FAIL $name rc=$rc after $(( $(date +%s)-t0 ))s" >> $D/driver.log; exit $rc; fi
  touch $D/$name.done
  echo "$(date -u +%H:%M:%S) DONE $name in $(( $(date +%s)-t0 ))s" >> $D/driver.log
}
until [ -f $D/validate_x.done ]; do sleep 60; done
[ -d output_e5x ] || cp -r output output_e5x          # keep the stage-1 file
stage ce_band_test   20  python -u -m src.cross_encoder band --split test --tag e5 --exp e5x
stage ce_score_A    gpu  python -u -m src.cross_encoder score --split test --tag e5 --group A
stage ce_score_B    gpu  python -u -m src.cross_encoder score --split test --tag e5 --group B
stage ce_apply       30  python -u -m src.ce_blend apply --exp e5x --tag e5 --output-dir output_e5xce
stage validate_ce    20  python3 utils/validate_submission.py --matching output_e5xce/matching_results.tsv \
                             --candidate output_e5xce/candidate_pairs.tsv --test-dir dataset/test
cp output_e5xce/matching_results.tsv output_e5xce/candidate_pairs.tsv output/
echo "$(date -u +%H:%M:%S) FINAL_CE COMPLETE (output/ = e5xce, validated; NOT uploaded)" >> $D/driver.log
