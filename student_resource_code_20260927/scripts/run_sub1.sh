#!/bin/bash
# Submission #1 driver (E5 rebuild, stage-1 LightGBM). Resumable: each stage
# writes logs/sub1/<stage>.done when it succeeds and is skipped on rerun; an
# interrupted stage resumes from its own part files. After a container restart:
#   bash scripts/run_sub1.sh   (from the project root)
# Progress: logs/sub1/driver.log and logs/sub1/<stage>.log.
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh
D=logs/sub1
mkdir -p $D

stage() {  # stage <name> <ulimit GB> <command...>
  local name=$1 gb=$2; shift 2
  if [ -f $D/$name.done ]; then echo "$(date -u +%H:%M:%S) skip $name (done)" >> $D/driver.log; return 0; fi
  echo "$(date -u +%H:%M:%S) START $name: $*" >> $D/driver.log
  local t0=$(date +%s)
  (ulimit -v $((gb*1024*1024)); "$@") > $D/$name.log 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "$(date -u +%H:%M:%S) FAIL $name rc=$rc after $(( $(date +%s)-t0 ))s" >> $D/driver.log
    exit $rc
  fi
  touch $D/$name.done
  echo "$(date -u +%H:%M:%S) DONE $name in $(( $(date +%s)-t0 ))s" >> $D/driver.log
}

# Gate A v2 (smoke, old name_core) must not overlap the recore rewrite.
while pgrep -f "python -u -m src.block train --sample-n 3000 " >/dev/null; do sleep 15; done

stage recore        30 python -u -m src.recore train test
stage block_train   34 python -u -m src.block train --sample-n 300000 --tag e5s
stage feat_train    38 python -u -m src.run_e5 features --split train --tag e5s
stage model_train   42 python -u -m src.run_e5 train --tag e5s --exp e5
# C6 test candidates come from the GPU job (logs/dense_test.log); wait for them.
while [ ! -f cache/test/cand_c6.parquet ] && pgrep -f "src.dense_block|src.embed" >/dev/null; do sleep 30; done
[ -f cache/test/cand_c6.parquet ] || { echo "$(date -u +%H:%M:%S) FAIL no cache/test/cand_c6.parquet" >> $D/driver.log; exit 1; }
stage block_test    40 python -u -m src.block test --tag e5
stage feat_test     40 python -u -m src.run_e5 features --split test --tag e5
stage infer         40 python -u -m src.run_e5 infer --tag e5 --exp e5 --output-dir output
stage validate      20 python3 utils/validate_submission.py --matching output/matching_results.tsv \
                           --candidate output/candidate_pairs.tsv --test-dir dataset/test
echo "$(date -u +%H:%M:%S) SUB1 COMPLETE" >> $D/driver.log
