#!/bin/bash
# Submission path v2 = E5 rebuild + E5x India channels (src/block_extra.py),
# stage-1 LightGBM exp e5x. Resumable: shares logs/sub1/<stage>.done markers
# with run_sub1.sh (recore / block_train are reused). NEVER uploads.
#   bash scripts/run_sub1x.sh      (from the project root, as its own command)
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh
D=logs/sub1
mkdir -p $D

stage() {  # stage <name> <ulimit GB> <command...>
  local name=$1 gb=$2; shift 2
  if [ -f $D/$name.done ]; then echo "$(date -u +%H:%M:%S) skip $name (done)" >> $D/driver.log; return 0; fi
  echo "$(date -u +%H:%M:%S) START $name: $*" >> $D/driver.log
  local t0=$(date +%s)
  # CUDA reserves huge VIRTUAL memory, so ulimit -v breaks GPU stages (26 Sep: block_test with
  # ER_GPU_TOPK=1 died at a 15 MB alloc under a 40 GB cap). GPU stages rely on logs/mem.log instead.
  if [ "$gb" = "gpu" ] || { [ "${ER_GPU_TOPK:-0}" = "1" ] && [[ "$name" == block*_test ]]; }; then
    "$@" > $D/$name.log 2>&1
  else
    (ulimit -v $((gb*1024*1024)); "$@") > $D/$name.log 2>&1
  fi
  local rc=$?
  if [ $rc -ne 0 ]; then
    echo "$(date -u +%H:%M:%S) FAIL $name rc=$rc after $(( $(date +%s)-t0 ))s" >> $D/driver.log
    exit $rc
  fi
  touch $D/$name.done
  echo "$(date -u +%H:%M:%S) DONE $name in $(( $(date +%s)-t0 ))s" >> $D/driver.log
}

stage recore         30 python -u -m src.recore train test
stage block_train    34 python -u -m src.block train --sample-n 300000 --tag e5s
stage blockx_train   24 python -u -m src.block_extra train --base-tag e5s
stage feat_train     46 python -u -m src.run_e5 features --split train --tag e5s
stage featx_train    46 python -u -m src.run_e5 features --split train --tag e5s --extra
stage model_train_x  42 python -u -m src.run_e5 train --tag e5s --exp e5x --with-extra
[ -f cache/test/cand_c6.parquet ] || { echo "$(date -u +%H:%M:%S) FAIL no cache/test/cand_c6.parquet" >> $D/driver.log; exit 1; }
stage block_test     40 python -u -m src.block test --tag e5
stage blockx_test    30 python -u -m src.block_extra test --base-tag e5
stage feat_test      46 python -u -m src.run_e5 features --split test --tag e5
stage featx_test     46 python -u -m src.run_e5 features --split test --tag e5 --extra
# 27 Sep: CPU lgb.predict on 228M pairs ~4 h and run_e5 infer needs >40 GB -> exact GPU tree scoring
# (src/gpu_lgbm.py, verified |dp| 5e-16) + memory-lean group-wise writer (src/lean_output.py).
stage score_x        gpu python -u -m src.gpu_lgbm score --tag e5 --exp e5x --with-extra
stage infer_x        24 python -u -m src.lean_output stage1 --exp e5x --tag e5 --out output
stage validate_x     20 python3 utils/validate_submission.py --matching output/matching_results.tsv \
                            --candidate output/candidate_pairs.tsv --test-dir dataset/test
echo "$(date -u +%H:%M:%S) SUB1X COMPLETE" >> $D/driver.log
