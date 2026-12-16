#!/bin/bash
# Build a delta zip right after each expensive TEST stage finishes (markers in logs/sub1).
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh
z() {  # z <marker> <name> <globs...>
  local m=$1 name=$2; shift 2
  until [ -f logs/sub1/$m.done ]; do sleep 60; done
  python -u scripts/zip_delta.py "$name" "$@" >> logs/auto_delta.log 2>&1
}
z block_test   delta_test_cand   "cache/test/cand_e5/**"
z blockx_test  delta_test_candx  "cache/test/candx_e5/**"
z featx_test   delta_test_feat   "cache/test/feat_e5/**" "cache/test/featx_e5/**"
z validate_x   delta_test_scores "cache/test/scores_e5x.parquet" "output/**"
echo "$(date -u +%H:%M:%S) auto_delta finished" >> logs/auto_delta.log
