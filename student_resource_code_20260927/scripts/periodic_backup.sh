#!/bin/bash
# Every 90 min: zip outputs (matching files, one candidate file), models, configs, code, docs, logs. Keeps the last 3.
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh
while true; do
  cf=$(ls -t output_*/candidate_pairs.tsv 2>/dev/null | head -1)
  python -u scripts/zip_delta.py backup_periodic "output*/matching_results.tsv" "output*/_accepted.parquet" ${cf:+"$cf"} \
      "cache/models_*/**" "cache/ce_A2/**" "cache/ce_B2/**" "cache/train/oof_*.parquet" "cache/train/ce_scores_e5s_*.parquet" \
      >> logs/periodic_backup.log 2>&1
  ls -t ../backup_periodic_*.zip 2>/dev/null | tail -n +4 | xargs -r rm -f      # keep the 3 newest
  sleep 5400
done
