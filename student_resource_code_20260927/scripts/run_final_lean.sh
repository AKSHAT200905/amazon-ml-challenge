#!/bin/bash
# Final assembly (lean, one S1 group at a time). NEVER uploads. Order = priority:
#   output_s2          e5xband2t + exclusivity (owner = logit(p) + 2*CE)   <- submission #2 candidate
#   output_band        e5xband2t, no exclusivity (reference)
#   output_band_excl   e5xband2t + p-based exclusivity (reference)
#   output_s3o         e5xband2t + outer model + CE-owner exclusivity       <- submission #3 candidate (a)
# then logs/conflicts_final.txt (label-free false-merge proxy per country).
#   bash scripts/run_final_lean.sh      (as its own background command)
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh
L=logs/final_lean.log
log() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
# wait for the SEQUENTIAL CE chain (it rewrites A2/B2 score files at the end; parallel runs do not)
until [ -f logs/sub1/ce_score_B2.done ]; do sleep 30; done
for g in A B A2 B2; do [ -f cache/test/ce_scores_e5_$g.parquet ] || { log "missing CE $g"; exit 1; }; done
log "all CE scores present"
val() { timeout 1800 python3 utils/validate_submission.py --matching $1/matching_results.tsv \
          --candidate $1/candidate_pairs.tsv --test-dir dataset/test > logs/validate_$1.log 2>&1; \
        local rc=$?; log "validator $1 rc=$rc: $(tail -1 logs/validate_$1.log)"; return $rc; }
cpu() { local name=$1; shift; log "START $name"; (ulimit -v $((30*1024*1024)); "$@") > logs/$name.log 2>&1 \
          || { log "FAIL $name: $(tail -2 logs/$name.log | tr '\n' ' ')"; return 1; }; log "DONE $name"; }
gpu() { local name=$1; shift; log "START $name"; "$@" > logs/$name.log 2>&1 \
          || { log "FAIL $name: $(tail -2 logs/$name.log | tr '\n' ' ')"; return 1; }; log "DONE $name"; }
cpu final_band python -u -m src.lean_output final --exp e5x --tag e5 --band e5xband2t --out output_band && val output_band
gpu excl_s2    python -u -m src.lean_output exclusive --src output_band --out output_s2 --ce-weight 2 && val output_s2
python scripts/conflicts.py output_e5x output_band output_s2 > logs/conflicts_s2.txt 2>&1; log "conflicts_s2 written"
cpu excl_p     python -u -m src.lean_output exclusive --src output_band --out output_band_excl && val output_band_excl
cpu final_outer python -u -m src.lean_output final --exp e5x --tag e5 --band e5xband2t --outer e5xband2t_o --out output_band_o && val output_band_o
gpu excl_s3o   python -u -m src.lean_output exclusive --src output_band_o --out output_s3o --ce-weight 2 && val output_s3o
python scripts/conflicts.py output_e5x output_band output_band_excl output_s2 output_band_o output_s3o > logs/conflicts_final.txt 2>&1
log "FINAL_LEAN COMPLETE"
