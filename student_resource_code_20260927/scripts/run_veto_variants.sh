#!/bin/bash
# After run_final_lean.sh has built output_band (and output_s2), build the veto variants. NEVER uploads.
#   output_bv    = e5xband2t + namesake veto
#   output_s2v   = e5xband2t + namesake veto + exclusivity (owner = logit(p) + 2*CE)   <- proposed submission #2
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh
L=logs/final_lean.log
log() { echo "$(date -u +%H:%M:%S) [veto] $*" >> $L; }
until grep -q "DONE excl_s2\|FAIL" $L 2>/dev/null; do sleep 30; done
grep -q "FAIL" $L && { log "runner failed, not building veto variants"; exit 1; }
val() { timeout 1800 python3 utils/validate_submission.py --matching $1/matching_results.tsv \
          --candidate $1/candidate_pairs.tsv --test-dir dataset/test > logs/validate_$1.log 2>&1; \
        local rc=$?; log "validator $1 rc=$rc: $(tail -1 logs/validate_$1.log)"; return $rc; }
(ulimit -v $((24*1024*1024)); python -u -m src.lean_output veto --src output_band --out output_bv --delta 0.05) > logs/veto_bv.log 2>&1 \
  && log "DONE veto: $(grep 'veto delta' logs/veto_bv.log | cut -c1-200)" && val output_bv || { log "FAIL veto"; exit 1; }
python -u -m src.lean_output exclusive --src output_bv --out output_s2v --ce-weight 2 > logs/excl_s2v.log 2>&1 \
  && log "DONE excl_s2v: $(grep 'removed' logs/excl_s2v.log | cut -c1-200)" && val output_s2v || { log "FAIL excl_s2v"; exit 1; }
python scripts/conflicts.py output_e5x output_band output_s2 output_bv output_s2v > logs/conflicts_s2v.txt 2>&1; python scripts/diff_outputs.py output_s2 output_s2v >> logs/conflicts_s2v.txt 2>&1
log "VETO VARIANTS COMPLETE"
