#!/bin/bash
# Final-day orchestrator (27 Sep). Replaces run_final_lean.sh + run_veto_variants.sh + the veto-train queue.
# Priority: submission #2 (output_s2v, user-approved) first; GPU and CPU lanes overlap. NEVER uploads.
# Resumable: each step writes logs/orch/<step>.done and is skipped on rerun.
#   bash scripts/orchestrate.sh       (as its own background command; do NOT edit while running)
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh
export PYTHONPATH=$PWD:$PYTHONPATH
O=logs/orch; mkdir -p $O
L=logs/final_lean.log
log() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
step() {  # step <name> <cpu|gpu> <cmd...>
  local name=$1 kind=$2; shift 2
  [ -f $O/$name.done ] && { log "skip $name"; return 0; }
  log "START $name"; local t0=$(date +%s)
  if [ "$kind" = cpu ]; then (ulimit -v $((30*1024*1024)); "$@") > $O/$name.log 2>&1; else "$@" > $O/$name.log 2>&1; fi
  local rc=$?
  if [ $rc -ne 0 ]; then log "FAIL $name rc=$rc: $(tail -2 $O/$name.log | tr '\n' ' ')"; return $rc; fi
  touch $O/$name.done; log "DONE $name in $(( $(date +%s)-t0 ))s"
}
val() {   # validator for one output dir (runs in background; logs PASS/FAIL)
  local d=$1
  timeout 1800 python3 utils/validate_submission.py --matching $d/matching_results.tsv \
     --candidate $d/candidate_pairs.tsv --test-dir dataset/test > $O/validate_$d.log 2>&1
  log "VALIDATOR $d rc=$?: $(tail -1 $O/validate_$d.log)"
}

# --- wait for the sequential CE chain (rewrites A2/B2 score files at its end) -----------------------------
until [ -f logs/sub1/ce_score_B2.done ]; do sleep 30; done
for g in A B A2 B2; do [ -f cache/test/ce_scores_e5_$g.parquet ] || { log "FAIL missing CE $g"; exit 1; }; done
log "all CE scores present"

# --- 1. band model on all groups (CPU, ~25 min) --------------------------------------------------------------
step final_band cpu python -u -m src.lean_output final --exp e5x --tag e5 --band e5xband2t --out output_band || exit 1
val output_band &

# --- 2. two lanes in parallel: (a) no-veto fallback s2 ; (b) veto -> s2v (submission #2) --------------------
( step excl_s2 gpu python -u -m src.lean_output exclusive --src output_band --out output_s2 --ce-weight 2 && val output_s2 ) &
PID_A=$!
( step veto_bv cpu python -u -m src.lean_output veto --src output_band --out output_bv --delta 0.05 && \
  step excl_s2v gpu python -u -m src.lean_output exclusive --src output_bv --out output_s2v --ce-weight 2 && val output_s2v ) &
PID_B=$!
wait $PID_A $PID_B
python scripts/conflicts.py output_e5x output_band output_s2 output_bv output_s2v > logs/conflicts_s2v.txt 2>&1
python scripts/diff_outputs.py output_s2 output_s2v >> logs/conflicts_s2v.txt 2>&1
wait   # background validators
log "SUBMISSION2 READY (output_s2v = #2, output_s2 = fallback); report logs/conflicts_s2v.txt"

# --- 3. next lanes: GPU = train CE on confident pairs (CE-veto study for #3); CPU = outer-model variant --------
( step veto_train_ce gpu nice -n 5 python -u cache/scratch/veto_train_score.py ) &
( step final_outer cpu python -u -m src.lean_output final --exp e5x --tag e5 --band e5xband2t --outer e5xband2t_o --out output_band_o && \
  step veto_bo cpu python -u -m src.lean_output veto --src output_band_o --out output_bov --delta 0.05 && \
  step excl_s3o gpu python -u -m src.lean_output exclusive --src output_bov --out output_s3o --ce-weight 2 && val output_s3o ) &
wait
python scripts/conflicts.py output_e5x output_s2 output_s2v output_s3o > logs/conflicts_s3.txt 2>&1
python scripts/diff_outputs.py output_s2v output_s3o >> logs/conflicts_s3.txt 2>&1
log "ORCHESTRATE PHASE-1 COMPLETE"
