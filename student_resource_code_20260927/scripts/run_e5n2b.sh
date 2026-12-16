#!/bin/bash
# Batch 2 (tag e5n2), re-gated 14:20 IST: the old run_e5n2.sh held every CPU step until batch-1 FINAL5 (~16:30 IST),
# which cannot finish before the 18:30 IST hard stop. Now: CPU steps start as soon as blocking ends, each gated on
# free memory (cgroup anon) instead of on batch 1. Fit waits for batch-1 fit (CPU); test apply waits for FINAL5
# (memory: band apply + 27 GB validator). NEVER uploads. Usage: bash scripts/run_e5n2b.sh <pid of running block>
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh; export PYTHONPATH=$PWD:$PYTHONPATH
D=logs/e5n2; mkdir -p $D; L=$D/chain.log; log() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
late() { [ "$(date -u +%H%M)" -ge 1300 ]; }        # 13:00 UTC = 18:30 IST
anon() { echo $(( $(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat) >> 30 )); }
memwait() { local need=$1; while [ $(( $(anon) + need )) -gt 47 ] || pgrep -f "utils/validate_submission" >/dev/null; do sleep 30; done; }
step() { local n=$1 k=$2 need=$3; shift 3; [ -f $D/$n.done ] && { log "skip $n"; return 0; }
  late && { log "HARD STOP (18:30 IST) before $n"; exit 2; }
  memwait $need; log "START $n (anon $(anon)G, needs ~${need}G)"; local t0=$(date +%s)
  if [ "$k" = cpu ]; then (ulimit -v $((46*1024*1024)); "$@") > $D/$n.log 2>&1; else "$@" > $D/$n.log 2>&1; fi
  local rc=$?; [ $rc -ne 0 ] && { log "FAIL $n rc=$rc: $(tail -2 $D/$n.log | tr '\n' ' ')"; exit $rc; }
  touch $D/$n.done; log "DONE $n in $(( $(date +%s)-t0 ))s"; }
export ER_GPU_TOPK=1
BP=$1
if [ ! -f $D/block.done ]; then
  log "re-gated chain: waiting for running block pid $BP"
  while kill -0 "$BP" 2>/dev/null; do sleep 30; done
  [ -f cache/train/blocking_report_e5n2.json ] || { log "FAIL block: no report after pid $BP exited"; exit 1; }
  touch $D/block.done; log "DONE block (adopted)"
fi
step blockx gpu 12 python -u -m src.block_extra train --base-tag e5n2
step feat   cpu 27 python -u -m src.run_e5 features --split train --tag e5n2
step featx  cpu 20 python -u -m src.run_e5 features --split train --tag e5n2 --extra
step score  gpu 14 python -u -m src.gpu_lgbm score --split train --tag e5n2 --exp e5x --with-extra
step rows   cpu 16 python -u -m src.band_expand rows --tag e5n2
step ce     gpu 5  python -u -m src.band_expand ce --tag e5n2
until grep -qE "BEST |FAIL" logs/e5n/fit.log logs/e5n/chain.log 2>/dev/null; do sleep 30; done
V=$(grep "BEST " logs/e5n/fit.log | sed -E 's/.*BEST (N|Nbig):.*/\1/'); [ -z "$V" ] && V=N
step fit    cpu 20 python -u -m src.band_expand fit --tag e5n --extra-tags e5n2 --only $V --name e5xband2tM
M=e5xband2tM; [ "$V" = "Nbig" ] && M=e5xband2tMbig
until grep -qE "FINAL5 COMPLETE|FAIL|chain failed" logs/e5n/final5.log 2>/dev/null; do sleep 30; done
step final  gpu 30 bash -c "ulimit -v $((30*1024*1024)); python -u -m src.lean_output final --exp e5x --tag e5 --band $M --out output_band5m"
step veto   cpu 24 python -u -m src.lean_output veto --src output_band5m --out output_bv5m --delta 0.05
step excl   gpu 20 python -u -m src.lean_output exclusive --src output_bv5m --out output_s5mx --ce-weight 2
step cev    gpu 20 python -u -m src.lean_output ceveto --src output_s5mx --out output_s5m --threshold 4 --models A,A2
timeout 1800 python3 utils/validate_submission.py --matching output_s5m/matching_results.tsv --candidate output_s5m/candidate_pairs.tsv \
   --test-dir dataset/test > $D/validate_s5m.log 2>&1; log "VALIDATOR output_s5m rc=$?: $(tail -1 $D/validate_s5m.log)"
python scripts/diff_outputs.py output_s5 output_s5m > $D/compare_s5m.txt 2>&1; md5sum output_s5m/matching_results.tsv >> $D/compare_s5m.txt
log "E5N2 COMPLETE"
