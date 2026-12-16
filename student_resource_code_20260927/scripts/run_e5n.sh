#!/bin/bash
# Band-expansion chain for the 600K new train S1 (tag e5n). Waits for blocking + India channels. NEVER uploads.
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh; export PYTHONPATH=$PWD:$PYTHONPATH
L=logs/e5n/chain.log; D=logs/e5n
log() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
step() { local n=$1 k=$2; shift 2; [ -f $D/$n.done ] && { log "skip $n"; return 0; }; log "START $n"; local t0=$(date +%s)
  if [ "$k" = cpu ]; then (ulimit -v $((46*1024*1024)); "$@") > $D/$n.log 2>&1; else "$@" > $D/$n.log 2>&1; fi
  local rc=$?; [ $rc -ne 0 ] && { log "FAIL $n rc=$rc: $(tail -2 $D/$n.log | tr '\n' ' ')"; exit $rc; }
  touch $D/$n.done; log "DONE $n in $(( $(date +%s)-t0 ))s"; }
until [ -f cache/train/blocking_report_e5n_x.json ]; do sleep 30; done
log "blocking + blockx done"
step feat  cpu python -u -m src.run_e5 features --split train --tag e5n
step featx cpu python -u -m src.run_e5 features --split train --tag e5n --extra
step score gpu python -u -m src.gpu_lgbm score --split train --tag e5n --exp e5x --with-extra
step rows  cpu python -u -m src.band_expand rows --tag e5n
step ce    gpu python -u -m src.band_expand ce --tag e5n
step fit   cpu python -u -m src.band_expand fit --tag e5n --name e5xband2tN
log "E5N CHAIN COMPLETE"
