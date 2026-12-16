#!/bin/bash
# Test apply for the best 3x-data band model (written by band_expand fit as "BEST <variant>"). NEVER uploads.
# band (group-wise, thresholds tuned on the 600K new S1) -> namesake veto -> CE-owner exclusivity -> CE veto -4 -> validator.
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh; export PYTHONPATH=$PWD:$PYTHONPATH
L=logs/e5n/final5.log; log() { echo "$(date -u +%H:%M:%S) $*" >> $L; }
until grep -q "BEST " logs/e5n/fit.log 2>/dev/null || grep -q "FAIL" logs/e5n/chain.log 2>/dev/null; do sleep 30; done
grep -q "FAIL" logs/e5n/chain.log && { log "chain failed; nothing to apply"; exit 1; }
V=$(grep "BEST " logs/e5n/fit.log | sed -E 's/.*BEST (N|Nbig):.*/\1/'); M=e5xband2tN; [ "$V" = "Nbig" ] && M=e5xband2tNbig
log "applying $M"
run() { local n=$1; shift; log "START $n"; "$@" > logs/e5n/$n.log 2>&1 || { log "FAIL $n: $(tail -2 logs/e5n/$n.log | tr '\n' ' ')"; exit 1; }; log "DONE $n"; }
run final_band5 bash -c "ulimit -v $((30*1024*1024)); python -u -m src.lean_output final --exp e5x --tag e5 --band $M --out output_band5"
run veto5      bash -c "ulimit -v $((24*1024*1024)); python -u -m src.lean_output veto --src output_band5 --out output_bv5 --delta 0.05"
run excl5      python -u -m src.lean_output exclusive --src output_bv5 --out output_s5x --ce-weight 2
run ceveto5    python -u -m src.lean_output ceveto --src output_s5x --out output_s5 --threshold 4 --models A,A2
timeout 1800 python3 utils/validate_submission.py --matching output_s5/matching_results.tsv --candidate output_s5/candidate_pairs.tsv \
   --test-dir dataset/test > logs/e5n/validate_s5.log 2>&1; log "VALIDATOR output_s5 rc=$?: $(tail -1 logs/e5n/validate_s5.log)"
python scripts/conflicts.py output_s3c output_s5 > logs/e5n/compare_s5.txt 2>&1
python scripts/diff_outputs.py output_s3c output_s5 >> logs/e5n/compare_s5.txt 2>&1
md5sum output_s5/matching_results.tsv >> logs/e5n/compare_s5.txt
log "FINAL5 COMPLETE"
