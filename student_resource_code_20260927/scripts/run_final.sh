#!/bin/bash
# Final test chain (replaces run_final_ce.sh). Waits for run_sub1x.sh
# (logs/sub1/validate_x.done), then on the stage-1 e5x test scores:
#   CE band -> CE scores A,B (+A2,B2 if config/final_choice.txt says e5xband2)
#   -> fallback: ce_blend (e5xce) -> output_e5xce/ + validator
#   -> final:    band_model (e5xband[2]) -> output_band/ + validator -> copy to output/
# config/final_choice.txt is read WHEN each stage runs ("e5xband" or "e5xband2"),
# so the choice can change without editing this running script. NEVER uploads.
#   bash scripts/run_final.sh     (from the project root, as its own command)
cd /home/jovyan/shared/aryan_amazon_ml/project/student_resource || exit 1
source scripts/env.sh
D=logs/sub1
stage() {
  local name=$1 gb=$2; shift 2
  if [ -f $D/$name.done ]; then echo "$(date -u +%H:%M:%S) skip $name (done)" >> $D/driver.log; return 0; fi
  echo "$(date -u +%H:%M:%S) START $name: $*" >> $D/driver.log
  local t0=$(date +%s)
  if [ "$gb" = "gpu" ]; then "$@" > $D/$name.log 2>&1; else (ulimit -v $((gb*1024*1024)); "$@") > $D/$name.log 2>&1; fi
  local rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -u +%H:%M:%S) FAIL $name rc=$rc after $(( $(date +%s)-t0 ))s" >> $D/driver.log; exit $rc; fi
  touch $D/$name.done
  echo "$(date -u +%H:%M:%S) DONE $name in $(( $(date +%s)-t0 ))s" >> $D/driver.log
}
choice() { tr -d ' \n' < config/final_choice.txt 2>/dev/null || echo e5xband; }

until [ -f $D/validate_x.done ]; do sleep 60; done
[ -d output_e5x ] || cp -r output output_e5x                       # stage-1 file kept
stage ce_band_test  20  python -u -m src.cross_encoder band --split test --tag e5 --exp e5x
stage ce_score_A   gpu  python -u -m src.cross_encoder score --split test --tag e5 --group A
stage ce_score_B   gpu  python -u -m src.cross_encoder score --split test --tag e5 --group B
# variant name encodes its flags: e5xband[2][3][s][t] -> --ce2 --ce3 --sib2 --tc
V=$(choice); FLAGS=""
case "$V" in e5xband2*) FLAGS="$FLAGS --ce2";; esac
[[ "$V" == *3* ]] && FLAGS="$FLAGS --ce3"
[[ "${V#e5xband}" == *s* ]] && FLAGS="$FLAGS --sib2"
[[ "${V#e5xband}" == *t* ]] && FLAGS="$FLAGS --tc"
if [[ "$FLAGS" == *--ce2* ]]; then
  stage ce_score_A2 gpu python -u -m src.cross_encoder score --split test --tag e5 --group A2
  stage ce_score_B2 gpu python -u -m src.cross_encoder score --split test --tag e5 --group B2
fi
if [[ "$FLAGS" == *--ce3* ]]; then
  stage ce_score_A3 gpu python -u -m src.cross_encoder score --split test --tag e5 --group A3
  stage ce_score_B3 gpu python -u -m src.cross_encoder score --split test --tag e5 --group B3
fi
if [[ "$FLAGS" == *--tc* ]]; then
  stage tc_test gpu python -u -m src.target_comp test
fi
stage ce_apply      30  python -u -m src.ce_blend apply --exp e5x --tag e5 --output-dir output_e5xce
stage validate_ce   20  python3 utils/validate_submission.py --matching output_e5xce/matching_results.tsv \
                            --candidate output_e5xce/candidate_pairs.tsv --test-dir dataset/test
stage band_apply    30  python -u -m src.band_model apply --tag e5 --exp e5x $FLAGS --output-dir output_band
stage validate_band 20  python3 utils/validate_submission.py --matching output_band/matching_results.tsv \
                            --candidate output_band/candidate_pairs.tsv --test-dir dataset/test
cp output_band/matching_results.tsv output_band/candidate_pairs.tsv output/
echo "$(date -u +%H:%M:%S) FINAL COMPLETE: output/ = $(choice) (validated), fallback output_e5xce/ (validated), stage-1 output_e5x/. NOT uploaded." >> $D/driver.log
