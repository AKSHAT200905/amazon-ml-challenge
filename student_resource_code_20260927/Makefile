# Requires GNU make (not installed in every shell on this machine -- if `make`
# is unavailable, run the command in the target body directly).

.PHONY: validate test folds e4 e4-infer e4-outputs

validate:
	python3 utils/validate_submission.py --matching output/matching_results.tsv --candidate output/candidate_pairs.tsv --test-dir dataset/test

test:
	pytest tests/ -v

folds:
	python -m src.folds

# E4, in order. e4 trains the 5 fold models, calibrates and tunes (t1, t2) into
# config/decision.yaml; e4-infer scores the test split and writes output/.
# e4-outputs re-applies the decision rule to the cached test scores only --
# use it after editing config/decision.yaml, it takes seconds instead of
# redoing the ~20 minute feature pass.
e4:
	python -u -m src.run_e4 --block-run c1 --sample-n 300000

e4-infer:
	python -u -m src.run_e4_infer --block-run c1 --exp e4

e4-outputs:
	python -u -m src.run_e4_infer --block-run c1 --exp e4 --from-scores
