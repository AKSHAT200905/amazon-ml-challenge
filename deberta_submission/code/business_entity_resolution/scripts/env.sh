# Source before any pipeline command. Packages live on the shared disk so a
# container restart (OOM kills the whole container: memory.oom.group=1) doesn't wipe them.
# optional extra package dir (reference box used a shared-disk pydeps folder):
export PYTHONPATH=${ER_PYDEPS:+$ER_PYDEPS:}${PYTHONPATH}
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
