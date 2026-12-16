# Source before any pipeline command. Packages live on the shared disk so a
# container restart (OOM kills the whole container: memory.oom.group=1) doesn't wipe them.
export PYTHONPATH=/home/jovyan/shared/aryan_amazon_ml/pydeps${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
