"""Thread limits for every `python -m src.<module>` entry point.

This package is imported before any submodule, so the environment variables
below are set before numpy/OpenBLAS/OpenMP read them. On a shared host
`os.cpu_count()` reports every host core (224 on Shakti) while the cgroup
quota allows only a few (3); OpenBLAS then starts 128 threads and LightGBM's
num_threads=-1 starts 224, and the kernel throttles all of them. CPU_BUDGET is
the real quota.
"""
import os


def _cgroup_cpu_budget() -> int:
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return max(1, int(int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


CPU_BUDGET = int(os.environ.get("ER_CPU_BUDGET", _cgroup_cpu_budget()))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, str(CPU_BUDGET))
