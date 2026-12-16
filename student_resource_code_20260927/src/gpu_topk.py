"""GPU drop-in for sparse_dot_topn.sp_matmul_topn (user rule 26 Sep: use the GPU
where it saves time within VRAM/RAM limits, without changing results).

Same contract as the CPU call used in src/block.py / src/block_extra.py:
  C = sp_matmul_topn(A, B, top_n, threshold, sort=True)
A: csr [n, V] (S1 rows), B: csr [V, m] (targets, transposed). Returns csr [n, m]
with, per row, the top_n largest entries STRICTLY greater than `threshold`
(sparse_dot_topn semantics, checked 26 Sep), in float32.

Method: targets as a CUDA sparse CSR [m, V]; S1 rows in small dense blocks
[V, b]; scores = sparse @ dense -> [m, b] on the GPU; torch.topk over the
target axis. The block size b adapts to free VRAM so a concurrent GPU job
(cross-encoder, target_comp) is never starved. Exact same arithmetic up to
float32 summation order; `verify()` checks pair-level agreement vs the CPU path.

Enabled by env ER_GPU_TOPK=1 (default off: the CPU path stays the reference).
"""
import os

import numpy as np
import scipy.sparse as sp
import torch

VRAM_FRACTION = 0.2     # of CURRENTLY free VRAM for the [m, b] score block (cuSPARSE needs workspace too)


def enabled() -> bool:
    return os.environ.get("ER_GPU_TOPK", "0") == "1" and torch.cuda.is_available()


def _to_cuda_csr(m: sp.csr_matrix):
    m = m.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(torch.from_numpy(m.indptr.astype(np.int64)),
                                   torch.from_numpy(m.indices.astype(np.int64)),
                                   torch.from_numpy(m.data), size=m.shape, device="cuda")


@torch.inference_mode()
def sp_matmul_topn_gpu(A: sp.csr_matrix, B: sp.csr_matrix, top_n: int, threshold: float) -> sp.csr_matrix:
    n, m = A.shape[0], B.shape[1]
    if n == 0 or m == 0:
        return sp.csr_matrix((n, m), dtype=np.float32)
    k = min(top_n, m)
    T = _to_cuda_csr(B.T.tocsr())                      # [m, V]
    free, _ = torch.cuda.mem_get_info()
    b = int(max(8, min(2048, VRAM_FRACTION * free / (m * 8 + A.shape[1] * 8))))   # S and S.T both live briefly
    rows, cols, vals = [], [], []
    A = A.tocsr().astype(np.float32)
    s = 0
    while s < n:
        blk = A[s: s + b]
        try:
            # sparse block -> GPU, densified THERE (CPU toarray() of [b, V] was the bottleneck:
            # 1 CPU core busy, GPU idle, 26 Sep)
            D = _to_cuda_csr(blk).to_dense().T.contiguous()  # [V, b]; contiguous: SpMM 2070 -> 109 ms
            S = torch.sparse.mm(T, D).T.contiguous()          # [b, m]; topk over the last dim is ~3x faster
            v, i = torch.topk(S, k, dim=1)                    # [b, k], sorted desc
        except (torch.OutOfMemoryError, RuntimeError) as e:  # MIG reports OOM as an NVML assert
            if b <= 8:
                raise
            D = S = None
            torch.cuda.empty_cache()
            b = max(8, b // 2)
            print(f"gpu_topk: GPU memory short ({type(e).__name__}); block -> {b}", flush=True)
            continue
        v, i = v.cpu().numpy(), i.cpu().numpy()         # [b, k]
        keep = v > threshold                            # row-major -> each row stays score-sorted
        rows.append(keep.sum(1)); cols.append(i[keep]); vals.append(v[keep])
        del D, S
        s += blk.shape[0]
    counts, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    # Build the CSR directly: scipy's (data, (row, col)) constructor re-sorts each row by COLUMN,
    # but the blockers rank candidates by position in the row (sparse_dot_topn sort=True order).
    indptr = np.r_[0, np.cumsum(counts)].astype(np.int64)
    return sp.csr_matrix((vals.astype(np.float32), cols.astype(np.int32), indptr), shape=(n, m))


def topn(A, B, top_n, threshold, n_threads):
    """Backend switch used by the blockers."""
    if enabled():
        return sp_matmul_topn_gpu(A, B, top_n, threshold)
    from sparse_dot_topn import sp_matmul_topn
    return sp_matmul_topn(A, B, top_n=top_n, threshold=threshold, n_threads=n_threads, sort=True)


def verify(A, B, top_n, threshold):
    """Also checks per-row ORDER (the blockers derive ranks from it)."""
    """Pair-level agreement of GPU vs CPU results (for the equivalence gate)."""
    from sparse_dot_topn import sp_matmul_topn
    c = sp_matmul_topn(A, B, top_n=top_n, threshold=threshold, sort=True).tocoo()
    g = sp_matmul_topn_gpu(A, B, top_n, threshold).tocoo()
    cs, gs = set(zip(c.row, c.col)), set(zip(g.row, g.col))
    cc, gg = sp_matmul_topn(A, B, top_n=top_n, threshold=threshold, sort=True).tocsr(), sp_matmul_topn_gpu(A, B, top_n, threshold)
    same_order = all(np.array_equal(cc.indices[cc.indptr[r]:cc.indptr[r + 1]], gg.indices[gg.indptr[r]:gg.indptr[r + 1]])
                     for r in range(min(cc.shape[0], 2000)))
    return {"cpu_pairs": len(cs), "gpu_pairs": len(gs), "both": len(cs & gs),
            "agreement": len(cs & gs) / max(1, len(cs | gs)), "row_order_identical": same_order}
