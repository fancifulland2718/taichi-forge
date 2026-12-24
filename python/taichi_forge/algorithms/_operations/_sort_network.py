"""Odd-even merge network for the original Field sorting route."""

from taichi_forge._kernels import sort_stage
from taichi_forge.lang.runtime_ops import sync


def _parallel_sort_legacy(keys, values=None):
    """Odd-even merge sort implementation used as compatibility fallback.

    References:
        https://developer.nvidia.com/gpugems/gpugems2/part-vi-simulation-and-numerical-algorithms/chapter-46-improved-gpu-sorting
        https://en.wikipedia.org/wiki/Batcher_odd%E2%80%93even_mergesort
    """
    N = keys.shape[0]

    p = 1
    while p < N:
        k = p
        while k >= 1:
            invocations = int((N - k - k % p) / (2 * k)) + 1
            if values is None:
                sort_stage(keys, 0, keys, N, p, k, invocations)
            else:
                sort_stage(keys, 1, values, N, p, k, invocations)
            k = int(k / 2)
        p = int(p * 2)
    # Consecutive dispatches already execute in order. Preserve completion at
    # the public call boundary without waiting between compare-exchange stages.
    if N > 1:
        sync()
