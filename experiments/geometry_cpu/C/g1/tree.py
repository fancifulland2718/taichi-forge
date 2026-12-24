"""Vectorised exact KD-tree builder.

A complete tree is split at each level in batches. Leaf sizes differ by
at most one. Packed arrays are read-only during queries and can be reused.
"""
from dataclasses import dataclass
import numpy as np


def rows3(a, label):
    a = np.asarray(a)
    if a.ndim != 2 or a.shape[1] != 3 or a.dtype != np.float64 or not a.flags.c_contiguous:
        raise ValueError(f"{label} should be a C-contiguous n x 3 float64 array")
    if len(a) >= 2**30 or not np.isfinite(a).all() or (np.abs(a) > 1e145).any():
        raise ValueError(f"{label}: expected < 2**30 rows and finite coordinates in ±1e145")
    return a


@dataclass(frozen=True)
class KdTree:
    xyz: np.ndarray
    orig_id: np.ndarray
    bounds: np.ndarray
    meta: np.ndarray
    leaves: int


def build(points, leaf=16):
    points = rows3(points, "points")
    n = len(points)
    if n < 1 or leaf < 1 or type(leaf) is not int:
        raise ValueError("expected at least one point and a positive leaf width")
    # Choose a power of two without empty leaves.
    leaves = min(1 << ((n-1)//leaf).bit_length(), 1 << (n.bit_length()-1))
    bounds = np.zeros((2*leaves, 7), np.float64)  # min.xyz, max.xyz, split
    meta = np.zeros((2*leaves, 4), np.int32)     # lo, hi, min_id, axis
    permutation = np.arange(n, dtype=np.int32)
    stops = np.array([0, n], dtype=np.int32)
    count = 1
    while count <= leaves:
        nodes = slice(count, 2*count)
        start, stop = stops[:-1], stops[1:]
        widths = stop - start
        # Repeat the last element only to form dense rows. The padded keys
        # are set to +inf before partitioning and never enter the tree.
        cols = np.arange(int(widths.max()), dtype=np.int32)
        mask = cols[None, :] < widths[:, None]
        row_ids = permutation[np.minimum(start[:, None] + cols[None, :], stop[:, None]-1)]
        rows = points[row_ids]
        meta[nodes, 0] = start
        meta[nodes, 1] = stop
        meta[nodes, 2] = np.min(row_ids, axis=1)
        lo = rows.min(axis=1)
        hi = rows.max(axis=1)
        bounds[nodes, :3], bounds[nodes, 3:6] = lo, hi
        if count == leaves:
            break
        axis = np.argmax(hi-lo, axis=1)
        meta[nodes, 3] = axis
        keys = np.take_along_axis(rows, axis[:, None, None], axis=2)[:, :, 0]
        keys[~mask] = np.inf
        half = widths//2
        kth = np.unique(half)
        if widths.min() != widths.max():
            # The right partition is unordered. Force the +inf sentinel
            # into its last slot before the ragged mask is applied.
            kth = np.union1d(kth, keys.shape[1]-1)
        perm = np.argpartition(keys, kth, axis=1)
        sorted_ids = np.take_along_axis(row_ids, perm, axis=1)
        permutation = sorted_ids[mask]
        bounds[nodes, 6] = keys[np.arange(count), perm[np.arange(count), half]]
        new_stops = np.empty(count*2+1, np.int32)
        new_stops[::2], new_stops[1::2] = stops, start+half
        stops = new_stops
        count *= 2
    return KdTree(points[permutation], permutation, bounds, meta, leaves)
