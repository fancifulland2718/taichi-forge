"""Independent public API reference and exhaustive checks outside timing."""
import numpy as np
from scipy.spatial import cKDTree


def build(points, leafsize=16):
    return cKDTree(points, leafsize=leafsize, compact_nodes=True, balanced_tree=True)


def query(tree, queries, k=16, workers=1):
    d, i = tree.query(queries, k=k, eps=0., p=2., workers=workers)
    return d.reshape(len(queries), k), i.reshape(len(queries), k)


def brute(points, queries, k=16):
    """Reference with stable point-id tie breaking, O(n) workspace per query."""
    ids = np.empty((len(queries), k), np.int64)
    dist = np.empty((len(queries), k), np.float64)
    for j, q in enumerate(queries):
        delta = points - q
        d2 = np.sum(delta * delta, axis=1)
        ids[j] = np.argsort(d2, kind="stable")[:k]
        dist[j] = np.sqrt(d2[ids[j]])
    return dist, ids


def verify(points, queries, outputs, *, k=16, reference=None, seed=17,
           exhaustive=12, require_lex=False):
    """Check every distance and returned id, plus independent brute probes.

    If sorted distances match the exact order statistics, IDs are distinct
    and their distances match, the k-set is valid even at boundary ties.
    The optional stricter check tests deterministic ties on the probes.
    """
    d, ids = outputs
    shape = (len(queries), k)
    if d.shape != shape or ids.shape != shape or d.dtype != np.float64 or ids.dtype.kind not in "iu":
        return dict(valid=False, reason="shape or dtype")
    invalid = int(((ids < 0) | (ids >= len(points))).sum())
    nonfinite = int((~np.isfinite(d)).sum())
    if nonfinite or invalid:
        return dict(valid=False, invalid=invalid, nonfinite=nonfinite)
    ref_d, ref_i = query(build(points), queries, k) if reference is None else reference
    duplicates = int(np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0, axis=1).sum())
    unordered = int(np.any(np.diff(d, axis=1) < 0, axis=1).sum())
    scale = np.maximum(1., ref_d)
    # Strict geometric errors also catch a plausible distance with the wrong id.
    actual_error = 0.
    for start in range(0, len(d), 4096):
        sl = slice(start, start + 4096)
        v = queries[sl, None, :] - points[ids[sl]]
        expected = np.sqrt(np.sum(v * v, axis=2))
        actual_error = max(actual_error, float(np.max(np.abs(d[sl] - expected) / scale[sl])))
    dist_error = float(np.max(np.abs(ref_d - d) / scale))
    r = np.random.default_rng([seed, len(d), 111])
    first = np.arange(min(8, len(d), exhaustive))
    tail = r.choice(len(d), size=min(len(d), max(exhaustive-len(first), 0)), replace=False)
    probes = np.union1d(first, tail)
    brute_error, mismatch = 0., 0
    if len(probes):
        exact_d, exact_i = brute(points, queries[probes], k)
        brute_error = float(np.max(np.abs(exact_d - d[probes]) / np.maximum(1., exact_d)))
        mismatch = int(np.any(exact_i != ids[probes], axis=1).sum())
    tol = 16 * np.finfo(np.float64).eps
    return dict(valid=bool(not (duplicates or unordered) and
                       max(actual_error, dist_error, brute_error) <= tol and
                       (not require_lex or mismatch == 0)),
                n_points=len(points), n_queries=len(queries), k=k,
                query_rows_with_other_valid_ties_or_error=int(np.any(ref_i != ids, axis=1).sum()),
                repeated_ids=duplicates, unordered=unordered,
                max_scaled_point_distance_error=actual_error,
                max_scaled_order_stat_error=dist_error, max_scaled_brute_error=brute_error,
                eps_scale_tolerance=float(tol), exhaustive_queries=len(probes),
                brute_lex_probe_mismatches=mismatch)


def canonical(tree, queries, k=16, workers=1):
    """SciPy reference with lexicographic (squared-distance, point ID) ties.

    A k+1 query cheaply identifies when the k returned IDs may be missing
    boundary ties. Only those ambiguous rows require radius search and a
    full candidate sort. Squared distances are recomputed in NumPy.
    """
    if not 1 <= k <= tree.n:
        raise ValueError(k)
    d, idx = query(tree, queries, k=min(tree.n,k+1), workers=workers)
    ids = idx[:, :k].copy()
    if k < tree.n:
        tied = np.flatnonzero(d[:, k] == d[:, k-1])
        # Block to bound candidate-list memory on highly duplicated clouds.
        batch = max(1, min(4096, 2**20 // tree.n))
        for i in range(0, len(tied), batch):
            rows = tied[i:i+batch]
            balls = tree.query_ball_point(queries[rows], np.nextafter(d[rows, k-1], np.inf),
                                          workers=workers, return_sorted=False)
            for row, candidates in zip(rows, balls):
                cand = np.asarray(candidates, dtype=np.int64)
                if len(cand) < k:
                    raise RuntimeError("radius search missed points on the boundary")
                delta = tree.data[cand] - queries[row]
                d2 = np.sum(delta * delta, axis=1)
                ids[row] = cand[np.lexsort((cand, d2))[:k]]
    for i in range(0, len(queries), 8192):
        sl = slice(i, i+8192)
        delta = tree.data[ids[sl]] - queries[sl, None, :]
        d2 = np.sum(delta * delta, axis=2)
        order = np.lexsort((ids[sl], d2), axis=1)
        ids[sl] = np.take_along_axis(ids[sl], order, axis=1)
    return d[:, :k], ids
