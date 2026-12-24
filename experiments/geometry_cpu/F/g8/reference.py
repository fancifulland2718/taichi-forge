"""Exact boundary checks for binary64 inputs, sorting-based independent reference."""
import numpy as np
from .inputs import generate, Cells


def binary_unit(bits):
    """Return an integer multiple of 2^-1074, preserving subnormal bits."""
    b = int(bits)
    exponent = (b >> 52) & 2047
    if exponent == 2047:
        raise ValueError('nonfinite binary64')
    m = b & ((1 << 52)-1)
    if exponent:
        m = (m + (1 << 52)) << (exponent-1)
    return -m if b >> 63 else m


def exact_keys(cloud):
    x, o, h = cloud.points, cloud.origin, cloud.step
    q = (x-o)/h
    key = np.floor(q).astype(np.int64)
    # Away from integer boundaries there is no floor ambiguity with two
    # correctly rounded arithmetic operations in our documented input range.
    mask = np.abs(q-np.rint(q)) <= 8*np.finfo(float).eps*np.maximum(1.,np.abs(q))
    adjusted = 0
    for j in range(3):
        rows = np.flatnonzero(mask[:, j])
        vals = x[rows,j].view(np.uint64)
        unique, inv = np.unique(vals, return_inverse=True)
        a, b = binary_unit(o[j].view(np.uint64)), binary_unit(h[j].view(np.uint64))
        true = np.array([(binary_unit(t)-a)//b for t in unique], np.int64)[inv]
        adjusted += int((true != key[rows,j]).sum())
        key[rows,j] = true
    return key, dict(ambiguous_axes=int(mask.sum()), rounded_floor_disagreements=adjusted)


class Sorting:
    def __init__(self, cloud):
        self.m = cloud
        self.coords, self.stats = exact_keys(cloud)

    def solve(self):
        p = self.m.points
        order = np.lexsort(self.coords.T[::-1])
        coords = self.coords[order]
        first = np.r_[True, (coords[1:] != coords[:-1]).any(axis=1)]
        starts = np.flatnonzero(first)
        refs = order[starts]
        group_order = np.argsort(refs)
        counts = np.diff(np.r_[starts, len(p)])
        centers = p[refs].astype(np.longdouble)
        delta = p[order].astype(np.longdouble) - np.repeat(centers, counts, axis=0)
        sums = np.add.reduceat(delta, starts, axis=0)
        means = centers + sums/counts[:, None]
        inverse = np.empty(len(p), np.int32)
        inverse[order] = np.argsort(group_order)[np.cumsum(first)-1]
        counts = counts[group_order].astype(np.int32)
        offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
        members = np.argsort(inverse, kind='stable').astype(np.int32)
        return Cells(coords[starts][group_order], counts, inverse, offsets, members,
                     means[group_order].astype(np.float64))


if __name__ == '__main__':
    for family in ('regular', 'hard'):
        m = generate(4096, family)
        ref = Sorting(m)
        d = ref.solve()
        print(m.name, len(d.keys), d.counts.max(), ref.stats, d.keys.min(), d.keys.max())
        np.testing.assert_array_equal(d.keys[d.inverse], ref.coords)
