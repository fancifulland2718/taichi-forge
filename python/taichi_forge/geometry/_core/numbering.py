"""Checked host tables. Directions of maps are defined at their call sites."""

import numpy as np


def ids(values, n):
    a = np.asarray(values)
    if (
        a.shape != (n,)
        or a.dtype.kind not in "iu"
        or (a < 0).any()
        or (a >= 2**31).any()
    ):
        raise ValueError("expected nonnegative i32 IDs")
    return a.astype(np.int32, copy=False)


def permutation(values, n, *, batch=(), message="expected a complete permutation"):
    a = np.asarray(values)
    if (
        a.shape != (*batch, n)
        or a.dtype.kind not in "iu"
        or not (np.sort(a, axis=-1) == np.arange(n)).all()
    ):
        raise ValueError(message)
    return a.astype(np.int32, copy=False)
