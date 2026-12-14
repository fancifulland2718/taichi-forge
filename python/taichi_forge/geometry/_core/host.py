"""Shared snapshot and bounded-work contracts."""

from operator import index

import numpy as np


def _budget(n):
    if index(n) < 0:
        raise ValueError("negative query budget")
    return index(n)


def _freeze(a):
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)
