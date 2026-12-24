"""Stable input/output digests for comparison with the reference."""
import hashlib
import numpy as np
FAMILIES = ("regular", "hard")

def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        if a is not None:
            h.update(np.asarray(a).tobytes())
    return h.hexdigest()
