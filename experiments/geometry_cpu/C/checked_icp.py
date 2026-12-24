"""Optional input check preceding the frozen G7 solver.

This supplements argument diagnostics, without changing any kernel,
geometric tolerance or stopping criterion. Not in the main timing driver.
"""
import numpy as np
from g7.solver import solve


def solve_checked(source,target,**kwargs):
    """Reject malformed clouds before either side may trigger degeneracy."""
    for name,a in (("source",source),("target",target)):
        if (not isinstance(a,np.ndarray) or a.ndim!=2 or a.shape[1]!=3 or a.shape[0]<3
                or a.dtype!=np.float64 or not np.isfinite(a).all()):
            raise ValueError(f"{name} must contain at least three finite float64 3D points")
    return solve(source,target,**kwargs)
