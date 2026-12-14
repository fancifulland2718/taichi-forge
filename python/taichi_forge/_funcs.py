"""Import compatibility for the former collection of top-level functions."""
from .lang._field_fill import (
    field_fill_taichi_scope as field_fill_taichi_scope,
)
from .linalg._decomposition import (
    _eig2x2 as _eig2x2,
)
from .linalg._decomposition import (
    _polar_decompose2d as _polar_decompose2d,
)
from .linalg._decomposition import (
    _polar_decompose3d as _polar_decompose3d,
)
from .linalg._decomposition import (
    _svd2d as _svd2d,
)
from .linalg._decomposition import (
    _svd3d as _svd3d,
)
from .linalg._decomposition import (
    _svd3d_result as _svd3d_result,
)
from .linalg._decomposition import (
    _sym_eig2x2 as _sym_eig2x2,
)
from .linalg._decomposition import (
    _sym_eig3x3 as _sym_eig3x3,
)
from .linalg._decomposition import (
    dsyevq3 as dsyevq3,
)
from .linalg._decomposition import (
    dsytrd3 as dsytrd3,
)
from .linalg._decomposition import (
    eig as eig,
)
from .linalg._decomposition import (
    polar_decompose as polar_decompose,
)
from .linalg._decomposition import (
    svd as svd,
)
from .linalg._decomposition import (
    sym_eig as sym_eig,
)
from .linalg._dense_solve import (
    _combine as _combine,
)
from .linalg._dense_solve import (
    _gauss_elimination_2x2 as _gauss_elimination_2x2,
)
from .linalg._dense_solve import (
    _gauss_elimination_3x3 as _gauss_elimination_3x3,
)
from .linalg._dense_solve import (
    solve as solve,
)
from .math._random import (
    _randn as _randn,
)
from .math._random import (
    randn as randn,
)

__all__ = ["randn", "polar_decompose", "eig", "sym_eig", "svd", "solve"]
