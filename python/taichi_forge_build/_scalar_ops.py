"""Scalar scheduling operations shared with frontend-free source discovery.

Names identify candidates only. The AST transformer resolves the actual
functions and capture still compiles and validates every edited entry.
"""

BOUND_OPS = ("min", "max")
SCALAR_OPS = (*BOUND_OPS, "cast", "abs")
