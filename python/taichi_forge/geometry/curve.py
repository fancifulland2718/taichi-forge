"""Stateless f32 geometry of ordered three-dimensional polyline vertices."""

from ._differential.hinge import dihedral_angle as dihedral_angle
from ._differential.rod import segment as segment
from ._differential.rod import turning_angle as turning_angle
from ._differential.rod import turning_angle_from_tangents as turning_angle_from_tangents
from ._differential.rod import turning_vector as turning_vector
from ._differential.rod import turning_vector_jvp as turning_vector_jvp
from ._differential.rod import turning_vector_vjp as turning_vector_vjp

__all__ = [
    "dihedral_angle",
    "segment",
    "turning_angle",
    "turning_angle_from_tangents",
    "turning_vector",
    "turning_vector_jvp",
    "turning_vector_vjp",
]
