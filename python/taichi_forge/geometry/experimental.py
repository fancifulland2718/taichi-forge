"""Geometry APIs whose contracts may still change."""

from ._differential import camera, sliding
from ._differential import hinge as shell
from ._differential.tri3 import Tri3
from ._material.rows import MaterialRows, gather, sample_hit, transpose_add
from ._material.triangle_binding import TriangleBinding
from ._material.triangle_binding import bind as bind_triangles
from ._material.world_surface import SphereBlocks, WorldSurface
from ._paths.cylinder import cylinder_path

__all__ = [
    "cylinder_path",
    "shell",
    "sliding",
    "camera",
    "Tri3",
    "MaterialRows",
    "gather",
    "sample_hit",
    "transpose_add",
    "TriangleBinding",
    "bind_triangles",
    "WorldSurface",
    "SphereBlocks",
]
