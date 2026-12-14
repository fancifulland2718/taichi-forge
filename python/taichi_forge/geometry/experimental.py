"""Opt-in geometry APIs and compatibility exports for promoted functions."""

# Keep explicit and wildcard imports working with the original function objects.
from ._api import (
    interpolate,
    perspective,
    perspective_jvp,
    perspective_vjp,
    scatter_add,
    segment_box_interval,
)
from ._differential import camera, sliding
from ._differential import hinge as shell
from ._differential.tri3 import Tri3
from ._index.box_index import _BoxIndex as BoxIndex
from ._material.rows import MaterialRows, gather, sample_hit, transpose_add
from ._material.triangle_binding import TriangleBinding
from ._material.triangle_binding import bind as bind_triangles
from ._material.world_surface import SphereBlocks, WorldSurface
from ._paths.cylinder import cylinder_path
from ._queries import grid_rays
from ._queries.features import closest_point_segment_f64
from ._queries.grid_rays import GridRays
from ._queries.triangle import closest_point_triangle_f64

__all__ = [
    "closest_point_segment_f64",
    "closest_point_triangle_f64",
    "interpolate",
    "scatter_add",
    "BoxIndex",
    "segment_box_interval",
    "cylinder_path",
    "shell",
    "sliding",
    "camera",
    "Tri3",
    "perspective",
    "perspective_jvp",
    "perspective_vjp",
    "MaterialRows",
    "gather",
    "sample_hit",
    "transpose_add",
    "TriangleBinding",
    "bind_triangles",
    "WorldSurface",
    "SphereBlocks",
    "grid_rays",
    "GridRays",
]
