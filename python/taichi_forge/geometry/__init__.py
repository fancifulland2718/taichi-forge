"""Portable device queries and mesh geometry."""

from taichi_forge.lang.mesh import Mesh as Mesh

from ._queries import _cross_parts as _cross_parts
from ._queries import _double_rays as _double_rays
from ._queries import _edges as _edges
from ._queries import _empty_hit as _empty_hit
from ._queries import _finish_hit as _finish_hit
from ._queries import _finish_ray as _finish_ray
from ._queries import _integer_rays as _integer_rays
from ._queries import _lattice_ray as _lattice_ray
from ._queries import _project64 as _project64
from ._queries import _project_triangle as _project_triangle
from ._queries import _ray_depth as _ray_depth
from ._queries import _ray_dispatch as _ray_dispatch
from ._queries import _ray_hit as _ray_hit
from ._queries import _ray_policy as _ray_policy
from ._queries import _ray_test as _ray_test
from ._queries import _ray_triangle as _ray_triangle
from ._queries import _segment as _segment
from ._queries import _split as _split
from ._queries import _split_difference as _split_difference
from ._queries import _triple as _triple
from ._queries import _wide_ray as _wide_ray
from ._queries import closest_point_triangle as closest_point_triangle
from ._storage import _field as _field
from ._storage import _positions as _positions
from ._bvh import _BVH as _BVH
from ._bvh import _morton_order as _morton_order
from ._mesh import _Surface as _Surface
from ._mesh import _Topology as _Topology
from ._mesh import _copy_connectivity as _copy_connectivity
from ._features import closest_point_segment as closest_point_segment
from ._features import closest_segments as closest_segments
from ._features import closest_segment_box as closest_segment_box
from ._features import triangle_sphere as triangle_sphere
from ._features import triangle_box as triangle_box
from ._shapes import sdf_sphere as sdf_sphere
from ._shapes import surface_sphere as surface_sphere
from ._shapes import sdf_capsule as sdf_capsule
from ._shapes import surface_capsule as surface_capsule
from ._shapes import sdf_box as sdf_box
from ._shapes import surface_box as surface_box
from ._shapes import sdf_cylinder as sdf_cylinder
from ._shapes import surface_cylinder as surface_cylinder
from ._analytic_rays import ray_aabb_interval as ray_aabb_interval
from ._analytic_rays import ray_box as ray_box
from ._analytic_rays import ray_sphere as ray_sphere
from ._analytic_rays import ray_ellipsoid as ray_ellipsoid
from ._analytic_rays import ray_cylinder as ray_cylinder
from ._analytic_rays import ray_capsule as ray_capsule
from ._topology import SurfaceTopology as SurfaceTopology
from ._parametric import SurfaceData as SurfaceData
from ._corners import interpolate_corners as interpolate_corners

from ._grid import grid_stencil as grid_stencil
from ._grid import sample_grid as sample_grid

__all__ = [
    "Mesh",
    "SurfaceData",
    "SurfaceTopology",
    "closest_point_segment",
    "closest_point_triangle",
    "closest_segment_box",
    "closest_segments",
    "grid_stencil",
    "interpolate_corners",
    "ray_aabb_interval",
    "ray_box",
    "ray_capsule",
    "ray_cylinder",
    "ray_ellipsoid",
    "ray_sphere",
    "sample_grid",
    "sdf_box",
    "sdf_capsule",
    "sdf_cylinder",
    "sdf_sphere",
    "surface_box",
    "surface_capsule",
    "surface_cylinder",
    "surface_sphere",
    "triangle_box",
    "triangle_sphere",
]
