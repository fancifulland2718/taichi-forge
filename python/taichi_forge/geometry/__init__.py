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

__all__ = ["Mesh", "closest_point_triangle"]
