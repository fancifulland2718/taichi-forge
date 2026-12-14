"""Device-facing exports loaded once the language frontend is ready."""

from ._core.corners import interpolate_corners as interpolate_corners
from ._mesh.parametric import SurfaceData as SurfaceData
from ._core.topology import SurfaceTopology as SurfaceTopology
from ._queries.analytic_rays import ray_aabb_interval as ray_aabb_interval
from ._queries.analytic_rays import ray_box as ray_box
from ._queries.analytic_rays import ray_capsule as ray_capsule
from ._queries.analytic_rays import ray_cylinder as ray_cylinder
from ._queries.analytic_rays import ray_ellipsoid as ray_ellipsoid
from ._queries.analytic_rays import ray_sphere as ray_sphere
from ._queries.features import closest_point_segment as closest_point_segment
from ._queries.features import closest_segment_box as closest_segment_box
from ._queries.features import closest_segments as closest_segments
from ._queries.features import triangle_box as triangle_box
from ._queries.features import triangle_sphere as triangle_sphere
from ._queries.grid import grid_stencil as grid_stencil
from ._queries.grid import sample_grid as sample_grid
from ._queries.shapes import sdf_box as sdf_box
from ._queries.shapes import sdf_capsule as sdf_capsule
from ._queries.shapes import sdf_cylinder as sdf_cylinder
from ._queries.shapes import sdf_sphere as sdf_sphere
from ._queries.shapes import surface_box as surface_box
from ._queries.shapes import surface_capsule as surface_capsule
from ._queries.shapes import surface_cylinder as surface_cylinder
from ._queries.shapes import surface_sphere as surface_sphere
from ._queries.triangle import closest_point_triangle as closest_point_triangle
