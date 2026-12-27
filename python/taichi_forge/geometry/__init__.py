"""Portable device queries and mesh geometry."""

from typing import TYPE_CHECKING as _TYPE_CHECKING

from ._mesh import Mesh as Mesh
from ._mesh.native import MeshBuilder as MeshBuilder
from ._mesh.native import MeshInstance as MeshInstance
from ._mesh.native import MeshMetadata as MeshMetadata
from ._mesh.native import mesh_local as mesh_local
from ._mesh.native import mesh_patch_idx as mesh_patch_idx

if _TYPE_CHECKING:
    from . import curve as curve
    from . import experimental as experimental
    from ._api import *


def _load_export(name):
    # lang.impl needs the mesh proxies before ti.func and ti.kernel exist.
    # Keep the native types importable without evaluating device decorators.
    from importlib import import_module

    if name == "curve":
        return import_module(".curve", __name__)
    if name == "experimental":
        return import_module(".experimental", __name__)
    if name in __all__:
        value = getattr(import_module("._api", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Keep a stable identity for the compiler to distinguish this resolver from
# application-installed module hooks. Normal imports stay lazy.
__getattr__ = _load_export


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "experimental",
    "BoxIndex",
    "GridRays",
    "MaterialRows",
    "RadiusIndex",
    "Mesh",
    "MeshBuilder",
    "MeshInstance",
    "MeshMetadata",
    "mesh_local",
    "mesh_patch_idx",
    "SurfaceData",
    "SurfaceTopology",
    "TriangleBinding",
    "bind_triangles",
    "brown_conrady",
    "closest_point_segment",
    "closest_point_triangle",
    "closest_segment_box",
    "closest_segments",
    "curve",
    "cylinder_path",
    "device_grid_interpolation",
    "device_grid_lookup",
    "device_knn",
    "device_knn_workspace_size",
    "device_radius",
    "device_radius_workspace_size",
    "device_voxel_keys",
    "dihedral_angle",
    "grid_corner",
    "grid_stencil",
    "hinge",
    "hinge_jvp",
    "hinge_vjp",
    "morton30",
    "morton30_numpy",
    "interpolate",
    "interpolate_corners",
    "knn",
    "perspective",
    "perspective_jvp",
    "perspective_vjp",
    "prepare_knn",
    "principal_stretches",
    "project_brown_conrady",
    "ray_aabb_interval",
    "ray_aabb_interval_inv",
    "ray_box",
    "ray_capsule",
    "ray_cylinder",
    "ray_ellipsoid",
    "ray_sphere",
    "sample_grid",
    "scatter_add",
    "sdf_box",
    "sdf_capsule",
    "sdf_cylinder",
    "sdf_sphere",
    "segment_box_interval",
    "surface_box",
    "surface_capsule",
    "surface_cylinder",
    "surface_sphere",
    "triangle_box",
    "triangle_plane_coordinates",
    "triangle_sphere",
    "turning_angle",
]
