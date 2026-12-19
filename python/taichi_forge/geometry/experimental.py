"""Experimental geometry, plus compatibility aliases for stable forward cameras and paths."""

from ._collision.convex_bounds import convex_distance_bounds
from ._differential import camera, sliding
from ._differential import hinge as shell
from ._differential.tri3 import Tri3
from ._material.world_surface import SphereBlocks, WorldSurface
from ._paths.cylinder import cylinder_path

__all__ = [
    "convex_distance_bounds",
    "cylinder_path",
    "shell",
    "sliding",
    "camera",
    "Tri3",
    "WorldSurface",
    "SphereBlocks",
]
