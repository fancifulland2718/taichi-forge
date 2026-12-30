"""Compatibility imports for geometry APIs available directly under taichi_forge.geometry."""

from . import SphereBlocks, Tri3, WorldSurface, camera, convex_distance_bounds, cylinder_path, shell, sliding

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
