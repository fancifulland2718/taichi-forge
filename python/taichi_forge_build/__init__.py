"""Build-time reuse for recipes that declare their complete deterministic inputs."""
from ._frozen import FrozenBuildCache

__all__ = ["FrozenBuildCache"]
