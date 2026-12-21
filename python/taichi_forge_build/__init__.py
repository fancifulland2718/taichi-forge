"""Build-time reuse for recipes that declare their complete deterministic inputs."""
from ._frozen import FrozenBuildCache


def publish_indexed_library(source, destination, *, previous=None):
    """Experimental standalone delivery from a unified version 2 package."""
    from ._indexed import publish_indexed_library as publish

    return publish(source, destination, previous=previous)


__all__ = ["FrozenBuildCache", "publish_indexed_library"]
