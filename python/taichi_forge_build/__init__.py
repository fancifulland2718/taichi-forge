"""Build-time reuse for recipes that declare their complete deterministic inputs."""
from ._frozen import FrozenBuildCache


def publish_indexed_library(source, destination, *, previous=None):
    """Experimental standalone delivery from a unified version 2 package."""
    from ._indexed import publish_indexed_library as publish

    return publish(source, destination, previous=previous)


def export_indexed_library(package, output, *, source_root, arch=None, caps=None, build_cache=None,
                           distribution=None):
    """Produce an experimental indexed distribution directly, without a unified directory."""
    from pathlib import Path

    from taichi_forge.aot._unified_package import export_library

    root, out = Path(source_root).resolve(strict=True), Path(output).resolve()
    if out.exists():
        raise FileExistsError(out)
    if out.is_relative_to(root):
        raise ValueError("Package output must be outside its application source root")
    cache = build_cache.producer_cache if isinstance(build_cache, FrozenBuildCache) else build_cache
    if cache is not None and Path(cache).resolve().is_relative_to(out):
        raise ValueError("Build cache index must be outside the package output")
    return export_library(package, out, arch, caps, root, build_cache, distribution=distribution)


__all__ = ["FrozenBuildCache", "publish_indexed_library", "export_indexed_library"]
