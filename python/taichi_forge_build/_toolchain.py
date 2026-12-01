"""Forge sources used exclusively to assemble the public Host wheel."""
import importlib.util
from pathlib import Path


# Source discovery and decorator resolution in taichi_forge.tools are shared
# with capture. Only the wheel writer and its build-time wrapper belong here.
WHEEL_ONLY_SOURCES = {"taichi_forge": "tools/_host_wheel.py", "taichi_forge_build": "_host_wheel.py"}


def wheel_only_sources():
    """Locate the installed tools without importing the numerical frontend."""
    for package, filename in WHEEL_ONLY_SOURCES.items():
        try:
            spec = importlib.util.find_spec(package)
        except (ImportError, ValueError):
            continue  # A custom loader without a package spec stays fully tracked.
        if spec and spec.submodule_search_locations:
            for directory in spec.submodule_search_locations:
                yield Path(directory).resolve() / filename
