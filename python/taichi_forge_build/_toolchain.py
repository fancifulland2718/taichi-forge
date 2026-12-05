"""Inputs to the definition producer and public Host wheel writer."""
import importlib.util
import os
import sys
import sysconfig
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


def _pth_roots(site_dirs, search_path):
    """Include active path entries without running any site startup code again."""
    for directory in site_dirs:
        for pth in directory.glob("*.pth"):
            if pth.name.startswith("."):
                continue
            try:
                contents = pth.read_text(encoding="utf-8-sig" if sys.version_info >= (3, 13) else "locale")
            except UnicodeDecodeError:
                contents = pth.read_text(encoding="locale")
            for line in contents.splitlines():
                if line.strip() and not line.startswith(("#", "import ", "import\t")):
                    # site.addsitedir normalizes '..' before resolving any links.
                    path = Path(os.path.abspath(directory / line.rstrip()))
                    if path in search_path:
                        yield path.resolve()


def unified_toolchain(cache, source_root, extra):
    """Locate the interpreter, installed producer and any declared external inputs."""
    base = Path(sys.base_prefix)
    libraries = {Path(sysconfig.get_path(name)).resolve() for name in ("purelib", "platlib")}
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    toolchain = set(libraries)
    toolchain.update(p for p in stdlib.iterdir() if p.name not in {"__pycache__", "site-packages", "dist-packages"})
    search_path = {Path(os.path.abspath(p)) for p in sys.path if p}
    site_dirs = {p for p in search_path if p.name in {"site-packages", "dist-packages"} and p.is_dir()}
    toolchain.update(site_dirs)
    try:
        toolchain.update(p for p in _pth_roots(site_dirs, search_path) if not p.is_relative_to(source_root))
    except (OSError, UnicodeError, RuntimeError):
        return None  # An unreadable startup declaration cannot identify a frozen recipe.
    stdlib_zip = f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    toolchain.update(p for p in search_path if p.name == stdlib_zip and p.is_file())
    toolchain.update(p for p in (base / "DLLs", Path(sys.prefix) / "pyvenv.cfg", base / "python.exe")
                     if p.exists())
    toolchain.update(base.glob("*.dll"))
    libdir, libname = sysconfig.get_config_var("LIBDIR"), sysconfig.get_config_var("LDLIBRARY")
    if libdir and libname and (Path(libdir) / libname).is_file():
        toolchain.add(Path(libdir) / libname)
    toolchain.add(Path(sys.executable))
    for module in ("taichi_forge", "taichi_forge_runtime", "taichi_forge_build"):
        spec = importlib.util.find_spec(module)
        if spec is None:
            raise ModuleNotFoundError(f"Missing frozen producer package: {module}")
        for path in spec.submodule_search_locations or ():
            root = Path(path).resolve()
            if not any(root.is_relative_to(parent.resolve()) for parent in toolchain):
                toolchain.add(root)
    for name in ("TI_LIB_DIR", "TAICHI_RUNTIME_DIR"):
        if os.environ.get(name):
            toolchain.add(Path(os.environ[name]))
    if os.environ.get("TAICHI_NATIVE_RUNTIME_DIR"):
        directory = Path(os.environ["TAICHI_NATIVE_RUNTIME_DIR"])
        toolchain.update(directory.glob("libtaichi_runtime*.so"))
        toolchain.update(directory.glob("taichi_runtime.dll"))
    # Account for importable overlays as well as the installed interpreter.
    # The application source tree already participates as a recipe input.
    if not sys.flags.ignore_environment and os.environ.get("PYTHONPATH"):
        for item in os.environ["PYTHONPATH"].split(os.pathsep):
            path = Path(item or ".").resolve()
            if cache.is_relative_to(path):
                return None
            if path.exists() and not path.is_relative_to(source_root):
                toolchain.add(path)
    toolchain.update(map(Path, extra))
    roots = []
    for path in sorted({p.resolve() for p in toolchain}, key=lambda p: (len(p.parts), p)):
        if not any(path.is_relative_to(parent) for parent in roots):
            roots.append(path)
    return roots
