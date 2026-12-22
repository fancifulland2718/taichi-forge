"""Select source JIT or discovered definition packages at application startup.

Discovery reads manifests and installed distribution RECORDs only. It does not
import providers, replace existing modules, compile source, or select sample models.
"""

from contextlib import ExitStack
from contextvars import ContextVar
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import threading
import sys
from types import ModuleType

_import_lock = threading.RLock()
_import_session = None
_hybrid_public_import = ContextVar("forge_hybrid_public_import", default=False)


class _HostExport(ModuleType):
    """A public import name with live globals owned by its projected Host module."""

    @property
    def __dict__(self):
        # Introspection and star imports see the current names. Import metadata
        # and child modules belong to this public path, never to its owner.
        local = ModuleType.__dict__["__dict__"].__get__(self)
        values = {k: v for k, v in vars(self.__host__).items()
                  if not (k.startswith("__") and k.endswith("__"))
                  and self.__loader__.session._public_module_name(v) is None}
        values.update(local)
        values.pop("__host__", None)
        return values

    def __setattr__(self, key, value):
        if ((key.startswith("__") and key.endswith("__"))
                or isinstance(value, ModuleType) and sys.modules.get(self.__name__ + "." + key) is value):
            super().__setattr__(key, value)
        else:
            setattr(self.__host__, key, value)

    def __delattr__(self, key):
        if key in ModuleType.__dict__["__dict__"].__get__(self):
            super().__delattr__(key)
        else:
            delattr(self.__host__, key)


class _PackageImports(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, session):
        self.session = session
        self.modules = {}

    def find_spec(self, fullname, path=None, target=None):
        if self.session.mode == "hybrid":
            if fullname not in self.session._module_names:
                return None
            if (fullname in self.session._jit_dependencies
                    and importlib.machinery.PathFinder.find_spec(fullname, path) is not None):
                return None
        elif fullname.split(".")[0] not in self.session._roots:
            return None
        spec = importlib.util.spec_from_loader(fullname, self, is_package=self.session._is_package(fullname))
        if self.session.mode == "hybrid" and spec.submodule_search_locations is not None:
            source = importlib.machinery.PathFinder.find_spec(fullname, path)
            if source is not None and source.submodule_search_locations is not None:
                spec.submodule_search_locations = list(source.submodule_search_locations)
        return spec

    def create_module(self, spec):
        return ModuleType(spec.name)

    def exec_module(self, module):
        name = module.__name__
        children = self.session._namespace_children.get(name)
        if children:
            # Independent SDKs can publish siblings without any single Host
            # __init__ owning their shared parent. Resolve only exported paths.
            def get_child(key):
                if key not in children:
                    raise AttributeError(f"module {name!r} has no attribute {key!r}")
                if self.session._closed:
                    raise RuntimeError("The AOT import session is closed")
                return importlib.import_module(f"{name}.{key}")

            module.__all__ = sorted(children)
            module.__getattr__ = get_child
            module.__dir__ = lambda: sorted(set(vars(module)).union(children))
            self.modules[name] = module
            return
        projected = self.session.module(name)
        if projected is not None:
            if self.session._explicit_host(projected):
                self._bind_export(module, projected)
                self.modules[name] = module
                return
            # Functions/classes retain their private package globals and owner.
            # Never mutate the loaded projection's __name__/spec/import boundary.
            aliases = {}
            for key, value in vars(projected).items():
                if key.startswith("__") and key.endswith("__"):
                    continue
                public_name = self.session._public_module_name(value)
                if public_name is None:
                    module.__dict__[key] = value
                else:
                    aliases[key] = public_name
            module.__doc__ = projected.__doc__
            module.__file__ = projected.__file__
            if hasattr(projected, "__all__"):
                module.__all__ = projected.__all__
            original_getattr = vars(projected).get("__getattr__")
            original_dir = vars(projected).get("__dir__")

            def get_attribute(key):
                if key in aliases:
                    value = importlib.import_module(aliases[key])
                elif original_getattr is not None:
                    # A public package's lazy exports can name caller-side
                    # siblings outside the numerical package. Keep this scope
                    # confined to public hybrid lookup; private/standalone
                    # projected calls still require their exported closure.
                    token = _hybrid_public_import.set(self.session.mode == "hybrid")
                    try:
                        value = original_getattr(key)
                    finally:
                        _hybrid_public_import.reset(token)
                    public_name = self.session._public_module_name(value)
                    if public_name is None:
                        return value
                    value = importlib.import_module(public_name)
                else:
                    raise AttributeError(f"module {name!r} has no attribute {key!r}")
                setattr(module, key, value)
                return value

            # A retained parent may already hold private child-module objects.
            # Resolve them lazily through normal import to preserve public
            # identity for both `from package import child` and direct imports.
            module.__getattr__ = get_attribute
            module.__dir__ = lambda: sorted(
                set(vars(module)) | aliases.keys() | (set(original_dir()) if original_dir is not None else set())
            )
        self.modules[name] = module

    def _bind_export(self, module, projected):
        # All aliases use the same Python globals, including bindings that
        # change during initialization or are replaced by a later Host call.
        def get_attribute(key):
            if key.startswith("__") and key.endswith("__") and key != "__all__":
                raise AttributeError(key)
            token = _hybrid_public_import.set(self.session.mode == "hybrid")
            try:
                value = getattr(projected, key)
            finally:
                _hybrid_public_import.reset(token)
            public = self.session._public_module_name(value, parent=module.__name__, attribute=key)
            return importlib.import_module(public) if public else value

        module.__doc__ = projected.__doc__
        module.__file__ = projected.__file__
        module.__host__ = projected
        module.__getattr__ = get_attribute
        module.__dir__ = lambda: sorted(set(vars(module)) | set(dir(projected)))
        module.__class__ = _HostExport

    def close(self):
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        for name, module in reversed(tuple(self.modules.items())):
            if sys.modules.get(name) is module:
                del sys.modules[name]
            parent, _, child = name.rpartition(".")
            namespace = sys.modules.get(parent)
            if namespace is not None and vars(namespace).get(child) is module:
                delattr(namespace, child)
        self.modules.clear()


def _arch(name):
    if name == "cpu":
        return "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    if name not in ("x64", "arm64", "cuda", "vulkan"):
        raise ValueError(f"Unsupported execution backend: {name!r}")
    return name


def _paths(value):
    if isinstance(value, (str, os.PathLike)):
        value = (value,)
    return tuple(Path(path).expanduser().resolve() for path in value)


class ExecutionSession:
    """Resolve the same module API through JIT or AOT, once per session.

    Use ordinary imports inside the session. ``mode`` defaults to
    FORGE_EXECUTION_MODE, then jit. AOT discovers packages
    below explicit ``package_paths`` / FORGE_AOT_PACKAGE_PATH and in installed
    distributions. Use separate sessions for separate modes; existing objects
    never change implementation. Close instances/calls before closing a session.
    A supplied AOT Runtime remains owned by the caller (including borrowed JIT
    runtimes used to prepare script-side inputs).
    ``hybrid`` shares the frontend Program and adapts qualified input storage;
    applications normally select it with ``ti.init(execution_mode='hybrid')``.
    """

    def __init__(
        self, *, mode=None, arch="cpu", package_paths=(), runtime=None, jit_options=None, runtime_options=None
    ):
        self.mode = mode if mode is not None else os.environ.get("FORGE_EXECUTION_MODE", "jit")
        if self.mode not in ("jit", "aot", "hybrid"):
            raise ValueError("execution mode must be 'jit', 'aot' or 'hybrid'")
        self.arch = _arch(arch)
        self.package_paths = _paths(package_paths) + _paths(
            path for path in os.environ.get("FORGE_AOT_PACKAGE_PATH", "").split(os.pathsep) if path
        )
        self.jit_options, self.runtime_options = dict(jit_options or {}), dict(runtime_options or {})
        if {"arch", "enable_fallback"} & self.jit_options.keys():
            raise ValueError("Select arch on ExecutionSession; backend fallback is disabled")
        if "arch" in self.runtime_options:
            raise ValueError("Select arch on ExecutionSession")
        if self.mode == "jit" and (runtime is not None or self.runtime_options):
            raise ValueError("runtime and runtime_options apply only to AOT")
        if self.mode == "aot" and self.jit_options:
            raise ValueError("jit_options apply only to JIT")
        if self.mode == "hybrid" and self.runtime_options:
            raise ValueError("Hybrid execution uses the initialized JIT Program")
        if runtime is not None and (runtime.arch != self.arch or self.runtime_options):
            raise ValueError("Supplied Runtime must match arch and cannot be reconfigured")
        self.runtime = runtime
        self._stack = ExitStack()
        self._lock = threading.RLock()
        self._modules, self._packages = {}, {}
        self._index = None
        self._discovered_projection = None
        self._roots = set()
        self._module_names = set()
        self._namespace_children = {}
        self._jit_dependencies = set()
        self._active = self._closed = False

    @property
    def loaded_packages(self):
        """Resolved package directories; querying does not initialize a device."""
        return tuple(self._packages)

    def __enter__(self):
        try:
            return self._enter()
        except BaseException:
            if not self._active:
                self.close()
            raise

    def _enter(self):
        global _import_session
        with self._lock:
            if self._closed or self._active:
                raise RuntimeError("Execution session is closed or already active")
            if self.mode in ("jit", "hybrid"):
                if _import_session is not None:
                    raise RuntimeError("Cannot select JIT imports inside an active AOT import session")
                ti = importlib.import_module("taichi_forge")
                if ti.lang.impl.get_runtime().prog is not None:
                    if str(ti.lang.impl.current_cfg().arch).split(".")[-1] != self.arch or self.jit_options:
                        raise ValueError("Existing JIT runtime differs or would require reconfiguration")
                else:
                    ti.init(
                        arch=getattr(ti, self.arch), enable_fallback=False, execution_mode="jit", **self.jit_options
                    )
                    self._stack.callback(ti.reset)
            if self.mode != "jit":
                with _import_lock:
                    if _import_session is not None:
                        raise RuntimeError("An AOT import session is already active")
                    self._discover()
                    if not self._index:
                        raise ModuleNotFoundError(
                            "No definition packages found; install the SDK or set FORGE_AOT_PACKAGE_PATH"
                        )
                    self._roots = {name.split(".")[0] for item in self._index for name in item[3]}
                    self._module_names = {name for item in self._index for name in item[3]}
                    self._module_names.update(
                        name.rsplit(".", count)[0]
                        for name in tuple(self._module_names)
                        for count in range(1, name.count(".") + 1)
                    )
                    if self.mode == "hybrid":
                        exported = {root for item in self._index for root in item[2]}
                        existing = sorted(
                            name
                            for name in sys.modules
                            if name in self._module_names and name not in self._jit_dependencies
                            and (name in exported or not self._is_package(name))
                        )
                    else:
                        existing = sorted(name for name in sys.modules if name.split(".")[0] in self._roots)
                    if existing:
                        raise RuntimeError(f"Select AOT before importing application packages: {existing}")
                    if self.mode == "hybrid":
                        from taichi_forge.aot._hybrid import PackageArrays

                        if self.runtime is None:
                            self.runtime = self._stack.enter_context(ti.aot.borrow_runtime())
                        if getattr(self.runtime, "_frontend_program", None) is not ti.lang.impl.get_runtime().prog:
                            raise ValueError("Hybrid packages must borrow the active JIT Program")
                        arrays = PackageArrays(self.runtime)
                        self.runtime._package_array_adapter = arrays
                        self._stack.callback(arrays.close)
                    self._finder = _PackageImports(self)
                    sys.meta_path.insert(0, self._finder)
                    _import_session = self
            self._active = True
            return self

    def _discover(self):
        candidates = set()
        for root in self.package_paths:
            if not root.exists():
                raise FileNotFoundError(f"AOT package search path does not exist: {root}")
            if root.is_file():
                if root.name != "package.json":
                    raise ValueError("Use a package directory, catalog directory, or package.json (unzip ZIPs first)")
                candidates.add(root)
            else:
                candidates.update(path.resolve() for path in root.rglob("package.json"))
        # A conventional payload directory on Python's import path also works
        # before installation, without a new registry or importable factory.
        for location in sys.path:
            location = Path(location or os.curdir)
            if (location / "package.json").is_file():
                candidates.add((location / "package.json").resolve())
            root = location / "forge_aot"
            if root.is_dir():
                candidates.update(path.resolve() for path in root.rglob("package.json"))
        # RECORD locations avoid walking site-packages or executing entry-point
        # factories. Wheels keep the existing package.json beside their payload.
        for distribution in metadata.distributions():
            # A normal wheel often lists thousands of unrelated files. Only
            # rule out plain RECORDs that cannot name a manifest. Leave CSV
            # quoting, legacy inventories and custom finders to importlib.
            if type(distribution) is metadata.PathDistribution:
                record = distribution.read_text("RECORD")
                if record and "package.json" not in record and '"' not in record:
                    continue
            for file in distribution.files or ():
                if file.name == "package.json":
                    candidates.add(Path(distribution.locate_file(file)).resolve())
        index = []
        self._discovered_projection = None
        jit_dependencies = set()
        package_owned = set()
        identities = {}
        from .aot._component_storage import _unique_record_fields

        for path in sorted(candidates):
            try:
                manifest = json.loads(path.read_text(encoding="utf8"), object_pairs_hook=_unique_record_fields)
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot read package manifest: {path}") from error
            kind = manifest.get("kind") if isinstance(manifest, dict) else None
            projection = None
            if kind in ("forge_unified_definition_library", "forge_indexed_definition_library"):
                if self.arch not in manifest["targets"]:
                    continue
                if kind == "forge_indexed_definition_library":
                    from .aot._indexed_library import IndexedLibrary

                    projection = IndexedLibrary(path.parent, manifest)
                    manifest = projection.discovery_manifest(self.arch)
                else:
                    from .aot._unified_library import select_manifest

                    projection = manifest = select_manifest(manifest, self.arch)
            if not isinstance(manifest, dict) or manifest.get("kind") != "forge_definition_package_prototype":
                continue
            root = manifest.get("entry_module", manifest.get("module_root"))
            modules = manifest.get("application_modules")
            if "application_modules" not in manifest and isinstance(root, str):
                # A single-root package stores its Host tree relative to that
                # root. Its source inventory also covers the public children.
                modules = [name for name in manifest.get("sources", {})
                           if name == root or name.startswith(root + ".")]
            if (
                not isinstance(root, str)
                or not isinstance(modules, list)
                or not all(isinstance(x, str) for x in modules)
            ):
                raise ValueError(f"Package has no valid module import boundary: {path}")
            contract = manifest.get("distribution")
            routes = {}
            if contract is not None:
                identity = contract["name"]
                if identity in identities:
                    raise ValueError(f"Ambiguous AOT distribution {identity!r}: {identities[identity]} and {path}")
                identities[identity] = path
                routes = contract["exports"]
                root = contract["default"]
                modules = roots = list(routes)
            else:
                roots = manifest.get("module_roots", [root])
            module_names = frozenset(modules) | {root}
            if not isinstance(roots, list) or root not in roots or not all(
                isinstance(name, str) and name in module_names for name in roots
            ):
                raise ValueError(f"Package has invalid export roots: {path}")
            exported = frozenset(roots)
            target = manifest.get("frontend_target", manifest.get("target"))
            if contract is not None:
                # The retained closure belongs only to private Host imports.
                package_owned.update(exported)
            elif self.mode == "hybrid" and target == self.arch:
                helpers = manifest.get("jit_dependency_modules", [])
                if not isinstance(helpers, list) or not all(isinstance(name, str) for name in helpers):
                    raise ValueError(f"Invalid JIT dependency module list: {path}")
                helpers = set(helpers)
                if not helpers <= module_names or helpers.intersection(exported):
                    raise ValueError(f"Invalid JIT dependency module list: {path}")
                jit_dependencies.update(helpers)
                package_owned.update(module_names.difference(helpers))
            packages = frozenset(
                name
                for name in module_names
                if "host/" + routes.get(name, name).replace(".", "/") + "/__init__.py" in manifest.get("files", {})
            )
            index.append((path.parent, target, exported, module_names, packages))
            # The ordinary single-library session already decoded this edition
            # during import discovery. Transfer it to the loader on first use.
            # Catalog discovery keeps only the small index for multiple SDKs.
            if len(index) == 1 and projection is not None:
                self._discovered_projection = (path.parent, projection)
            else:
                self._discovered_projection = None
        self._index = tuple(index)
        self._jit_dependencies = jit_dependencies - package_owned
        # Index only parents of public roots, once during discovery. A real
        # module under an exported root keeps its own Host namespace.
        parents = {}
        local = [item for item in index if item[1] == self.arch]
        for directory, _, roots, _, _ in local:
            for root in roots:
                parent, _, child = root.rpartition(".")
                while parent:
                    parents.setdefault(parent, {}).setdefault(directory, set()).add(child)
                    parent, _, child = parent.rpartition(".")
        for name, by_package in parents.items():
            matches = [item for item in local if name in item[3]]
            if matches and (len(by_package) == 1 or any(
                name == root or name.startswith(root + ".") for item in matches for root in item[2]
            )):
                continue
            self._namespace_children[name] = frozenset().union(*by_package.values())

    def _is_package(self, name):
        return any(name in item[4] or any(m.startswith(name + ".") for m in item[3]) for item in self._index)

    def _explicit_host(self, module):
        for package in self._packages.values():
            if module.__name__.startswith(package._name + "."):
                return package._manifest.get("distribution", {}).get("visibility") == "explicit"
        return False

    def _public_module_name(self, value, *, parent=None, attribute=None):
        if isinstance(value, ModuleType):
            for package in self._packages.values():
                prefix = package._name + "."
                if "application_modules" not in package._manifest:
                    if value.__name__ == package._name or value.__name__.startswith(prefix):
                        return package._manifest["module_root"] + value.__name__[len(package._name):]
                    continue
                if value.__name__.startswith(prefix):
                    source = value.__name__[len(prefix) :]
                    contract = package._manifest.get("distribution")
                    if contract is not None:
                        routes = contract["exports"]
                        # An earlier private import can already have attached
                        # the child to its parent. A from-import must select the
                        # same public module as importing this exact path first.
                        if parent is not None:
                            child = parent + "." + attribute
                            if routes.get(child) == source:
                                return child
                        if routes.get(source) != source:
                            return next((k for k, v in routes.items() if v == source), None)
                    return source
        return None

    def _resolve(self, name):
        if self._index is None:
            self._discover()
        matches = [item for item in self._index if name in item[3] and item[1] == self.arch]
        # A public root owns its included submodules even when another SDK
        # retains them as dependencies. A nested public root is more specific.
        root = name
        while len(matches) > 1 and root:
            owners = [item for item in matches if root in item[2]]
            if owners:
                matches = owners
                break
            root = root.rpartition(".")[0]
        if not matches:
            available = sorted({str(item[1]) for item in self._index if name in item[3]})
            raise ModuleNotFoundError(
                f"No AOT package for {name!r} on {self.arch}; available targets: {available}. "
                "Install the backend SDK or set package_paths / FORGE_AOT_PACKAGE_PATH. No JIT fallback."
            )
        if len(matches) != 1:
            raise ValueError(f"Ambiguous AOT package for {name!r}: {[str(item[0]) for item in matches]}")
        return matches[0][0]

    def module(self, name):
        """Return the normal module interface, with numerical code selected by mode."""
        if not isinstance(name, str) or not name or not all(part.isidentifier() for part in name.split(".")):
            raise ValueError("Expected an absolute Python module name")
        if self._active and not self._closed and name in self._namespace_children:
            return importlib.import_module(name)
        with self._lock:
            if not self._active or self._closed:
                raise RuntimeError("Enter an active execution session before resolving modules")
            if name not in self._modules:
                if self.mode == "jit":
                    module = importlib.import_module(name)
                else:
                    directory = self._resolve(name)
                    from .aot import Runtime, load_package

                    if self.runtime is None:
                        self.runtime = self._stack.enter_context(Runtime(self.arch, **self.runtime_options))
                    if directory not in self._packages:
                        projection = self._discovered_projection
                        if projection is not None and projection[0] == directory:
                            from .aot._package import LoadedPackage

                            package = LoadedPackage(self.runtime, directory, _projection=projection[1])
                            self._discovered_projection = None
                        else:
                            package = load_package(self.runtime, directory)
                        package = self._stack.enter_context(package)
                        package._public_hybrid_imports = self.mode == "hybrid" and self._finder is not None
                        self._packages[directory] = package
                    module = self._packages[directory].module(name)
                self._modules[name] = module
            return self._modules[name]

    def close(self):
        global _import_session
        with self._lock:
            if self._closed:
                return
            try:
                self._stack.close()
            finally:
                with _import_lock:
                    if _import_session is self:
                        self._finder.close()
                        _import_session = None
                self._closed, self._active = True, False
                self._modules.clear()
                self._packages.clear()
                self._discovered_projection = None

    def __exit__(self, *_):
        self.close()
