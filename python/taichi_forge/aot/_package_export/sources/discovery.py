"""Source boundaries for the existing decorator-driven package compiler."""

import ast
from contextlib import nullcontext
from pathlib import Path
from pkgutil import get_data
from types import ModuleType

from taichi_forge.tools._host_inventory import audit_source_imports, source_inventory


def shader_assets(sources, modules, syntax=None):
    """Collect compiled shaders read by package Host code via pkgutil.get_data."""
    payloads = {}
    for name, source, relative, text in sources:
        if ".spv" not in text:
            continue
        aliases = {key for key, value in vars(modules[name]).items() if value is get_data}
        if not aliases:
            continue
        tree = syntax.get(name) if syntax is not None else None
        for call in ast.walk(tree if tree is not None else ast.parse(text.removeprefix("\ufeff"))):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id in aliases and len(call.args) == 2
                    and isinstance(call.args[0], ast.Name) and call.args[0].id == "__package__"
                    and isinstance(call.args[1], ast.Constant) and isinstance(call.args[1].value, str)):
                continue
            path = Path(call.args[1].value)
            if path.suffix != ".spv":
                continue
            resolved = (source.parent / path).resolve()
            if path.anchor or ".." in path.parts or not resolved.is_relative_to(source.parent.resolve()):
                raise ValueError(f"Shader asset outside package {name}: {path}")
            key = "host/" + (relative.parent / path).as_posix()
            data = resolved.read_bytes()
            if len(data) < 20 or len(data) % 4 or data[:4] != b"\x03\x02\x23\x07":
                raise ValueError(f"Invalid SPIR-V shader asset: {resolved}")
            payloads[key] = data
    return payloads


def package_roots(package, source_root):
    """Normalize public roots without inventing an aggregate application module."""
    packages = (package,) if isinstance(package, ModuleType) else package
    if not isinstance(packages, (tuple, list)) or not packages:
        raise TypeError("Package export requires an imported source module or a nonempty sequence of modules")
    roots = {}
    for item in packages:
        if not isinstance(item, ModuleType) or not getattr(item, "__file__", None):
            raise TypeError("Package export roots must be imported source modules or packages")
        previous = roots.get(item.__name__)
        if previous is not None and Path(previous.__file__).resolve() != Path(item.__file__).resolve():
            raise ValueError("Conflicting package root origins: " + item.__name__)
        roots.setdefault(item.__name__, item)
    if len(roots) > 1 and source_root is None:
        raise ValueError("Multiple package roots require a common application source_root")
    return tuple(roots.values())


def collect_sources(package, source_root, *, source_snapshots=None, build_cache=None):
    packages = package_roots(package, source_root)
    package = packages[0]
    source = Path(package.__file__).resolve()
    if source_root is None:
        result = {}
        paths = sorted(source.parent.rglob("*.py")) if hasattr(package, "__path__") else [source]
        for path in paths:
            relative = path.relative_to(source.parent) if hasattr(package, "__path__") else Path("__init__.py")
            parts = relative.with_suffix("").parts
            suffix = parts[:-1] if parts[-1] == "__init__" else parts
            result[".".join((package.__name__, *suffix))] = (path, relative)
        return result, (), None

    roots = [(item.__name__, item.__file__) for item in packages]
    return application_sources(roots, source_root, source_snapshots=source_snapshots, build_cache=build_cache,
                               packages={item.__name__ for item in packages if hasattr(item, "__path__")})


def _application_inventory(source_root):
    # Applications may contain a ``taichi`` compatibility shim that re-exports
    # Forge. Numerical frontend/runtime implementations remain external; their
    # source is never another application compilation unit.
    external_runtime = {"taichi", "taichi_forge", "taichi_forge_runtime"}
    return {
        name: item for name, item in source_inventory(source_root).items() if name.split(".")[0] not in external_runtime
    }


def application_root_files(package, source_root):
    """Resolve explicit discovery names without running application initializers in the caller."""
    names = (package,) if isinstance(package, str) else package
    if isinstance(names, (tuple, list)) and names and all(isinstance(name, str) for name in names):
        available = _application_inventory(source_root)
        result = []
        for name in sorted(set(names)):
            if name not in available:
                raise ValueError("Unknown application source module: " + name)
            result.append((name, str(Path(available[name]["source"]).resolve())))
        return result

    return sorted((root.__name__, str(Path(root.__file__).resolve()))
                  for root in package_roots(package, source_root))


def application_sources(roots, source_root, *, source_snapshots=None, build_cache=None, packages=None):
    """Discover a source project before importing any explicitly published modules."""
    available = _application_inventory(source_root)
    starts = set()
    for name, filename in roots:
        selected = available.get(name)
        if selected is None or Path(selected["source"]).resolve() != Path(filename).resolve():
            raise ValueError("Selected module origin does not match the application source root: " + name)
        starts.add(name)
        is_package = selected["package"] if packages is None else name in packages
        if is_package:
            starts.update(child for child in available if child.startswith(name + "."))
    roots = sorted(starts)
    index = nullcontext()
    if build_cache is not None:
        from taichi_forge.tools import _host_inventory
        from ..compilation.preflight_cache import PreflightIndex

        index = PreflightIndex(build_cache, _host_inventory.__file__)
    with index as imports:
        report = audit_source_imports(available, roots=roots, include_type_checking=False,
                                      source_snapshots=source_snapshots, import_index=imports)
    if report["unresolved_local_imports"]:
        raise ValueError("Unresolved local source imports: " + repr(report["unresolved_local_imports"]))
    result = {name: (Path(available[name]["source"]), Path(available[name]["relative"])) for name in report["visited"]}
    parents = set()
    for name in result:
        parent = name.rpartition(".")[0]
        while parent:
            parents.add(parent)
            parent = parent.rpartition(".")[0]
    namespaces = sorted(parents - result.keys())
    return result, namespaces, report


def declaration_tail(source_root, report):
    """Import independent free-kernel declarations after application initialization.

    Only functions with an inert interface may follow the shared import prefix.
    An import into the tail, including one from another leaf, disqualifies it.
    """
    incoming = {edge["module"] for edge in report["import_edges"] if edge["importer"]}
    tail = {}
    for name in report["visited"]:
        if name in incoming:
            continue
        path = Path(source_root) / report["missing_modules"][name]["path"]
        if path.name != "__init__.py":
            tree = ast.parse(path.read_bytes())
            if _free_kernels(tree):
                tail[name] = tree
    return tail


def _free_kernels(tree):
    dsl = None
    kernels = False
    for i, node in enumerate(tree.body):
        if i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.Import) and len(node.names) == 1:
            alias = node.names[0]
            if dsl or alias.name not in ("taichi", "taichi_forge"):
                return False
            dsl = alias.asname or alias.name
            continue
        if isinstance(node, ast.ImportFrom) and node.level and node.module:
            if any(a.name == "*" or (a.asname or a.name) == dsl for a in node.names):
                return False
            continue
        if not isinstance(node, ast.FunctionDef) or not dsl or node.name == dsl or getattr(node, "type_params", ()):
            return False
        args = node.args
        if args.defaults or any(v is not None for v in args.kw_defaults):
            return False
        annotations = [a.annotation for a in (*args.posonlyargs, *args.args, *args.kwonlyargs,
                                               args.vararg, args.kwarg) if a] + [node.returns]
        if not node.decorator_list:
            if any(annotations):
                return False
            continue
        if [ast.unparse(d) for d in node.decorator_list] != [dsl + ".kernel"]:
            return False
        if any(not _scalar_or_array(a, dsl) for a in annotations if a):
            return False
        kernels = True
    return kernels


def independent_declarations(name, tree):
    """Check live bindings before executing a candidate, without invoking module hooks."""
    import sys
    from importlib.util import resolve_name

    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            origin = resolve_name("." * node.level + node.module, name.rpartition(".")[0])
            owner = sys.modules.get(origin)
            if type(owner) is not ModuleType or any(a.name not in vars(owner) for a in node.names):
                return False
        if isinstance(node, ast.Import):
            alias = node.names[0]
            dsl = alias.asname or alias.name
        if not isinstance(node, ast.FunctionDef) or not node.decorator_list:
            continue
        # The import order must not depend on an edit inside a kernel body.
        # Prove the absence of captures and Python calls separately.
        names = {dsl, *(arg.arg for arg in node.args.args)}
        for statement in node.body:
            for use in ast.walk(statement):
                if isinstance(use, ast.Name) and use.id not in names:
                    return False
                if isinstance(use, ast.Attribute) and not (_scalar_or_array(use, dsl)
                                                          or ast.unparse(use) == dsl + ".cast"):
                    return False
                if isinstance(use, ast.Call) and ast.unparse(use.func) != dsl + ".cast":
                    return False
    return True


def _scalar_or_array(node, dsl):
    if isinstance(node, ast.Call):
        if (ast.unparse(node.func) != dsl + ".types.ndarray" or len(node.args) != 1
                or any(k.arg != "ndim" or not isinstance(k.value, ast.Constant)
                       or type(k.value.value) is not int for k in node.keywords)):
            return False
        node = node.args[0]
    return (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == dsl
            and node.attr in {"i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f16", "f32", "f64"})
