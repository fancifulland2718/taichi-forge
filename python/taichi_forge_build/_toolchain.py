"""Inputs to the definition producer and public Host wheel writer."""
import ast
from functools import lru_cache
import hashlib
import importlib.util
import os
import sys
import sysconfig
from pathlib import Path


# Source discovery and decorator resolution in taichi_forge.tools are shared
# with capture. Only the wheel writer and its build-time wrapper belong here.
WHEEL_ONLY_SOURCES = {"taichi_forge": "tools/_host_wheel.py", "taichi_forge_build": "_host_wheel.py"}


# These passes run before capture lookup. The projected schema, actual
# receiver, choices and bindings they produce already key the lookup.
_DECLARATION_PASSES = frozenset({
    "aot/_package_export/owners/function_inputs.py", "aot/_package_export/owners/inputs.py",
    "aot/_package_export/resources/declarations.py", "aot/_package_export/sources/host_source.py",
})

# Other modules mix query analysis with work that affects lowering. Keep the
# task-context proof and the actual construction of layout witnesses in the
# compiler identity. Only the analysis below is replayed from its outputs.
_METHOD_ANALYSIS = {"_member_paths", "_MethodSyntax", "_MethodInputPaths", "_MethodDeclarationCache"}
_STATIC_ANALYSIS = {"_structural", "_local_use", "_argument_use", "_use", "_value_branch",
                    "entry_uses", "schema_uses", "classify", "project"}


def _syntax_digest(tree):
    return hashlib.sha256(ast.dump(tree).encode("utf8")).hexdigest()


def method_rules(path):
    tree = ast.parse(Path(path).read_bytes())
    tree.body = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
                 or getattr(node, "name", None) in _METHOD_ANALYSIS]
    return _syntax_digest(tree)


def _capture_outline(tree, name):
    # A numerical helper shipped with Forge has the same per-use source and
    # binding observations as a user helper. Keep its interface and all Host
    # code here. Edits to its body are checked by _source_facts at its users.
    decorators = ("func", "real_func", "kernel")
    modules = {a.asname or a.name for n in tree.body if isinstance(n, ast.Import)
               for a in n.names if a.name == "taichi_forge"}
    # lang and math also supply intrinsics invoked implicitly by the frontend.
    # Keep those implementations in the shared compiler key.
    if name.startswith(("lang/", "math/")):
        return False
    direct = {a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom)
              and n.module in ("taichi_forge", "taichi_forge.lang.kernel_impl")
              for a in n.names if a.name in decorators}
    changed = False
    if name == "aot/_package_export/owners/owner_graph.py":
        tree.body = [n for n in tree.body if getattr(n, "name", None) not in _METHOD_ANALYSIS]
        changed = True
    if name == "aot/_package_export/compilation/static.py":
        for n in tree.body:
            if isinstance(n, ast.ClassDef) and n.name == "StaticPreparation":
                n.body = [part for part in n.body if getattr(part, "name", None) not in _STATIC_ANALYSIS]
        tree.body = [n for n in tree.body if getattr(n, "name", None) != "_in_arm"]
        changed = True
    if name == "aot/_package_export/owners/optional.py":
        # ordered_presence_conditions also participates in manifest creation.
        tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name.startswith("project_"))]
        changed = True
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or len(node.decorator_list) != 1:
            continue
        decorator = node.decorator_list[0]
        if ((isinstance(decorator, ast.Name) and decorator.id in direct) or
                (isinstance(decorator, ast.Attribute) and decorator.attr in decorators
                 and isinstance(decorator.value, ast.Name) and decorator.value.id in modules)):
            node.body = []
            changed = True
    return changed


# Unified definitions reference these consumer methods but never execute
# their bodies. Keep the class, signatures, imports, descriptors, and every
# unclassified method (including plan validation and serialization) keyed.
_CONSUMER_METHODS = {
    # These checks run on an already published package. Keep the shared
    # manifest encoder and the call-facing loader signatures fully keyed.
    "aot/_package.py": {
        "LoadedPackage": frozenset({"__init__"}),
        "_AdmissionValidation": frozenset({"_group", "_object", "admissions"}),
    },
    "aot/_plan.py": {
        "ExecutionPlan": frozenset({"argpack", "value", "_kernel_argument_uses", "prepare", "_prepare"}),
    },
    "aot/_workspace.py": {
        "WorkspacePool": frozenset({
            "__init__", "_admit", "_record_failure", "acquire", "_lease_free", "_acquire_discarded",
            "initialize", "info", "close", "_close", "__enter__", "__exit__", "__del__",
        }),
        "WorkspaceLease": frozenset({
            "__init__", "_slot", "submit", "_completion", "done", "wait", "_return", "release", "discard",
            "__enter__", "__exit__", "__del__",
        }),
    },
}


def _runtime_outline(tree, name):
    methods = _CONSUMER_METHODS.get(name, {})
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in methods and not node.decorator_list:
            for method in node.body:
                if (isinstance(method, ast.FunctionDef) and method.name in methods[node.name]
                        and not method.decorator_list):
                    method.body = []


@lru_cache(maxsize=1024)
def _source_keys(path, name, digest, runtime):
    # The byte digest is the lookup key. Do not retain source text or syntax.
    try:
        tree = ast.parse(path.read_bytes(), filename=str(path))
    except (SyntaxError, ValueError):
        return digest, digest
    if runtime:
        _runtime_outline(tree, name)
        source = _syntax_digest(tree)
        return source, source
    source = _syntax_digest(tree)
    capture = _syntax_digest(tree) if _capture_outline(tree, name) else source
    return source, capture


_SYNTAX_KEY = "forge_syntax_v3"


def source_records(memo):
    """Share only reusable source observations with the isolated worker."""
    # The frozen receipt sorts keys. Match that order on cold builds too
    # so a reload alone cannot change the serialized declaration evidence.
    return {path: dict(sorted(row.items())) for path, row in memo.items() if _SYNTAX_KEY in row}


def source_identity(path, name, digest, memo, *, capture=False, runtime=False):
    """Use producer syntax for the recipe and only capture inputs for its numerical cache."""
    record = memo.get(str(path))
    cached = record.get(_SYNTAX_KEY) if record is not None else None
    if cached and cached[0] == name and cached[1] is runtime:
        identities = cached[2]
    else:
        identities = _source_keys(Path(path), name, digest, runtime)
        if record is not None:
            record[_SYNTAX_KEY] = (name, runtime, identities)
    return identities[1 if capture else 0]


def forge_sources(*, required=False):
    """Locate packages without importing the numerical frontend."""
    for name in ("taichi_forge", "taichi_forge_runtime", "taichi_forge_build"):
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            if required:
                raise
            continue  # Keep custom loaders without package specs fully byte-tracked.
        if spec is None:
            if required:
                raise ModuleNotFoundError(f"Missing frozen producer package: {name}")
            continue
        for directory in spec.submodule_search_locations or ():
            yield name, Path(directory).resolve()


def loaded_interpreter_sources(modules, inputs):
    """Already imported Python dependencies of the standalone export worker."""
    from types import ModuleType

    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    installed = {Path(sysconfig.get_path(kind)).resolve() for kind in ("purelib", "platlib")}
    excluded = tuple(root.resolve() for root in inputs)
    for name, module in modules:
        if not isinstance(name, str) or not isinstance(module, ModuleType):
            continue
        filename = vars(module).get("__file__")
        if not isinstance(filename, str) or not filename.endswith(".py"):
            continue
        # A matching import name alone cannot establish provenance. Do not
        # seed application overlays or other packages from the environment.
        top = name.partition(".")[0]
        if top == "numpy":
            roots = installed
        elif top in sys.stdlib_module_names:
            roots = (stdlib,)
        else:
            continue
        if not all(part.isidentifier() for part in name.split(".")):
            continue
        path = Path(filename)
        relative = Path(*name.split("."))
        if path.name == "__init__.py":
            relative /= "__init__.py"
        else:
            relative = relative.with_suffix(".py")
        if (any(path == root / relative for root in roots) and path.resolve() == path
                and not any(path.is_relative_to(source) for source in excluded)):
            yield str(path)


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
    for _, root in forge_sources(required=True):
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
