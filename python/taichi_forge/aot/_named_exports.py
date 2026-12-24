"""Private experiment for an explicitly requested numerical library.

A release recipe can use the same add_kernel calls on a Module or on
this collector. No calls are learned from JIT or from application imports.
"""
import ast
import keyword
import math
from pathlib import Path
import sys

from taichi_forge_runtime._static_values import read_static_key, static_key
from taichi_forge.tools._compiled_host import decorator_resolver

from ._package import PackageExportError
from .module import _resolve_kernel


def _target(module, fn):
    kernel, name, bound = _resolve_kernel(fn)
    if (bound or kernel.func.__qualname__ != name or kernel.func.__module__ != module.__name__
            or vars(module).get(name) is not fn or getattr(fn, "_primal", None) is not kernel):
        raise PackageExportError("Named delivery requires a module-level primal kernel in the selected module")
    return name, {kernel.arguments[i].name for i in kernel.template_slot_locations}


def _check_name(module, target, name):
    if (type(name) is not str or not name.isidentifier() or not name.isascii()
            or keyword.iskeyword(name) or name.startswith("_")):
        raise PackageExportError("Expected a public ASCII identifier for the exported kernel")
    if name != target and name in vars(module):
        raise PackageExportError(f"Named export {name!r} shadows an existing module binding")


class _NamedExports:
    """Collect one module's numerical exports without compiling examples."""

    def __init__(self, module):
        self._module = module
        self._calls = {}
        self._targets = {}

    def add_kernel(self, kernel_fn, template_args=None, name=None):
        target, slots = _target(self._module, kernel_fn)
        name = target if name is None else name
        _check_name(self._module, target, name)
        if name in self._calls:
            raise PackageExportError(f"Duplicate named export {name!r}")
        args = {} if template_args is None else template_args
        if type(args) is not dict or not all(type(k) is str for k in args) or args.keys() != slots:
            raise PackageExportError(f"{target}: template_args must specify exactly {sorted(slots)}")
        for key, value in args.items():
            if type(value) not in (bool, int, str, float) or type(value) is float and not math.isfinite(value):
                raise PackageExportError(f"{target}.{key}: expected a finite built-in scalar or string")
        if self._targets.setdefault(target, kernel_fn) is not kernel_fn:
            raise PackageExportError(f"Selected kernel {target!r} changed during collection")
        self._calls[name] = (target, {k: static_key(args[k]) for k in sorted(args)})

    def _export(self, output, *, source_root, build_cache=None, arch=None):
        from ._unified_package import _init_options, export_library

        if not self._calls:
            raise PackageExportError("No named exports selected")
        module = self._module
        if sys.modules.get(module.__name__) is not module:
            raise PackageExportError("Selected module is no longer current")
        for name, (target, _) in self._calls.items():
            _check_name(module, target, name)
            if vars(module).get(target) is not self._targets[target]:
                raise PackageExportError(f"Selected kernel {target!r} changed during collection")
        output = Path(output).resolve()
        root = Path(source_root).resolve()
        if output.exists():
            raise FileExistsError(output)
        if output.is_relative_to(root) or (build_cache is not None and
                (Path(build_cache).resolve().is_relative_to(root) or Path(build_cache).resolve().is_relative_to(output))):
            raise ValueError("Keep named export output and cache outside the source tree and separate")
        options = _init_options()
        options["_named_exports"] = [module.__name__, dict(sorted(self._calls.items()))]
        from taichi_forge_build._indexed import export_result

        descriptor = export_library(module, output, arch, None, root, build_cache, options=options)
        return export_result(output, descriptor, files_only=False)


def project_inputs(inputs, request):
    """Project only the numerical declarations. Retain original source identities."""
    files, _, _, _, modules, _, _, syntax = inputs
    origin, calls = request
    if origin not in modules:
        raise PackageExportError(f"Missing named export module {origin}")
    module = modules[origin]
    groups = {}
    for name, (target, arguments) in calls.items():
        _check_name(module, target, name)
        entry = vars(module).get(target)
        if entry is None or _target(module, entry) != (target, arguments.keys()):
            raise PackageExportError(f"{target}: named export signature changed")
        groups.setdefault(target, {})[name] = {k: read_static_key(v) for k, v in arguments.items()}
    for mod, _, _, text in files:
        tree = syntax.get(mod) or ast.parse(text.removeprefix("\ufeff"))
        kind = decorator_resolver(tree)
        selected = groups if mod == origin else {}
        body = []
        found = set()
        for node in tree.body:
            if isinstance(node, ast.Import) and any(a.name in ("taichi", "taichi_forge") for a in node.names):
                body.append(node)
            elif isinstance(node, ast.ImportFrom) and node.module in ("taichi", "taichi_forge"):
                body.append(node)
            elif isinstance(node, ast.FunctionDef):
                roles = [kind(d) for d in node.decorator_list]
                if node.name in selected:
                    if roles != ["kernel"] or node.name in found:
                        raise PackageExportError(f"Ambiguous numerical definition {mod}.{node.name}")
                    found.add(node.name)
                    body.append(node)
                elif roles in (["func"], ["real_func"]):
                    body.append(node)
        if selected.keys() != found:
            raise PackageExportError(f"Missing numerical definitions {sorted(selected.keys() - found)}")
        view = ast.Module(body=body, type_ignores=[])
        view._named_exports = selected
        syntax[mod] = view
