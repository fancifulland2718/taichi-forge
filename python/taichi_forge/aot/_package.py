"""Definition-driven package export without model execution tracing.

The supported slice is typed value/ndarray owners with ordinary decorators.
Existing component lowering is an internal compiler service, not a registration
or recording API required of the application. Unsupported definitions fail the
whole export rather than silently disappearing from the package.
"""

import ast
import copy
import hashlib
import importlib
import inspect
import json
from functools import reduce
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

from taichi_forge.tools._compiled_host import decorator_resolver
from ._package_export.sources.types import (
    RESOURCE_ROLES,
    qualified_kind,
    resolve_type,
    type_expression,
    type_spec,
)
from ._package_export.resources.fields import HostFieldDimensions, field_declarations, field_allocation, field_allocation_cases
from ._package_export.sources.factories import reuse_factory_sources
from ._package_export.owners.function_inputs import reuse_declaration_syntax
from ._package_export.sources.host_source import ProjectedHost, entry_slot, host_source_index
from ._package_export.sources.discovery import collect_sources, package_roots, shader_assets
from ._package_export.owners.inheritance import resolve_owners
from ._package_export.sources.errors import is_error_interface, project_error_interface
from ._package_export.resources.declarations import scope_declarations
from ._package_export.sources.targets import BACKEND_NAMES, backend_constant, backend_query, select_target_branches
from ._package_export.owners.records import dimension_relations
from ._package_export.sources.constants import resolve_constants
from ._package_export.owners.contexts import resource_context_group
from ._package_export.owners.construction import (
    construction_functions,
    discover_construction_methods,
    materialize_inherited_construction,
)

_DTYPES = frozenset(("f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"))
_DECORATORS = frozenset(("kernel", "func", "real_func", "pyfunc", "data_oriented", "dataclass"))
_PREFIX = "_forge_package_"
_HOST_OPS = frozenset(("ndarray", "graph", "sync", "algorithms", "hardware", "Format", "Texture",
                       "TaichiRuntimeError", "dense_storage_snapshot"))
_HOST_RESOURCE_TYPES = frozenset(("Field", "ScalarField", "MatrixField", "StructField"))
_PRODUCER_ALLOCATIONS = frozenset(
    ("root", "FieldsBuilder", "field", "axes", "Vector.field", "Matrix.field", "Struct.field", "types.struct.field")
)


class PackageExportError(ValueError):
    """A definition cannot yet be represented by the package exporter."""


def _prepared_choices(schema, name):
    resource = schema.get(name, {})
    return resource["choices"] if resource.get("prepare_static") else None


def _same_entry_contract(left, right):
    """Compare manifest values, including a cached JSON array and a fresh tuple."""
    if left is right or left == right:
        return True
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_entry_contract(value, right[key])
                                                   for key, value in left.items())
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_same_entry_contract(a, b) for a, b in zip(left, right))
    return False


def _input_requirement_paths(paths):
    """Preserve short-circuit order while combining reads of one optional input."""
    if not paths or all(len(path) < 2 for path in paths):
        return paths
    if any(not path for path in paths):
        return [[]]

    from ._package_export.compilation.capture_cache import _tuples

    # A caller and an outlined helper may test the same Prepare fact. The
    # first read dominates later occurrences, and opposite outcomes cannot
    # occur on the same path. Never hoist a member test above its parent.
    normalized = set()
    for path in paths:
        seen = {}
        for expression, truth in path:
            expression = _tuples(expression)
            if seen.setdefault(expression, truth) != truth:
                break
        else:
            normalized.add(tuple(seen.items()))

    # Once a prefix requires this input, no extension can require it more.
    # Retain incomparable branches in the original deterministic wire order.
    prefixes, kept = {}, []
    for path in sorted(normalized, key=len):
        branch = prefixes
        for test in path:
            if None in branch:
                break
            branch = branch.setdefault(test, {})
        else:
            branch[None] = True
            kept.append(path)
    return sorted(kept, key=repr)


def _project_reads(reads, shared):
    """Project each shared guard sequence once, keeping its member bindings."""
    from taichi_forge_runtime._dimensions import extent_dependencies

    requirements, keys = {}, set()
    for name, paths in reads.items():
        # Only interned tuples have build-long immutable ownership. The
        # identity lookup cannot merge numerically equal, differently typed
        # tests. Retain the original in the cache to pin that identity.
        cached = shared.get(id(paths)) if isinstance(paths, tuple) else None
        if cached is None:
            projected = _input_requirement_paths(paths)
            dependencies = {key for path in projected for expression, _ in path
                            for key in extent_dependencies(expression)}
            if isinstance(paths, tuple):
                shared[id(paths)] = paths, projected, dependencies
        else:
            _, projected, dependencies = cached
        requirements[name] = projected
        keys.update(dependencies)
    return requirements, keys


class _EntryResources:
    """Index the parts of one resolved owner schema used by entry projection."""

    def __init__(self, schema):
        self.schema = schema
        self.owners = {}
        self.borrowed = {}
        self.ports = {}
        self.version = 0
        for key, item in schema.items():
            if item["kind"] in ("owner", "owner_input"):
                self.owners[key] = item
                if item.get("dynamic_input_record"):
                    self.version = max(93, self.version)
            elif item["kind"] == "borrowed_field":
                self.borrowed[key] = item
            if (item.get("optional_input") or item.get("external") or item.get("dynamic_input_storage")
                    or item.get("dynamic_input_record") or item.get("dynamic_storage_condition")):
                self.ports[key] = item
            if item.get("nested_query_input"):
                self.version = 94
        self.owner_paths = {tuple(item.get("path", (key,))) for key, item in self.owners.items()}


def _fail(module, node, message):
    raise PackageExportError(f"{module}:{getattr(node, 'lineno', 1)}: {message}")


def _describe_entry_argument(argument, *, portable=False):
    """Check the existing package ABI before creating any representative arrays."""
    from taichi_forge.types._argument_descriptor import describe_annotation
    from taichi_forge.types.annotations import Template
    from taichi_forge.types.ndarray_type import NdarrayType
    from taichi_forge.types.texture_type import TextureType
    from taichi_forge.lang.matrix import MatrixType
    from taichi_forge.lang.struct import StructType

    annotation = argument.annotation
    if isinstance(annotation, Template):
        raise ValueError(
            "template input requires a definition-proven owner, resource or static domain; "
            "the exporter cannot infer it from a model/test invocation"
        )
    descriptor = describe_annotation(annotation)
    if descriptor.kind in ("acceleration_structure", "rw_texture"):
        from taichi_forge.lang import impl

        if not portable and impl.current_cfg().arch.name != "vulkan":
            raise ValueError("acceleration structures and storage image inputs require Vulkan")
        if descriptor.kind == "rw_texture" and descriptor.ndim not in (1, 2, 3):
            raise ValueError("storage image arguments require rank 1, 2 or 3")
        if argument.default is not inspect.Parameter.empty:
            raise ValueError("kernel default arguments are not yet supported")
        return descriptor
    if isinstance(annotation, TextureType):
        from taichi_forge.lang import impl

        if type(descriptor.ndim) is not int or descriptor.ndim not in (1, 2, 3):
            raise ValueError("sampled texture arguments require rank 1, 2 or 3")
        if not portable and impl.current_cfg().arch.name not in ("cuda", "vulkan"):
            raise ValueError("sampled texture arguments require CUDA or Vulkan")
        if argument.default is not inspect.Parameter.empty:
            raise ValueError("kernel default arguments are not yet supported")
        return descriptor
    if descriptor.element is None:
        raise ValueError("requires an explicit value or ndarray type")
    if isinstance(annotation, NdarrayType):
        if not descriptor.element.is_complete or type(annotation.ndim) is not int or annotation.needs_grad:
            raise ValueError("ndarray arguments require explicit element type/rank and no gradients")
    elif not isinstance(annotation, (MatrixType, StructType)) and str(descriptor.element.scalar_type) not in _DTYPES:
        raise ValueError("requires a supported scalar, compound value or ndarray type")
    if argument.default is not inspect.Parameter.empty:
        raise ValueError("kernel default arguments are not yet supported")
    return descriptor


def _signature_failures(sources, imported_modules, *, templates_resolved=True):
    """Report independent kernel signature gaps together, without compilation."""
    from taichi_forge.types.annotations import Template

    failures = []
    for module, _, _, _, tree, _, _, definitions in sources:
        imported = imported_modules[module]
        for definition in definitions:
            if definition["kind"] != "kernel" or definition.get("requires_owner") or definition.get("error_interface"):
                continue
            owner = definition["owner"]
            namespace = getattr(imported, owner) if owner is not None else imported
            entry = getattr(namespace, definition["node"].name)
            kernel = getattr(entry, "_primal", None)
            if kernel is None:
                continue  # The normal export check reports unsupported descriptors.
            arguments = kernel.arguments[1:] if owner is not None else kernel.arguments
            for argument in arguments:
                # A failed declaration scan stops before discover_function_inputs.
                # Only that later analysis can prove a template input is missing.
                if not templates_resolved and isinstance(argument.annotation, Template):
                    continue
                if argument.name in definition.get("function_templates", ()):
                    continue
                try:
                    _describe_entry_argument(argument, portable=getattr(tree, "_package_portable", False))
                except (TypeError, ValueError) as error:
                    failures.append(
                        f"{module}:{definition['node'].lineno}: {definition['name']} "
                        f"argument {argument.name!r}: {error}"
                    )
    return failures


def _owner_schema(
    module,
    node,
    kind,
    namespace,
    *,
    include_preparation=False,
    functions=None,
    earlier=None,
    extend_earlier=False,
    inherited=None,
    owner_class=None,
    external_dependencies=None,
):
    """Infer types from syntax, never run __init__ or select a model branch."""
    if node.keywords:
        _fail(module, node, "custom owner metaclasses require further support")
    schema = (earlier if extend_earlier else copy.deepcopy(earlier)) if earlier is not None else {}
    for function in construction_functions(node) if functions is None else functions:
        if getattr(function, "_package_preparation_method", False) and not include_preparation:
            continue
        dependencies = {**(external_dependencies or {}), **(inherited or {}), **schema}
        for name, declaration in _construction_schema(
            module, node, function, kind, namespace, dependencies, owner_class=owner_class
        ).items():
            if functions is not None:
                declaration["declaration_module"] = module
                declaration["declaration_owner"] = node.name
            preparation = getattr(function, "_package_preparation_method", False)
            if preparation and declaration["kind"] == "host_owner_sequence":
                # Rebind an existing sequence under its original owner path. The
                # Runtime checks every member against the constructor's domain.
                previous = schema.get(name, {})
                if (previous.get("kind") != "host_owner_sequence"
                        or previous.get("borrowed_sequence") != declaration.get("borrowed_sequence")):
                    _fail(module, function, "Prepared owner sequences require a matching constructor declaration")
                previous["scope_allocations"] = [
                    *previous.get("scope_allocations", [previous["scope_allocation"]]),
                    declaration["scope_allocation"],
                ]
                children = getattr(function, "_package_preparation_children", ())
                function._package_preparation_children = tuple(dict.fromkeys((*children, name)))
                continue
            if preparation and declaration.get("external"):
                declaration["binding_phase"] = "preparation"
            if preparation and declaration["kind"] == "owner":
                declaration["binding_phase"] = "preparation"
                children = getattr(function, "_package_preparation_children", ())
                function._package_preparation_children = tuple(dict.fromkeys((*children, name)))
            if (preparation
                    and declaration["kind"] == "owner_input"
                    and ("owner_type" in declaration or "reference_path" in declaration)):
                # Declared child paths use resolve_inputs() to prove the source
                # type and retain the same runtime identity check as constructor
                # references. Their type need not be known in this syntax pass.
                declaration["binding_phase"] = "preparation"
            if preparation and declaration["kind"] == "borrowed_field":
                if "input_parameter" in declaration:
                    _fail(module, function, "Prepared Field inputs require a definition-proven allocation path")
                declaration["binding_phase"] = "preparation"
            if (
                preparation
                and declaration["kind"] == "dense_field"
                and not declaration.get("storage_nodes")
                and not declaration.get("group_builder", {}).get("context")
            ):
                _fail(module, function, "Preparation resource allocations require explicit group contexts")
            if preparation and (
                "presence_parameter" in declaration
                or declaration["kind"] == "owner_input"
                and "owner_type" not in declaration and "reference_path" not in declaration
            ):
                _fail(
                    module,
                    function,
                    "Preparation groups require explicit owner input types and unconditional constructor inputs",
                )
            if name in schema and schema[name]["kind"] != "value":
                previous = schema[name]
                if (previous.get("initial_owner_absence")
                        and declaration["kind"] == "owner_input"
                        and declaration.get("binding_phase") == "preparation"
                        and declaration.get("reference_path") and declaration.get("conditions")):
                    # The constructor proves absence before preparation; the
                    # declared boolean guard supplies the present variant. No
                    # artificial dead else arm is needed at the binding site.
                    declaration["optional_presence"] = True
                if (previous.get("initial_owner_absence")
                        and declaration["kind"] == "owner_input"
                        and declaration.get("binding_phase") == "preparation"
                        and declaration.get("optional_presence")):
                    schema[name] = declaration
                    continue
                origins = (
                    "scope_allocation",
                    "scope_allocations",
                    "declaration_module",
                    "declaration_owner",
                    "static_declaration",
                )
                if (
                    declaration["kind"] == previous["kind"] == "dimension"
                    and not declaration.get("conditions")
                    and not previous.get("conditions")
                    and {k: v for k, v in declaration.items() if k not in (*origins, "expression")}
                    == {k: v for k, v in previous.items() if k not in (*origins, "expression")}
                    and (
                        not declaration.get("expression")
                        or not previous.get("expression")
                        or declaration["expression"] == previous["expression"]
                    )
                ):
                    # A later helper may state the relation of a count already
                    # used elsewhere. Keep that invariant; a plain dim() is a
                    # reference and must not erase it on subsequent visits.
                    expression = declaration.get("expression", previous.get("expression"))
                    if expression is not None:
                        declaration["expression"] = previous["expression"] = expression
                if (
                    declaration["kind"] == previous["kind"]
                    and declaration["kind"] in ("dimension", "static")
                    and (
                        {k: v for k, v in declaration.items() if k not in origins}
                        == {k: v for k, v in previous.items() if k not in origins}
                    )
                ):
                    previous["scope_allocations"] = [
                        *previous.get("scope_allocations", [previous["scope_allocation"]]),
                        declaration["scope_allocation"],
                    ]
                    if declaration["kind"] == "static":
                        # Each preparation keeps its own Host declaration site;
                        # the owner still has one identical configuration domain.
                        schema[name] = {**declaration, "scope_allocations": previous["scope_allocations"]}
                    continue
                _fail(module, function, f"Repeated construction resource declaration {name!r}")
            schema[name] = declaration
    # Local scope validation cannot see relations introduced in other helpers.
    from taichi_forge_runtime._dimensions import extent_dependencies

    checked = set()

    def check_relation(name, visiting):
        if name in visiting:
            _fail(module, node, f"Cyclic derived dimension {name!r}")
        if name in checked:
            return
        for child in extent_dependencies(schema.get(name, {}).get("expression", ("const", 0))):
            check_relation(child, (*visiting, name))
        checked.add(name)

    for name, declaration in schema.items():
        if declaration["kind"] == "dimension":
            check_relation(name, ())
    del check_relation  # Its recursive closure owns the entire schema.
    return schema


_SOURCE_RESOURCE_FIELDS = frozenset((
    "type_node",
    "allocation",
    "allocation_members",
    "dimension_sources",
    "local_type_source",
    "dimension_alias_checks",
    "declaration_module",
    "type_declaration_module",
    "declaration_owner",
    "value_declaration",
    "static_declaration",
    "excluded_static_pairs",
    "excluded_static_groups",
    "owner_static_choices",
    "constant_declaration",
    "constant_from_class",
    "scope_allocation",
    "scope_allocations",
    "group_builder",
    "placement",
    "placement_alias",
    "borrow_declaration",
    "reference_declaration",
    "reference_assignment",
    "constructor_call",
    "input_references",
    "default_constructor_call",
    "order_source",
    "sequence_declaration",
    "prepared_presence",
    "constructors",
    "owner_alternatives",
    "choice_guards",
    "shape_guards",
    "source_guards",
    "_device_declarations",
))


def _public_resource(item):
    result = {key: value for key, value in item.items() if key not in _SOURCE_RESOURCE_FIELDS}
    if item.get("storage_nodes"):
        result.update(kind="fixed_snode_field", shape_expressions=[
            item.get("dimension_expressions", {}).get(axis, ("const", axis)) for axis in item["shape"]
        ])
    return result


def _construction_schema(module, node, constructor, kind, namespace, earlier=None, *, owner_class=None):
    from ._package_export.sources.targets import common_resource_schema, resource_views

    variants = {}
    for targets, branch in resource_views(constructor, module, kind, _fail, namespace):
        schema = _construction_schema(module, node, branch, kind, namespace, earlier, owner_class=owner_class)
        variants.update(dict.fromkeys(targets, schema))
    if variants:
        return common_resource_schema(variants, lambda message: _fail(module, constructor, message))
    conditions = getattr(constructor, "_package_construction_conditions", {})
    for name in conditions:
        declaration = (earlier or {}).get(name, {})
        if not (
            declaration.get("kind") == "static"
            and declaration.get("choices")
            and {tuple(v) for v in declaration["choices"]} <= {("bool", False), ("bool", True)}
            and not declaration.get("kernel_only")
            and all(conditions.get(key) is value for key, value in declaration.get("conditions", {}).items())
        ):
            _fail(module, constructor, "Construction method guard requires a declared boolean owner static")
    annotations = {
        a.arg: a.annotation
        for a in (*constructor.args.posonlyargs, *constructor.args.args, *constructor.args.kwonlyargs)
    }
    schema = field_declarations(module, constructor, kind, _fail)
    if conditions and schema:
        _fail(module, constructor, "Conditional construction fields require scoped resource declarations")
    for statement in ast.walk(constructor):
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)):
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        for target in targets:
            if not (
                isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self"
            ):
                continue
            value = statement.value
            if target.attr in schema and schema[target.attr]["kind"] == "dense_field":
                continue
            if isinstance(value, ast.Call) and qualified_kind(value, kind) == "ndarray":
                if conditions or statement not in constructor.body or len(targets) != 1:
                    _fail(module, statement, "conditional or aliased allocation requires a resource contract")
                arguments = dict(zip(("dtype", "shape"), value.args))
                if len(value.args) > 2 or any(k.arg not in ("dtype", "shape") for k in value.keywords):
                    _fail(module, value, "only ndarray dtype and shape are supported")
                arguments.update((k.arg, k.value) for k in value.keywords)
                shape = arguments.get("shape")
                if "dtype" not in arguments or shape is None:
                    _fail(module, value, "ndarray requires a fixed element type and explicit shape")
                rank = len(shape.elts) if isinstance(shape, (ast.Tuple, ast.List)) else 1
                spec = dict(kind="ndarray", type_node=arguments["dtype"], ndim=rank)
            else:
                annotation = annotations.get(value.id) if isinstance(value, ast.Name) else None
                dtype = {"int": "i32", "float": "f32", "bool": "i32"}.get(
                    annotation.id if isinstance(annotation, ast.Name) else None
                )
                dtype = dtype or (kind(annotation) if annotation is not None else None)
                if isinstance(value, ast.Constant):
                    dtype = {int: "i32", float: "f32", bool: "i32"}.get(type(value.value))
                if dtype not in _DTYPES:
                    continue  # Host-only data is preserved; a numerical use diagnoses missing type information.
                spec = dict(kind="value", dtype=dtype, **({"conditions": dict(conditions)} if conditions else {}))
            if target.attr in schema and schema[target.attr] != spec:
                _fail(module, statement, f"attribute {target.attr!r} has conflicting types")
            schema[target.attr] = spec
    for name, declaration in scope_declarations(
        module,
        constructor,
        kind,
        _fail,
        namespace,
        earlier,
        owner_node=node,
        owner_class=owner_class,
        initial_conditions=conditions,
    ).items():
        if name in schema and schema[name]["kind"] != "value":
            _fail(module, constructor, f"ResourceScope role {name!r} conflicts with a resource allocation")
        schema[name] = declaration
        if "presence_parameter" in declaration:
            declaration["presence_owner"] = module + "." + node.name
    resolve_constants(module, node, schema, namespace, _fail, constructor=constructor, owner_class=owner_class)
    return schema


def _module_syntax(module, tree, kind):
    """Source-only facts, before inheritance, target selection or factory expansion."""
    direct = {node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef):
            direct.update(node for node in cls.body if isinstance(node, ast.FunctionDef)
                          and any(kind(d) in ("kernel", "func", "real_func", "pyfunc") for d in node.decorator_list))
    nested = target_reference = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            name = node.id
            if not target_reference:
                target_reference = kind(node) in BACKEND_NAMES
        elif isinstance(node, ast.Attribute):
            name = node.attr
            target_reference = target_reference or name == "arch" or name in BACKEND_NAMES
        elif isinstance(node, ast.arg):
            name = node.arg
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
            if (not isinstance(node, ast.ClassDef) and node not in direct
                    and any(kind(d) in _DECORATORS for d in node.decorator_list)):
                nested = True
        else:
            continue
        if name.startswith(_PREFIX):
            _fail(module, tree, "reserved package-export identifier")
    return nested, target_reference


def _imported_kernels(tree, namespace, module):
    """Expose explicitly imported Forge kernels without shipping the frontend.

    Project only the actual bound free definitions. The declaration tree is
    private to this build and the entry compiler still consumes the original
    Kernel, including its own lexical namespace and annotation descriptors.
    """
    body = []
    imported = set()
    for statement in tree.body:
        if (not isinstance(statement, ast.ImportFrom) or statement.level
                or not (statement.module or "").startswith(("taichi_forge.", "taichi."))):
            body.append(statement)
            continue
        origin = sys.modules.get(statement.module)
        remaining = []
        for alias in statement.names:
            name = alias.asname or alias.name
            value = vars(origin).get(alias.name) if origin is not None else None
            if not inspect.isfunction(value) or not getattr(value, "_is_wrapped_kernel", False):
                remaining.append(alias)
                continue
            kernel = value._primal
            if (name in imported or namespace.get(name) is not value
                    or not kernel.func.__module__.startswith("taichi_forge.")
                    or kernel.func.__qualname__ != kernel.func.__name__):
                _fail(module, statement, "Imported kernel requires an unchanged free definition")
            imported.add(name)
            entry = kernel._definition.acquire(cache=True)[0].body[0]
            entry.name = name
            ast.copy_location(entry, alias)
            entry._package_imported_kernel = True
            body.append(entry)
        if remaining:
            statement.names = remaining
            body.append(statement)
    tree.body = body


def _analyze(module, source, namespace, target, *, defer_owners=False, build_cache=None, tree=None):
    if tree is None:
        tree = ast.parse(source.removeprefix("\ufeff"))
    kind = decorator_resolver(tree)
    if build_cache is None:
        nested, target_reference = _module_syntax(module, tree, kind)
    else:
        nested, target_reference = build_cache.module_syntax(module, source, lambda: _module_syntax(module, tree, kind))
    from ._package_export.sources.types import normalize_tensor_arrays

    if "ndarray" in source:
        normalize_tensor_arrays(tree, kind, _DTYPES)
    construction = materialize_inherited_construction(tree, namespace, module, _fail, kind)
    construction.extend(discover_construction_methods(tree, namespace, module, _fail, kind))
    tree._package_portable = target is None
    tree._package_target_selections = (select_target_branches(tree, kind, target, module, _fail,
                                                            include_host=target is None) if target_reference else [])
    from ._package_export.sources.factories import normalize_factories
    from ._package_export.owners.contexts import discover_contexts

    tree._package_resource_contexts = discover_contexts(tree, namespace, module, _fail)
    tree._package_factory_declarations = construction + normalize_factories(tree, namespace, module, _fail, kind)
    from ._package_export.resources.allocations import normalize_allocation_helpers

    tree._package_factory_declarations.extend(normalize_allocation_helpers(tree, namespace, kind, module, _fail))
    from ._package_export.sources.type_factories import normalize_type_member_factories

    tree._package_factory_declarations.extend(normalize_type_member_factories(tree, namespace, kind, module, _fail))
    definitions, owners = [], {}
    supported = set()
    from ._package_export.sources.closures import discover

    tree._package_closure_factories, closures = discover(module, tree, kind, namespace, _fail) if nested else ({}, [])
    definitions.extend(closures)
    supported.update(id(item["node"]) for item in closures)
    _imported_kernels(tree, namespace, module)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            decorators = [kind(d) for d in node.decorator_list]
            inherited_owner = getattr(namespace.get(node.name), "_data_oriented", False)
            device_mixin = any(
                isinstance(n, ast.FunctionDef)
                and any(kind(d) in ("kernel", "func", "real_func", "pyfunc") for d in n.decorator_list)
                for n in node.body
            )
            declared_owner = any(
                any(
                    isinstance(part, ast.Call)
                    and qualified_kind(part, kind) == "experimental.ResourceScope"
                    or getattr(part, "_package_resource_context", None) is not None
                    for part in ast.walk(n)
                )
                for n in construction_functions(node)
            )
            if (
                "data_oriented" not in decorators
                and "dataclass" not in decorators
                and not inherited_owner
                and not device_mixin
                and not declared_owner
            ):
                continue
            if decorators not in ([], ["data_oriented"], ["dataclass"]):
                _fail(module, node, "owner decorator combinations are not yet supported")
            if (
                decorators == ["data_oriented"]
                or inherited_owner
                or (declared_owner and any(isinstance(n, ast.FunctionDef) and n.name == "__init__" for n in node.body))
            ):
                constructor = next(
                    (n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None
                )
                inherits_construction = constructor is not None and any(
                    isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "__init__"
                    for n in ast.walk(constructor)
                )
                # The complete MRO pass must establish base declarations before
                # analyzing derived owner_dim/type/shape references. An empty
                # marker here retains the owner without guessing base resources.
                owners[node.name] = (
                    {} if inherits_construction or defer_owners else _owner_schema(module, node, kind, namespace)
                )
            dataclass_owner = decorators == ["dataclass"]
            members = [(node.name, n) for n in node.body]
        else:
            dataclass_owner = False
            members = [(None, node)]
        for owner, entry in members:
            if not isinstance(entry, ast.FunctionDef):
                continue
            if getattr(entry, "_package_imported_kernel", False):
                decorators = ["kernel"]
            else:
                decorators = [kind(d) for d in entry.decorator_list]
            dsl = next((d for d in decorators if d in _DECORATORS), None)
            if dsl is None:
                continue
            if owner is not None and dataclass_owner and dsl in ("kernel", "pyfunc"):
                _fail(
                    module, entry, "dataclass Host entries are not yet supported; device methods must be func/real_func"
                )
            if dsl not in ("kernel", "func", "real_func", "pyfunc") or decorators != [dsl]:
                _fail(module, entry, "unsupported numerical decorator combination")
            error_interface = is_error_interface(entry, namespace)
            if dsl == "pyfunc" and not error_interface:
                # Its Python body is numerical too: exporting it requires a
                # declared value domain, never a signature learned from calls.
                arguments = entry.args.args[1:] if owner is not None else entry.args.args
                if any(a.annotation is None for a in arguments):
                    _fail(module, entry, "pyfunc export requires explicit parameter types")
                if any(
                    qualified_kind(n, kind)
                    in ("lang.impl.inside_kernel", "lang.impl.inside_kernel_scope", "lang.impl.inside_python")
                    for n in ast.walk(entry)
                ):
                    _fail(module, entry, "scope-dependent pyfunc requires separate Host and numerical definitions")
            supported.add(id(entry))
            definitions.append(
                dict(
                    owner=owner,
                    node=entry,
                    kind=dsl,
                    name=".".join(p for p in (owner, entry.name) if p),
                    requires_owner=owner is not None and owner not in owners and not dataclass_owner,
                    error_interface=error_interface,
                )
            )
    # Only construction and preparation bodies can acquire new syntax. Numerical
    # target selection retains existing statements with their source locations.
    constructors = [fn for cls in tree.body if isinstance(cls, ast.ClassDef) for fn in construction_functions(cls)]
    candidates = ast.walk(tree) if nested else (node for fn in constructors for node in ast.walk(fn))
    for node in candidates:
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(kind(d) in _DECORATORS for d in node.decorator_list)
            and id(node) not in supported
        ):
            _fail(module, node, "nested, inherited, or asynchronous numerical definitions require further support")
    for fn in constructors:
        ast.fix_missing_locations(fn)
    return tree, kind, owners, definitions


def _host_projection(
    module,
    tree,
    kind,
    owners,
    definitions,
    entries,
    package_name,
    device_functions,
    is_package,
    namespace,
    builder,
    application_modules=None,
    error_interfaces=frozenset(),
    host_contexts=None,
    construction_schema=None,
    source_index=None,
):
    deferred_entries = {} if entries is None else None

    def entry_symbol(name):
        if deferred_entries is not None:
            return entry_slot(deferred_entries, name)
        return ast.Constant(entries[name]["symbol"])

    input_families = getattr(tree, "_package_input_families", {})
    context_schemas = owners
    owners = dict(owners)
    for base, variants in input_families.items():
        owners[base] = context_schemas[variants[0]["owner"].rpartition(".")[2]]
    binding_schemas = {
        **getattr(tree, "_package_construction_schemas", {}),
        **getattr(tree, "_package_preparation_schemas", {}),
        **owners,
    }
    binding_schemas = {
        owner: {
            key: item
            for key, item in schema.items()
            if item.get("declaration_module", module) == module and item.get("declaration_owner", owner) == owner
        }
        for owner, schema in binding_schemas.items()
    }
    numerical = {item["name"]: item for item in definitions}
    definitions_at = {
        (item["node"].lineno, item["node"].col_offset): item for item in definitions if not item.get("inherited")
    }
    owners_at = {
        (node.lineno, node.col_offset) for node in tree.body if isinstance(node, ast.ClassDef) and node.name in owners
    }
    imported_helpers = set()

    def internal_import(origin):
        if application_modules is not None:
            return origin in application_modules
        return origin == package_name or (origin or "").startswith(package_name + ".")

    def module_import(origin):
        return ast.Call(
            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "import_module", ast.Load()),
            [ast.Constant(origin)],
            [],
        )

    def device_import(alias, origin):
        if f"{origin}.{alias.name}" in error_interfaces:
            return False
        value = namespace.get(alias.asname or alias.name)
        return f"{origin}.{alias.name}" in device_functions or (
            getattr(value, "_is_taichi_function", False) and not value.func.pyfunc
        )

    def import_origin(node):
        if node.level:
            parent = module if is_package else module.rpartition(".")[0]
            return importlib.util.resolve_name("." * node.level + (node.module or ""), parent)
        return node.module

    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            origin = import_origin(node)
            imported_helpers.update(a.asname or a.name for a in node.names if device_import(a, origin))

    class Project(ast.NodeTransformer):
        owner = None
        minimum_version = 1

        def __init__(self):
            self.producer_only = []
            self.optional_imports = set()
            self.host_functions = []
            self.runtime_requirements = set()
            self.uses_algorithms = False
            self.field_dimensions = HostFieldDimensions()

        def producer_allocation(self, node, role):
            if not self.host_functions:
                _fail(module, node, f"Unprojected {role!r} allocation is eager Host code")
            self.minimum_version = max(self.minimum_version, 18)
            self.producer_only.append(
                dict(module=module, operation=role, line=node.lineno, function=self.host_functions[-1])
            )
            return ast.copy_location(
                ast.Call(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "producer_allocation", ast.Load()),
                    [ast.Constant(role), ast.Constant(f"{module}:{node.lineno}")],
                    [],
                ),
                node,
            )

        def visit_Assign(self, node):
            return self._allocation(node)

        def visit_AnnAssign(self, node):
            return self._allocation(node)

        def visit_If(self, node):
            mask = getattr(node, "_package_target_mask", None)
            schema = binding_schemas.get(self.owner)
            if mask is not None and schema is not None and any("_device_declarations" in item for item in schema.values()):
                from ._package_export.sources.targets import PORTABLE_TARGETS, resource_schema_for_mask

                outer = getattr(self, "target_mask", (1 << len(PORTABLE_TARGETS)) - 1)
                node.test = self.visit(node.test)
                try:
                    for key, active in (("body", outer & mask), ("orelse", outer & ~mask)):
                        if not active:
                            setattr(node, key, [ast.copy_location(ast.Pass(), node)] if key == "body" else [])
                            continue
                        self.target_mask = active
                        binding_schemas[self.owner] = resource_schema_for_mask(schema, active)
                        suite = ast.Module(body=getattr(node, key), type_ignores=[])
                        setattr(node, key, self.generic_visit(suite).body)
                finally:
                    binding_schemas[self.owner] = schema
                    self.target_mask = outer
                return node
            bound_presence = getattr(node, "_package_bound_owner_presence", None)
            if bound_presence:
                flag, parameter = bound_presence
                update = ast.Assign(
                    [ast.Attribute(ast.Name("self", ast.Load()), flag, ast.Store())],
                    ast.Compare(ast.Name(parameter, ast.Load()), [ast.IsNot()], [ast.Constant(None)]),
                )
                return [self.generic_visit(node), ast.copy_location(update, node)]
            optional = getattr(node, "_package_optional_input_borrows", ())
            if optional:
                absent = []
                for call in optional:
                    copied = copy.deepcopy(call)
                    copied.args[1] = ast.Constant(None)
                    copied.keywords = [keyword for keyword in copied.keywords if keyword.arg != "dimensions"]
                    absent.append(ast.copy_location(ast.Expr(copied), call))
                if isinstance(node.test.ops[0], ast.IsNot):
                    node.orelse = absent
                else:
                    node.body = absent
            return self.generic_visit(node)

        def _allocation(self, node):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            schema = binding_schemas.get(self.owner, {})
            from ._package_export.resources.native_storage import projected_assignment

            projected = projected_assignment(node, schema, _PREFIX + "runtime")
            if projected is not None:
                self.minimum_version = max(self.minimum_version, 103)
                return projected
            if (
                isinstance(target, ast.Attribute)
                and schema.get(target.attr, {}).get("reference_assignment") == [node.lineno, node.col_offset]
            ):
                self.minimum_version = max(self.minimum_version, 22)
                return ast.copy_location(
                    ast.Expr(ast.Call(
                        ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "owner_reference", ast.Load()),
                        [ast.Constant(module + "." + self.owner), self.visit(target.value),
                         ast.Constant(target.attr), self.visit(node.value)],
                        [],
                    )),
                    node,
                )
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and "array_extents" in schema.get(target.attr, {})
                and schema[target.attr]["allocation"] == [node.lineno, node.col_offset]
            ):
                self.minimum_version = max(self.minimum_version, 71)
                arguments = dict(zip(("dtype",), node.value.args))
                arguments.update((keyword.arg, keyword.value) for keyword in node.value.keywords)
                node.value = ast.Call(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "scoped_array", ast.Load()),
                    [ast.Name("self", ast.Load()), ast.Constant(target.attr), arguments["dtype"], arguments["shape"]],
                    [],
                )
                return self.generic_visit(node)
            placement = next(
                (
                    item["placement"]
                    for item in schema.values()
                    if item.get("placement", {}).get("declaration") == [node.lineno, node.col_offset]
                ),
                None,
            )
            if placement is not None:
                self.minimum_version = max(self.minimum_version, 10)
                node.value = ast.Call(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "placement", ast.Load()),
                    [ast.Name("self", ast.Load()), ast.parse(placement["expression"], mode="eval").body],
                    [],
                )
                return node
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and schema.get(target.attr, {}).get("kind") == "dense_field"
                and schema[target.attr]["allocation"] == [node.lineno, node.col_offset]
            ):
                variants = input_families.get(self.owner)
                receivers = getattr(tree, "_package_construction_owners", {}).get(self.owner) or getattr(
                    tree, "_package_preparation_owners", {}
                ).get(self.owner)
                if receivers:
                    variants = []
                    for identity in sorted(receivers):
                        concrete = construction_schema(identity)
                        if getattr(self, "target_mask", None) is not None and concrete.get(target.attr, {}).get("_device_declarations"):
                            from ._package_export.sources.targets import resource_schema_for_mask

                            concrete = resource_schema_for_mask(concrete, self.target_mask)
                        if concrete.get(target.attr, {}).get("allocation") == [node.lineno, node.col_offset]:
                            variants.append({"owner": identity, "schema": concrete})
                    if not variants:
                        _fail(module, node, "Cooperative allocation has no concrete resource contract")
                if variants:
                    choices = (
                        (v["owner"], v["schema"] if "schema" in v else context_schemas[v["owner"].rpartition(".")[2]])
                        for v in variants
                    )
                    cases = field_allocation_cases(node, target.attr, self.field_dimensions, choices)
                    cases.append(ast.match_case(ast.MatchAs(), None, [ast.Raise(
                        ast.Call(ast.Name("ValueError", ast.Load()),
                                 [ast.Constant("Selected owner contract has no allocation for " + target.attr)], []), None
                    )]))
                    # Source families can contain hundreds of distinct Field
                    # layouts. Keep the original local allocation expressions
                    # lazy, but do not encode their selection as a recursively
                    # nested expression or repeatedly resolve the owner type.
                    return ast.copy_location(
                        ast.Match(
                            ast.Call(
                                ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "owner_contract", ast.Load()),
                                [ast.Name("self", ast.Load()), ast.Constant(module + "." + self.owner)], [],
                            ), cases,
                        ), node,
                    )
                else:
                    node.value = field_allocation(module + "." + self.owner, target.attr, schema, self.field_dimensions)
                return node
            return self.generic_visit(node)

        def visit_Import(self, node):
            replacements = []
            for alias in node.names:
                if alias.name in ("taichi", "taichi_forge"):
                    replacements.append(
                        ast.Assign(
                            [ast.Name(alias.asname or alias.name, ast.Store())],
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "host", ast.Load()),
                        )
                    )
                elif alias.name == "importlib" or (alias.name.startswith("importlib.") and alias.asname is None):
                    if alias.name != "importlib":
                        replacements.append(ast.Import([alias]))
                    replacements.append(
                        ast.Assign(
                            [ast.Name(alias.asname or "importlib", ast.Store())],
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "importlib", ast.Load()),
                        )
                    )
                elif alias.name.startswith(("taichi.", "taichi_forge.")):
                    _fail(module, node, "frontend submodule imports require further Host projection support")
                elif internal_import(alias.name):
                    # Keep Python's import binding rules, while resolving the
                    # code owner through this loaded package's private namespace.
                    if alias.asname is None and "." in package_name and application_modules is None:
                        _fail(module, node, "nested package absolute imports require an explicit alias")
                    value = module_import(alias.name)
                    root = alias.name.split(".")[0] if application_modules is not None else package_name
                    if alias.asname is None and alias.name != root:
                        replacements.append(ast.Expr(value))
                        value = module_import(root)
                    replacements.append(
                        ast.Assign([ast.Name(alias.asname or alias.name.split(".")[0], ast.Store())], value)
                    )
                else:
                    replacements.append(ast.Import([alias]))
            return replacements

        def visit_Try(self, node):
            # Only a direct import probe with its own ImportError fallback
            # can opt into the consumer's frontend-free import boundary.
            if (len(node.handlers) == 1 and isinstance(node.handlers[0].type, ast.Name)
                    and node.handlers[0].type.id == "ImportError"
                    and all(isinstance(stmt, ast.ImportFrom) for stmt in node.body)):
                self.optional_imports.update(node.body)
            return self.generic_visit(node)

        def visit_ImportFrom(self, node):
            origin = import_origin(node)
            if host_contexts is not None:
                selected, remaining = [], []
                for alias in node.names:
                    value = namespace.get(alias.asname or alias.name)
                    if host_contexts.contains(value):
                        helper_module, helper_name = host_contexts.select(value)
                        selected.append(
                            ast.Assign(
                                [ast.Name(alias.asname or alias.name, ast.Store())],
                                ast.Call(
                                    ast.Attribute(
                                        ast.Name(_PREFIX + "runtime", ast.Load()), "context_function", ast.Load()
                                    ),
                                    [ast.Constant(helper_module), ast.Constant(helper_name)],
                                    [],
                                ),
                            )
                        )
                    else:
                        remaining.append(alias)
                if selected:
                    node.names = remaining
                    rest = self.visit_ImportFrom(node) if remaining else None
                    return [*selected, *(rest if isinstance(rest, list) else [rest] if rest else [])]
            node.names = [a for a in node.names if not device_import(a, origin)]
            if not node.names:
                return None
            if origin == "importlib" and not node.level:
                if any(a.name == "*" for a in node.names):
                    _fail(module, node, "wildcard importlib imports cannot preserve the package import boundary")
                ordinary = [a for a in node.names if a.name != "import_module"]
                return ([ast.ImportFrom(origin, ordinary, level=0)] if ordinary else []) + [
                    ast.Assign(
                        [ast.Name(a.asname or a.name, ast.Store())],
                        ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "dynamic_import", ast.Load()),
                    )
                    for a in node.names
                    if a.name == "import_module"
                ]
            if not node.level and node.module in ("taichi", "taichi_forge"):
                if any(a.name in ("Format", "Texture") for a in node.names):
                    self.minimum_version = max(self.minimum_version, 98)
                if any(a.name in ("hardware", "TaichiRuntimeError") for a in node.names):
                    self.minimum_version = max(self.minimum_version, 97)
                if any(a.name == "algorithms" for a in node.names):
                    self.minimum_version = max(self.minimum_version, 61)
                    self.uses_algorithms = True
                # Resource calls are lowered in visit_Call, including aliases.
                names = [a for a in node.names if a.name not in _DECORATORS and a.name not in RESOURCE_ROLES]
                tensors = [a for a in names if a.name in ("Vector", "Matrix")]
                names = [a for a in names if a not in tensors]
                if tensors:
                    self.minimum_version = max(self.minimum_version, 8)
                if any(a.name not in _DTYPES | _HOST_OPS | BACKEND_NAMES for a in names):
                    _fail(module, node, "unsupported frontend dependency in Host code")
                return [
                    ast.Assign(
                        [ast.Name(a.asname or a.name, ast.Store())],
                        (
                            ast.Call(
                                ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "arch", ast.Load()),
                                [ast.Constant(backend_constant(ast.Name(a.asname or a.name, ast.Load()), kind))],
                                [],
                            )
                            if a.name in BACKEND_NAMES
                            else ast.Attribute(
                                ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "host", ast.Load()),
                                a.name,
                                ast.Load(),
                            )
                        ),
                    )
                    for a in names
                ] + [
                    ast.Assign(
                        [ast.Name(a.asname or a.name, ast.Store())],
                        ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "tensor", ast.Load()),
                    )
                    for a in tensors
                ]
            if not node.level and (node.module or "").startswith(("taichi.", "taichi_forge.")):
                if node.module in ("taichi.aot", "taichi_forge.aot") and all(
                    a.name == "written_resources" for a in node.names
                ):
                    self.minimum_version = max(self.minimum_version, 48)
                    return [
                        ast.Assign(
                            [ast.Name(a.asname or a.name, ast.Store())],
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "written_resources", ast.Load()),
                        )
                        for a in node.names
                    ]
                if node.module in ("taichi.lang._ndarray", "taichi_forge.lang._ndarray"):
                    from ..lang._ndarray import Ndarray

                    imported = importlib.import_module(node.module)
                    if all(a.name == "Ndarray" and getattr(imported, a.name, None) is Ndarray for a in node.names):
                        self.minimum_version = max(self.minimum_version, 17)
                        return [
                            ast.Assign(
                                [ast.Name(a.asname or a.name, ast.Store())],
                                ast.Call(
                                    ast.Attribute(
                                        ast.Name(_PREFIX + "runtime", ast.Load()), "resource_type", ast.Load()
                                    ),
                                    [ast.Constant("ndarray")],
                                    [],
                                ),
                            )
                            for a in node.names
                        ]
                if (node in self.optional_imports and node.module.startswith(("taichi.lang.", "taichi_forge.lang."))
                        and all(a.name != "*" for a in node.names)):
                    # Keep ordinary projections (e.g. Ndarray) above. An
                    # unavailable implementation detail raises ImportError
                    # through the same boundary as importlib.import_module.
                    return [
                        ast.Assign(
                            [ast.Name(a.asname or a.name, ast.Store())],
                            ast.Attribute(ast.Call(
                                ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "dynamic_import", ast.Load()),
                                [ast.Constant(node.module)], []), a.name, ast.Load()),
                        )
                        for a in node.names
                    ]
                _fail(module, node, "frontend submodule imports require further Host projection support")
            if not node.level and internal_import(origin):
                if any(a.name == "*" for a in node.names):
                    _fail(module, node, "wildcard imports cannot expose removed device-only definitions")
                return [
                    ast.Assign(
                        [ast.Name(a.asname or a.name, ast.Store())],
                        ast.Call(
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "import_from", ast.Load()),
                            [ast.Constant(origin), ast.Constant(a.name)],
                            [],
                        ),
                    )
                    for a in node.names
                ]
            return node

        def visit_With(self, node):
            recipe = getattr(node, "_package_resource_context", None)
            if recipe is not None:
                call = node.items[0].context_expr
                group = module + "." + self.owner + ":" + resource_context_group(node)
                helper_module, helper_name = recipe["definition"].rsplit(".", 1)
                deferred = getattr(node, "_package_deferred_context", False)
                node.items[0].context_expr = ast.copy_location(
                    ast.Call(
                        ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "resource_context", ast.Load()),
                        [ast.Constant(helper_module), ast.Constant(helper_name), *call.args],
                        [
                            *call.keywords,
                            ast.keyword("_forge_package_group", ast.Constant(group)),
                            *([ast.keyword("_forge_package_owner", ast.Name("self", ast.Load()))] if deferred else []),
                        ],
                    ),
                    call,
                )
                self.minimum_version = max(self.minimum_version, 53 if deferred else 16)
            return self.generic_visit(node)

        def visit_ClassDef(self, node):
            if [kind(d) for d in node.decorator_list] == ["dataclass"]:
                return ast.copy_location(
                    ast.Assign(
                        [ast.Name(node.name, ast.Store())], type_expression(type_spec(namespace[node.name], builder))
                    ),
                    node,
                )
            previous, self.owner = self.owner, node.name
            managed = (node.lineno, node.col_offset) in owners_at
            if node.name in getattr(tree, "_package_host_compositions", ()):
                from ._package_export.sources.host_composition import ProjectHostComposition

                self.minimum_version = max(self.minimum_version, 96)
                node.decorator_list = []
                node = ProjectHostComposition(kind).visit(node)
                # Source schemas already served type discovery. Do not turn
                # plain Host references into instance resource contracts.
                previous_schema = binding_schemas.pop(node.name, None)
                node = self.generic_visit(node)
                if previous_schema is not None:
                    binding_schemas[node.name] = previous_schema
                self.owner = previous
                return node
            if managed or getattr(node, "_package_constructor_template", False):
                node.decorator_list = []
            node = self.generic_visit(node)
            self.owner = previous
            if not node.body:
                node.body = [ast.Pass()]
            for flag, item in binding_schemas.get(node.name, {}).items():
                if item.get("prepared_presence"):
                    node.body.append(ast.Assign([ast.Name(flag, ast.Store())], ast.Constant(False)))
                if "layout_guard" in item:
                    guard = item["layout_guard"]
                    path = binding_schemas[node.name][guard].get("path", (guard,))
                    node.body.append(ast.parse(
                        f"@property\ndef {flag}(self):\n    return self." + ".".join(path)
                    ).body[0])
                    self.minimum_version = max(self.minimum_version, 100)
            if managed:
                node.decorator_list = [
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "managed_class", ast.Load())
                ]
                for definition in definitions:
                    if (
                        definition["owner"] == node.name
                        and definition.get("inherited")
                        and definition["kind"] in ("kernel", "pyfunc")
                        and not definition.get("error_interface")
                    ):
                        input_method = definition.get("free_template")
                        if input_method:
                            self.minimum_version = max(self.minimum_version, 51)
                        node.body.append(
                            ast.Assign(
                                [ast.Name(definition["node"].name, ast.Store())],
                                ast.Call(
                                    ast.Attribute(
                                        ast.Name(_PREFIX + "runtime", ast.Load()),
                                        "method_entry" if input_method else "entry",
                                        ast.Load(),
                                    ),
                                    [
                                        ast.Constant(definition["function_identity"])
                                        if input_method else entry_symbol(definition["name"])
                                    ],
                                    [],
                                ),
                            )
                        )
            return node

        def visit_FunctionDef(self, node):
            nonlocal kind, namespace
            preparation = getattr(node, "_package_free_preparation", None)
            if preparation is not None:
                identity, receiver, normalized = preparation
                normalized = copy.deepcopy(normalized)
                normalized.args = copy.deepcopy(node.args)
                previous, self.owner = self.owner, identity
                try:
                    projected = self.visit_FunctionDef(normalized)
                finally:
                    self.owner = previous
                if receiver != "self":
                    offset = int(
                        bool(projected.body)
                        and isinstance(projected.body[0], ast.Expr)
                        and isinstance(projected.body[0].value, ast.Constant)
                        and isinstance(projected.body[0].value.value, str)
                    )
                    projected.body.insert(
                        offset, ast.Assign([ast.Name("self", ast.Store())], ast.Name(receiver, ast.Load()))
                    )
                return projected
            definition = definitions_at.get((node.lineno, node.col_offset))
            if definition is None:
                if host_contexts is not None and self.owner is None:
                    node = host_contexts.project_definition(module, node)
                previous, outer_namespace = kind, namespace
                try:
                    # Defaults, annotations and decorators execute in the outer
                    # scope, unlike the deferred body of ordinary Host methods.
                    node.args = self.visit(node.args)
                    node.decorator_list = [self.visit(d) for d in node.decorator_list]
                    if node.returns is not None:
                        node.returns = self.visit(node.returns)
                    # The same lexical frontend imports used to classify a
                    # type expression must also be visible to resolve_type.
                    # Keep them out of defaults and out of sibling methods.
                    local = decorator_resolver(node)
                    kind = lambda expression: local(expression) or previous(expression)
                    for statement in node.body:
                        if isinstance(statement, ast.Import):
                            for alias in statement.names:
                                if alias.name in ("taichi", "taichi_forge"):
                                    import taichi_forge as frontend

                                    namespace = {**namespace, alias.asname or alias.name: frontend}
                    self.host_functions.append(".".join(n for n in (self.owner, node.name) if n))
                    try:
                        groups = (
                            [
                                module + "." + self.owner + ":" + resource_context_group(part)
                                for part in ast.walk(node)
                                if getattr(part, "_package_resource_context", None) is not None
                                and getattr(part, "_package_deferred_context", False)
                            ]
                            if self.owner is not None and getattr(node, "_package_preparation_method", False)
                            else []
                        )
                        body = self.visit(ast.Module(body=node.body, type_ignores=[]))
                        node.body = body.body
                        if groups:
                            self.minimum_version = max(self.minimum_version, 58 if len(groups) > 1 else 53)
                            offset = int(
                                bool(node.body)
                                and isinstance(node.body[0], ast.Expr)
                                and isinstance(node.body[0].value, ast.Constant)
                                and isinstance(node.body[0].value.value, str)
                            )
                            transaction = ast.Call(
                                ast.Attribute(
                                    ast.Name(_PREFIX + "runtime", ast.Load()), "preparation_groups", ast.Load()
                                ),
                                [
                                    ast.Name("self", ast.Load()),
                                    ast.Tuple([ast.Constant(group) for group in groups], ast.Load()),
                                ],
                                [],
                            )
                            node.body[offset:] = [
                                ast.copy_location(ast.With([ast.withitem(transaction)], node.body[offset:]), node)
                            ]
                        children = getattr(node, "_package_preparation_children", ())
                        if children:
                            self.minimum_version = max(self.minimum_version, 74)
                            offset = int(
                                bool(node.body) and isinstance(node.body[0], ast.Expr)
                                and isinstance(node.body[0].value, ast.Constant)
                                and isinstance(node.body[0].value.value, str)
                            )
                            transaction = ast.Call(
                                ast.Attribute(
                                    ast.Name(_PREFIX + "runtime", ast.Load()), "preparation_children", ast.Load()
                                ),
                                [
                                    ast.Name("self", ast.Load()),
                                    ast.Tuple([ast.Constant(name) for name in children], ast.Load()),
                                ],
                                [],
                            )
                            node.body[offset:] = [
                                ast.copy_location(ast.With([ast.withitem(transaction)], node.body[offset:]), node)
                            ]
                    finally:
                        self.host_functions.pop()
                    return node
                finally:
                    kind, namespace = previous, outer_namespace
            if definition.get("error_interface"):
                return self.generic_visit(project_error_interface(node, module + "." + definition["name"]))
            if definition.get("closure_definition"):
                self.minimum_version = max(self.minimum_version, 25)
                options = definition.get("closure_options", {})
                if options or definition.get("conditional_factory"):
                    self.minimum_version = max(self.minimum_version, 31)
                names = definition["closure_names"]
                descriptor = ast.Call(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "closure_entry", ast.Load()),
                    [
                        ast.Constant(module + "." + definition["name"]),
                        ast.Dict(
                            [ast.Constant(name) for name in names], [ast.Name(name, ast.Load()) for name in names]
                        ),
                    ],
                    (
                        [
                            ast.keyword(
                                "options",
                                ast.Dict(
                                    [ast.Constant(key) for key in options], [copy.deepcopy(v) for v in options.values()]
                                ),
                            )
                        ]
                        if options
                        else []
                    ),
                )
                return ast.copy_location(ast.Assign([ast.Name(node.name, ast.Store())], descriptor), node)
            if definition["kind"] in ("func", "real_func"):
                return None
            if definition.get("free_template"):
                method = definition["owner"] is not None
                self.minimum_version = max(self.minimum_version, 51 if method else 50)
                descriptor = ast.Call(
                    ast.Attribute(
                        ast.Name(_PREFIX + "runtime", ast.Load()),
                        "method_entry" if method else "function_entry",
                        ast.Load(),
                    ),
                    [ast.Constant(definition["function_identity"])],
                    [],
                )
                return ast.copy_location(ast.Assign([ast.Name(node.name, ast.Store())], descriptor), node)
            if definition.get("requires_owner"):
                descriptor = ast.Call(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "unbound_entry", ast.Load()),
                    [ast.Constant(module + "." + definition["name"])],
                    [],
                )
                return ast.copy_location(ast.Assign([ast.Name(node.name, ast.Store())], descriptor), node)
            def bind(local, key):
                descriptor = ast.Call(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "entry", ast.Load()),
                    [entry_symbol(key)],
                    [],
                )
                return ast.copy_location(ast.Assign([ast.Name(local, ast.Store())], descriptor), node)

            if "named_requests" in definition:
                return [bind(key, key) for key in definition["named_requests"]]
            return bind(node.name, definition["name"])

        def visit_Attribute(self, node):
            role = qualified_kind(node, kind)
            if isinstance(node.ctx, ast.Load) and role in RESOURCE_ROLES.values():
                _fail(module, node, "Resource constructors must be called directly in Host code")
            if isinstance(node.ctx, ast.Load) and role == "runtime.stats" and self.host_functions:
                # Program-wide diagnostic counters have no standalone C-API
                # snapshot yet. Preserve the optional Host method and report
                # that exact producer-only operation; calling it must fail
                # explicitly, without importing a frontend or inventing data.
                self.minimum_version = max(self.minimum_version, 9)
                self.producer_only.append(dict(module=module, operation=role, line=node.lineno,
                                               function=self.host_functions[-1]))
                return ast.copy_location(ast.Call(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "producer_type", ast.Load()),
                    [ast.Constant("ti." + role)], []), node)
            if isinstance(node.ctx, ast.Load) and role == "runtime.fault_snapshot":
                self.minimum_version = max(self.minimum_version, 87)
                self.runtime_requirements.add("fault_snapshot")
                return ast.copy_location(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "runtime_fault", ast.Load()), node)
            if isinstance(node.ctx, ast.Load) and role == "lang.util.to_numpy_type":
                self.minimum_version = max(self.minimum_version, 83)
                return ast.copy_location(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "numpy_type", ast.Load()), node
                )
            if isinstance(node.ctx, ast.Load) and role and role.startswith("ui."):
                from taichi_forge.ui import constants as ui_constants

                # Keyboard/mouse tokens are public strings, not device or UI
                # runtime objects. Retained Host code needs no frontend for them.
                value = vars(ui_constants).get(role.removeprefix("ui."))
                if type(value) is str:
                    return ast.copy_location(ast.Constant(value), node)
            role = qualified_kind(node, kind)
            if isinstance(node.ctx, ast.Load) and role in _PRODUCER_ALLOCATIONS:
                return self.producer_allocation(node, role)
            if isinstance(node.ctx, ast.Load) and role in _HOST_RESOURCE_TYPES:
                self.minimum_version = max(self.minimum_version, 18)
                return ast.copy_location(
                    ast.Call(
                        ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "resource_type", ast.Load()),
                        [ast.Constant(role)],
                        [],
                    ),
                    node,
                )
            if isinstance(node.ctx, ast.Load) and role in ("Layout.AOS", "Layout.SOA"):
                self.minimum_version = max(self.minimum_version, 18)
                return ast.copy_location(
                    ast.Call(
                        ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "layout", ast.Load()),
                        [ast.Constant(role.split(".")[-1])],
                        [],
                    ),
                    node,
                )
            if role == "lang.impl.get_runtime.prog" and isinstance(node.ctx, ast.Load):
                if not isinstance(node.value, ast.Call) or node.value.args or node.value.keywords:
                    _fail(module, node, "Runtime identity query takes no arguments")
                self.minimum_version = max(self.minimum_version, 9)
                return ast.copy_location(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "program", ast.Load()), node
                )
            if role in ("graph", "sync"):
                self.minimum_version = max(self.minimum_version, 9)
            if role == "aot.written_resources":
                self.minimum_version = max(self.minimum_version, 48)
                return ast.copy_location(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "written_resources", ast.Load()), node
                )
            # Window creation belongs to the frontend. Offscreen consumers
            # can use the rest of a package, but cannot construct its UI.
            if role in ("aot.Component", "aot.Module", "ui.Window", "ui.Gui", "ui.Canvas") and isinstance(node.ctx, ast.Load):
                self.minimum_version = max(self.minimum_version, 9)
                self.producer_only.append(dict(module=module, operation=role, line=node.lineno))
                return ast.copy_location(
                    ast.Call(
                        ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "producer_type", ast.Load()),
                        [ast.Constant("ti." + role)],
                        [],
                    ),
                    node,
                )
            if isinstance(node.ctx, ast.Load):
                if backend_query(node, kind):
                    return ast.copy_location(
                        ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "target", ast.Load()), node
                    )
                backend = backend_constant(node, kind)
                if backend is not None:
                    return ast.copy_location(
                        ast.Call(
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "arch", ast.Load()),
                            [ast.Constant(backend)],
                            [],
                        ),
                        node,
                    )
            if isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name):
                cls = namespace.get(node.value.id)
                if inspect.isclass(cls):
                    value = next((vars(base)[node.attr] for base in cls.__mro__ if node.attr in vars(base)), None)
                    if getattr(value, "_is_wrapped_kernel", False) or getattr(value, "_is_taichi_function", False):
                        _fail(module, node, "unbound numerical references require a qualified receiver binding")
            if (
                isinstance(node.ctx, ast.Load)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and numerical.get(f"{self.owner}.{node.attr}", {}).get("kind") in ("func", "real_func")
                and not numerical[f"{self.owner}.{node.attr}"].get("error_interface")
            ):
                _fail(module, node, "Host references a device-only helper")
            role = kind(node)
            if role == "algorithms":
                self.minimum_version = max(self.minimum_version, 61)
                self.uses_algorithms = True
            if role in ("hardware", "TaichiRuntimeError"):
                self.minimum_version = max(self.minimum_version, 97)
            if role in ("Format", "Texture"):
                self.minimum_version = max(self.minimum_version, 98)
            if isinstance(node.ctx, ast.Load) and kind(node.value) == "Format":
                from taichi_forge._lib import core as _ti_core
                if not hasattr(_ti_core.Format, node.attr):
                    _fail(module, node, "unknown image format")
                self.minimum_version = max(self.minimum_version, 98)
                return ast.copy_location(ast.Constant(node.attr), node)
            if qualified_kind(node, kind) in (
                "math.vec2",
                "math.vec3",
                "math.vec4",
                "math.mat2",
                "math.mat3",
                "math.mat4",
                "math.ivec2",
                "math.ivec3",
                "math.ivec4",
                "math.uvec2",
                "math.uvec3",
                "math.uvec4",
            ):
                self.minimum_version = max(self.minimum_version, 8)
                return ast.copy_location(type_expression(type_spec(resolve_type(node, namespace), builder)), node)
            if role is not None and role not in _DTYPES | _HOST_OPS:
                _fail(module, node, f"Host frontend operation {role!r} needs a Runtime projection")
            return self.generic_visit(node)

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load) and kind(node) in RESOURCE_ROLES:
                _fail(module, node, "Resource constructors must be called directly in Host code")
            if isinstance(node.ctx, ast.Load) and (
                (
                    numerical.get(node.id, {}).get("kind") in ("func", "real_func")
                    and not numerical[node.id].get("error_interface")
                )
                or node.id in imported_helpers
            ):
                _fail(module, node, "Host references a device-only helper")
            return node

        def visit_Subscript(self, node):
            if self.host_functions and isinstance(node.slice, ast.Constant) and node.slice.value is None:
                self.minimum_version = max(self.minimum_version, 18)
            return self.generic_visit(node)

        def visit_Call(self, node):
            if getattr(node, "_package_plan_extent", False):
                self.minimum_version = max(self.minimum_version, 105)
            if (qualified_kind(node.func, kind) in ("lang.misc.is_extension_supported", "is_extension_supported")
                    and len(node.args) == 2 and not node.keywords and backend_query(node.args[0], kind)
                    and qualified_kind(node.args[1], kind) == "extension.data64"):
                import taichi_forge as ti

                # The frontend extension is an architecture contract. Vulkan's
                # optional shader float64 capability has different semantics.
                supported = tuple(name for name in sorted(BACKEND_NAMES - {"cpu"})
                                  if ti.lang.misc.is_extension_supported(getattr(ti, name), ti.extension.data64))
                target = ast.Attribute(self.visit(node.args[0]), "name", ast.Load())
                return ast.copy_location(ast.Compare(target, [ast.In()], [ast.Constant(supported)]), node)
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in ("getattr", "hasattr")
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "algorithms"
                and kind(ast.Attribute(node.args[0], "algorithms", ast.Load())) == "algorithms"
            ):
                self.minimum_version = max(self.minimum_version, 61)
                self.uses_algorithms = True
            method = node.func.attr if isinstance(node.func, ast.Attribute) else None
            for item in binding_schemas.get(self.owner, {}).values():
                if method == "owner_reference" and item.get("reference_declaration") == [
                    getattr(node, "lineno", None),
                    getattr(node, "col_offset", None),
                ]:
                    self.minimum_version = max(self.minimum_version, 22)
                    return ast.copy_location(
                        ast.Call(
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "owner_reference", ast.Load()),
                            [
                                ast.Constant(module + "." + self.owner),
                                self.visit(node.func.value),
                                *(self.visit(arg) for arg in node.args),
                            ],
                            [ast.keyword(k.arg, self.visit(k.value)) for k in node.keywords],
                        ),
                        node,
                    )
            for item in binding_schemas.get(self.owner, {}).values():
                if method == "borrow" and item.get("borrow_declaration") == [
                    getattr(node, "lineno", None), getattr(node, "col_offset", None)
                ]:
                    self.minimum_version = max(
                        self.minimum_version,
                        (60 if item.get("optional_input") else 59) if item.get("external") else 20,
                    )
                    return ast.copy_location(
                        ast.Call(
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "borrow", ast.Load()),
                            [
                                ast.Constant(module + "." + self.owner),
                                self.visit(node.func.value),
                                *(self.visit(arg) for arg in node.args),
                            ],
                            [ast.keyword(k.arg, self.visit(k.value)) for k in node.keywords],
                        ),
                        node,
                    )
            for item in binding_schemas.get(self.owner, {}).values():
                if item.get("group_builder", {}).get("allocation") == [
                    getattr(node, "lineno", None),
                    getattr(node, "col_offset", None),
                ]:
                    self.minimum_version = max(self.minimum_version, 10)
                    return ast.copy_location(
                        ast.Call(
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "group_builder", ast.Load()),
                            [
                                ast.Name("self", ast.Load()),
                                ast.Constant(module + "." + self.owner),
                                ast.Constant(item["group"]),
                            ],
                            [],
                        ),
                        node,
                    )
            role = qualified_kind(node, kind)
            if role == "experimental.ndarray_view":
                if len(node.args) != 1 or node.keywords:
                    _fail(module, node, "Package ndarray_view currently requires one whole-storage input")
                self.minimum_version = max(self.minimum_version, 75)
                node.func = ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "ndarray_view", ast.Load())
                return self.generic_visit(node)
            if role in ("types.vector", "types.matrix"):
                self.minimum_version = max(self.minimum_version, 9)
                node.func = ast.Attribute(
                    ast.Name(_PREFIX + "runtime", ast.Load()), role.split(".")[-1] + "_type", ast.Load()
                )
                return self.generic_visit(node)
            if role == "types.struct" and self.host_functions:
                self.minimum_version = max(self.minimum_version, 35)
                node.func = ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "struct_type", ast.Load())
                return self.generic_visit(node)
            if qualified_kind(node, kind) in ("Vector", "Matrix"):
                self.minimum_version = max(self.minimum_version, 8)
                node.func = ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "tensor", ast.Load())
                return self.generic_visit(node)
            if qualified_kind(node, kind) == "experimental.ResourceScope":
                if (
                    len(node.args) == 1
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id == "self"
                    and (
                        getattr(node, "_package_scope_initializer", False)
                        or any(
                            [node.lineno, node.col_offset]
                            in item.get("scope_allocations", [item.get("scope_allocation")])
                            for item in binding_schemas.get(self.owner, {}).values()
                        )
                    )
                ):
                    # The normal scope forwards attributes to this same owner;
                    # declarations are projected separately at their source sites.
                    registration = getattr(node, "_package_child_registration", None)
                    if registration is not None:
                        self.minimum_version = max(self.minimum_version, 66)
                        return ast.copy_location(
                            ast.Call(
                                ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "child_scope", ast.Load()),
                                [*copy.deepcopy(registration), ast.Name("self", ast.Load())],
                                [],
                            ),
                            node,
                        )
                    return ast.copy_location(
                        ast.Call(
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "resource_scope", ast.Load()),
                            [ast.Name("self", ast.Load())],
                            [],
                        ),
                        node,
                    )
                _fail(module, node, "Package ResourceScope builder/initialization requires further support")
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Call)
                and isinstance(node.func.value.func, ast.Name)
                and node.func.value.func.id == "super"
                and numerical.get(f"{self.owner}.{node.func.attr}", {}).get("kind") in _DECORATORS
            ):
                _fail(module, node, "explicit super numerical calls require a qualified receiver binding")
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                _fail(module, node, "builtin dynamic import requires an explicit importlib boundary")
            if qualified_kind(node, kind) in ("types.vector", "types.matrix", "types.struct", "types.ndarray"):
                try:
                    spec = type_spec(resolve_type(node, namespace, allow_ndarray=True), builder)
                except (KeyError, TypeError, ValueError) as error:
                    _fail(module, node, f"Host type declaration requires fixed types: {error}")
                if spec["kind"] == "ndarray_annotation":
                    self.minimum_version = max(self.minimum_version, 7)
                elif spec["kind"] == "tensor":
                    self.minimum_version = max(self.minimum_version, 8)
                return ast.copy_location(type_expression(spec), node)
            if kind(node) in _DTYPES:
                _fail(module, node, "Host scalar casts require further Runtime projection support")
            return self.generic_visit(node)

        def visit_Expr(self, node):
            aliases = getattr(node, "_package_alias_mapping", None)
            if aliases is not None:
                self.minimum_version = max(self.minimum_version, 36)
                source, expected = aliases
                return ast.copy_location(ast.Expr(ast.Call(
                    ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "check_alias_mapping", ast.Load()),
                    [self.visit(source), ast.Constant(expected)], [],
                )), node)
            constant = next(
                (
                    item
                    for item in binding_schemas.get(self.owner, {}).values()
                    if item.get("constant_declaration") == [node.lineno, node.col_offset]
                ),
                None,
            )
            if constant is not None:
                # Keep the ordinary declaration's position and attribute read.
                name = node.value.args[0].value
                self.minimum_version = max(self.minimum_version, 30)
                return ast.copy_location(
                    ast.Expr(
                        ast.Call(
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "declare_constant", ast.Load()),
                            [ast.Name("self", ast.Load()), ast.Constant(name)],
                            [],
                        )
                    ),
                    node,
                )
            declaration = next(
                (
                    (name, item)
                    for name, item in binding_schemas.get(self.owner, {}).items()
                    if item.get("value_declaration") == [node.lineno, node.col_offset]
                ),
                None,
            )
            if declaration is not None:
                name, item = declaration
                element = item.get("element")
                if element is None:
                    element = type_spec(resolve_type(item["type_node"], namespace), builder)
                return ast.copy_location(
                    ast.Expr(
                        ast.Call(
                            ast.Attribute(ast.Name(_PREFIX + "runtime", ast.Load()), "declare_value", ast.Load()),
                            [
                                ast.Name("self", ast.Load()),
                                ast.Constant(name),
                                ast.parse(repr(element), mode="eval").body,
                                ast.parse(repr(item.get("path", [name])), mode="eval").body,
                            ],
                            [],
                        )
                    ),
                    node,
                )
            return self.generic_visit(node)

    try:
        projector = Project()
        # Numerical bodies become descriptors (or disappear) in visit_FunctionDef.
        # Do not clone their potentially large IR syntax just to discard it. Walk
        # only retained scopes, using the same definition locations as projection;
        # error interfaces and normalized Host preparations still need their bodies.
        memo = {}
        pending = [tree] if definitions_at else []
        while pending:
            node = pending.pop()
            definition = (
                definitions_at.get((node.lineno, node.col_offset))
                if isinstance(node, ast.FunctionDef) else None
            )
            if (
                definition is not None and not definition.get("error_interface")
                and getattr(node, "_package_free_preparation", None) is None
            ):
                memo[id(node.body)] = []
            else:
                pending.extend(ast.iter_child_nodes(node))
        # Module-level analysis tables are read from the producer tree above;
        # only syntax and annotations on retained child nodes enter the Host copy.
        host_tree = ast.Module(body=tree.body, type_ignores=tree.type_ignores)
        host_tree = copy.deepcopy(host_tree, memo)
        memo.clear()
        if getattr(builder, "_arch", None) is not None and not getattr(tree, "_package_portable", False):
            # Select ordinary Host backend branches only after discovering
            # typed numerical call tuples. Changing that discovery syntax can
            # lose receiver provenance for Host-selected Kernel references.
            select_target_branches(host_tree, kind, builder._arch.name, module, _fail, include_host=True)
        # Host projection follows the same proven TYPE_CHECKING guards
        # as source discovery. Keep annotation imports in the producer AST.
        from taichi_forge.tools._host_inventory import _inactive_type_checking_suites

        for statement, arm in _inactive_type_checking_suites(host_tree).items():
            setattr(statement, arm, [ast.copy_location(ast.Pass(), statement)] if arm == "body" else [])
        projected = projector.visit(host_tree)
        factory_definitions = {fact["definition"] for fact in tree._package_factory_declarations}

        class DeclarationImports(ast.NodeTransformer):
            def visit_ImportFrom(self, node):
                retained = []
                for alias in node.names:
                    local = alias.asname or alias.name
                    value = namespace.get(local)
                    definition = (value.__module__ + "." + value.__qualname__) if inspect.isfunction(value) else None
                    if local in loaded_names or definition not in factory_definitions:
                        retained.append(alias)
                node.names = retained
                return node if retained else None

        if factory_definitions:
            loaded_names = {n.id for n in ast.walk(projected) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            projected = DeclarationImports().visit(projected)
        # Preserve future-import placement and the original module docstring.
        position = 0
        for node in projected.body:
            if (isinstance(node, ast.ImportFrom) and node.module == "__future__") or (
                isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
            ):
                position += 1
            else:
                break
        projected.body[position:position] = ast.parse(
            f"from taichi_forge_runtime.aot._package import bind_module as {_PREFIX}bind\n"
            f"{_PREFIX}runtime = {_PREFIX}bind(__name__)\n"
        ).body + list(projector.field_dimensions.helpers.values())
        ast.fix_missing_locations(projected)
        if deferred_entries is not None:
            source = ProjectedHost(module, projected, deferred_entries, projector.uses_algorithms, source_index)
        else:
            compile(projected, f"<projected-host:{module}>", "exec")
            source = ast.unparse(projected) + "\n"
        return (source, projector.minimum_version,
                projector.producer_only, sorted(projector.runtime_requirements))
    finally:
        # Local transformer classes form cycles (including their MRO). Their
        # method closures must not pin the complete declaration/owner graph or
        # native builder until a later full GC, including on projection failure.
        # Only drop our references; caller-owned schemas and resources stay intact.
        tree = definitions = definitions_at = numerical = None
        owners = context_schemas = binding_schemas = input_families = None
        namespace = builder = host_contexts = construction_schema = entries = deferred_entries = None


def _package_source_inputs(package, arch, source_root, *, build_cache=None, discovery_roots=None, tail_proof=None):
    import taichi_forge as ti

    packages = package_roots(package, source_root) if discovery_roots is None else ()
    if arch is not None:
        from taichi_forge.lang import impl

        targets = {"cpu": ti.cpu, "x64": ti.x64, "arm64": ti.arm64, "cuda": ti.cuda, "vulkan": ti.vulkan}
        selected = targets.get(arch) if isinstance(arch, str) else arch
        if selected not in (ti.cpu, ti.cuda, ti.vulkan):
            raise ValueError("Package arch must be the native CPU (cpu, x64 or arm64), cuda or vulkan")
        if impl.get_runtime().prog is None:
            ti.init(arch=selected, enable_fallback=False)
        elif impl.current_cfg().arch != selected:
            raise ValueError(
                "Package arch differs from the live JIT Runtime; initialize the chosen backend in a fresh process"
            )

    snapshots = {}
    if discovery_roots is None:
        paths, namespaces, dependency_report = collect_sources(packages, source_root, source_snapshots=snapshots,
                                                              build_cache=build_cache)
    else:
        from ._package_export.sources.discovery import application_sources

        # Both import phases use the complete inventory, independent of
        # which modules were explicitly named as discovery starts.
        paths, namespaces, dependency_report = application_sources(
            discovery_roots, source_root, source_snapshots=snapshots, build_cache=build_cache)
    program = ti.lang.impl.get_runtime().prog
    if program is None:
        raise PackageExportError("Initialize the Runtime or select an export backend")
    target_arch = ti.lang.impl.current_cfg().arch
    application_modules = set(paths) | set(namespaces) if source_root is not None else None
    source_files, imported_modules, syntax = [], {}, {}
    selected_modules = {item.__name__: item for item in packages}
    order = list(paths)
    tail = {}
    if discovery_roots is not None:
        from ._package_export.sources.discovery import declaration_tail, independent_declarations

        tail = declaration_tail(source_root, dependency_report)
        order.sort(key=tail.__contains__)
    for name in order:
        path, relative = paths[name]
        if name in snapshots:
            text, syntax[name] = snapshots.pop(name)
        else:
            text = path.read_text(encoding="utf8")
        observe = tail_proof is not None and name in tail
        if observe:
            independent = independent_declarations(name, tail[name])
            before = set(sys.modules)
        imported = selected_modules[name] if name in selected_modules else importlib.import_module(name)
        if observe:
            # Dynamic imports can bypass the static graph. A leaf cannot be
            # cut off if it initialized early or brought in another module.
            if independent and sys.modules.keys() - before == {name}:
                tail_proof.append(name)
            else:
                tail_proof.clear()
        if ti.lang.impl.get_runtime().prog is not program or ti.lang.impl.current_cfg().arch != target_arch:
            raise PackageExportError(f"Module import changed the selected export Runtime: {name}")
        if Path(imported.__file__).resolve() != path:
            raise PackageExportError(f"Module origin differs from scanned source: {name}")
        imported_modules[name] = imported
        source_files.append((name, path, relative, text))
    if discovery_roots is not None:
        source_files.sort(key=lambda row: row[0])
        imported_modules = {name: imported_modules[name] for name in paths}
        packages = tuple(imported_modules[name] for name, _ in discovery_roots)
    return source_files, namespaces, dependency_report, application_modules, imported_modules, target_arch, packages, syntax


def _preflight_package(package, *, arch=None, source_root=None, inputs=None, build_cache=None, portable=False,
                       preflight_cache=None, template_calls=None, host_queries=None, selected_modules=None):
    if preflight_cache is None and build_cache is not None:
        preflight_cache = build_cache.directory
    if inputs is None:
        inputs = _package_source_inputs(package, arch, source_root, build_cache=preflight_cache)
    # A recording graph can follow a device helper while proving resource
    # dependencies. Only unobserved formulas may skip that query on an edit.
    consulted = set() if portable and build_cache is not None and host_queries is None else None
    with reuse_factory_sources(preflight_cache), reuse_declaration_syntax(host_queries, consulted):
        result = _resolve_declarations(inputs, build_cache, portable, template_calls, selected_modules)
    if consulted is not None:
        build_cache.inventory_functions = {id(fn) for fn in consulted}
    return result


def _resolve_declarations(inputs, build_cache, portable, template_calls=None, selected_modules=None):
    """Resolve declarations once the current sources and imported bindings are known."""
    source_files, namespaces, dependency_report, application_modules, imported_modules, target_arch, packages, syntax = inputs
    sources, failures = [], []
    for name, path, relative, text in source_files:
        imported = imported_modules[name]
        try:
            tree = syntax.pop(name, None)
            named = getattr(tree, "_named_exports", None)
            tree, kind, owners, definitions = _analyze(name, text, vars(imported), None if portable else target_arch.name,
                                                      defer_owners=True, build_cache=build_cache if named is None else None,
                                                      tree=tree)
            if named is not None:
                # The independent numerical library has no application Host body.
                tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
                kernels = {d["name"]: d for d in definitions if d["kind"] == "kernel" and not d["error_interface"]}
                if kernels.keys() != named.keys():
                    raise PackageExportError(f"{name}: named selection requires ordinary free kernels")
                for target, requests in named.items():
                    kernels[target].update(named_requests=requests, function_templates=tuple(next(iter(requests.values()))))
        except PackageExportError as error:
            failures.append(str(error))
            continue
        sources.append((name, path, relative, text, tree, kind, owners, definitions))
    if failures:
        signatures = _signature_failures(sources, imported_modules, templates_resolved=False)
        if signatures:
            failures.append("Entry signatures:\n" + "\n".join(signatures))
        raise PackageExportError("Package declaration preflight failed:\n" + "\n".join(failures))
    from ._package_export.owners.contexts import HostContexts
    from ._package_export.sources.factories import _source_value

    host_contexts = HostContexts(imported_modules)
    for name, _, _, _, tree, *_ in sources:
        if not tree._package_resource_contexts:
            continue
        for node in ast.walk(tree):
            recipe = getattr(node, "_package_resource_context", None)
            if recipe is not None:
                function = _source_value(node.items[0].context_expr.func, vars(imported_modules[name]))
                host_contexts.add(function, recipe)
    # Resolve preparation declarations with the complete owner hierarchy. The
    # local declaration pass describes construction only; neither pass executes
    # Host preparation or infers its contract from a sample model.
    from ._package_export.owners.preparations import declaration_dependencies, preparation_candidates

    try:
        candidates = preparation_candidates(sources, imported_modules)
        preparation_projections = {}
        preparation_dependencies = declaration_dependencies(sources, imported_modules, _fail, candidates,
                                                          preparation_projections)
    except ValueError as error:
        raise PackageExportError(str(error)) from error

    def complete_owner_schema(module, node, kind, namespace, **kwargs):
        cls = kwargs.get("owner_class") or namespace.get(node.name)
        dependencies = preparation_dependencies.get(cls, {})
        return _owner_schema(
            module,
            node,
            kind,
            namespace,
            include_preparation=True,
            external_dependencies=dependencies,
            **kwargs,
        )

    resolve_owners(
        sources,
        imported_modules,
        complete_owner_schema,
        _fail,
    )
    from ._package_export.owners.owner_sequences import resolve_sequences

    resolve_sequences(sources, imported_modules)
    from ._package_export.owners.inputs import resolve_inputs

    resolve_inputs(sources, imported_modules, partial=True, selected_modules=selected_modules)
    from ._package_export.owners.preparations import resolve as resolve_preparations

    try:
        resolve_preparations(
            sources,
            imported_modules,
            complete_owner_schema,
            _fail,
            host_contexts,
            candidates,
            preparation_projections,
        )
    except ValueError as error:
        raise PackageExportError(str(error)) from error
    resolve_inputs(sources, imported_modules, selected_modules=selected_modules)
    input_contexts = {
        name + "." + base: [variant["owner"] for variant in variants]
        for name, _, _, _, tree, *_ in sources
        for base, variants in getattr(tree, "_package_input_families", {}).items()
    }
    for name, _, _, _, tree, _, schemas, _ in sources:
        # Inherited methods still have one Python definition. Their receivers
        # must use the same concrete identities as the projected owner schemas.
        for attribute in ("_package_construction_owners", "_package_preparation_owners"):
            receivers = getattr(tree, attribute, {})
            for method, declared in receivers.items():
                receivers[method] = {concrete for key in declared for concrete in input_contexts.get(key, (key,))}
        for owner, schema in schemas.items():
            for member, declaration in schema.items():
                relation = declaration.get("sequence_dimension")
                if relation and schema.get(relation["sequence"], {}).get("scope_allocations"):
                    _fail(
                        name, tree,
                        f"Cannot rebind {owner}.{relation['sequence']} because it determines dimension {member}",
                    )
                if declaration["kind"] == "host_owner_sequence":
                    concrete = {child["owner_type"] for child in declaration["constructors"]}
                    for declared in declaration.get("owner_types", ()):
                        concrete.update(input_contexts.get(declared, (declared,)))
                    declaration["owner_types"] = sorted(concrete)
                if declaration.get("initial_owner_absence"):
                    _fail(name, tree, "Initial absent owner requires a typed optional preparation binding: "
                          + owner + "." + member)
    from ._package_export.owners.function_inputs import discover as discover_function_inputs

    try:
        function_inputs, input_failures = discover_function_inputs(
            sources, imported_modules, template_calls=template_calls)
    except ValueError as error:
        raise PackageExportError(str(error)) from error
    signatures = input_failures + _signature_failures(sources, imported_modules)
    if signatures:
        raise PackageExportError("Package entry signature preflight failed:\n" + "\n".join(signatures))
    from ._package_export.resources.field_like import resolve_field_likes

    resolve_field_likes(sources, imported_modules)
    from ._package_export.sources.closures import calls as closure_calls

    factory_calls = closure_calls(sources, imported_modules, _fail)
    from ._package_export.sources.host_composition import mark_host_compositions

    mark_host_compositions(sources, function_inputs, factory_calls)
    return (
        sources, namespaces, dependency_report, application_modules, imported_modules,
        host_contexts, function_inputs, factory_calls, target_arch, packages,
    )


def check_package(package, *, arch=None, source_root=None, build_cache=None):
    """Check package declarations without compiling kernels or writing artifacts.

    Accepts one module or multiple roots under a common ``source_root``.
    Uses the exporter's source discovery and declaration resolution. With a
    source root, an optional external build_cache reuses per-module import
    scans. The cache also indexes resource factory references for live lookup.
    Normal imports and backend initialization still occur. Raises
    PackageExportError for unsupported declarations; successful inspection does
    not qualify device compilation, Host projection or numerical execution.
    """
    sources, namespaces, dependencies, _, _, _, inputs, factories, target, packages = _preflight_package(
        package, arch=arch, source_root=source_root, preflight_cache=build_cache
    )
    modules = {}
    for name, path, relative, text, tree, kind, owners, definitions in sources:
        records = []
        for definition in definitions:
            records.append(
                dict(
                    name=name + "." + definition["name"],
                    kind=definition["kind"], line=definition["node"].lineno,
                    requires_owner=bool(definition.get("requires_owner")),
                    free_template=bool(definition.get("free_template")),
                    error_interface=bool(definition.get("error_interface")),
                    closure_definition=bool(definition.get("closure_definition")),
                )
            )
        modules[name] = dict(
            source=str(path), relative=relative.as_posix(),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            definitions=records, owners=sorted(owners),
            types=[
                dict(name=name + "." + node.name, kind=kind(decorator), line=node.lineno)
                for node in tree.body if isinstance(node, ast.ClassDef)
                for decorator in node.decorator_list if kind(decorator) in ("dataclass", "data_oriented")
            ],
            declarations=tree._package_factory_declarations,
            target_selections=tree._package_target_selections,
        )
    return dict(
        kind="forge_package_preflight", version=1, module_root=packages[0].__name__,
        module_roots=[item.__name__ for item in packages],
        target=target.name, declaration_check="passed", compilation="not_run",
        host_projection="not_run", consumption="not_run", modules=modules,
        namespaces=list(namespaces), dependencies=dependencies,
        function_inputs={name: sorted({call["definition"] for call in calls}) for name, calls in inputs.items()},
        closure_inputs={name: sorted({attribute for attribute, _, _ in calls}) for name, calls in factories.items()},
    )


def _publish_package(staging, output):
    # Windows scanners can briefly deny directory renames after large writes.
    # Keep publication atomic; never fall back to copying into a visible output.
    for delay in (0.0, 0.1, 0.2, 0.4, 0.8, 1.6):
        if delay:
            time.sleep(delay)
        try:
            staging.rename(output)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or delay == 1.6:
                raise PackageExportError(
                    f"Package is complete but could not be published to {output}: {error}. "
                    f"The complete package is preserved at {staging}; move that directory "
                    "after resolving the destination or filesystem lock, without rebuilding."
                ) from error


def export_package(package, output, *, arch=None, caps=None, source_root=None, artifact_format=None,
                   build_cache=True, files_only=False, distribution=None):
    """Export decorated definitions without executing a model to discover coverage.

    ``check_package`` runs this same declaration phase without compilation.
    Multiple roots share one compiler and source closure, not separate exports.
    For a target-specific package, select one ``arch`` or use the active backend.
    An explicit target initializes a cold Runtime or must match the active backend.
    With ``artifact_format="unified-bitcode-library"``, produce one portable LLVM
    library. The directory stores an indexed descriptor and objects. The
    returned mapping is a logical manifest with the complete file inventory.
    Omitting ``arch`` allows x64, CUDA and Vulkan consumers. One arch
    or a list restricts the allowed consumers. Prepare resolves supported device
    predicates and compiles the executable on the consuming backend.
    A completed package is retained at the reported staging path if publication fails.
    CPU/CUDA bitcode and Vulkan SPIR-V retain eligible typed helper calls for
    consumer specialization and backend inlining. x64 packages default to
    ``x64-bitcode-library`` to share compatible bitcode units across entry points.
    CUDA accepts ``cuda-bitcode-library``. ``x64-bitcode``, ``arm64-bitcode``
    and ``cuda-bitcode`` keep self-contained roots. ``cuda-ptx``, ``cuda-cubin``
    and ``vulkan-spirv`` select the corresponding device code. Qualified names
    must match the export backend. Legacy bc/bc-library/unified-bc-library/ptx/cubin
    remain accepted and share archive identifiers and cache keys with the new names.
    Vulkan Host code can load compiled shader assets with
    ``from pkgutil import get_data`` and ``get_data(__package__, "path/to/shader.spv")``.
    Literal package-relative paths are included in the export and its cache identity.
    Supported formats reuse the configured offline cache by default. An explicit
    ``build_cache=directory`` selects a producer workspace; ``build_cache=None``
    disables the package result cache for this request.
    Unchanged source-driven builds reuse the previous complete package before
    declaration analysis. Unified exports with a source_root automatically use
    the last published output for local edits. Include every source input under
    that root, or pass FrozenBuildCache.for_unified with additional inputs for
    a custom build recipe. Keep the cache and output outside the source tree.
    With CPU or Vulkan offline caching, free scalar kernels and
    owner-bound entries with matching source, bindings and resource contracts
    can reuse their compiled objects before capture after a local edit.
    Keep the referenced output for full-package
    hits. A missing optional object takes the ordinary compile path.
    For unified applications, ``distribution`` may declare a stable dotted
    ``name``, a ``default`` public name and ``exports`` listing discovered Host
    modules or mapping aliases to those names. The positional modules then control
    discovery only. Without this option existing imports and defaults remain.
    Set ``files_only=True`` to return the targets, module roots and file inventory
    used for distribution. The output directory always contains the full package.
    Device exports store an indexed directory when it reduces delivery size.
    Copy the full inventory, including catalog and section files when present.
    The returned manifest keeps the logical device entries in either layout.
    """
    from ._package_export.compilation.compiler import PackageCompilation
    from ._artifact_format import normalize_artifact_format

    requested_format = artifact_format
    artifact_format = normalize_artifact_format(artifact_format)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if source_root is not None and output.is_relative_to(Path(source_root).resolve()):
        raise ValueError("Package output must be outside its application source root")
    if build_cache is True:
        from ._package_export.compilation.build_cache import default_cache_directory

        build_cache = default_cache_directory(package, source_root, arch, artifact_format, distribution=distribution)
    elif build_cache is False:
        build_cache = None
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_build._frozen import manifest_for_files

    frozen = isinstance(build_cache, FrozenBuildCache)
    if distribution is not None and (artifact_format != "unified-bc-library" or source_root is None):
        raise ValueError("A distribution requires unified-bitcode-library and source_root")
    if frozen and artifact_format != "unified-bc-library":
        raise ValueError("A frozen producer recipe requires unified-bitcode-library (legacy: unified-bc-library)")
    directory = build_cache.producer_cache if frozen else build_cache
    if directory is not None and Path(directory).resolve().is_relative_to(output):
        raise ValueError("Build cache index must be outside the package output")
    if artifact_format == "unified-bc-library":
        from ._unified_package import export_library

        from taichi_forge_build._indexed import export_result

        descriptor = export_library(package, output, arch, caps, source_root, build_cache,
                                    files_only=files_only, distribution=distribution)
        return export_result(output, descriptor, files_only=files_only)
    from taichi_forge_build._build_log import build_log

    log = build_log("producer")
    if log:
        log.stage("discover sources and check package cache")
    inputs = _package_source_inputs(package, arch, source_root, build_cache=build_cache)
    source_files, _, dependencies, _, imported_modules, target_arch, packages, syntax = inputs
    normalize_artifact_format(requested_format, arch=target_arch)
    if artifact_format is None and target_arch.name == "x64":
        artifact_format = "bc-library"
    assets = shader_assets(source_files, imported_modules, syntax) if target_arch.name == "vulkan" else {}
    cache = None
    if build_cache is not None:
        from ._package_export.compilation.build_cache import PackageBuildCache

        cache = PackageBuildCache(build_cache, source_files, imported_modules, packages, caps, artifact_format,
                                  discovery=dependencies, assets=assets)
        cached = cache.reuse(output, _publish_package)
        if cached is not None:
            cache.record(output)
            if log:
                log.write("up to date (whole package reused)")
                log.finish()
            return manifest_for_files(cached) if files_only else cached
    if log:
        mode = "incremental attempt" if cache and cache.previous else "cold"
        log.stage(f"{mode}: resolve declarations")
    declarations = _preflight_package(package, inputs=inputs, build_cache=cache)
    del inputs, source_files, imported_modules
    with PackageCompilation() as compilation:
        result = _export_package(output, declarations, source_root, caps, artifact_format, compilation, cache, assets,
                                 log=log)
    if log:
        if cache and cache.capture_object_attempts:
            log.write(f"restored native capture objects: {cache.capture_object_hits}/{cache.capture_object_attempts}")
        log.finish()
    return manifest_for_files(result) if files_only else result


def _source_version(tree, kind, schemas, definitions, application):
    """Minimum package version implied by this source before lowering."""
    if getattr(tree, "_package_construction_owners", None):
        return 68
    if getattr(tree, "_package_preparation_owners", None):
        return 62
    if getattr(tree, "_package_input_families", None):
        return 43
    if tree._package_target_selections or any(
        backend_query(node, kind) or backend_constant(node, kind) is not None for node in ast.walk(tree)
    ):
        return 6
    if any("value_declaration" in item or ("scope_allocation" in item and item["kind"] != "value")
           for schema in schemas.values() for item in schema.values()):
        return 5
    if any(row.get("inherited") or row.get("requires_owner") for row in definitions):
        return 3
    return 2 if application else 1


def _export_package(output, declarations, source_root, caps, artifact_format, compilation, cache, assets,
                    *, projection=None, numerical_slice=None, log=None, explicit_publication=False, retry_writer=None):
    import taichi_forge as ti
    from taichi_forge.aot._component import Component
    from taichi_forge_runtime._static_values import static_key, read_static_key
    from ._package_export.compilation.variants import compile_owner_variants, compile_static_variants, family_domain
    from ._package_export.owners.input_families import source_class
    from taichi_forge.aot.module import Module
    from taichi_forge.types.ndarray_type import NdarrayType
    from taichi_forge.lang.matrix import MatrixType
    from taichi_forge.lang.struct import StructType
    from ._package_export.sources.closures import materialize as materialize_closure

    (
        sources, namespaces, dependency_report, application_modules, imported_modules,
        host_contexts, function_inputs, factory_calls, target_arch, packages,
    ) = declarations
    package = packages[0]
    if log:
        log.stage("prepare owners and project Host code")
    module = Module(caps=caps, artifact_format=artifact_format)
    if projection is not None:
        module._aot_builder._set_unified_build_directory(str(projection.directory.parent / "bodies"), cache is not None)
    portable_ir = module._arch == ti.vulkan or (
        module._arch in (ti.cpu, ti.cuda) and artifact_format in (None, "bc", "bc-library", "unified-bc-library")
    )
    if artifact_format == "unified-bc-library":
        compilation.array_descriptor_arguments = True
    compilation.attach(module, function_library=portable_ir)
    if cache is not None and cache.objects_enabled:
        compilation.capture_cache = cache
        if compilation.portable:
            module._package_storage_cache = cache
    from ._package_export.owners.owner_graph import OwnerGraph, owner_bindings, layout_owner

    owner_graph = OwnerGraph(sources, imported_modules, module, field_trees=compilation.field_trees,
                             build_cache=cache, function_inputs=function_inputs)
    # Configuration classification belongs to the definition producer, not
    # the CUDA function-library storage format. All specialization-capable IR
    # routes must project the same numeric predicates and query resources
    # before exploring their finite domain.
    if portable_ir:
        from ._package_export.compilation.static import StaticPreparation

        compilation.static_preparation = StaticPreparation(
            sources, method_implementations=owner_graph.method_implementations,
            portable=compilation.portable, imported_modules=imported_modules)
    manifest = dict(
        version=1,
        kind="forge_definition_package_prototype",
        artifact_format=artifact_format or "default",
        target="unified-llvm" if artifact_format == "unified-bc-library" else module._arch.name,
        target_capabilities=list(caps or ()),
        module_root=package.__name__,
        module_roots=[item.__name__ for item in packages],
        discovery=("named_numerical_exports" if any(hasattr(row[4], "_named_exports") for row in sources)
                   else "all_decorated_definitions"),
        entries={},
        entry_families={},
        closure_entries={},
        files={},
        sources={},
        owners={},
        field_groups={},
        producer_only=[],
        declaration_factories=[
            fact for _, _, _, _, tree, _, _, _ in sources for fact in tree._package_factory_declarations
        ],
        target_selections={
            name: tree._package_target_selections
            for name, _, _, _, tree, _, _, _ in sources
            if tree._package_target_selections
        },
        owner_templates=[
            name + "." + definition["name"]
            for name, _, _, _, _, _, _, definitions in sources
            for definition in definitions
            if definition.get("requires_owner")
            and not definition.get("closure_definition")
            and definition["kind"] in ("kernel", "pyfunc")
            and not definition.get("error_interface")
        ],
        input_families={
            name + "." + base: variants
            for name, _, _, _, tree, *_ in sources
            for base, variants in getattr(tree, "_package_input_families", {}).items()
        },
        preparation_owners={
            name + "." + base: sorted(receivers)
            for name, _, _, _, tree, *_ in sources
            for base, receivers in getattr(tree, "_package_preparation_owners", {}).items()
        },
        construction_owners={
            name + "." + base: sorted(receivers)
            for name, _, _, _, tree, *_ in sources
            for base, receivers in getattr(tree, "_package_construction_owners", {}).items()
        },
        error_interfaces=[
            name + "." + definition["name"]
            for name, _, _, _, _, _, _, definitions in sources
            for definition in definitions
            if definition.get("error_interface")
        ],
    )
    payloads = assets.copy()
    if artifact_format == "unified-bc-library":
        # A target-neutral body may still have different source-level
        # implementations selected by ti.static or a hardware provider.
        manifest["frontend_target"] = module._arch.name
    # A numerical slice can discard source declarations. Capture their
    # requirements before selection, then account for generated records
    # in the same scope as their source digest.
    versions = {name: _source_version(tree, kind, schemas, definitions, source_root is not None)
                for name, _, _, _, tree, kind, schemas, definitions in sources}
    if source_root is not None:
        manifest.update(
            application_modules=sorted(application_modules),
            entry_module=package.__name__,
            dependencies=dependency_report,
        )
        payloads["host/__init__.py"] = b""
        # Namespace parents remain namespaces; no application initializer is
        # invented or removed. Real initializers are ordinary scanned sources.
    device_functions = {
        name + "." + definition["name"]
        for name, _, _, _, _, _, _, definitions in sources
        for definition in definitions
        if definition["kind"] in ("func", "real_func") and not definition.get("error_interface")
    }
    # Project retained Host code once, before spending time on numerical
    # compilation. Only final entry symbols depend on compiled identities.
    # Projection reads declaration schemas; it must not create layout witnesses
    # or retain all numerical owners merely to prepare the Host half of a package.
    export_roots = manifest["module_roots"]
    if numerical_slice is not None:
        # A module selected for recompilation can be a private dependency.
        # Only the original public roots determine its hybrid import role.
        export_roots = numerical_slice.package_roots or export_roots
        if numerical_slice.context_imports and not numerical_slice.replay:
            host_contexts.retain_imports(numerical_slice.context_imports, sources)
        # Resolve guards, inherited owners and function input declarations
        # against the full package before selecting numerical work.
        sources = numerical_slice.select_sources(sources, function_inputs, factory_calls, owner_graph)
    host_projections, host_failures = {}, []
    with host_source_index(cache.directory if cache is not None else None) as source_index:
        for name, _, relative, _, tree, kind, schemas, definitions in sources:
            if numerical_slice is not None and numerical_slice.replay:
                host_projections[name] = numerical_slice.previous_host(name, relative)
                continue
            imported = imported_modules[name]
            try:
                host_projections[name] = _host_projection(
                    name, tree, kind, schemas, definitions, None, package.__name__, device_functions,
                    hasattr(imported, "__path__"), vars(imported), module, application_modules,
                    frozenset(manifest["error_interfaces"]), host_contexts,
                    lambda identity: owner_graph.definitions[identity][2], source_index,
                )
            except PackageExportError as error:
                host_failures.append(str(error))
    if host_failures:
        raise PackageExportError("Package Host projection failed before numerical compilation:\n"
                                 + "\n".join(host_failures))
    if compilation.portable and cache is not None and source_root and numerical_slice is None:
        from ._package_export.compilation.declaration_replay import record_sources, register_formulas

        cache.resolved_sources = record_sources(sources, host_projections, function_inputs, factory_calls,
                                                imported_modules, getattr(cache, "inventory_functions", None))
        register_formulas(cache, cache.resolved_sources)
    from ._primitive_exports import export_host_unique_recipes
    export_host_unique_recipes(module, sources, host_projections)
    if log:
        log.stage("build numerical entries and resource contracts")
    shared_entries, pyfunc_kernels, closure_kernels = {}, {}, {}
    projected_reads = {}
    # Only completed storage records enter the optional indexed slot pool.
    # Code identity, binding checks and layout selection remain independent.
    capture_slots = getattr(projection, "capture_slots", None)
    factory_modules = {fact["definition"].rpartition(".")[0] for fact in manifest["declaration_factories"]}
    for source_index, (name, source_path, relative, text, tree, kind, schemas, definitions) in enumerate(sources):
        manifest["version"] = versions[name]
        imported = imported_modules[name]
        if any(getattr(node, "_package_inherited_resource_dependencies", False) for node in tree.body):
            manifest["version"] = max(67, manifest["version"])
        owners = {}
        environments = {}
        compilation_schemas = {}

        entries = {}
        compiled_definitions = []
        input_methods = {}
        input_families = getattr(tree, "_package_input_families", {})
        inherited_templates = set()
        for definition in definitions:
            if definition.get("free_template"):
                if definition.get("inherited"):
                    inherited_templates.add((definition["owner"], definition["function_identity"]))
                continue
            if "named_requests" in definition:
                for key, args in definition["named_requests"].items():
                    compiled_definitions.append(dict(definition, name=key, bound_values=args,
                                                     function_identity=name + "." + definition["name"]))
                continue
            variants = input_families.get(definition["owner"])
            if variants:
                # Remember each source method's concrete names when expanding
                # receivers. Only their final symbols depend on code generation.
                methods = input_methods[definition["name"]] = {}
                for variant in variants:
                    context = variant["owner"].rpartition(".")[2]
                    method = context + definition["name"][len(definition["owner"]):]
                    methods[variant["owner"]] = method
                    compiled_definitions.append({**definition, "owner": context, "name": method})
            else:
                compiled_definitions.append(definition)
        function_definitions = set()
        for class_name in schemas:
            for call in function_inputs.get(name + "." + class_name, ()):
                call_owner = class_name
                try:
                    input_fields = {
                        key: (owner_graph.input_field_type(value["owner_type"], value["path"])
                              if "owner_type" in value else value)
                        for key, value in call["field_inputs"].items()
                    }
                except ValueError as error:
                    _fail(name, call["node"], str(error))
                if call["owner_inputs"]:
                    call_owner = "__call_" + hashlib.sha256(
                        json.dumps([call["owner_inputs"], input_fields], sort_keys=True).encode()).hexdigest()
                    owner_graph.register_call_context(name + "." + call_owner, call["owner_inputs"], input_fields,
                                                      call["node"], call["resources"].values())
                    manifest["owners"][name + "." + call_owner] = {
                        **{"_arg_" + key: dict(kind="owner_input", owner_type=value)
                           for key, value in call["owner_inputs"].items()},
                        **{"_arg_" + key: dict(kind="ndarray", **value) for key, value in input_fields.items()},
                    }
                    manifest["version"] = max(92 if input_fields else 91, manifest["version"])
                function_name = call_owner + ".__function_" + hashlib.sha256(
                    json.dumps([call["definition"], call["templates"], call["resources"]], sort_keys=True).encode()
                ).hexdigest()
                if function_name in function_definitions:
                    continue  # Equal typed ports do not compile once per upstream owner path.
                function_definitions.add(function_name)
                compiled_definitions.append(
                    dict(
                        owner=call_owner,
                        node=call["node"],
                        kind="kernel",
                        name=function_name,
                        # Template expansion replaces the method definition. Preserve
                        # the concrete receiver's MRO decision, including fixed guards
                        # that rule out the base method's required storage.
                        inherited=(source_class(tree, class_name), call["definition"]) in inherited_templates,
                        function_kernel=call["kernel"],
                        function_identity=call["definition"],
                        function_receiver=call["receiver"],
                        function_templates=call["templates"],
                        function_resources=call["resources"],
                        function_owner_inputs=call["owner_inputs"],
                        function_owner_type=name + "." + class_name,
                        function_field_inputs=input_fields,
                    )
                )
        numerical_owners = {
            definition["owner"] for definition in compiled_definitions
            if definition["kind"] in ("kernel", "pyfunc")
            and not definition.get("requires_owner") and not definition.get("error_interface")
        }
        numerical_owners.update(
            class_name for class_name in schemas if factory_calls.get(name + "." + class_name)
        )

        def owner_context(class_name):
            if class_name not in owners:
                value, _, context, expanded = owner_graph.context(name + "." + class_name)
                owners[class_name], environments[class_name] = value, context
                compilation_schemas[class_name] = expanded
            return owners[class_name]

        for class_name in schemas:
            # A selected numerical owner supplies this layout too. Do not
            # construct a reduced copy immediately before its full compilation.
            owner, schema, environment, expanded = (
                owner_graph.context(name + "." + class_name) if class_name in numerical_owners
                else owner_graph.contract(name + "." + class_name)
            )
            schemas[class_name] = schema
            if (
                len(
                    {
                        (item.get("declaration_module"), item.get("declaration_owner"))
                        for item in schema.values()
                        if item["kind"] == "dense_field"
                    }
                )
                > 1
            ):
                manifest["version"] = max(67, manifest["version"])
            if any(item["kind"] == "owner" for item in schema.values()):
                manifest["version"] = max(21, manifest["version"])
            if any(item["kind"] == "owner_input" for item in schema.values()):
                manifest["version"] = max(22, manifest["version"])
            if any("reference_path" in item or item.get("input_references") for item in schema.values()):
                manifest["version"] = max(38, manifest["version"])
            if any("like_source_path" in item for item in schema.values()):
                manifest["version"] = max(39, manifest["version"])
            if any(item.get("struct_borrow") for item in schema.values()):
                manifest["version"] = max(41, manifest["version"])
            if any(item.get("sequence_dimension") for item in schema.values()):
                manifest["version"] = max(102, manifest["version"])
            if any(item.get("owner_dimension") for item in schema.values()):
                manifest["version"] = max(42, manifest["version"])
            if any(item["kind"] == "host_owner_sequence" for item in schema.values()):
                manifest["version"] = max(44, manifest["version"])
            if any(item.get("source_presence") for item in schema.values()):
                manifest["version"] = max(45, manifest["version"])
            if any(item["kind"] == "borrowed_field" and "input_parameter" in item for item in schema.values()):
                manifest["version"] = max(23, manifest["version"])
            if any(item.get("optional_input") for item in schema.values()):
                manifest["version"] = max(24, manifest["version"])
            if any(item["kind"] == "static" for item in schema.values()):
                manifest["version"] = max(11, manifest["version"])
            if any(item["kind"] == "constant" for item in schema.values()):
                manifest["version"] = max(30, manifest["version"])
            if any(item.get("affects_plan") for item in schema.values()):
                manifest["version"] = max(33, manifest["version"])
            if any(item.get("dimension_alias_checks") for item in schema.values()):
                manifest["version"] = max(34, manifest["version"])
            if any(item.get("local_type_source") is not None or "member_initialization" in item for item in schema.values()):
                manifest["version"] = max(35, manifest["version"])
            if any("presence_parameter" in item for item in schema.values()):
                manifest["version"] = max(13, manifest["version"])
            if any(item["kind"] == "record" or item.get("constraints") for item in schema.values()):
                manifest["version"] = max(19, manifest["version"])
            if any(item["kind"] == "record" and item.get("optional") for item in schema.values()):
                manifest["version"] = max(54, manifest["version"])
            if any(
                item["kind"] == "borrowed_field" and (item.get("path") or item.get("binding_phase"))
                for item in schema.values()
            ):
                manifest["version"] = max(55, manifest["version"])
            if any(item.get("input_method") for item in schema.values()):
                manifest["version"] = max(56, manifest["version"])
            if any(item["kind"] == "owner_input" and item.get("binding_phase") == "preparation"
                   for item in schema.values()):
                manifest["version"] = max(85, manifest["version"])
            if any(item.get("source_policy") for item in schema.values()):
                manifest["version"] = max(73, manifest["version"])
            if any(item.get("source_policy", {}).get("presence") for item in schema.values()):
                manifest["version"] = max(82, manifest["version"])
            if any(item["kind"] == "ndarray" and item.get("dtype_policy") for item in schema.values()):
                manifest["version"] = max(77, manifest["version"])
            if any(item.get("dynamic_storage_condition") for item in schema.values()):
                manifest["version"] = max(78, manifest["version"])
            if any(item["kind"] == "owner" and item.get("dynamic_input_record") for item in schema.values()):
                manifest["version"] = max(93, manifest["version"])
            if any(item.get("input_conditions") for item in schema.values()):
                manifest["version"] = max(79, manifest["version"])
            if any(item.get("external") and item.get("shape_policy") for item in schema.values()):
                manifest["version"] = max(88, manifest["version"])
            if any(item.get("external") and item.get("dtype_policy") for item in schema.values()):
                manifest["version"] = max(89, manifest["version"])
            if any(item.get("external") and item.get("conditions") for item in schema.values()):
                manifest["version"] = max(90, manifest["version"])
            if any(item.get("input_presence_attribute") for item in schema.values()):
                manifest["version"] = max(57, manifest["version"])
            if any(item["kind"] == "dimension" and item.get("expression") for item in schema.values()):
                manifest["version"] = max(15, manifest["version"])
            if any(item.get("struct_field") for item in schema.values()):
                manifest["version"] = max(14, manifest["version"])
            if any(item.get("optional_presence") for item in schema.values()):
                manifest["version"] = max(13, manifest["version"])
            manifest["owners"][name + "." + class_name] = {
                attribute: _public_resource(item)
                for attribute, item in schema.items()
            }
            for attribute, item in schema.items():
                if "_device_declarations" in item:
                    from ._package_export.sources.targets import device_resource
                    from taichi_forge_runtime.aot._unified_library import differences

                    for target in item["_device_declarations"]:
                        selected_resource = device_resource(item, target)
                        path = [name + "." + class_name, attribute]
                        if selected_resource is None:
                            changes = [[path]]
                        else:
                            changes = [[path + suffix, *replacement] for suffix, *replacement in
                                       differences(_public_resource(item), _public_resource(selected_resource))]
                        if changes:
                            manifest.setdefault("device_resources", {}).setdefault(target, []).extend(changes)
                if item.get("owner_alternatives"):
                    version = 101 if item.get("prepared_type_guards") else 69
                    manifest["version"] = max(version, manifest["version"])
                    manifest["owners"][name + "." + class_name][attribute]["owner_alternatives"] = [
                        dict(owner_type=choice["owner_type"], conditions=choice.get("conditions", {}))
                        for choice in item["owner_alternatives"]
                    ]
            if any(item["kind"] == "dense_field" for item in schema.values()):
                from ._component import _dense_group

                owner_key = name + "." + class_name
                for group in sorted(
                    {item.get("group", "fields") for item in schema.values() if item["kind"] == "dense_field" and not item.get("storage_nodes")}
                ):
                    layout, members, dimensions, _ = _dense_group(
                        environment, owner, group, projections=compilation.dense_projections,
                        placements=compilation.dense_placements,
                    )
                    if any(paths[0] == "schema_nodes" for paths in members.values()):
                        manifest["version"] = max(26, manifest["version"])
                    key = owner_key if group == "fields" else owner_key + ":" + group
                    manifest["field_groups"][key] = dict(schema=layout, members=members, dimensions=sorted(dimensions))
                    member_schemas = {
                        attribute: schema[
                            environment._source_scope_paths.get(
                                attribute, environment._paths[attribute]
                            )[0]
                        ]
                        for attribute in members
                    }
                    shapes = {
                        attribute: member_schemas[attribute]["shape_policy"]
                        for attribute in members
                        if member_schemas[attribute].get("shape_policy")
                    }
                    for attribute, item in member_schemas.items():
                        for target, view in item.get("_device_declarations", {}).items():
                            if view is None or view.get("shape") != item.get("shape"):
                                device_members = manifest["field_groups"][key].setdefault("device_field_declarations", {})
                                device_members.setdefault(target, {})[attribute] = view["shape"] if view else None
                    if shapes:
                        manifest["field_groups"][key]["shapes"] = shapes
                        # The generated Host allocation supplies dimensions for
                        # both legal layouts. Selection projects this union to
                        # the chosen native schema; the first witness is not
                        # the complete allocation contract.
                        manifest["field_groups"][key]["dimensions"] = sorted(set(dimensions) | {
                            axis for policy in shapes.values() for branch in ("if_true", "if_false")
                            for axis in policy[branch] if isinstance(axis, str)
                        })
                        manifest["version"] = max(76 if any("condition_path" in p for p in shapes.values()) else 70,
                                                  manifest["version"])
                    dtypes = {
                        attribute: member_schemas[attribute]["dtype_policy"]
                        for attribute in members
                        if member_schemas[attribute].get("dtype_policy")
                    }
                    if dtypes:
                        manifest["field_groups"][key]["dtypes"] = dtypes
                        manifest["version"] = max(76 if any("condition_path" in p for p in dtypes.values()) else 72,
                                                  manifest["version"])
                    conditions = {
                        attribute: member_schemas[attribute]["conditions"]
                        for attribute in members
                        if member_schemas[attribute].get("conditions")
                    }
                    if conditions:
                        from taichi_forge_runtime.aot._package_layout import _tree

                        layout_paths, _ = _tree(json.loads(layout)["nodes"])

                        def placement_path(selector):
                            return (
                                layout_paths[selector[1][0]][:-1]
                                if selector[0] == "schema_nodes"
                                else tuple(selector[0][:-1])
                            )

                        manifest["field_groups"][key]["conditions"] = conditions
                        presence = {
                            flag: list(environment._paths[flag])
                            for guards in conditions.values()
                            for flag in guards
                            if expanded[flag]["kind"] == "record"
                            and expanded[flag].get("optional")
                        }
                        if presence:
                            manifest["field_groups"][key]["record_presence"] = presence
                            manifest["version"] = max(58, manifest["version"])
                        containers = {
                            placement_path(members[attribute]): member_schemas[attribute]["placement"]["conditions"]
                            for attribute in members
                            if "placement" in member_schemas[attribute]
                        }
                        manifest["field_groups"][key]["containers"] = [
                            dict(path=list(path), conditions=guard) for path, guard in sorted(containers.items())
                        ]
                        version = 46 if any(paths[0] == "schema_nodes" for paths in members.values()) else 12
                        manifest["version"] = max(version, manifest["version"])
                    orders = {
                        attribute: member_schemas[attribute]["order_policy"]
                        for attribute in members
                        if member_schemas[attribute].get("order_policy")
                    }
                    if orders:
                        from taichi_forge_runtime.aot._package_layout import select_layout

                        contract = manifest["field_groups"][key]
                        contract["orders"] = orders
                        selection = {policy["condition"]: True for policy in orders.values()}
                        selection.update({flag: True for guards in conditions.values() for flag in guards})
                        # Validate each independent layout choice, not a Cartesian
                        # product of owner configurations or numerical entries.
                        select_layout(contract, selection)
                        for flag in {policy["condition"] for policy in orders.values()}:
                            select_layout(contract, {**selection, flag: False})
                        manifest["version"] = max(40, manifest["version"])
                    for attribute in members:
                        path = environment._paths[attribute]
                        item = manifest["owners"][owner_key][path[0]]
                        item["field_group"] = key
                        if len(path) > 1:
                            item.setdefault("member_ids", {})[path[1]] = attribute
        for class_name in schemas:
            for attribute, call, recipe in factory_calls.get(name + "." + class_name, ()):
                owner_context(class_name)
                closure_environment = copy.copy(environments[class_name])
                try:
                    kernel, bindings, selected = materialize_closure(
                        recipe, call, owners[class_name], closure_environment, closure_kernels
                    )
                except (KeyError, TypeError, ValueError) as error:
                    _fail(name, call, str(error))
                compiled_definitions.append(
                    dict(
                        owner=class_name,
                        node=selected["node"],
                        kind="kernel",
                        name=class_name + "." + attribute,
                        closure_kernel=kernel,
                        closure_bindings=bindings,
                        closure_identity=selected["identity"],
                        closure_options=selected["options"],
                        closure_template_owner=selected["template_owner"],
                        closure_environment=closure_environment,
                    )
                )
        entries_to_build = (d for d in compiled_definitions
                            if d["kind"] in ("kernel", "pyfunc") and not d.get("requires_owner")
                            and not d.get("error_interface")
                            and (numerical_slice is None or numerical_slice.needs(name, d)))
        projected, minimum_version, producer_only, runtime_requirements = host_projections.pop(name)
        retained = {}
        if input_methods or numerical_slice is not None:
            entries_to_build = list(entries_to_build)
            planned = {d["name"] for d in entries_to_build}
            input_methods = {key: methods for key, methods in input_methods.items()
                             if not planned.isdisjoint(methods.values())}
            if numerical_slice is not None:
                # Check the fixed Host text and recover unvisited slots before
                # emitting any code for a template that cannot be linked.
                planned.update(input_methods)
                retained = numerical_slice.retained_host_entries(projected, planned, relative)
        if log:
            stats = compilation.streaming_export_statistics if compilation.portable else None
            entries_to_build = log.definitions(entries_to_build, name, source_index + 1, len(sources), stats)
        for definition in entries_to_build:
            if retry_writer:
                retry_writer()
            owner_name, node = definition["owner"], definition["node"]
            definition_name = definition.get("function_identity", name + "." + definition["name"])
            owner = owner_context(owner_name) if owner_name is not None else None
            entry = (
                definition["function_kernel"]
                if "function_kernel" in definition
                else (
                    definition["closure_kernel"]
                    if "closure_kernel" in definition
                    else getattr(owner if owner is not None else imported, node.name)
                )
            )
            if definition.get("closure_template_owner"):
                # Reuse Component's explicit template receiver. No generated
                # numerical wrapper or per-model template object is compiled.
                entry = SimpleNamespace(_primal=entry._primal, _kernel_owner=owner)
            if definition["kind"] == "pyfunc":
                from taichi_forge.lang.kernel_impl import Kernel, AutodiffMode

                # Compile the original function definition with its declared
                # entry signature. In-kernel calls still use the normal Func;
                # no application decorator or alternate numerical body exists.
                identity = (entry.func.func, owner is not None)
                if identity not in pyfunc_kernels:
                    pyfunc_kernels[identity] = Kernel(
                        entry.func.func, AutodiffMode.NONE, _classkernel=owner is not None
                    )
                kernel = pyfunc_kernels[identity]
                entry = SimpleNamespace(_primal=kernel, _kernel_owner=owner)
            kernel = getattr(entry, "_primal", None)
            if kernel is None:
                _fail(name, node, "decorated definition did not resolve to a Forge kernel")
            object_key = None
            if (cache is not None and owner_name is None and definition["kind"] == "kernel"
                    and "function_kernel" not in definition and "closure_kernel" not in definition
                    and "bound_values" not in definition
                    and (kernel.func.__module__, kernel.func.__qualname__) == (name, definition["name"])):
                object_key = cache.scalar_object_key(kernel)
                if object_key:
                    restored = cache.restore_object(object_key, module)
                    if restored is not None:
                        if capture_slots is not None:
                            capture_slots.retain(restored)
                        manifest["entries"][restored["symbol"]] = restored
                        entries[definition["name"]] = restored
                        continue
            entry = compilation.entry(entry)
            compilation.entry_scopes.clear()
            kernel = entry._primal
            compilation.object_kernel = kernel if object_key else None
            arguments = kernel.arguments
            if "function_kernel" in definition:
                bound = {
                    definition["function_receiver"],
                    *definition["function_templates"],
                    *definition["function_resources"],
                    *definition["function_owner_inputs"],
                    *definition["function_field_inputs"],
                }
                arguments = [arg for arg in arguments if arg.name not in bound]
            elif "bound_values" in definition:
                arguments = [arg for arg in arguments if arg.name not in definition["bound_values"]]
            elif owner is not None and ("closure_kernel" not in definition or definition.get("closure_template_owner")):
                arguments = arguments[1:]
            values, argument_schema = [], []
            for argument in arguments:
                annotation = argument.annotation
                try:
                    descriptor = _describe_entry_argument(argument, portable=compilation.portable)
                except (TypeError, ValueError) as error:
                    _fail(name, node, f"argument {argument.name!r}: {error}")
                dtype = str(descriptor.element.scalar_type) if descriptor.element is not None else None
                if descriptor.kind == "acceleration_structure":
                    # As in Graph injection, the type alone proves the ABI.
                    # Do not construct producer geometry or an acceleration structure.
                    values.append(None)
                    argument_schema.append(dict(name=argument.name, kind="acceleration_structure"))
                    manifest["version"] = max(98, manifest["version"])
                elif descriptor.kind == "rw_texture":
                    values.append(annotation if compilation.portable else ti.Texture(descriptor.fmt, (2,) * descriptor.ndim))
                    argument_schema.append(dict(name=argument.name, kind="rw_texture",
                                                ndim=descriptor.ndim, fmt=descriptor.fmt.name,
                                                lod=annotation.lod))
                    manifest["version"] = max(98, manifest["version"])
                elif descriptor.kind == "texture":
                    values.append(annotation if compilation.portable else ti.Texture(ti.Format.rgba8, (2,) * descriptor.ndim))
                    argument_schema.append(dict(name=argument.name, kind="texture", ndim=descriptor.ndim))
                    manifest["version"] = max(86, manifest["version"])
                elif isinstance(annotation, NdarrayType):
                    value = ti.ndarray(annotation.dtype, (1,) * annotation.ndim)
                    # A definition export has no caller allocation to specialize
                    # against. Reuse the Graph/runtime affine ABI so compact
                    # arrays and qualified borrowed Field views share this code.
                    value._runtime_affine_exemplar = True
                    values.append(value)
                    argument_schema.append(
                        dict(
                            name=argument.name,
                            kind="ndarray",
                            element=type_spec(annotation.dtype, module),
                            ndim=annotation.ndim,
                        )
                    )
                elif isinstance(annotation, (MatrixType, StructType)):
                    values.append(annotation(0) if isinstance(annotation, MatrixType) else annotation())
                    argument_schema.append(
                        dict(name=argument.name, kind="compound", element=type_spec(annotation, module))
                    )
                elif dtype not in _DTYPES:
                    _fail(name, node, f"argument {argument.name!r} requires a supported scalar type; got {dtype}")
                else:
                    values.append(0.0 if dtype.startswith("f") else 0)
                    argument_schema.append(dict(name=argument.name, kind="value", dtype=dtype))
            environment = (
                definition["closure_environment"]
                if "closure_environment" in definition
                else environments[owner_name] if owner_name is not None else Component()
            )
            compilation_schema = compilation_schemas.get(owner_name, {})

            def template_arguments(receiver):
                if "function_kernel" not in definition:
                    return definition.get("bound_values")
                return {
                    **({key: getattr(receiver, "_arg_" + key) for key in definition["function_owner_inputs"]}
                       if definition["function_owner_inputs"] else {definition["function_receiver"]: receiver}),
                    **{key: getattr(receiver, "_arg_" + key) for key in definition["function_field_inputs"]},
                    **{key: read_static_key(value) for key, value in definition["function_templates"].items()},
                    **{key: reduce(getattr, path, receiver) for key, path in definition["function_resources"].items()},
                }

            from ._package_export.compilation.variants import implied_presence

            def validate_capture(code, capture_owner, capture_environment, capture_schema):
                if "closure_environment" in definition and any(
                    capture_schema[key].get("owner_alternatives")
                    for key in owner_bindings(capture_environment, capture_schema, code.used)
                ):
                    _fail(name, node, "Closure factory using a child implementation choice requires its own typed root")
                condition_values = {**code.static, **{key: static_key(value) for key, value in code.objects.items()}}
                condition_values.update(implied_presence(capture_schema, code.static))
                for attribute in set(code.dynamic) | code.static.keys():
                    resource = capture_schema.get(attribute, {})
                    if (resource.get("external") or resource.get("dynamic_input_storage")
                            or resource.get("input_record")) and attribute in code.dynamic:
                        continue
                    # A definition constant has no nullable storage to read.
                    # Nested query projection retains its value and emits the
                    # ordered presence predicates for consumer admission. Only
                    # those projected predicates may move out of static guards;
                    # finite layout/implementation ancestors remain required.
                    prepared_conditions = (resource.get("input_conditions", ())
                                           if resource.get("nested_query_input")
                                           and resource.get("kind") == "constant" else ())
                    if any(condition_values.get(key) != static_key(value)
                           for key, value in resource.get("conditions", {}).items()
                           if key not in prepared_conditions):
                        _fail(
                            name,
                            node,
                            f"Conditional resource {attribute!r} requires its declared static guard in the numerical entry",
                        )

            owner_type = (name + "." + owner_name
                          if owner_name is not None and "closure_environment" not in definition else None)
            try:
                inherited_absences = [] if definition.get("inherited") else None
                if "closure_environment" not in definition and any(
                    item.get("owner_alternatives")
                    or item.get("storage_flags")
                    or item.get("shape_policy")
                    or item.get("dtype_policy")
                    or item.get("source_policy")
                    for item in compilation_schema.values()
                ):
                    contexts = compile_owner_variants(
                        owner_graph, name + "." + owner_name, entry, values, template_args=template_arguments,
                        on_compiled=compilation.compile,
                        validate_capture=validate_capture,
                        inherited_absences=inherited_absences,
                    )
                else:
                    contexts = [
                        (code, owner, environment, compilation_schema)
                        for code in compile_static_variants(
                            environment,
                            entry,
                            values,
                            owner,
                            compilation_schema,
                            template_args=template_arguments(owner),
                            on_compiled=compilation.compile,
                            validate_capture=validate_capture,
                            inherited_absences=inherited_absences,
                            query_paths=(owner_graph.entry_query_paths(
                                owner_type, entry._primal.func.__name__,
                                compilation_schema, environment._paths)
                                if owner_type is not None else None),
                            owner_type=owner_type,
                        )
                    ]
            except Exception as error:
                raise PackageExportError(f"{definition_name}: {error}") from error
            variants = []
            family_contexts = []
            resources = None
            for code, owner, environment, compilation_schema in contexts:
                # Each sealed module entry owns its decoded emission contract.
                # A rebound view can have a different allocation projection.
                contract = (code.contract if getattr(code, "_package_rebound_dense_slots", False)
                            else module._component_entries[compilation.symbol(code)]["contract"])
                if compilation.static_preparation is not None:
                    environment, compilation_schema, _ = compilation.static_preparation.project(
                        environment, compilation_schema, code.kernel, owner_type=owner_type)
                if resources is None or resources.schema is not compilation_schema:
                    resources = _EntryResources(compilation_schema)
                    manifest["version"] = max(manifest["version"], resources.version)
                family_contexts.append((compilation_schema, environment._paths))

                def presence_conditions(item):
                    if not item.get('nested_query_input'):
                        return {}
                    from ._package_export.owners.optional import ordered_presence_conditions

                    flags = ordered_presence_conditions(
                        compilation_schema, environment._paths,
                        (flag for flag in item.get('conditions', {})
                         if flag != item.get('input_presence_attribute')))
                    return {'presence_conditions': [dict(path=list(environment._paths[flag])) for flag in flags]} if flags else {}

                def nullable_capture(resource):
                    result = {}
                    if resource.get("input_record"):
                        predicate = resource["input_record"]
                        nullable = ("nullable_boolean" if compilation_schema[predicate].get("dynamic_storage_condition")
                                    else "nullable_record")
                        result[nullable] = list(environment._paths[predicate])
                    guards = resource.get("input_conditions", ())
                    # A single condition may already be the boolean presence
                    # slot of the same field. Nested and flat projections must
                    # describe that capture identically. Keep the short-circuit
                    # order intact for paths with more than one predicate.
                    if guards and not (len(guards) == 1 and "nullable_boolean" in result
                                       and guards[0] == resource["input_record"]):
                        result["nullable_booleans"] = [
                            {"path": list(environment._paths[predicate])} for predicate in guards
                        ]
                    return result

                condition_values = {**code.static, **{key: static_key(value) for key, value in code.objects.items()}}
                implied = implied_presence(compilation_schema, code.static)
                condition_values.update(implied)
                # Sharing is decided by the compiler object/key and its actual
                # ABI/dependency guards, never by a semantic hash alone.
                bound_used = {
                    key: value
                    for key, value in code.used.items()
                    if compilation_schema.get(key, {}).get("external")
                    and key in code.dynamic
                    or compilation_schema.get(key, {}).get("dynamic_input_storage")
                    or all(
                        condition_values.get(flag) == static_key(expected)
                        for flag, expected in compilation_schema.get(key, {}).get("conditions", {}).items()
                    )
                }
                constraints, dimensions, _ = environment.constraint_facts(owner, bound_used)
                identity = (code.kernel, code.key)
                projection_key = None
                previous_version = manifest["version"]
                if (compilation.portable and cache is not None and identity not in shared_entries
                        and not object_key and "function_kernel" not in definition and "closure_kernel" not in definition):
                    projection_key, previous_key = cache.projection_keys(
                        compilation.entry_scopes.get(environment), code, resources, environment,
                        definition_name, argument_schema, constraints, dimensions, contract)
                if projection_key is not None:
                    cached = cache.previous_projection(projection_key, relocated_from=previous_key,
                                                       symbol=compilation.symbol(code), contract=contract)
                    if cached is not None:
                        entry_manifest, selection, version = cached
                        symbol = entry_manifest["symbol"]
                        if capture_slots is not None:
                            capture_slots.retain(entry_manifest)
                        manifest["entries"][symbol] = shared_entries[identity] = entry_manifest
                        manifest["version"] = max(previous_version, version)
                        variants.append(dict(selection=selection, symbol=symbol))
                        continue
                    # Measure the minimum format required by this projection
                    # independently of the other entries present in this build.
                    manifest["version"] = 0
                input_presence = {
                    key: dict(
                        path=list(environment._paths[key]),
                        present=key in code.dynamic if item.get("external") else key in bound_used,
                    )
                    for key, item in resources.ports.items()
                    if key in code.used and item.get("optional_input") and not item.get("external")
                }
                dynamic_presence = {
                    item["input_presence_attribute"]: dict(
                        path=list(environment._paths[key]),
                        flag_path=list(environment._paths[item["input_presence_attribute"]]),
                        **presence_conditions(item),
                    )
                    for key, item in resources.ports.items()
                    if item.get("external")
                    and item.get("optional_input")
                    and (key in code.used or item["input_presence_attribute"] in code.used)
                }
                if dynamic_presence:
                    manifest["version"] = max(63, manifest["version"])
                reads = contract.get("input_requirements", {})
                requirements, guard_keys = _project_reads(reads, projected_reads)
                assertions = contract.get("static_assertions", {})
                if assertions:
                    manifest["version"] = max(106, manifest["version"])
                record_names = code.used.keys() | requirements.keys()
                # Admission also references predicates through resources and
                # constraints; they need bindings even when absent from the ABI.
                for key in (*code.dynamic, *(spec["when"] for spec in constraints.values())):
                    item = compilation_schema.get(key, {})
                    if item.get("input_record"):
                        record_names.add(item["input_record"])
                        record_names.update(item.get("input_conditions", ()))
                input_records = {
                    key: dict(
                        path=list(environment._paths[key]),
                        required_when=requirements.get(key, []),
                        **({"boolean": True} if item.get("dynamic_storage_condition") else {}),
                        **presence_conditions(item),
                    )
                    for key, item in resources.ports.items()
                    if key in record_names and (item.get("dynamic_input_record") or item.get("dynamic_storage_condition"))
                }
                for key in input_records:
                    flag = compilation_schema[key]["input_presence_attribute"]
                    dynamic_presence[flag] = dict(
                        path=list(environment._paths[key]),
                        flag_path=list(environment._paths[flag]),
                        **({"boolean": True} if compilation_schema[key].get("dynamic_storage_condition") else {}),
                        **presence_conditions(compilation_schema[key]),
                    )
                    manifest["version"] = max(64, manifest["version"])
                from taichi_forge_runtime._dimensions import extent_dependencies

                guard_keys.update(key for paths in assertions.values() for branch in paths
                                  for expression, _ in branch for key in extent_dependencies(expression))
                guard_values = {
                    key: dict(path=list(environment._paths[key]),
                              **nullable_capture(compilation_schema[key]))
                    for key in sorted(guard_keys - dynamic_presence.keys())
                }
                if guard_values:
                    manifest["version"] = max(80, manifest["version"])
                    if any(set(binding) - {"path"} for binding in guard_values.values()):
                        manifest["version"] = max(94, manifest["version"])
                used_prefixes = set()
                if resources.borrowed:
                    for key in bound_used:
                        path = tuple(environment._paths.get(key, ()))
                        used_prefixes.update(path[:depth] for depth in range(len(path) + 1))
                source_bindings = {
                    key: dict(
                        path=list(environment._paths[key]),
                        source_path=item["source_path"],
                        **({"presence": item["source_presence"]} if item.get("source_presence") else {}),
                        **presence_conditions(item),
                    )
                    for key, item in resources.borrowed.items() if tuple(environment._paths[key]) in used_prefixes
                }
                child_bindings = owner_bindings(environment, resources.owners, bound_used)
                layout_owner_paths = resources.owner_paths
                for key, binding in child_bindings.items():
                    binding.update(presence_conditions(compilation_schema[key]))
                from taichi_forge_runtime._dimensions import extent_dependencies

                external_resources = {
                    key: dict(
                        path=list(environment._paths[key]),
                        element=item["element"],
                        shape_expressions=item["shape_expressions"],
                        dimensions=dimension_relations(
                            environment,
                            {dim for axis in item["shape_expressions"] for dim in extent_dependencies(axis)},
                        ),
                        **(
                            {"required_when": requirements.get(key, [[]])}
                            if item.get("optional_input")
                            else {}
                        ),
                        **({"input_record": item["input_record"]} if item.get("input_record") else {}),
                        **presence_conditions(item),
                    )
                    for key, item in resources.ports.items()
                    if key in code.dynamic and item.get("external")
                }
                conditional_resources = {
                    key: dict(
                        path=list(environment._paths[key]),
                        element=item["element"],
                        input_record=item["input_record"],
                        **({"input_conditions": item["input_conditions"]} if item.get("input_conditions") else {}),
                        shape_expressions=[
                            ("dim", axis) if isinstance(axis, str) else ("const", axis) for axis in item["shape"]
                        ],
                        dimensions=dimension_relations(
                            environment, {axis for axis in item["shape"] if isinstance(axis, str)}
                        ),
                        **layout_owner(environment, layout_owner_paths, key),
                    )
                    for key, item in resources.ports.items()
                    if key in code.dynamic and item.get("dynamic_input_storage")
                }
                if conditional_resources:
                    manifest["version"] = max(65, manifest["version"])
                    for key, resource in conditional_resources.items():
                        # The original read relationship decides whether this
                        # member has an independent guard. Only compact the
                        # predicates shipped to the consumer.
                        if not _same_entry_contract(reads.get(key, [[]]), reads.get(resource["input_record"], [[]])):
                            # Keep ownership admission for present storage, but
                            # do not require a late member on an inactive branch.
                            resource["required_when"] = requirements.get(key, [[]])
                            manifest["version"] = max(95, manifest["version"])
                constants = {
                    key: dict(path=list(environment._paths[key]), value=value,
                              **presence_conditions(compilation_schema[key]))
                    for key, value in code.static.items()
                    if compilation_schema.get(key, {}).get("kind") == "constant"
                }
                constraint_conditions = {
                    key: compilation_schema[constraint["when"]]["input_conditions"]
                    for key, constraint in constraints.items()
                    if compilation_schema.get(constraint["when"], {}).get("nested_query_input")
                    and compilation_schema[constraint["when"]].get("input_conditions")
                }
                admission = (
                    dict(
                        constraints=constraints,
                        dimensions=dimension_relations(environment, dimensions),
                        **({"source_bindings": source_bindings} if source_bindings else {}),
                        **({"owner_bindings": child_bindings} if child_bindings else {}),
                        **({"input_presence": input_presence} if input_presence else {}),
                        **({"dynamic_input_presence": dynamic_presence} if dynamic_presence else {}),
                        **({"input_guard_values": guard_values} if guard_values else {}),
                        **({"static_assertions": assertions} if assertions else {}),
                        **(
                            {
                                "input_records": input_records,
                                "constraint_records": {
                                    key: compilation_schema[constraint["when"]]["input_record"]
                                    for key, constraint in constraints.items()
                                    if compilation_schema.get(constraint["when"], {}).get("input_record")
                                },
                                **({"constraint_conditions": constraint_conditions} if constraint_conditions else {}),
                            }
                            if input_records
                            else {}
                        ),
                        **({"external_resources": external_resources} if external_resources else {}),
                        **({"conditional_resources": conditional_resources} if conditional_resources else {}),
                        **({"constants": constants} if constants else {}),
                    )
                    if constraints
                    or assertions
                    or source_bindings
                    or child_bindings
                    or input_presence
                    or dynamic_presence
                    or constants
                    or external_resources
                    else None
                )
                shared = shared_entries.get(identity)
                if (shared is None or getattr(code, "_package_rebound_dense_slots", False)
                        or any(not _same_entry_contract(c.get("prepare_static"), _prepared_choices(compilation_schema, c["name"]))
                               or not _same_entry_contract(c.get("prepare_when"),
                                                           compilation_schema.get(c["name"], {}).get("prepare_when"))
                               for c in shared["captures"])):
                    capture = [
                        {
                            "name": capture_name,
                            **(
                                {"path": list(environment._paths[capture_name])}
                                if capture_name not in code.workspaces and len(environment._paths[capture_name]) > 1
                                else {}
                            ),
                            "kind": schema[0],
                            "dtype": schema[1],
                            **({"element_shape": list(schema[2])} if schema[0] == "value" and schema[2] else {}),
                        }
                        for capture_name, schema in contract["captures"]
                    ]
                    for item in capture:
                        resource = compilation_schema.get(item["name"], {})
                        if resource.get("_device_declarations") and item["kind"] == "dense_field":
                            absent = [target for target, view in resource["_device_declarations"].items() if view is None]
                            if absent:
                                item["absent_devices"] = sorted(absent)
                                item["optional_array"] = dict(element=resource["element"], ndim=len(resource["shape"]))
                        if resource.get("prepare_static"):
                            item["prepare_static"] = resource["choices"]
                            guard = resource.get("prepare_when")
                            if guard and all(control in code.dynamic for control, _, _ in guard):
                                item["prepare_when"] = guard
                                manifest["version"] = max(107, manifest["version"])
                            manifest["version"] = max(81, manifest["version"])
                        item.update(nullable_capture(resource))
                        if resource.get("input_conditions"):
                            manifest["version"] = max(79, manifest["version"])
                        if resource.get("external") and (
                            resource.get("optional_input") or resource.get("input_record")
                        ):
                            item["optional_array"] = dict(element=resource["element"], ndim=resource["ndim"])
                        if resource.get("dynamic_input_storage"):
                            item["optional_array"] = dict(element=resource["element"], ndim=len(resource["shape"]))
                        if item["kind"] == "local_tensor_workspace":
                            item.update(code.workspaces[item["name"]])
                            manifest["version"] = max(27, manifest["version"])
                        if item["kind"] == "model_tensor_field":
                            shape = environment.declarations[item["name"]].element_shape
                            item["model_element_shape"] = list(shape)
                            item["model_dimension_relations"] = dimension_relations(
                                environment, (n for n in shape if isinstance(n, str))
                            )
                        if item["kind"] in ("dense_field", "model_tensor_field"):
                            item.update(layout_owner(environment, layout_owner_paths, item["name"]))
                        if item["kind"] in ("ndarray", "dense_field", "model_tensor_field"):
                            item.pop("dtype")
                        if item["kind"] == "dimension" and environment.declarations[item["name"]].expression:
                            relations = dimension_relations(environment, (item["name"],))
                            if environment._derived_attributes.intersection(relations):
                                item["dimension_relations"] = relations
                else:
                    capture = shared_entries[identity]["captures"]
                if identity in shared_entries:
                    entry_manifest = shared_entries[identity]
                    if definition_name not in entry_manifest["definitions"]:
                        entry_manifest["definitions"].append(definition_name)
                    projected_captures = not _same_entry_contract(entry_manifest["captures"], capture)
                    if projected_captures:
                        binding_keys = {"layout_owner_path", "layout_member", "prepare_static", "prepare_when"}
                        original_captures = entry_manifest["captures"]
                        if len(capture) != len(original_captures):
                            raise PackageExportError(f"{definition_name}: shared numerical capture count changed")
                        for original, current in zip(original_captures, capture):
                            if not _same_entry_contract(original.get("prepare_static"), current.get("prepare_static")):
                                manifest["version"] = max(104, manifest["version"])
                            changed = sorted(key for key in (original.keys() | current.keys()) - binding_keys
                                             if not _same_entry_contract(original.get(key), current.get(key)) or
                                             (key in original) != (key in current))
                            if changed:
                                raise PackageExportError(
                                    f"{definition_name}: shared numerical capture {current['name']} differs from "
                                    f"{entry_manifest['definition']} in {', '.join(changed)}")
                    if not _same_entry_contract(entry_manifest.get("admission"), admission) or projected_captures:
                        # The compiler's code/ABI identity is already equal.
                        # Instance type/provenance checks are a separate logical
                        # entry, never a reason to export that code again.
                        binding = dict(code=entry_manifest["symbol"], admission=admission)
                        if projected_captures:
                            binding["captures"] = capture
                            manifest["version"] = max(84, manifest["version"])
                        binding_symbol = (
                            "binding_" + hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
                        )
                        if capture_slots is not None:
                            capture_slots.retain(binding)
                        manifest.setdefault("entry_bindings", {})[binding_symbol] = binding
                        manifest["version"] = max(47, manifest["version"])
                        entry_manifest = {**entry_manifest, "symbol": binding_symbol}
                        entry_manifest.pop("admission", None)
                else:
                    # Semantic capture identity alone does not describe the
                    # per-kernel compilation policy. Target and module options
                    # are common to this export; the decorator override is not.
                    compile_options = {"opt_level": code.kernel.opt_level}
                    symbol = compilation.symbol(code)
                    entry_manifest = dict(
                        symbol=symbol,
                        definition=definition_name,
                        definitions=[definition_name],
                        arguments=argument_schema,
                        captures=capture,
                        dependencies=dict(methods=contract["methods"], functions=contract["functions"]),
                        compile_options=compile_options,
                    )
                    if code.fixed_dependencies:
                        from ._package_export.resources.native_storage import entry_storage
                        entry_manifest["native_storage"] = entry_storage(module, code)
                        manifest["version"] = max(manifest["version"], 103)
                    from ._resource_effects import package_effects

                    entry_manifest["resource_effects"] = package_effects(
                        compilation.effects(identity), argument_schema, capture)
                    if "function_kernel" in definition and code.resource_templates:
                        entry_manifest["template_resources"] = {
                            kernel.arguments[slot[0]].name: list(environment._paths[binding])
                            for slot, binding in code.resource_templates.items()
                        }
                    if contract.get("model_static_ranges"):
                        manifest["version"] = max(28, manifest["version"])
                        entry_manifest["model_static_ranges"] = contract["model_static_ranges"]
                    if contract.get("model_blocks"):
                        manifest["version"] = max(29, manifest["version"])
                        entry_manifest["model_blocks"] = contract["model_blocks"]
                    if capture_slots is not None:
                        capture_slots.retain(entry_manifest)
                    manifest["entries"][symbol] = entry_manifest
                    shared_entries[identity] = entry_manifest
                if admission:
                    entry_manifest["admission"] = admission
                if object_key and getattr(code, "_build_object_key", None):
                    cache.record_object(object_key, code._build_object_key, entry_manifest, module)
                from ._package_export.resources.native_storage import selection as storage_selection

                variants.append(
                    dict(
                        selection={
                            # Keep normal construction/type selection even when
                            # compatible child data reuses one numerical code.
                            # These guards belong to the logical binding only.
                            **{
                                flag: static_key(value)
                                for key in child_bindings
                                for flag, value in compilation_schema[key].get("choice_guards", {}).items()
                            },
                            **{
                                key: static_key(value)
                                for key, value in storage_selection(compilation_schema, environment, code).items()
                            },
                            **implied,
                            **{key: value for key, value in code.static.items() if key not in constants},
                            **{
                                key: ("bool", value)
                                for key, value in code.objects.items()
                                if compilation_schema.get(key, {}).get("optional")
                            },
                        },
                        symbol=entry_manifest["symbol"],
                    )
                )
                if projection_key is not None:
                    cache.remember_projection(projection_key, entry_manifest, variants[-1]["selection"], manifest["version"])
                    manifest["version"] = max(previous_version, manifest["version"])
            if not variants or any(variant["selection"] for variant in variants):
                # An inherited method excluded by this receiver's fixed guards
                # keeps a normal empty family. It cannot bind the base code.
                # Logical method identity is separate from its shared numerical
                # entries. Unread owner options are absent from this family.
                # One Host sequence position may select several factory
                # compilation options. Each family retains its own code map.
                family_identity = json.dumps([name + "." + definition["name"], variants], sort_keys=True).encode()
                symbol = "family_" + hashlib.sha256(family_identity).hexdigest()
                used = {key for variant in variants for key in variant["selection"]}
                family_schema, family_paths = family_domain(used, family_contexts)
                presence = {key for key in used if family_schema[key].get("optional")}
                manifest["entry_families"][symbol] = dict(
                    arguments=argument_schema,
                    variants=variants,
                    domain={
                        key: ([["bool", False], ["bool", True]] if key in presence else family_schema[key]["choices"])
                        for key in sorted(used)
                    },
                    **({"record_presence": sorted(presence)} if presence else {}),
                    **(
                        {"paths": {key: list(family_paths[key]) for key in sorted(used)}}
                        if any(len(family_paths[key]) > 1 for key in used)
                        else {}
                    ),
                )
                conditions = {
                    key: dict(family_schema[key]["conditions"])
                    for key in sorted(used)
                    if family_schema[key].get("conditions")
                }
                for key in sorted(used):
                    path = family_paths[key]
                    for parent in sorted(presence):
                        prefix = family_paths[parent]
                        if len(prefix) < len(path) and path[: len(prefix)] == prefix:
                            conditions.setdefault(key, {})[parent] = True
                if conditions:
                    manifest["version"] = max(manifest["version"], 37)
                    manifest["entry_families"][symbol]["conditions"] = conditions
                entries[definition["name"]] = dict(symbol=symbol)
            else:
                entries[definition["name"]] = entry_manifest
            if "function_kernel" in definition:
                manifest["version"] = max(manifest["version"], 50)
                descriptor = manifest.setdefault("function_entries", {}).setdefault(
                    definition["function_identity"],
                    dict(
                        receiver=definition["function_receiver"],
                        parameters=[argument.name for argument in kernel.arguments],
                        templates=[
                            argument.name
                            for argument in kernel.arguments
                            if argument.name
                            in {
                                definition["function_receiver"],
                                *definition["function_templates"],
                                *definition["function_resources"],
                                *definition["function_owner_inputs"],
                                *definition["function_field_inputs"],
                            }
                        ],
                        owners={},
                    ),
                )
                case = dict(symbol=entries[definition["name"]]["symbol"], values=definition["function_templates"])
                if definition["function_resources"]:
                    manifest["version"] = max(manifest["version"], 52)
                    case["resources"] = definition["function_resources"]
                if definition["function_owner_inputs"]:
                    case.update(inputs=definition["function_owner_inputs"], context=name + "." + owner_name)
                if definition["function_field_inputs"]:
                    case["fields"] = definition["function_field_inputs"]
                cases = descriptor["owners"].setdefault(definition["function_owner_type"], [])
                if case not in cases:
                    cases.append(case)
            if "closure_kernel" in definition:
                manifest["version"] = max(manifest["version"], 25)
                if definition["closure_template_owner"]:
                    manifest["version"] = max(manifest["version"], 32)
                manifest["closure_entries"].setdefault(definition["closure_identity"], []).append(
                    dict(
                        symbol=entries[definition["name"]]["symbol"],
                        owner_type=name + "." + owner_name,
                        bindings=definition["closure_bindings"],
                        **({"template_owner": True} if definition["closure_template_owner"] else {}),
                        **(
                            {
                                "options": {
                                    key: static_key(value) for key, value in definition["closure_options"].items()
                                }
                            }
                            if definition["closure_options"]
                            else {}
                        ),
                    )
                )
            if compilation.static_preparation is not None:
                compilation.static_preparation.release_entry(kernel)
        for method, concrete in input_methods.items():
            methods = {owner: entries[key]["symbol"] for owner, key in concrete.items()}
            identity = json.dumps([name + "." + method, methods], sort_keys=True).encode()
            symbol = "inputs_" + hashlib.sha256(identity).hexdigest()
            first = next(iter(methods.values()))
            code_symbol = manifest.get("entry_bindings", {}).get(first, {}).get("code", first)
            contract = manifest["entry_families"].get(first) or manifest["entries"][code_symbol]
            manifest["entry_families"][symbol] = dict(arguments=contract["arguments"], owner_inputs=methods)
            entries[method] = dict(symbol=symbol)
        # The private package retains its projection. An unpackaged JIT caller
        # may independently need the original device helpers or Field factory.
        # Never divert an exported root, numerical entry, or resource owner.
        if application_modules is not None and not entries and not schemas:
            free_helpers = all(d["kind"] in ("func", "real_func") and not d.get("owner")
                               and not d.get("error_interface") for d in definitions)
            helper_module = bool(definitions) and not any(isinstance(node, ast.ClassDef) for node in tree.body)
            # Explicit publication filters candidates at the import boundary.
            # A new public name must never require rediscovering helpers.
            implicit_root = not explicit_publication and any(
                name == root or name.startswith(root + ".") for root in export_roots)
            if free_helpers and (helper_module or name in factory_modules) and not implicit_root:
                manifest.setdefault("jit_dependency_modules", []).append(name)
        host_source = projected.bind({**retained, **entries} if retained else entries)
        payloads["host/" + relative.as_posix()] = host_source.encode("utf8")
        versions[name] = max(manifest["version"], minimum_version)
        manifest["producer_only"].extend(producer_only)
        if runtime_requirements:
            manifest["runtime_requirements"] = sorted(
                set(manifest.get("runtime_requirements", ())) | set(runtime_requirements))
        manifest["sources"][name] = hashlib.sha256(text.encode("utf8")).hexdigest()
        owner_graph.release_module(name)
        owners.clear()
        environments.clear()
        compilation_schemas.clear()
        # Coverage and source-integrity facts are already in the manifest. Do
        # not retain every processed source tree until the final archive. The
        # static/task helper analysis owns only the syntax it still needs.
        sources[source_index] = (name, source_path, relative, None, None, kind, {}, ())
    if projection is not None and source_root is not None:
        # A private slice may have consulted other modules during discovery.
        # Only requirements of the sources actually emitted belong to it.
        versions = {name: versions[name] for name in manifest["sources"]}
        manifest["source_versions"] = versions
    manifest["version"] = max(versions.values(), default=1)
    if log:
        log.stage("seal entries and serialize package contracts")
    context_payloads, manifest["host_contexts"] = host_contexts.render()
    payloads.update(context_payloads)
    from ._package_export.resources.native_storage import public_groups
    public_groups(module, manifest)

    # A private module replacement may only project Host sources. Its
    # retained numerical entries live in the complete baseline.
    if not manifest["entries"] and (numerical_slice is None or numerical_slice.definitions is not None):
        raise PackageExportError("Package contains no supported decorated kernels")
    if projection is not None:
        if any(hashlib.sha256(path.read_text(encoding="utf8").encode("utf8")).hexdigest() != manifest["sources"][name]
               for name, path, *_ in sources):
            raise PackageExportError("Source changed during unified export")
        # All entry and binding projections are complete. The archive uses
        # their sealed contracts, never another candidate search or witness.
        projected_reads.clear()
        compilation.release_candidates()
        owner_graph = owner = environment = expanded = compilation_schema = None
        contexts = compiled_definitions = None
        return projection.finish(module, manifest, payloads)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".forge-package-", dir=output.parent))
    complete = False
    try:
        # Entry contracts and numerical blocks share source ownership.
        if module.archive(str(staging / "code.tcm"), shared_component_contracts=True, _pack_shader_members=True,
                          _device_entries=manifest["entries"]):
            from taichi_forge_runtime.aot._entry_catalog import REQUIREMENT as RUNTIME_REQUIREMENT

            requirements = set(manifest.get("runtime_requirements", ()))
            manifest["runtime_requirements"] = sorted(requirements | {RUNTIME_REQUIREMENT})
        # Archive owns complete bytes/contracts. No following file publication
        # needs frontend definitions, native witnesses or builder cache leases.
        owner_graph = owner = environment = expanded = compilation_schema = None
        contexts = compiled_definitions = None
        compilation._release()
        for relative, data in payloads.items():
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                manifest["files"][path.relative_to(staging).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        if any(
            hashlib.sha256(path.read_text(encoding="utf8").encode("utf8")).hexdigest() != manifest["sources"][name]
            for name, path, *_ in sources
        ):
            raise PackageExportError("Source changed during export")
        from taichi_forge_build._indexed import write_device_index

        write_device_index(staging, manifest)
        if log:
            log.stage("publish package and cache")
        complete = True
        _publish_package(staging, output)
    finally:
        # This is the exact private staging directory allocated above, never user input.
        if not complete and staging.exists() and staging.parent == output.parent and staging.name.startswith(".forge-package-"):
            shutil.rmtree(staging)
    if cache is not None:
        cache.record(output)
    return manifest
