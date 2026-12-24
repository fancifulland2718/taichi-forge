"""Prove free-kernel receiver domains from ordinary source calls.

Only owner type/path facts flow through Host functions. This does not execute
constructors, Host branches or numerical definitions to discover input types.
"""

import ast
import builtins
import copy
import functools
from collections import deque
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, MISSING
import inspect
import importlib.util
import json
import types
import typing
from weakref import WeakKeyDictionary

from taichi_forge_runtime._static_values import static_key
from ._package_factories import _source_value
from ._package_input_families import source_class
from ._package_owner_sequences import sequence_domain


class _InventoryLocalAliases(ast.NodeTransformer):
    """Keep one traversal's bindings on an instance, not a cyclic local type."""

    def __init__(self, aliases, stores, tainted):
        self.aliases, self.stores, self.tainted = aliases, stores, tainted
        self.active = set()
        self.used = []

    def visit_Name(self, part):
        if isinstance(part.ctx, ast.Load) and part.id in self.aliases and self.stores.get(part.id) == 1:
            from ._package_source_sequences import UnprovenSourceSequence

            if part.id in self.tainted:
                raise UnprovenSourceSequence('Inventory local sequence escaped or was mutated')
            if part.id in self.active:
                raise UnprovenSourceSequence('Recursive local inventory alias')
            self.active.add(part.id)
            self.used.append(self.aliases[part.id])
            replacement = self.visit(copy.deepcopy(self.aliases[part.id]))
            self.active.remove(part.id)
            return replacement
        return part

    def visit_Lambda(self, part):
        return part


class _SourceProjection(ast.NodeVisitor):
    """Replace source expressions without mutating the input or losing call-site identity."""

    def generic_visit(self, node):
        # Per-iteration call IDs track local uses; the source ID tracks coverage
        # across iterations. Preserve both even when a call has no replacements.
        result = copy.copy(node) if isinstance(node, ast.Call) else node
        if result is not node:
            result._package_call_site = getattr(node, '_package_call_site', id(node))
        for field, original in ast.iter_fields(node):
            if isinstance(original, list):
                updated = original
                for index, item in enumerate(original):
                    if isinstance(item, ast.AST):
                        replacement = self.visit(item)
                        if replacement is not item:
                            if updated is original:
                                updated = list(original)
                            updated[index] = replacement
            elif isinstance(original, ast.AST):
                updated = self.visit(original)
            else:
                continue
            if updated is not original:
                if result is node:
                    result = copy.copy(node)
                setattr(result, field, updated)
        return result


class _InventoryIteration(_SourceProjection):
    def __init__(self, projector, bindings):
        self.projector, self.bindings = projector, bindings

    def visit_Name(self, part):
        if isinstance(part.ctx, ast.Load) and part.id in self.bindings:
            result = ast.copy_location(self.projector.syntax(self.bindings[part.id]), part)
            if self._row(result):
                result._package_static_row = True
            return result
        return part

    @staticmethod
    def _literal(node):
        return (isinstance(node, ast.Constant) and type(node.value) in (int, float, bool, str)
                and not hasattr(node, "_package_input_fact"))

    @classmethod
    def _row(cls, node):
        return (isinstance(node, ast.Tuple) and not getattr(node, "_package_source_domain", False)
                and all(cls._literal(item) for item in node.elts))

    def visit_Subscript(self, part):
        result = self.generic_visit(part)
        if (isinstance(part.ctx, ast.Load) and isinstance(part.value, ast.Name)
                and part.value.id in self.bindings and self._row(result.value)
                and self._literal(result.slice) and type(result.slice.value) is int):
            index = result.slice.value
            if 0 <= index < len(result.value.elts):
                return ast.copy_location(copy.copy(result.value.elts[index]), part)
        return result

    def statement(self, part, lexical):
        """Carry straight-line scalar bindings only within this iteration."""
        result = self.visit(part)
        if not (isinstance(part, ast.Assign) and len(part.targets) == 1
                and (self._literal(result.value) or self._row(result.value))):
            return result
        names = lexical.names(part.value)
        if not names or not names <= self.bindings.keys():
            return result
        from ._package_source_sequences import UnprovenSourceSequence

        local = {}
        try:
            self.projector.bind(part.targets[0], result.value, local)
        except UnprovenSourceSequence:
            return result
        if all(lexical.stores.get(name) == 1 and name not in lexical.imports for name in local):
            self.bindings.update(local)
        return result

    def visit_FunctionDef(self, part):
        return part

    visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef


class _DeclarationSyntax:
    def __init__(self):
        self.imports = WeakKeyDictionary()
        self.functions = WeakKeyDictionary()
        self.calls = WeakKeyDictionary()
        self.module_calls = {}


_declaration_syntax = ContextVar("aot_declaration_syntax", default=None)


@contextmanager
def reuse_declaration_syntax(host_queries=None, consulted=None):
    # A projected body has its own AST identity. In-place constructor
    # normalization invalidates that body. Live bindings are resolved per pass.
    syntax = _DeclarationSyntax()
    syntax.host_queries = host_queries
    syntax.consulted = consulted
    token = _declaration_syntax.set(syntax)
    try:
        yield
    finally:
        _declaration_syntax.reset(token)


def invalidate_declaration_syntax(node):
    cache = _declaration_syntax.get()
    if cache is not None:
        cache.imports.pop(node, None)
        cache.functions.pop(node, None)
        cache.calls.pop(node, None)


def module_call_sites(tree):
    """Calls in normalized module syntax, shared by the final declaration passes."""
    cache = _declaration_syntax.get()
    if cache is not None and tree in cache.module_calls:
        return cache.module_calls[tree]
    sites = tuple(node for node in ast.walk(tree) if isinstance(node, ast.Call))
    if cache is not None:
        cache.module_calls[tree] = sites
    return sites


def _local_imports(node):
    cache = _declaration_syntax.get()
    if cache is not None and node in cache.imports:
        return cache.imports[node]
    imports, shadowed = [], set()
    pending = list(reversed(node.body))
    while pending:
        part = pending.pop()
        if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            shadowed.add(part.name)
            continue
        if isinstance(part, ast.Lambda):
            continue
        if isinstance(part, ast.Name) and not isinstance(part.ctx, ast.Load):
            shadowed.add(part.id)
        if isinstance(part, (ast.Import, ast.ImportFrom)):
            imports.append(part)
        pending.extend(reversed(tuple(ast.iter_child_nodes(part))))
    result = (imports, shadowed) if imports else ((), ())
    if cache is not None:
        cache.imports[node] = result
    return result


def source_function_namespace(function, node, imported, *, signature=inspect.signature):
    """Resolve lexical imports against the live bindings in the current closure."""
    imports, writes = _local_imports(node)
    namespace = dict(function.__globals__)
    if not imports:
        return namespace
    bindings, shadowed = {}, set(signature(function).parameters).union(writes)
    for part in imports:
        origin = None
        if isinstance(part, ast.ImportFrom):
            name = "." * part.level + (part.module or "")
            if part.level:
                name = importlib.util.resolve_name(name, namespace["__package__"])
            origin = imported.get(name)
        for alias in part.names:
            if origin is not None:
                value = vars(origin).get(alias.name, imported.get(name + "." + alias.name))
            elif isinstance(part, ast.Import):
                value = imported.get(alias.name if alias.asname else alias.name.split(".")[0])
            else:
                value = None
            key = alias.asname or (alias.name if isinstance(part, ast.ImportFrom) else alias.name.split(".")[0])
            if key in bindings and bindings[key] is not value:
                shadowed.add(key)
            bindings[key] = value
    for name, value in bindings.items():
        namespace.pop(name, None)
        if name not in shadowed and value is not None:
            namespace[name] = value
    return namespace


@dataclass(frozen=True)
class _Owner:
    identity: str
    root: str = ""
    path: tuple = ()


@dataclass(frozen=True)
class _UnboundInput:
    """An open Host parameter, not evidence for any numerical input type."""
    source: tuple


def _has_unbound_input(value):
    if isinstance(value, _UnboundInput):
        return True
    if isinstance(value, (_Mapping, _Record)):
        return any(_has_unbound_input(item) for _, item in value.items)
    if isinstance(value, _Choice):
        return any(_has_unbound_input(item) for item in value.alternatives)
    return isinstance(value, tuple) and any(_has_unbound_input(item) for item in value)


@dataclass(frozen=True)
class _Resource:
    owner: _Owner
    path: tuple
    optional: bool = False


@dataclass(frozen=True)
class _FieldABI:
    """A public array annotation supplies type/rank, never a storage instance."""
    element: str
    ndim: int


@dataclass(frozen=True)
class _Graph:
    pass


@dataclass(frozen=True)
class _Kernel:
    function: object
    receiver: object = None


@dataclass(frozen=True)
class _Host:
    function: object
    receiver: object = None


@dataclass(frozen=True)
class _CallableMetadata:
    source: object
    path: tuple = ()


@dataclass(frozen=True)
class _ScopeReference:
    owner: object


@dataclass(frozen=True)
class _SourceDomain:
    items: tuple


@dataclass(frozen=True)
class _Mapping:
    items: tuple


@dataclass(frozen=True)
class _Record:
    cls: type
    items: tuple


@dataclass(frozen=True)
class _Choice:
    source: tuple
    alternatives: tuple


@dataclass(frozen=True)
class _FixedTuple:
    """An ordered tuple of proven Field sources or a literal iteration row."""

    items: tuple


@dataclass(frozen=True)
class _AbsentMember:
    """No member/call exists on the absent arm of an optional owner."""


def _callable_fact(item):
    return (all(_callable_fact(arm) for arm in item.alternatives)
            if isinstance(item, _Choice) else isinstance(item, (_Host, _Kernel)))


def _choice_contexts(arguments):
    """Keep repeated reads of one declared owner choice correlated."""
    def expand(value, selected):
        if isinstance(value, _AbsentMember):
            return
        if isinstance(value, _Choice):
            indices = (selected[value.source],) if value.source in selected else range(len(value.alternatives))
            for index in indices:
                yield from expand(value.alternatives[index], {**selected, value.source: index})
        elif isinstance(value, (_Mapping, _Record)):
            for items, choices in entries(value.items, selected):
                yield (_Record(value.cls, items) if isinstance(value, _Record) else _Mapping(items)), choices
        elif isinstance(value, tuple):
            for items, choices in entries(tuple(enumerate(value)), selected):
                yield tuple(item for _, item in items), choices
        else:
            yield value, selected

    def entries(items, selected):
        if not items:
            yield (), selected
            return
        (name, value), *rest = items
        for item, choices in expand(value, selected):
            for tail, choices in entries(rest, choices):
                yield ((name, item), *tail), choices

    try:
        for items, _ in entries(tuple(arguments.items()), {}):
            yield dict(items)
    finally:
        expand = entries = None


@dataclass(frozen=True, eq=False)
class _Literal:
    value: object

    def __hash__(self):
        return hash(static_key(self.value))

    def __eq__(self, other):
        return isinstance(other, _Literal) and static_key(self.value) == static_key(other.value)


@dataclass(frozen=True)
class _TemplateNone:
    """A declared template domain, never evidence for pruning Host control flow."""


def _literal_key(value):
    if isinstance(value, _TemplateNone):
        return static_key(None)
    if isinstance(value, _Literal):
        return static_key(value.value)
    if isinstance(value, _FixedTuple):
        value = value.items
    if type(value) is tuple:
        return ("tuple", tuple(_literal_key(item) for item in value))
    raise ValueError("Template value has no immutable definition source")


def _complete_fact(value):
    if isinstance(value, tuple):
        return all(_complete_fact(item) for item in value)
    if isinstance(value, (_Record, _Mapping)):
        return all(_complete_fact(item) for _, item in value.items)
    if isinstance(value, _SourceDomain):
        return all(_complete_fact(item) for item in value.items)
    if isinstance(value, _Choice):
        return all(_complete_fact(item) for item in value.alternatives)
    return value is not None


def _select_source_fact(value, source, index):
    """Refine one correlated source choice, leaving independent choices symbolic."""
    if isinstance(value, _Choice):
        if value.source == source:
            return _select_source_fact(value.alternatives[index], source, index)
        return _Choice(value.source, tuple(_select_source_fact(item, source, index) for item in value.alternatives))
    if isinstance(value, tuple):
        return tuple(_select_source_fact(item, source, index) for item in value)
    if isinstance(value, (_Mapping, _Record)):
        items = tuple((name, _select_source_fact(item, source, index)) for name, item in value.items)
        return _Record(value.cls, items) if isinstance(value, _Record) else _Mapping(items)
    if isinstance(value, _SourceDomain):
        return _SourceDomain(tuple(_select_source_fact(item, source, index) for item in value.items))
    if isinstance(value, (_Kernel, _Host)):
        return type(value)(value.function, _select_source_fact(value.receiver, source, index))
    if isinstance(value, _CallableMetadata):
        return _CallableMetadata(_select_source_fact(value.source, source, index), value.path)
    if isinstance(value, _ScopeReference):
        return _ScopeReference(_select_source_fact(value.owner, source, index))
    return value


def _plain_record(cls):
    """Only generated frozen record constructors preserve their input members."""
    return (
        inspect.isclass(cls)
        and type(cls) is type
        and is_dataclass(cls)
        and cls.__dataclass_params__.frozen
        and inspect.isfunction(cls.__init__)
        and cls.__init__.__code__.co_filename == "<string>"
        and not hasattr(cls, "__post_init__")
        and cls.__new__ is object.__new__
        and cls.__getattribute__ is object.__getattribute__
        and all(not hasattr(vars(base).get(field.name), "__get__")
                or type(vars(base).get(field.name)) is types.MemberDescriptorType
                for base in cls.__mro__ for field in fields(cls))
    )


def _returns_on_all_paths(body):
    if not body:
        return False
    last = body[-1]
    return isinstance(last, ast.Return) or (
        isinstance(last, ast.If) and _returns_on_all_paths(last.body) and _returns_on_all_paths(last.orelse)
    )


class _FunctionSyntax:
    """Conservative lexical facts shared by a normalized body's input contexts.

    These facts depend only on the original source, never on a receiver, a
    selected branch or a projected source sequence. Keep all argument-dependent
    reachability and escape decisions in build_context.
    """

    def __init__(self, node):
        nodes = []
        self.regions = {}
        pending = [(part, None) for part in reversed(node.body)]

        while pending:
            part, region = pending.pop()
            control = isinstance(part, (ast.If, ast.IfExp, ast.For))
            if region is None and not control:
                region = self.regions[part] = []
            if isinstance(part, ast.Lambda):
                parameters = part.args
                if not (parameters.posonlyargs or parameters.args or parameters.kwonlyargs
                        or parameters.vararg or parameters.kwarg
                        or any(isinstance(child, (ast.NamedExpr, ast.Yield, ast.YieldFrom))
                               for child in ast.walk(part.body))):
                    pending.append((part.body, region))
                continue
            if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            nodes.append(part)
            # Between control decisions, only these nodes are consumed by
            # call/return discovery or the source resource inventory.
            if region is not None and (control or isinstance(part, (ast.Call, ast.Return, ast.Name, ast.Attribute))):
                region.append(part)
            child_region = None if control else region
            pending.extend((child, child_region) for child in reversed(list(ast.iter_child_nodes(part))))

        self.stores, self.imports, self.aliases, self.reads = {}, {}, {}, {}
        # Only a direct unpack of an incoming parameter can project a
        # caller-proven row. Keep its arity and check it in each context.
        self.row_unpacks = {}
        for statement in node.body:
            if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                    and isinstance(statement.value, ast.Name)):
                target = statement.targets[0]
                if isinstance(target, (ast.Tuple, ast.List)) and all(isinstance(t, ast.Name) for t in target.elts):
                    for index, item in enumerate(target.elts):
                        self.row_unpacks[item.id] = (statement.value.id, index, len(target.elts), statement.end_lineno)
        self.calls, self.writes = [], set()
        self.owner_iterations = {}
        for part in nodes:
            if isinstance(part, ast.For) and isinstance(part.target, ast.Name):
                source = part.iter
                if isinstance(source, ast.Subscript) and isinstance(source.slice, ast.Slice):
                    source = source.value
                if isinstance(source, ast.Attribute):
                    first, last = part.body[0], part.body[-1]
                    self.owner_iterations.setdefault(part.target.id, []).append(
                        (source, (first.lineno, first.col_offset), (last.end_lineno, last.end_col_offset))
                    )
            if isinstance(part, ast.Name):
                counts = self.reads if isinstance(part.ctx, ast.Load) else self.stores
                counts[part.id] = counts.get(part.id, 0) + 1
            if isinstance(part, (ast.Import, ast.ImportFrom)):
                for item in part.names:
                    name = item.asname or (item.name if isinstance(part, ast.ImportFrom) else item.name.split('.')[0])
                    self.imports[name] = self.imports.get(name, 0) + 1
            if isinstance(part, ast.Assign) and len(part.targets) == 1:
                assignments = [(part.targets[0], part.value)]
                while assignments:
                    target, expression = assignments.pop()
                    if isinstance(target, ast.Name):
                        self.aliases[target.id] = expression
                    elif (isinstance(target, (ast.Tuple, ast.List))
                          and isinstance(expression, (ast.Tuple, ast.List))
                          and len(target.elts) == len(expression.elts)):
                        assignments.extend(reversed(list(zip(target.elts, expression.elts))))
            if isinstance(part, (ast.Subscript, ast.Attribute)) and not isinstance(part.ctx, ast.Load):
                self.writes.update(self.names(part.value))
            if isinstance(part, ast.Call):
                exposed = [*part.args, *(keyword.value for keyword in part.keywords)]
                if isinstance(part.func, ast.Attribute):
                    exposed.append(part.func.value)
                self.calls.append((part, tuple((item, self.names(item)) for item in exposed)))

        # Python leaves the last loop binding in scope. Only disjoint loop
        # bodies prove a new element independently on every iteration.
        self.owner_iterations = {
            name: iterations for name, iterations in self.owner_iterations.items()
            if all(previous[2] <= following[1] for previous, following in zip(iterations, iterations[1:]))
        }
        self.dependencies = {
            name: self.names(expression) for name, expression in self.aliases.items()
            if not isinstance(expression, (ast.Dict, ast.DictComp, ast.Tuple, ast.List))
        }
        self.record_dependencies = {
            name: self.dependencies[name] for name, expression in self.aliases.items()
            if isinstance(expression, (ast.Name, ast.Attribute))
        }

    def iteration_reads(self, node):
        """Only direct call arguments and receivers can prove element use."""
        if not self.owner_iterations:
            return {}
        direct = set()
        for call, _ in self.calls:
            if isinstance(call.func, ast.Attribute):
                direct.add(call.func.value)
            for arg in (*call.args, *(k.value for k in call.keywords)):
                direct.add(arg)
                if isinstance(arg, ast.Dict):
                    direct.update(arg.values)
                elif isinstance(arg, ast.Attribute):
                    direct.add(arg.value)

        reads, escaped = {}, set()
        # Include nested scopes and reads after the loop. A binding can
        # outlive the body, even across another loop with zero iterations.
        for part in ast.walk(node):
            if not isinstance(part, ast.Name) or not isinstance(part.ctx, ast.Load):
                continue
            iterations = self.owner_iterations.get(part.id)
            if not iterations:
                continue
            pos = (part.lineno, part.col_offset)
            source = next((src for src, first, last in iterations if first <= pos < last), None)
            if source is None or part not in direct:
                escaped.update(src for src, _, _ in iterations)
            else:
                reads.setdefault(source, []).append(part)
        return {src: uses for src, uses in reads.items() if src not in escaped}

    @staticmethod
    def names(expression):
        return frozenset(part.id for part in ast.walk(expression) if isinstance(part, ast.Name))


def _bind_template(entry_definitions, identity, receiver, parameters):
    for item in entry_definitions:
        item.update(free_template=receiver, function_templates=parameters, function_identity=identity)


def discover(sources, imported, *, preparation_receivers=None, preparation_guards=None, resource_inventory=None,
             template_calls=None):
    syntax = _declaration_syntax.get()
    if syntax is not None and syntax.host_queries is not None and (
            resource_inventory is not None or preparation_receivers is not None):
        return syntax.host_queries.discover(_discover, sources, imported, preparation_receivers,
                                           preparation_guards, resource_inventory)
    return _discover(sources, imported, preparation_receivers=preparation_receivers,
                     preparation_guards=preparation_guards, resource_inventory=resource_inventory,
                     template_calls=template_calls,
                     consulted=syntax.consulted if syntax is not None and resource_inventory is not None else None)


def _discover(sources, imported, *, preparation_receivers=None, preparation_guards=None, resource_inventory=None,
              template_calls=None, consulted=None):
    from taichi_forge.types.annotations import Template
    from taichi_forge.graph import GraphBuilder
    from taichi_forge.lang.field import ScalarField
    from taichi_forge.lang.matrix import Matrix, MatrixField, Vector
    from taichi_forge.lang.struct import StructField

    descriptors = {}
    # Signatures are stable for this pass. Bind each call separately and keep
    # classes and other callables with custom lookup out of the function cache.
    cached_signature = functools.lru_cache(maxsize=None)(inspect.signature)

    def signature_of(function):
        return cached_signature(function) if type(function) is types.FunctionType else inspect.signature(function)

    def static_member(cls, name, default=None):
        # Discovery neither executes models nor mutates their classes. Resolve
        # inherited descriptors once per pass, without invoking descriptors.
        # A later pass starts fresh after declaration/source normalization.
        # Use identity without executing a custom metaclass hash/equality.
        # Retain the class with its descriptor so identities cannot be reused.
        key = id(cls), name
        if key not in descriptors:
            descriptors[key] = cls, inspect.getattr_static(cls, name, default)
        return descriptors[key][1]

    owners, classes, functions, kernels, kernel_definitions = {}, {}, {}, {}, {}
    cached_sources = set()
    tensor_formulas = {}
    class_nodes, member_writes = {}, {}
    for module, _, _, _, tree, _, schemas, definitions in sources:
        namespace = vars(imported[module])
        for name, schema in schemas.items():
            identity = module + "." + name
            owners[identity] = schema
            classes[identity] = namespace[source_class(tree, name)]
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                function = namespace.get(node.name)
                if inspect.isfunction(function) and not node.decorator_list:
                    functions[function] = (module, node)
            elif isinstance(node, ast.ClassDef):
                cls = namespace.get(node.name)
                if inspect.isclass(cls):
                    if resource_inventory is not None:
                        class_nodes[cls] = node
                    for method in node.body:
                        if isinstance(method, ast.FunctionDef) and not method.decorator_list:
                            function = vars(cls).get(method.name)
                            if inspect.isfunction(function):
                                functions[function] = (module, method)
                        elif (resource_inventory is not None and isinstance(method, ast.FunctionDef)
                              and len(method.decorator_list) == 1
                              and isinstance(method.decorator_list[0], ast.Name)
                              and method.decorator_list[0].id == 'staticmethod'
                              and namespace.get('staticmethod', builtins.staticmethod) is builtins.staticmethod):
                            descriptor = vars(cls).get(method.name)
                            if type(descriptor) is staticmethod and inspect.isfunction(descriptor.__func__):
                                functions[descriptor.__func__] = (module, method)
                        elif (resource_inventory is not None and isinstance(method, ast.FunctionDef)
                              and len(method.decorator_list) == 1
                              and _source_value(method.decorator_list[0], namespace) is functools.cached_property):
                            descriptor = vars(cls).get(method.name)
                            if type(descriptor) is functools.cached_property and inspect.isfunction(descriptor.func):
                                functions[descriptor.func] = (module, method)
                                cached_sources.add(descriptor.func)
        for definition in definitions:
            if definition.get("error_interface") and resource_inventory is None:
                continue
            if definition["kind"] != "kernel" and resource_inventory is None:
                continue
            if definition["owner"] is None:
                entry = namespace.get(definition["node"].name)
            else:
                cls = namespace.get(source_class(tree, definition["owner"]))
                entry = static_member(cls, definition["node"].name, None) if inspect.isclass(cls) else None
            if resource_inventory is not None and inspect.isfunction(entry):
                functions[entry] = (module, definition["node"])
                if definition["kind"] in ("func", "real_func"):
                    from taichi_forge_build._kernel_edits import value_formula_interface

                    node = definition["node"]
                    args = node.args
                    result = node.body[-1]
                    if (not (args.vararg or args.kwarg or args.kwonlyargs or args.defaults)
                            and isinstance(result, ast.Return) and isinstance(result.value, ast.Call)
                            and value_formula_interface(node) is not None):
                        constructor = _source_value(result.value.func, namespace)
                        if constructor is Matrix or constructor is Vector:
                            tensor_formulas[entry] = len(args.posonlyargs) + len(args.args)
            kernel = getattr(entry, "_primal", None)
            if kernel is None:
                continue
            templates = [a.name for a in kernel.arguments if isinstance(a.annotation, Template)]
            if resource_inventory is not None or len(templates) > (1 if definition["owner"] is not None else 0):
                kernels.setdefault(entry, (module, definition, tuple(templates)))
                kernel_definitions.setdefault(entry, []).append(definition)
    # Free preparation already has a source-proven owner projection. Reuse its
    # normalized declarations (including helper-local aliases), with the actual
    # Python parameter name restored for ordinary call binding.
    preparations = {}
    if resource_inventory is None:
        for function, (module, node) in list(functions.items()):
            preparation = getattr(node, "_package_free_preparation", None)
            if preparation is None:
                continue
            owner, receiver, normalized = preparation

            class RestoreReceiver(ast.NodeTransformer):
                def __init__(self, parameter):
                    self.parameter = parameter

                def visit_Name(self, part):
                    if part.id == "self":
                        part.id = self.parameter
                    return part

                def visit_arg(self, part):
                    if part.arg == "self":
                        part.arg = self.parameter
                    return part

            restore = RestoreReceiver(receiver)
            functions[function] = (module, restore.visit(copy.deepcopy(normalized)))
            preparations[(module, owner, normalized.name)] = (function, receiver, restore)
    requested, request_sources = {}, {}
    for identity, schema in owners.items():
        if resource_inventory is not None:
            break
        for name, item in schema.items():
            if "input_expression" not in item:
                continue
            preparation = preparations.get((
                item.get("declaration_module"), item.get("declaration_owner"), item["input_method"]
            ))
            if preparation is not None:
                method, receiver, restore = preparation
                expression = restore.visit(copy.deepcopy(item["input_expression"]))
            else:
                method = static_member(classes[identity], item["input_method"], None)
                receiver, expression = "self", item["input_expression"]
            if method not in functions:
                raise ValueError("Prepared input method is outside its ordinary source definition: "
                                 + identity + "." + item["input_method"] + " (" + name + ")")
            request_sources[id(item)] = receiver, expression
            requested.setdefault(method, []).append((identity, name, item))
    if not kernels and not requested and preparation_receivers is None:
        return {}, []

    if template_calls is not None and not requested:
        # Host source, declarations and template signatures have the same
        # frozen inputs. Bind the recorded calls to current kernel objects.
        result = {}
        for entry, (_, definition, parameters) in kernels.items():
            identity = entry.__module__ + "." + entry.__qualname__
            descriptor = template_calls.get(identity)
            if descriptor is None:
                continue
            receiver = descriptor["receiver"]
            _bind_template(kernel_definitions[entry], identity, receiver, parameters)
            for owner, cases in descriptor["owners"].items():
                for case in cases:
                    result.setdefault(owner, []).append(dict(
                        kernel=entry, definition=identity, receiver=receiver, templates=case["values"],
                        resources=case.get("resources", {}), owner_inputs=case.get("inputs", {}),
                        field_inputs=case.get("fields", {}), node=definition["node"],
                    ))
        return result, []

    # A public constructor annotation names a source class, not the last
    # resource context produced for that class. Preserve its declared family
    # at Host call sites; each numerical callee still receives only its actual
    # typed tuple. Do not multiply the enclosing orchestration owner itself.
    from ._package_input_families import owner_annotation_types

    class_contexts = {}
    for identity, cls in classes.items():
        class_contexts.setdefault(cls, []).append(identity)
    input_families = {}
    for identity, schema in owners.items():
        constructor = classes[identity].__init__
        if not inspect.isfunction(constructor):
            continue
        parameters = signature_of(constructor).parameters
        for name, item in schema.items():
            if item.get('kind') != 'owner_input' or 'input_parameter' not in item:
                continue
            parameter = parameters.get(item['input_parameter'])
            if parameter is None:
                continue
            kinds = owner_annotation_types(parameter.annotation, constructor.__globals__)
            # Explicit union selections are already exact contexts. Only a
            # single annotated class can stand for its nested input family.
            if kinds and len(kinds) == 1 and len(class_contexts.get(kinds[0], ())) > 1:
                input_families[identity, name] = tuple(class_contexts[kinds[0]])

    pending = deque()
    host_array_inputs = {}
    annotation_namespaces = {}
    module_nodes = {module: tree for module, _, _, _, tree, _, _, _ in sources}
    def annotation_fact(annotation, function, identity, name, parameter):
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                annotation = ast.parse(annotation.value, mode="eval").body
            except SyntaxError:
                return None
        namespace = function.__globals__
        declared = _source_value(annotation, namespace)
        if declared is None:
            # TYPE_CHECKING imports may name classes already
            # present in the actual source closure. Reuse import
            # resolution without importing annotation-only code.
            origin = function.__module__
            if origin not in annotation_namespaces:
                annotation_namespaces[origin] = source_function_namespace(
                    function, module_nodes[origin], imported, signature=signature_of)
            namespace = annotation_namespaces[origin]
            declared = _source_value(annotation, namespace)
        if declared is GraphBuilder:
            return _Graph()
        else:
            from ._package_input_families import owner_annotation_types
            from ._package_types import type_spec
            from taichi_forge.types._argument_descriptor import describe_annotation
            from taichi_forge.types.ndarray_type import NdarrayType

            kinds = owner_annotation_types(annotation, namespace)
            # Constructor inputs may give a single source class several
            # declared layouts. Preserve their complete tuples, not a guessed
            # receiver or a product of the individual input fields.
            if kinds and all(kind in class_contexts for kind in kinds):
                root = identity + ":" + parameter
                choices = tuple(_Owner(context, root) for kind in kinds for context in class_contexts[kind])
                return choices[0] if len(choices) == 1 else _Choice((identity, name, parameter), choices)
            elif isinstance(declared, NdarrayType):
                descriptor = describe_annotation(declared)
                if (descriptor.element is not None and descriptor.element.is_complete
                        and descriptor.element.category in ('scalar', 'tensor')
                        and type(declared.ndim) is int and declared.ndim >= 0
                        and not declared.needs_grad):
                    element = type_spec(declared.dtype, imported[function.__module__])
                    return _FieldABI(json.dumps(element, sort_keys=True), declared.ndim)

    def typed_inputs(function, identity, name, initial):
        inputs = dict(initial)
        node = functions[function][1]
        for parameter in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if parameter.arg in initial or parameter.annotation is None:
                continue
            fact = annotation_fact(parameter.annotation, function, identity, name, parameter.arg)
            if fact is not None:
                inputs[parameter.arg] = fact
        if not initial and not any(isinstance(item, (_Owner, _Choice)) for item in inputs.values()):
            return  # A free Host forwarder needs a real declared receiver.
        for parameter, fact in inputs.items():
            if isinstance(fact, _FieldABI):
                host_array_inputs.setdefault(function, {})[parameter] = fact
        if preparation_receivers is None:
            for parameter in signature_of(function).parameters:
                inputs.setdefault(parameter, _UnboundInput((identity, name, parameter)))
        for context in _choice_contexts(inputs):
            pending.append((function, context, (function,), None))

    if resource_inventory is None and preparation_receivers is None:
        for function, (module, node) in functions.items():
            if (function.__qualname__ == node.name and function.__module__ == module
                    and not node.decorator_list):
                typed_inputs(function, module + '.' + node.name, node.name, {})

    for identity, cls in classes.items():
        if resource_inventory is not None:
            break
        seen = set()
        for base in cls.__mro__:
            for name, function in vars(base).items():
                if name in seen:
                    continue
                seen.add(name)
                if inspect.isfunction(function) and function in functions:
                    parameters = list(signature_of(function).parameters)
                    if parameters and parameters[0] == "self":
                        typed_inputs(function, identity, name, {"self": _Owner(identity)})

    inventory = set()
    if resource_inventory is not None:
        identity, method = resource_inventory
        function = static_member(classes[identity], method, None)
        if function not in functions or function in kernels:
            raise ValueError("Write inventory requires an ordinary recording definition: " + identity + "." + method)
        try:
            inputs = signature_of(function).bind(_Owner(identity), _Graph()).arguments
        except TypeError as error:
            raise ValueError("Write inventory recording requires its owner and a Graph builder") from error
        pending.append((function, dict(inputs), (function,), None))

    visited, domains, covered, failures = set(), {}, set(), []
    deferred_inputs = {}
    complete_inputs = {}
    invalid = set()
    return_cache = {}
    binding_domains = {}
    guard_parents = {}
    # Keep a strong reference per read until that exact element reaches
    # a Kernel template. Equal owner types alone do not prove forwarding.
    pending_elements = {}
    declaration_syntax = _declaration_syntax.get()
    syntax = declaration_syntax.functions if declaration_syntax is not None else {}

    def source_calls(node):
        # Coverage includes calls in nested definitions and annotations, unlike
        # the calls in _FunctionSyntax's lexical scope. Keep ast.walk order.
        cache = declaration_syntax.calls if declaration_syntax is not None else None
        if cache is None:
            return (part for part in ast.walk(node) if isinstance(part, ast.Call))
        if node not in cache:
            cache[node] = tuple(part for part in ast.walk(node) if isinstance(part, ast.Call))
        return cache[node]

    def shadows_cached_member(base, name):
        if base not in class_nodes:
            return False
        if base not in member_writes:
            member_writes[base] = {
                part.attr for part in ast.walk(class_nodes[base])
                if isinstance(part, ast.Attribute) and not isinstance(part.ctx, ast.Load)
                and isinstance(part.value, ast.Name) and part.value.id == 'self'
            }
        return name in member_writes[base]

    def record(callee, inputs, call, module, chain=()):
        call_site = getattr(call, '_package_call_site', id(call))
        if resource_inventory is not None:
            # A target-projected, literal-only NoReturn interface cannot write
            # device resources. Preserve its identity through Host dispatch so
            # it stays distinguishable from an unresolved Kernel.
            if kernels[callee][1].get("error_interface"):
                return
            if any(inputs.get(name) is None for name in kernels[callee][2]):
                missing = ', '.join(name for name in kernels[callee][2] if inputs.get(name) is None)
                failures.append(f"{module}:{call.lineno}: write inventory Kernel {callee.__qualname__} "
                                f"has unproven template inputs: {missing}")
                return
            for name in kernels[callee][2]:
                pending_elements.pop(id(inputs[name]), None)
            pending.append((callee, inputs, (*chain, callee), call_site))
            return
        origin, definition, parameters = kernels[callee]
        missing = [key for key in parameters if _has_unbound_input(inputs.get(key))]
        if missing:
            known = tuple((key, inputs[key].identity) for key in parameters
                          if isinstance(inputs.get(key), _Owner))
            deferred_inputs[(callee, call_site, known)] = (
                f"{module}:{call.lineno}: free Kernel {origin}.{definition['name']} "
                f"has an unproven template input: {', '.join(missing)}")
            return
        receivers = [key for key in parameters if isinstance(inputs.get(key), _Owner)]
        if not receivers:
            failures.append(
                f"{module}:{call.lineno}: free Kernel {origin}.{definition['name']} "
                "requires a definition-proven owner receiver"
            )
            invalid.add(callee)
            return
        receiver = receivers[0]
        owner = inputs[receiver]
        try:
            values, resources, field_inputs = [], [], []
            for key in parameters:
                if key in receivers:
                    continue
                item = inputs.get(key)
                if isinstance(item, _FieldABI):
                    field_inputs.append((key, None, item))
                elif isinstance(item, _Resource):
                    if item.optional:
                        raise ValueError("Optional Field forwarding requires its declared presence binding")
                    path = (*item.owner.path, *item.path)
                    sources = [
                        name for name in receivers
                        if (item.owner.root or item.owner.identity)
                        == (inputs[name].root or inputs[name].identity)
                        and path[:len(inputs[name].path)] == inputs[name].path
                    ]
                    if not sources:
                        field_inputs.append((key, item.owner.identity, item.path))
                        continue
                    source = max(sources, key=lambda name: len(inputs[name].path))
                    relative = path[len(inputs[source].path):]
                    resources.append((key, source, relative))
                else:
                    values.append((key, _literal_key(item)))
            owner_inputs = (tuple((key, inputs[key].identity) for key in receivers)
                            if len(receivers) > 1 or field_inputs else ())
            resources = [(key, ("_arg_" + source, *relative) if owner_inputs else relative)
                         for key, source, relative in resources]
        except ValueError as error:
            failures.append(
                f"{module}:{call.lineno}: free Kernel {origin}.{definition['name']} "
                f"has an unproven template input {key!r}: {error}"
            )
            invalid.add(callee)
            return
        domains.setdefault(callee, set()).add(
            (owner.identity, receiver, tuple(values), tuple(resources), owner_inputs, tuple(field_inputs)))
        complete_inputs.setdefault((callee, call_site), set()).add(
            tuple((key, inputs[key].identity) for key in receivers))
        covered.add(call_site)

    def source_callable(expression, namespace):
        if resource_inventory is not None and hasattr(expression, '_package_source_callable'):
            return expression._package_source_callable
        result = _source_value(expression, namespace)
        if result is None and isinstance(expression, ast.Attribute):
            cls = _source_value(expression.value, namespace)
            if inspect.isclass(cls):
                result = static_member(cls, expression.attr, None)
        return result

    namespaces = {}
    scope_factories = {}

    def scope_factory(callee, call):
        from ._package_factories import prove_factory
        key = (callee, ast.dump(call))
        if key not in scope_factories:
            try:
                normalized = prove_factory(callee, call)
            except (TypeError, ValueError, OSError):
                normalized = None
            scope_factories[key] = (normalized if getattr(normalized, '_package_role', None)
                                   == 'experimental.ResourceScope' else None)
        return scope_factories[key]
    sequence_projector = None
    cached_inventories = {}
    iteration_failures = {}

    def function_namespace(function):
        if function in namespaces:
            return namespaces[function]
        _, node = functions[function]
        namespace = source_function_namespace(
            inspect.unwrap(function) if resource_inventory is not None else function,
            node, imported, signature=signature_of,
        )
        namespaces[function] = namespace
        return namespace

    def member(owner, name):
        if isinstance(owner, _Record):
            return dict(owner.items).get(name)
        if not isinstance(owner, _Owner):
            return None
        item = owners[owner.identity].get(name, {})
        # Only an explicit, unconditional None declaration supplies this
        # template key. A Python initializer alone is not a domain. Keep the
        # fact separate from _Literal so analysis cannot remove a Host branch
        # after a later binding. Dispatch still checks the actual argument.
        if (resource_inventory is None and not item.get("conditions")
                and (item.get("kind") == "constant" and item.get("value") == static_key(None)
                     or item.get("kind") == "static" and item.get("kernel_only")
                     and item.get("choices") == [static_key(None)] and not item.get("excluded_static_pairs"))):
            return _TemplateNone()

        def owner_fact(kinds):
            root, path = owner.root or owner.identity, (*owner.path, name)
            choices = tuple(_Owner(kind, root, path) for kind in kinds)
            # A conditional owner binding has an absent arm in its resource
            # contract. Forwarding it through Host aliases must retain that
            # legal None input instead of publishing only the present type.
            # Read inventories still describe the present allocation itself.
            if resource_inventory is None and item.get('conditions'):
                choices += (_Literal(None),)
            return choices[0] if len(choices) == 1 else _Choice((root, path), choices)

        family = input_families.get((owner.identity, name))
        if family:
            return owner_fact(family)
        alternatives = tuple(dict.fromkeys(choice.get('owner_type') for choice in item.get('owner_alternatives', ())))
        if resource_inventory is not None and len(alternatives) > 1 and all(kind in owners for kind in alternatives):
            root, path = owner.root or owner.identity, (*owner.path, name)
            return _Choice((root, path), tuple(_Owner(kind, root, path) for kind in alternatives))
        if resource_inventory is not None and isinstance(static_member(classes[owner.identity], name, None), property):
            inventory.add((owner.identity, ()))
        if resource_inventory is not None and (
            item.get("kind") == "host_owner_sequence"
            or item.get("kind") in ("owner", "owner_input") and item.get("owner_type") not in owners
            or len({choice["owner_type"] for choice in item.get("owner_alternatives", ())}) > 1
        ):
            inventory.add((owner.identity, ()))
        if item.get("kind") in ("owner", "owner_input") and item.get("owner_type") in owners:
            if len({choice["owner_type"] for choice in item.get("owner_alternatives", ())}) > 1:
                return None  # A choice is not evidence for its first receiver type.
            return owner_fact((item["owner_type"],))
        if resource_inventory is not None and item.get("kind") == "ndarray" and item.get("external"):
            # A typed port can alias storage in a sequence, including a
            # conditional allocation hidden behind the public member.
            inventory.add((owner.identity, (name,)))
        if item.get("kind") in ("dense_field", "model_tensor_field", "borrowed_field", "fixed_snode_field") or (
            resource_inventory is not None and item.get("kind") == "field_like"
        ):
            return _Resource(owner, tuple(item.get("path", (name,))))
        return None

    def attribute(receiver, name):
        if isinstance(receiver, _AbsentMember) or isinstance(receiver, _Literal) and receiver.value is None:
            # None remains a valid argument in its own right. It cannot supply
            # a Field or a bound method, so this arm contributes no call-site
            # signature. Unknown receivers still return an unproven fact below.
            return _AbsentMember()
        if isinstance(receiver, _UnboundInput):
            return receiver
        if isinstance(receiver, _CallableMetadata):
            return _CallableMetadata(receiver.source, (*receiver.path, name))
        if isinstance(receiver, _ScopeReference):
            item = member(receiver.owner, name)
            if item is not None:
                return item
            return receiver  # Unknown scope use retains its owner at the call boundary.
        if isinstance(receiver, _Choice):
            return _Choice(receiver.source, tuple(attribute(item, name) for item in receiver.alternatives))
        item = member(receiver, name)
        if item is not None:
            return item
        if isinstance(receiver, _Owner):
            method = static_member(classes[receiver.identity], name, None)
            if resource_inventory is not None and type(method) is staticmethod and method.__func__ in functions:
                return _Host(method.__func__)
            if inspect.isfunction(method) and method in kernels:
                return _Kernel(method, receiver)
            if inspect.isfunction(method) and method in functions:
                return _Host(method, receiver)
        if resource_inventory is not None and isinstance(receiver, _Record):
            method = static_member(receiver.cls, name, None)
            if inspect.isfunction(method) and method in functions:
                return _Host(method, receiver)
        return None

    try:
        @contextmanager
        def build_context(function, arguments, return_chain):
            nonlocal sequence_projector
            try:
                module, node = functions[function]
                namespace = function_namespace(function)
                # A rebinding invalidates an earlier owner fact. Nested definitions have
                # their own lexical scope and cannot lend assignments to this call.
                nodes = []
                source_only_calls = set()
                source_expression_choices = {}
                condition_value = None

                def source_projection():
                    nonlocal sequence_projector
                    from ._package_source_sequences import SourceSequences
                    if sequence_projector is None:
                        sequence_projector = SourceSequences(sources, imported, inventory=True)
                        for callee, (_, definition) in functions.items():
                            if not definition.decorator_list or callee in cached_sources:
                                sequence_projector.functions[callee] = (definition, callee.__globals__)
                    projection = copy.copy(sequence_projector)
                    projection.resolve_method = sequence_method
                    projection.resolve_cached = sequence_cached
                    projection.resolve_namespace = function_namespace
                    return projection

                def sequence_environment():
                    def syntax(fact):
                        if (isinstance(fact, _Choice) and fact.alternatives
                                and all(isinstance(item, tuple) for item in fact.alternatives)
                                and len({len(item) for item in fact.alternatives}) == 1):
                            # Preserve positional unpacking and the common choice ID,
                            # without selecting every other operation in the recipe.
                            return ast.Tuple([
                                syntax(_Choice(fact.source, tuple(item[index] for item in fact.alternatives)))
                                for index in range(len(fact.alternatives[0]))
                            ], ast.Load())
                        if isinstance(fact, _FixedTuple):
                            return ast.Tuple([syntax(item) for item in fact.items], ast.Load())
                        if isinstance(fact, (tuple, _SourceDomain)):
                            expression = ast.Tuple([syntax(item) for item in (fact.items if isinstance(fact, _SourceDomain) else fact)], ast.Load())
                            if isinstance(fact, _SourceDomain):
                                expression._package_source_domain = True
                            return expression
                        expression = ast.Name('_package_input_fact', ast.Load())
                        expression._package_input_fact = fact
                        return expression
                    try:
                        return {name: syntax(fact) if isinstance(fact, (tuple, _SourceDomain, _FixedTuple)) else ast.Name(name, ast.Load())
                                for name, fact in arguments.items()}
                    finally:
                        syntax = None

                def walk(statement):
                    nonlocal sequence_projector
                    region = lexical.regions.get(statement)
                    if region is not None:
                        for part in region:
                            if isinstance(part, (ast.If, ast.IfExp, ast.For)):
                                walk(part)
                            else:
                                nodes.append(part)
                        return
                    if isinstance(statement, ast.Lambda):
                        parameters = statement.args
                        if not (
                            parameters.posonlyargs
                            or parameters.args
                            or parameters.kwonlyargs
                            or parameters.vararg
                            or parameters.kwarg
                            or any(
                                isinstance(part, (ast.NamedExpr, ast.Yield, ast.YieldFrom)) for part in ast.walk(statement.body)
                            )
                        ):
                            # A zero-argument Host callback retains its enclosing
                            # stable input facts. Discover its body without invoking
                            # the callback or its scheduler/profiler.
                            walk(statement.body)
                        return
                    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        return
                    if condition_value is not None and isinstance(statement, ast.For):
                        from ._package_source_sequences import SourceSequences, UnprovenSourceSequence

                        projection = source_projection()
                        try:
                            iteration = statement.iter
                            environment = sequence_environment()
                            substitution = _InventoryLocalAliases(aliases, stores, tainted)
                            iteration = substitution.visit(copy.deepcopy(statement.iter))
                            from taichi_forge.lang.impl import static
                            static_iteration = (isinstance(iteration, ast.Call) and source_callable(iteration.func, namespace) is static
                                                and len(iteration.args) == 1 and not iteration.keywords)
                            if static_iteration:
                                iteration = iteration.args[0]
                            # Keep the proven receiver resolver local to this lexical
                            # context; nested discovery must not replace another call's
                            # bindings. Choice IDs remain shared by the source analysis.
                            sequence = (projection.iteration(iteration, environment, namespace, ()) if static_iteration else
                                        projection.sequence(projection.value(iteration, environment, namespace)))
                            if not sequence_projector.immutable(sequence):
                                raise UnprovenSourceSequence('Iteration requires an immutable source sequence')
                            names = {part.id for part in ast.walk(statement.target) if isinstance(part, ast.Name)}
                            if any(isinstance(part, ast.Name) and part.id in names and not isinstance(part.ctx, ast.Load)
                                   for body in statement.body for part in ast.walk(body)):
                                raise UnprovenSourceSequence('Iteration source is rebound in the loop body')
                        except (UnprovenSourceSequence, TypeError) as error:
                            if (isinstance(iteration, ast.Call)
                                    and source_callable(iteration.func, namespace) in sequence_projector.functions
                                    or isinstance(statement.iter, ast.Attribute) and sequence_cached(statement.iter) is not None):
                                iteration_failures.setdefault(function, set()).add(str(error))
                        else:
                            # The source-only projector proved these expressions without
                            # executing application code. Do not rediscover a selected
                            # local helper as an opaque owner escape in the generic pass.
                            source_only_calls.update(id(part) for expression in substitution.used
                                                     for part in ast.walk(expression) if isinstance(part, ast.Call))
                            for item in sequence.values:
                                bindings = {}
                                sequence_projector.bind(statement.target, item, bindings)

                                iteration = _InventoryIteration(sequence_projector, bindings)
                                for body in statement.body:
                                    walk(iteration.statement(body, lexical))
                            for body in statement.orelse:
                                walk(body)
                            return
                    if (resource_inventory is not None and condition_value is not None
                            and isinstance(statement, (ast.If, ast.IfExp))):
                        fact = value(statement.test)
                        if isinstance(fact, _Choice) and fact.source[0] == 'source_sequence':
                            class SelectSource(ast.NodeTransformer):
                                def __init__(self, index):
                                    self.index = index

                                def visit_Name(self, part):
                                    if isinstance(part.ctx, ast.Load):
                                        original = value(part)
                                        selected = _select_source_fact(original, fact.source, self.index)
                                        if selected != original:
                                            part._package_input_fact = selected
                                    return part

                                def visit_IfExp(self, part):
                                    if getattr(part, '_package_source_choice', None) == fact.source[1]:
                                        return self.visit(part.body if self.index == 0 else part.orelse)
                                    original = value(part)
                                    if isinstance(original, _Choice) and original.source == fact.source:
                                        return self.visit(part.body if self.index == 0 else part.orelse)
                                    return self.generic_visit(part)
                            for index in range(len(fact.alternatives)):
                                walk(SelectSource(index).visit(copy.deepcopy(statement)))
                            return
                    nodes.append(statement)
                    if condition_value is not None and isinstance(statement, (ast.If, ast.IfExp)):
                        choice = condition_value(statement.test)
                        if choice is not None:
                            walk(statement.test)
                            selected = statement.body if choice else statement.orelse
                            for child in selected if isinstance(selected, list) else [selected]:
                                walk(child)
                            return
                        if resource_inventory is None:
                            # Narrow declared optional owners only on a branch
                            # whose explicit presence test proves that arm. Do
                            # not enumerate unrelated Host configuration axes.
                            tests = (statement.test.values if isinstance(statement.test, ast.BoolOp)
                                     and isinstance(statement.test.op, ast.And) else [statement.test])
                            selections = {}
                            for test in tests:
                                if not (isinstance(test, ast.Compare) and len(test.ops) == 1
                                        and isinstance(test.ops[0], ast.IsNot)):
                                    continue
                                left, right = value(test.left), value(test.comparators[0])
                                if isinstance(left, _Literal) and left.value is None:
                                    left, right = right, left
                                if not (isinstance(right, _Literal) and right.value is None
                                        and isinstance(left, _Choice)):
                                    continue
                                present = [i for i, arm in enumerate(left.alternatives) if isinstance(arm, _Owner)]
                                if len(present) == 1 and all(isinstance(arm, _Owner) or
                                        isinstance(arm, _Literal) and arm.value is None for arm in left.alternatives):
                                    selections[left.source] = present[0]
                            if selections:
                                class SelectPresent(_SourceProjection):
                                    def visit(self, part):
                                        if isinstance(part, (ast.Name, ast.Attribute)) and isinstance(part.ctx, ast.Load):
                                            original = value(part)
                                            selected = original
                                            for source, index in selections.items():
                                                selected = _select_source_fact(selected, source, index)
                                            if selected != original:
                                                part = copy.copy(part)
                                                part._package_input_fact = selected
                                                return part
                                        return super().visit(part)
                                walk(statement.test)
                                body = statement.body if isinstance(statement.body, list) else [statement.body]
                                for child in body:
                                    walk(SelectPresent().visit(child))
                                other = statement.orelse if isinstance(statement.orelse, list) else [statement.orelse]
                                for child in other:
                                    walk(child)
                                return
                    for child in ast.iter_child_nodes(statement):
                        walk(child)

                if node not in syntax:
                    syntax[node] = _FunctionSyntax(node)
                lexical = syntax[node]
                stores, aliases = lexical.stores, lexical.aliases
                # Imported names invalidate only matching incoming arguments, as
                # before. Never add that context-specific fact to the summary.
                imported_arguments = lexical.imports.keys() & arguments.keys()
                if imported_arguments:
                    stores = dict(stores)
                    for name in imported_arguments:
                        stores[name] = stores.get(name, 0) + lexical.imports[name]
                local_names = set(stores) | set(signature_of(function).parameters)

                def source_value(expression):
                    if (
                        isinstance(expression, ast.Name)
                        and expression.id in ("getattr", "hasattr", "callable", "dict", "isinstance", "id", "type")
                        and expression.id not in local_names
                    ):
                        builtin = getattr(builtins, expression.id)
                        supplied = namespace.get('__builtins__', vars(builtins))
                        supplied = supplied if isinstance(supplied, dict) else vars(supplied)
                        if namespace.get(expression.id, supplied.get(expression.id)) is builtin:
                            return builtin
                    return source_callable(expression, namespace)

                def graph_source(expression, visiting=()):
                    if isinstance(expression, ast.Name):
                        if expression.id in arguments and expression.id not in stores:
                            return isinstance(arguments[expression.id], _Graph)
                        if expression.id in aliases and stores.get(expression.id) == 1 and expression.id not in visiting:
                            return graph_source(aliases[expression.id], (*visiting, expression.id))
                    if isinstance(expression, ast.IfExp):
                        return graph_source(expression.body, visiting) and graph_source(expression.orelse, visiting)
                    if isinstance(expression, ast.Call):
                        if isinstance(expression.func, ast.Attribute) and expression.func.attr == "create_sequential":
                            return graph_source(expression.func.value, visiting)
                        root = expression.func
                        while isinstance(root, ast.Attribute):
                            root = root.value
                        return (
                            isinstance(root, ast.Name)
                            and root.id not in local_names
                            and _source_value(expression.func, namespace) is GraphBuilder
                            and not expression.args
                            and not expression.keywords
                        )
                    return False

                # A mapping passed through ordinary forwarding must remain unchanged.
                # Unknown calls and item writes invalidate its source, including aliases.
                tainted, record_tainted = set(lexical.writes), set(lexical.writes)
                dependencies, record_dependencies = lexical.dependencies, lexical.record_dependencies
                reads = lexical.reads

                def retained(name, visited=()):
                    if name in visited:
                        return False
                    return reads.get(name, 0) > 1 or any(
                        retained(item, (*visited, name)) for item in dependencies.get(name, ())
                    )

                def record_retained(name, visited=()):
                    if name in visited:
                        return False
                    return reads.get(name, 0) > 1 or any(
                        record_retained(item, (*visited, name)) for item in record_dependencies.get(name, ())
                    )

                def declared_receiver(expression, visiting=()):
                    if isinstance(expression, ast.Name):
                        name = expression.id
                        if name in arguments and name not in stores:
                            return arguments[name]
                        if name in aliases and stores.get(name) == 1 and name not in visiting:
                            return declared_receiver(aliases[name], (*visiting, name))
                    if isinstance(expression, ast.Attribute):
                        return member(declared_receiver(expression.value, visiting), expression.attr)
                    return None

                for part, exposed in lexical.calls:
                    resolved = source_value(part.func)
                    if isinstance(part.func, ast.Attribute):
                        receiver = declared_receiver(part.func.value)
                        if isinstance(receiver, _Owner):
                            resolved = static_member(classes[receiver.identity], part.func.attr, None)
                    known = (
                        (inspect.isfunction(resolved) and (resolved in functions or resolved in kernels))
                        or _plain_record(resolved)
                        or resolved is builtins.getattr
                    )
                    # Known local forwarding parameters are resolved below. Their
                    # mapping effects are checked in their own source context.
                    if isinstance(part.func, ast.Name) and isinstance(arguments.get(part.func.id), _Kernel):
                        known = True
                    pure_mapping_use = isinstance(part.func, ast.Attribute) and (
                        (part.func.attr in ("dispatch", "private_scalar", "_bind_internal_scalar") and graph_source(part.func.value))
                        or (part.func.attr == "items" and not part.args and not part.keywords)
                    )
                    # A proven Graph private_scalar consumes a Python numeric value;
                    # reading a frozen record member here cannot mutate the record.
                    # An unrelated object's method with this name is still opaque.
                    if not pure_mapping_use and not getattr(part, "_package_resource_metadata", False):
                        tainted.update(
                            name for _, names in exposed for name in names
                            if not known or retained(name)
                        )
                        # Reading several members of a frozen record to supply a
                        # Kernel does not expose the record itself for mutation.
                        # Unknown Host calls and repeated whole-record forwarding
                        # retain the conservative escape check.
                        record_tainted.update(
                            name for item, names in exposed for name in names
                            if (
                                not known
                                or resolved not in kernels
                                and resolved is not builtins.getattr
                                and isinstance(item, ast.Name)
                                and record_retained(name)
                            )
                        )
                for taint_set, edges in ((tainted, dependencies), (record_tainted, record_dependencies)):
                    pending_taints = list(taint_set)
                    while pending_taints:
                        for dependency in edges.get(pending_taints.pop(), ()):
                            if dependency not in taint_set:
                                taint_set.add(dependency)
                                pending_taints.append(dependency)

                iteration_elements = {}

                def value(expression, visiting=(), bindings=None):
                    if getattr(expression, '_package_unknown_iteration', False):
                        return None
                    if hasattr(expression, '_package_input_fact'):
                        return expression._package_input_fact
                    bindings = bindings or {}

                    def child(item):
                        return value(item, visiting, bindings)

                    def source(item):
                        if hasattr(item, '_package_source_callable'):
                            return item._package_source_callable
                        root = item
                        while isinstance(root, ast.Attribute):
                            root = root.value
                        if isinstance(root, ast.Name) and (root.id in local_names or root.id in bindings):
                            return None
                        return source_value(item)

                    if isinstance(expression, ast.Name):
                        name = expression.id
                        if name in bindings:
                            return bindings[name]
                        iterations = lexical.owner_iterations.get(name)
                        if (iterations and stores.get(name) == len(iterations)
                                and name not in lexical.imports and name not in visiting):
                            position = (expression.lineno, expression.col_offset)
                            for source, first, last in iterations:
                                if not first <= position < last:
                                    continue
                                sequence_owner = value(source.value, (*visiting, name), bindings)
                                if isinstance(sequence_owner, _Owner):
                                    sequence = owners[sequence_owner.identity].get(source.attr, {})
                                    if sequence.get("kind") == "host_owner_sequence":
                                        kinds = sequence.get("owner_types") or tuple(dict.fromkeys(
                                            item["owner_type"] for item in sequence.get("constructors", ())))
                                        if kinds and all(kind in owners for kind in kinds):
                                            origin = (function.__qualname__, source.lineno, name)
                                            alternatives = tuple(_Owner(kind) for kind in kinds)
                                            if resource_inventory is not None:
                                                alternatives = iteration_elements.setdefault(
                                                    (expression, tuple(kinds)), alternatives)
                                            return alternatives[0] if len(kinds) == 1 else _Choice(origin, alternatives)
                        if name in arguments and name not in stores:
                            item = arguments[name]
                            return (
                                None
                                if (
                                    isinstance(item, _Mapping)
                                    and name in tainted
                                    or isinstance(item, _Record)
                                    and name in record_tainted
                                )
                                else item
                            )
                        if name in lexical.row_unpacks and stores.get(name) == 1 and name not in lexical.imports:
                            parameter, index, width, end = lexical.row_unpacks[name]
                            if parameter not in stores and getattr(expression, "lineno", 0) > end:
                                row = arguments.get(parameter)
                                if isinstance(row, _UnboundInput):
                                    return row
                                if (isinstance(row, _FixedTuple) and len(row.items) == width
                                        and all(isinstance(v, _Literal) for v in row.items)):
                                    return row.items[index]
                        if name in aliases and stores.get(name) == 1 and name not in visiting:
                            item = value(aliases[name], (*visiting, name), bindings)
                            return (
                                None
                                if (
                                    isinstance(item, _Mapping)
                                    and name in tainted
                                    or isinstance(item, _Record)
                                    and name in record_tainted
                                )
                                else item
                            )
                        if name not in local_names:
                            resolved = _source_value(expression, namespace)
                            if inspect.isfunction(resolved) and resolved in kernels:
                                return _Kernel(resolved)
                            from ._component import _module_final

                            if type(resolved) in (bool, int, float, str) and _module_final(function.__globals__, name):
                                return _Literal(resolved)
                            if resource_inventory is not None and (name in namespace):
                                from ._package_factories import _literal
                                if _literal(resolved):
                                    return _Literal(resolved)
                        return None
                    if isinstance(expression, ast.Attribute):
                        receiver = child(expression.value)
                        item = attribute(receiver, expression.attr)
                        if item is not None:
                            return item
                        resolved = source(expression)
                        if inspect.isfunction(resolved) and resolved in kernels:
                            return _Kernel(resolved)
                        if resource_inventory is not None and isinstance(receiver, _Owner):
                            target = sequence_cached(expression, receiver)
                            if target is not None:
                                # A cached recipe may cross a Host call before it is
                                # iterated. Reuse the direct-loop proof and keep the
                                # receiver and choice IDs, never a concrete order or
                                # iteration count. Only the prepared Graph selects writes.
                                key = target, receiver
                                if key not in cached_inventories:
                                    from ._package_source_sequences import UnprovenSourceSequence

                                    cached_inventories[key] = None
                                    origin = ast.Name("_package_input_fact", ast.Load())
                                    origin._package_input_fact = receiver
                                    try:
                                        projection = source_projection()
                                        sequence = projection.invoke(target, [origin], {}, ())
                                        if projection.immutable(sequence):
                                            syntax = projection.syntax(sequence, allow_domain=True)
                                            cached_inventories[key] = child(syntax)
                                    except (UnprovenSourceSequence, TypeError) as error:
                                        iteration_failures.setdefault(function, set()).add(str(error))
                                return cached_inventories[key]
                    if isinstance(expression, (ast.Tuple, ast.List)):
                        items = tuple(child(item) for item in expression.elts)
                        if (resource_inventory is None and isinstance(expression, ast.Tuple) and items
                                and (all(isinstance(v, (_Resource, _FieldABI)) for v in items)
                                     or getattr(expression, "_package_static_row", False)
                                     and all(isinstance(v, _Literal) for v in items))):
                            return _FixedTuple(items)
                        return (_SourceDomain(items) if resource_inventory is not None
                                and getattr(expression, '_package_source_domain', False) else items)
                    if isinstance(expression, ast.Constant) and (
                        expression.value is None or type(expression.value) in (bool, int, float, str)
                    ):
                        return _Literal(expression.value)
                    if isinstance(expression, ast.BinOp) and isinstance(expression.op, ast.Add):
                        left, right = child(expression.left), child(expression.right)
                        if isinstance(left, _Literal) and isinstance(right, _Literal) and type(left.value) is type(right.value) is str:
                            return _Literal(left.value + right.value)
                    if isinstance(expression, ast.Subscript):
                        index = child(expression.slice)
                        if isinstance(index, _Literal) and type(index.value) is int:
                            parent = child(expression.value)
                            if isinstance(parent, _UnboundInput):
                                # A typed caller still has to prove this tuple
                                # projection at the very same kernel call site.
                                return parent
                            try:
                                if isinstance(parent, _FixedTuple):
                                    return parent.items[index.value]
                                if resource_inventory is not None and isinstance(parent, _Literal) and type(parent.value) is tuple:
                                    return _Literal(parent.value[index.value])
                            except IndexError:
                                return None
                    if isinstance(expression, ast.Dict):
                        entries = {}
                        for key, item in zip(expression.keys, expression.values):
                            if key is None:
                                expanded = child(item)
                                if not isinstance(expanded, _Mapping):
                                    return None
                                pairs = expanded.items
                            elif isinstance(key, ast.Constant) and isinstance(key.value, str):
                                pairs = ((key.value, child(item)),)
                            else:
                                return None
                            for name, fact in pairs:
                                if name in entries:
                                    return None
                                entries[name] = fact
                        return _Mapping(tuple(entries.items()))
                    if isinstance(expression, ast.DictComp) and len(expression.generators) == 1:
                        generator = expression.generators[0]
                        sequence = child(generator.iter)
                        target = generator.target
                        if (
                            not generator.is_async
                            and isinstance(sequence, tuple)
                            and isinstance(target, (ast.Tuple, ast.List))
                            and all(isinstance(n, ast.Name) for n in target.elts)
                        ):
                            items = []
                            for pair in sequence:
                                if not isinstance(pair, tuple) or len(pair) != len(target.elts):
                                    return None
                                context = dict(bindings, **{name.id: item for name, item in zip(target.elts, pair)})
                                conditions = [value(test, visiting, context) for test in generator.ifs]
                                if any(not isinstance(test, _Literal) or type(test.value) is not bool for test in conditions):
                                    return None
                                if not all(test.value for test in conditions):
                                    continue
                                key = value(expression.key, visiting, context)
                                if not isinstance(key, _Literal) or not isinstance(key.value, str):
                                    return None
                                items.append((key.value, value(expression.value, visiting, context)))
                            if len(set(key for key, _ in items)) == len(items):
                                return _Mapping(tuple(items))
                    if isinstance(expression, ast.IfExp):
                        if resource_inventory is not None and hasattr(expression, '_package_source_choice'):
                            return _Choice(('source_sequence', expression._package_source_choice),
                                           (child(expression.body), child(expression.orelse)))
                        condition = proven_condition(expression.test, visiting, bindings)
                        if condition is not None:
                            return child(expression.body if condition else expression.orelse)
                        left, right = child(expression.body), child(expression.orelse)
                        for resource, absent in ((left, right), (right, left)):
                            if isinstance(resource, _Resource) and isinstance(absent, _Literal) and absent.value is None:
                                return _Resource(resource.owner, resource.path, optional=True)
                        if left != right and (resource_inventory is not None
                                              or _callable_fact(left) and _callable_fact(right)):
                            projection = source_projection()
                            key = (getattr(expression, 'lineno', None), getattr(expression, 'col_offset', None),
                                   projection.source_key(expression))
                            if key not in source_expression_choices:
                                source_expression_choices[key] = projection.choice(expression.test)[1]
                            return _Choice(('source_sequence', source_expression_choices[key]), (left, right))
                        return left if left == right else None
                    if isinstance(expression, ast.Call):
                        cls = source(expression.func)
                        if (resource_inventory is not None and cls is inspect.signature
                                and len(expression.args) == 1 and not expression.keywords):
                            candidate = child(expression.args[0])
                            if (_callable_fact(candidate) or isinstance(candidate, _CallableMetadata)
                                    and candidate.path == ('_primal', 'func')
                                    and _callable_fact(candidate.source)):
                                # Public signatures describe a proven callable without
                                # invoking it. Retain its provenance if this metadata
                                # later escapes to an unknown Host operation.
                                return _CallableMetadata(candidate, ('signature',))
                        if (resource_inventory is not None and cls is builtins.type
                                and len(expression.args) == 1 and not expression.keywords
                                and isinstance(child(expression.args[0]), _Graph)):
                            # Capability queries inspect a Graph's class, not its
                            # recorded resources. Do not assume a Graph subtype.
                            source_only_calls.add(id(expression))
                            return None
                        if resource_inventory is not None and cls is builtins.callable and len(expression.args) == 1 and not expression.keywords:
                            source_only_calls.add(id(expression))
                            candidate = child(expression.args[0])
                            return _Literal(True) if _callable_fact(candidate) else None
                        if (resource_inventory is not None and cls is builtins.hasattr and len(expression.args) == 2
                                and not expression.keywords and isinstance(child(expression.args[0]), _Graph)
                                and isinstance(child(expression.args[1]), _Literal)):
                            # Known Graph objects expose frontend metadata. Do not
                            # claim a particular Graph subtype or prune either path.
                            source_only_calls.add(id(expression))
                            return None
                        if resource_inventory is not None and cls is builtins.id and len(expression.args) == 1 and not expression.keywords:
                            source_only_calls.add(id(expression))
                            return None  # Identity is Host data, never a code or resource identity.
                        if cls is builtins.dict and not expression.args and all(k.arg is not None for k in expression.keywords):
                            return _Mapping(tuple((k.arg, child(k.value)) for k in expression.keywords))
                        if cls is builtins.getattr and len(expression.args) in (2, 3) and not expression.keywords:
                            name = child(expression.args[1])
                            if isinstance(name, _Literal) and type(name.value) is str:
                                receiver = child(expression.args[0])
                                if resource_inventory is not None and name.value == '_primal' and _callable_fact(receiver):
                                    # Reading a proven function's metadata does not
                                    # invoke it or expose its bound owner to writes.
                                    return _CallableMetadata(receiver, ('_primal',))
                                result = child(ast.Attribute(expression.args[0], name.value, ast.Load()))
                                if resource_inventory is not None and result is None:
                                    # Same provenance as an ordinary attribute read.
                                    # Properties retain member()'s conservative effects;
                                    # a Host scalar lookup does not escape its owner.
                                    source_only_calls.add(id(expression))
                                return result
                        if (
                            _plain_record(cls)
                            and not any(isinstance(arg, ast.Starred) for arg in expression.args)
                            and all(item.arg is not None for item in expression.keywords)
                        ):
                            try:
                                bound = inspect.signature(cls).bind(
                                    *(child(arg) for arg in expression.args),
                                    **{k.arg: child(k.value) for k in expression.keywords},
                                )
                            except TypeError:
                                return None
                            members = dict(bound.arguments)
                            for field in fields(cls):
                                if field.name not in members:
                                    try:
                                        static_key(field.default)
                                        members[field.name] = _Literal(field.default) if field.default is not MISSING else None
                                    except ValueError:
                                        members[field.name] = None
                            return _Record(cls, tuple(members.items()))
                        if (
                            isinstance(expression.func, ast.Name)
                            and expression.func.id == "isinstance"
                            and "isinstance" not in local_names
                            and source(expression.func) is builtins.isinstance
                            and len(expression.args) == 2
                            and not expression.keywords
                        ):
                            item = child(expression.args[0])
                            cls = source(expression.args[1])
                            if inspect.isclass(cls) and (type(cls) is type or cls is Mapping):
                                def classify(item):
                                    if isinstance(item, _Choice):
                                        answers = tuple(classify(arm) for arm in item.alternatives)
                                        return answers[0] if all(answer == answers[0] for answer in answers) else _Choice(item.source, answers)
                                    if isinstance(item, _Literal) and type(item.value) in (bool, int, float, str, type(None)):
                                        return _Literal(isinstance(item.value, cls))
                                    if isinstance(item, _Owner):
                                        return _Literal(issubclass(classes[item.identity], cls))
                                    if isinstance(item, _Record):
                                        return _Literal(issubclass(item.cls, cls))
                                    # A template argument mapped through a frozen
                                    # record adapter in a dict comprehension
                                    # retains the None key. Outside this projection
                                    # leave ordinary Host type tests unresolved.
                                    if ((isinstance(item, (_Kernel, _Host))
                                         or bindings and isinstance(item, _TemplateNone)) and _plain_record(cls)):
                                        return _Literal(False)
                                    if isinstance(item, _Resource):
                                        # Allocation-proven Fields cannot be arbitrary Host
                                        # adapters. Optional inputs also admit None.
                                        candidates = (ScalarField, MatrixField, StructField)
                                        if item.optional:
                                            candidates += (type(None),)
                                        answers = {issubclass(candidate, cls) for candidate in candidates}
                                        if len(answers) == 1:
                                            return _Literal(answers.pop())
                                    return None
                                try:
                                    return classify(item)
                                finally:
                                    classify = None
                        if (
                            isinstance(expression.func, ast.Attribute)
                            and expression.func.attr == "items"
                            and not expression.args
                            and not expression.keywords
                        ):
                            mapping = child(expression.func.value)
                            if isinstance(mapping, _Mapping):
                                return tuple((_Literal(key), item) for key, item in mapping.items)
                        if source(expression.func) is GraphBuilder:
                            root = expression.func
                            while isinstance(root, ast.Attribute):
                                root = root.value
                            if (
                                isinstance(root, ast.Name)
                                and root.id not in local_names
                                and not expression.args
                                and not expression.keywords
                            ):
                                return _Graph()
                        if (
                            isinstance(expression.func, ast.Attribute)
                            and expression.func.attr == "create_sequential"
                            and isinstance(child(expression.func.value), _Graph)
                        ):
                            return _Graph()
                        if resource_inventory is not None and isinstance(expression.func, ast.Attribute) and isinstance(child(expression.func.value), _Graph):
                            method = expression.func.attr
                            if method == 'compile':
                                return _Graph()
                            if method in ('private_scalar', 'private_ndarray', '_bind_internal_scalar'):
                                source_only_calls.add(id(expression))
                                return None
                            children = expression.args
                            if ((method == 'append' and len(children) == 1)
                                    or (method == 'while_loop' and len(children) == 2)) and all(isinstance(child(item), _Graph) for item in children):
                                source_only_calls.add(id(expression))
                                return None
                        callee, receiver = call_target(expression.func, visiting, bindings)
                        # Local arithmetic on ordinary device values produces no
                        # resource identity. Evaluate the operands first: a Field,
                        # owner or a forwarded resource still needs ordinary tracing.
                        if (callee in tensor_formulas and receiver is None and not expression.keywords
                                and len(expression.args) == tensor_formulas[callee]
                                and all(not isinstance(arg, ast.Starred) and child(arg) is None
                                        for arg in expression.args)):
                            return None
                        if consulted is not None:
                            consulted.add(callee)
                        if resource_inventory is not None and receiver is None and callee in functions and callee not in kernels:
                            factory = scope_factory(callee, expression)
                            if factory is not None:
                                return _ScopeReference(child(factory.args[0]))
                        if (
                            callee in functions
                            and callee not in return_chain
                            and _returns_on_all_paths(functions[callee][1].body)
                            and not any(isinstance(arg, ast.Starred) for arg in expression.args)
                            and all(k.arg is not None for k in expression.keywords)
                        ):
                            args = ([receiver] if receiver is not None else []) + [child(arg) for arg in expression.args]
                            try:
                                bound = signature_of(callee).bind(
                                    *args, **{k.arg: child(k.value) for k in expression.keywords}
                                )
                            except TypeError:
                                return None
                            for name, parameter in bound.signature.parameters.items():
                                if name not in bound.arguments and parameter.default is not inspect.Parameter.empty:
                                    try:
                                        static_key(parameter.default)
                                        bound.arguments[name] = _Literal(parameter.default)
                                    except ValueError:
                                        pass
                            return_inputs = {
                                key: _Mapping(tuple(item.items())) if isinstance(item, dict) else item
                                for key, item in bound.arguments.items()
                            }
                            return_key = (callee, tuple(sorted(return_inputs.items())))
                            if return_key not in return_cache:
                                with build_context(callee, return_inputs, (*return_chain, callee)) as context:
                                    evaluate, _, returned_nodes, _, _ = context
                                    results = [evaluate(part.value) for part in returned_nodes if isinstance(part, ast.Return)]
                                result_domain = [context['result'] for result in results
                                                 for context in _choice_contexts({'result': result})]
                                if results and all(item == results[0] for item in results):
                                    returned = results[0]
                                elif (any(isinstance(item, (_Record, _Owner)) for item in result_domain)
                                      and all(isinstance(item, (_Record, _Owner))
                                              or isinstance(item, _Literal) and item.value is None for item in result_domain)
                                      and len({item for item in result_domain if isinstance(item, (_Record, _Owner))}) == 1):
                                    # Declared owner and frozen record returns retain
                                    # their sources. Presence stays a Host choice;
                                    # distinct source contracts are still checked below.
                                    returned = _Choice(('record_return', return_key), tuple(dict.fromkeys(results)))
                                else:
                                    returned = None
                                return_cache[return_key] = returned
                            if return_cache[return_key] is not None and (
                                    resource_inventory is None or _complete_fact(return_cache[return_key])):
                                return return_cache[return_key]
                        if resource_inventory is not None and callee in functions and callee not in return_chain:
                            from ._package_source_sequences import UnprovenSourceSequence
                            try:
                                projection = source_projection()
                                sequence = projection.sequence(projection.value(expression, sequence_environment(), namespace))
                                if projection.immutable(sequence):
                                    result = child(projection.syntax(sequence, allow_domain=True))
                                    source_only_calls.add(id(expression))
                                    return result
                            except (UnprovenSourceSequence, TypeError):
                                pass
                    return None

                def call_target(expression, visiting=(), bindings=None):
                    if resource_inventory is not None:
                        resolved = value(expression, visiting, bindings)
                        if isinstance(resolved, (_Kernel, _Host)):
                            return resolved.function, resolved.receiver
                    root = expression
                    while isinstance(root, ast.Attribute):
                        root = root.value
                    if isinstance(root, ast.Name) and root.id in local_names:
                        if isinstance(expression, ast.Name):
                            item = value(expression, visiting, bindings)
                            if isinstance(item, (_Kernel, _Host)):
                                return item.function, item.receiver
                        if isinstance(expression, ast.Attribute):
                            receiver = value(expression.value, visiting, bindings)
                            if isinstance(receiver, _Choice):
                                # A missing optional owner cannot be the receiver
                                # of a Host method. Preserve its present source
                                # for forwarding/sequence projection, without
                                # turning None arguments into present owners.
                                present = {item for item in receiver.alternatives
                                           if not (isinstance(item, _Literal) and item.value is None)}
                                if len(present) == 1 and all(isinstance(item, _Owner) for item in present):
                                    receiver = next(iter(present))
                            if isinstance(receiver, _Owner):
                                cls = classes[receiver.identity]
                                method = static_member(cls, expression.attr, None)
                                if inspect.isfunction(method) and (method in functions or method in kernels):
                                    return method, receiver
                        return None, None
                    result = source_callable(expression, namespace)
                    return (result, None) if inspect.isfunction(result) else (None, None)

                def proven_condition(expression, visiting=(), bindings=None):
                    fact = value(expression, visiting, bindings)
                    if isinstance(fact, _Literal) and type(fact.value) in (bool, int, float, str, type(None)):
                        return bool(fact.value)
                    if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, ast.Not):
                        answer = proven_condition(expression.operand, visiting, bindings)
                        return None if answer is None else not answer
                    if isinstance(expression, ast.BoolOp):
                        answers = [proven_condition(item, visiting, bindings) for item in expression.values]
                        if isinstance(expression.op, ast.And):
                            return False if False in answers else True if all(answer is True for answer in answers) else None
                        return True if True in answers else False if all(answer is False for answer in answers) else None
                    if (isinstance(expression, ast.Compare) and len(expression.ops) == 1
                            and isinstance(expression.ops[0], (ast.Is, ast.IsNot))):
                        left, right = value(expression.left, visiting, bindings), value(expression.comparators[0], visiting, bindings)
                        if isinstance(left, _Literal) and left.value is None:
                            left, right = right, left
                        if isinstance(right, _Literal) and right.value is None:
                            if isinstance(left, _Literal):
                                absent = left.value is None
                            elif isinstance(left, (_Owner, _Graph, _Host, _Kernel, _Record, _Mapping, _FieldABI)) or isinstance(left, _Resource) and not left.optional:
                                absent = False
                            else:
                                return None
                            return absent if isinstance(expression.ops[0], ast.Is) else not absent
                    return None

                def sequence_method(expression):
                    callee, receiver = call_target(expression)
                    if (isinstance(receiver, _Owner) and callee in functions
                            and not functions[callee][1].decorator_list):
                        return callee
                    return None

                def sequence_cached(expression, receiver=None):
                    if receiver is None:
                        receiver = value(expression.value)
                    if isinstance(receiver, _Owner):
                        cls = classes[receiver.identity]
                        descriptor = static_member(cls, expression.attr, None)
                        if (type(descriptor) is functools.cached_property and descriptor.func in cached_sources
                                and expression.attr not in owners[receiver.identity]
                                and not any(shadows_cached_member(base, expression.attr) for base in cls.__mro__)):
                            return descriptor.func
                    return None

                # Keep the original conservative rebinding/escape facts above.
                # Inventory and signature discovery must agree on reachable calls;
                # unknown or rebound optional inputs still contribute both paths.
                condition_value = proven_condition
                nodes = []
                for statement in node.body:
                    walk(statement)
                yield value, call_target, nodes, module, source_only_calls
            finally:
                # These callbacks are local to this lexical context. Break their
                # recursive cells on success and failure, including nested returns.
                # Assign our references; never clear the caller's source or facts.
                walk = graph_source = retained = record_retained = None
                declared_receiver = value = call_target = proven_condition = None
                condition_value = source_projection = sequence_environment = None
                sequence_method = sequence_cached = source_value = None
                namespace = arguments = nodes = aliases = stores = None


        if resource_inventory is None and preparation_receivers is None:
            for entry, (module, definition, templates) in kernels.items():
                owner = definition['owner']
                tree = module_nodes[module]
                body = tree.body
                if owner is not None:
                    source_owner = source_class(tree, owner)
                    body = next(node.body for node in body
                                if isinstance(node, ast.ClassDef) and node.name == source_owner)
                original = definition['node']
                namespace = vars(imported[module])
                declarations = [node for node in body
                                if isinstance(node, ast.FunctionDef) and node.name == original.name
                                and len(node.decorator_list) == 1
                                and _source_value(node.decorator_list[0], namespace) is typing.overload]
                for declaration in declarations:
                    # Overloads describe the existing implementation, never execute
                    # a model or replace its Kernel/Graph dispatch identity.
                    prefix = f"{module}:{declaration.lineno}: Kernel overload {definition['name']}"
                    args = copy.deepcopy(declaration.args)
                    expected = copy.deepcopy(original.args)
                    for group in (args, expected):
                        for arg in (*group.posonlyargs, *group.args, *group.kwonlyargs):
                            arg.annotation = None
                    if ast.dump(args) != ast.dump(expected):
                        raise ValueError(prefix + ' must preserve implementation parameters and defaults')
                    statements = [node for node in declaration.body if not (
                        isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, str))]
                    if len(statements) != 1 or not (isinstance(statements[0], ast.Pass) or (
                        isinstance(statements[0], ast.Expr) and isinstance(statements[0].value, ast.Constant)
                        and statements[0].value.value is Ellipsis)):
                        raise ValueError(prefix + ' must be an empty type declaration')
                    parameters = {arg.arg: arg for arg in (*declaration.args.posonlyargs,
                                  *declaration.args.args, *declaration.args.kwonlyargs)}
                    implementation = {arg.arg: arg for arg in (*original.args.posonlyargs,
                                      *original.args.args, *original.args.kwonlyargs)}
                    inputs = {}
                    if owner is not None:
                        inputs[templates[0]] = _Owner(module + '.' + owner)
                    for name, arg in parameters.items():
                        if name in inputs:
                            continue
                        if name not in templates:
                            if (ast.dump(arg.annotation) if arg.annotation is not None else None) != (
                                    ast.dump(implementation[name].annotation)
                                    if implementation[name].annotation is not None else None):
                                raise ValueError(prefix + ' must preserve non-template parameter types: ' + name)
                            continue
                        fact = annotation_fact(arg.annotation, entry._primal.func,
                                               module + '.' + definition['name'], original.name, name)
                        if not isinstance(fact, (_Owner, _Choice, _FieldABI)):
                            raise ValueError(prefix + ' requires a declared owner or fixed array type: ' + name)
                        inputs[name] = fact
                    for context in _choice_contexts(inputs):
                        record(entry, context, declaration, module)

        while pending:
            function, arguments, chain, call_site = pending.popleft()
            if consulted is not None and function in kernels:
                # Graph dispatch reaches record() directly, without forward_call.
                # The first use of a helper cannot be in the old callee inventory.
                consulted.add(function)
            identity = (function, tuple(sorted(arguments.items())))
            module = functions[function][0]
            # Call-site coverage is per incoming edge, but source facts are per
            # function/input context. In particular, repeated Graph dispatches must
            # not rebuild the same lexical and resource analysis before this guard.
            if preparation_receivers is not None and function in preparation_receivers:
                receivers = [(key, item.identity) for key, item in arguments.items() if isinstance(item, _Owner)]
                if not receivers:
                    # An ordinary Host wrapper can forward an external owner to an
                    # already declared allocation entry. Check that boundary below;
                    # an unknown caller never establishes a new receiver contract.
                    continue
                if len(receivers) != 1:
                    raise ValueError(f"{module}:{functions[function][1].lineno}: preparation requires one proven owner")
                preparation_receivers[function].add(receivers[0])
                if call_site is not None:
                    covered.add(call_site)
            if identity in visited:
                continue
            visited.add(identity)
            with build_context(function, arguments, (function,)) as context:
                value, target, nodes, module, source_only_calls = context
                for owner, name, item in requested.get(function, ()):
                    parameter, expression = request_sources[id(item)]
                    receiver = arguments.get(parameter)
                    if not isinstance(receiver, _Owner) or receiver.identity != owner:
                        continue
                    fact = value(expression)
                    alternatives = [fact]
                    while alternatives:
                        candidate = alternatives.pop()
                        if isinstance(candidate, _Choice):
                            alternatives.extend(candidate.alternatives)
                        elif isinstance(candidate, _Resource) and (not candidate.optional or item.get("optional_input")):
                            source = owners[candidate.owner.identity].get(candidate.path[0], {})
                            if source.get("kind") == "dense_field" and (
                                len(candidate.path) == 1 or source.get("struct_field") and len(candidate.path) == 2
                            ):
                                binding_domains.setdefault((owner, name), set()).add((candidate.owner.identity, candidate.path))
                def inventory_input(item):
                    if isinstance(item, _Resource):
                        inventory.add((item.owner.identity, item.path))
                    elif isinstance(item, _Owner):
                        # An opaque escape needs the whole declared domain. It cannot
                        # establish that a cyclic or unresolved child is unused.
                        inventory.add((item.identity, ()))
                    elif isinstance(item, (_Mapping, _Record)):
                        for _, child in item.items:
                            inventory_input(child)
                    elif isinstance(item, _SourceDomain):
                        for child in item.items:
                            inventory_input(child)
                    elif isinstance(item, (_Kernel, _Host)):
                        inventory_input(item.receiver)
                    elif isinstance(item, _CallableMetadata):
                        inventory_input(item.source)
                    elif isinstance(item, _ScopeReference):
                        inventory_input(item.owner)
                    elif isinstance(item, _Choice):
                        for child in item.alternatives:
                            inventory_input(child)
                    elif isinstance(item, tuple):
                        for child in item:
                            inventory_input(child)
                    elif isinstance(item, _Graph):
                        inventory.add((resource_inventory[0], ()))

                if resource_inventory is not None:
                    # This is a conservative source/type domain, not a second effects
                    # analysis. The existing compiler still selects actual writes.
                    node = functions[function][1]
                    loops = syntax[node].owner_iterations
                    reads = syntax[node].iteration_reads(node)
                    iteration_sources = {source for group in loops.values() for source, _, _ in group}
                    for part in nodes:
                        if part in iteration_sources:
                            # A direct iteration reads the sequence, not every
                            # sibling on its parent. Defer expansion only if all
                            # lexical reads identify the full declared domain.
                            receiver = value(part.value)
                            if isinstance(receiver, _Owner):
                                item = owners[receiver.identity].get(part.attr, {})
                                kinds = sequence_domain(item)
                                if (kinds and all(kind in owners for kind in kinds)
                                        and not isinstance(static_member(classes[receiver.identity], part.attr, None),
                                                           property)):
                                    uses = reads.get(part)
                                    if uses:
                                        for use in uses:
                                            fact = value(use)
                                            elements = fact.alternatives if isinstance(fact, _Choice) else (fact,)
                                            if (not all(isinstance(e, _Owner) for e in elements)
                                                    or {e.identity for e in elements} != kinds):
                                                break
                                            pending_elements.update((id(e), e) for e in elements)
                                        else:
                                            inventory.add((receiver.identity, (part.attr,)))
                                            continue
                                    inventory.update((kind, ()) for kind in kinds)
                                    continue
                        if isinstance(part, (ast.Name, ast.Attribute)):
                            fact = value(part)
                            if isinstance(fact, _Resource):
                                inventory_input(fact)

                def forward_call(callee, receiver, call, selected_values=None):
                    if resource_inventory is not None and receiver is None and callee not in kernels:
                        if scope_factory(callee, call) is not None:
                            if consulted is not None:
                                consulted.add(callee)
                            return  # Reuse the existing proof; construction performs no device work.
                    values = [receiver] if receiver is not None else []
                    unknown_expansion = any(k.arg is None for k in call.keywords)
                    unknown_position = False
                    for argument in call.args:
                        if isinstance(argument, ast.Starred):
                            items = value(argument.value)
                            if isinstance(items, _FixedTuple):
                                items = items.items
                            if isinstance(items, tuple) and not unknown_position:
                                values.extend(items)
                            else:
                                unknown_expansion = True
                                unknown_position = True
                        elif not unknown_position:
                            values.append(value(argument))
                    # A positional spread after the last template cannot
                    # change its binding. Keep Python arity/type validation at
                    # the real call. Never infer a template through *args or
                    # allow **kwargs to supply a hidden argument.
                    if unknown_expansion and callee in kernels and (
                        any(k.arg is None for k in call.keywords)
                        or not set(kernels[callee][2]).issubset(tuple(signature_of(callee).parameters)[:len(values)])
                    ):
                        failures.append(f"{module}:{call.lineno}: free Kernel inputs require explicit argument sources")
                        invalid.add(callee)
                        return
                    kwargs = {item.arg: value(item.value) for item in call.keywords if item.arg is not None}
                    if selected_values is not None:
                        positional, keywords = selected_values
                        values = ([receiver] if receiver is not None else []) + list(positional)
                        kwargs = dict(keywords)
                    if (callee in tensor_formulas and receiver is None and not kwargs and not unknown_expansion
                            and len(values) == tensor_formulas[callee] and all(item is None for item in values)):
                        return
                    if consulted is not None:
                        consulted.add(callee)
                    signature = signature_of(callee)
                    try:
                        # A successful ordinary Host call preserves its explicit
                        # positional prefix and named arguments even when other options
                        # are runtime data. Missing arguments provide no source facts;
                        # duplicate bindings still fail in the normal Python call.
                        bind = signature.bind_partial if unknown_expansion else signature.bind
                        bound = bind(*values, **kwargs)
                    except TypeError as error:
                        if callee in kernels:
                            failures.append(f"{module}:{call.lineno}: free Kernel argument mismatch: {error}")
                            invalid.add(callee)
                        elif resource_inventory is not None:
                            for item in [*values, *kwargs.values()]:
                                inventory_input(item)
                        return
                    if preparation_guards is not None and callee in preparation_receivers:
                        # A caller may own the layout choice for a free allocation
                        # helper. Associate its guards with the actual owner only.
                        if function not in guard_parents:
                            guard_parents[function] = {
                                child: parent for parent in ast.walk(functions[function][1])
                                for child in ast.iter_child_nodes(parent)
                            }
                        parents = guard_parents[function]
                        child = call
                        while (parent := parents.get(child)) is not None:
                            if isinstance(parent, (ast.If, ast.IfExp)) and child is not parent.test:
                                for predicate in ast.walk(parent.test):
                                    if isinstance(predicate, ast.Attribute):
                                        owner = value(predicate.value)
                                        if isinstance(owner, _Owner) and owner in bound.arguments.values():
                                            preparation_guards.setdefault((callee, owner.identity), set()).add(predicate.attr)
                            child = parent
                    if callee in kernels:
                        for context in _choice_contexts(bound.arguments):
                            record(callee, context, call, module, chain)
                    elif any(item is not None for item in bound.arguments.values()):
                        for name, parameter in signature.parameters.items():
                            if name not in bound.arguments and parameter.default is not inspect.Parameter.empty:
                                try:
                                    static_key(parameter.default)
                                    bound.arguments[name] = _Literal(parameter.default)
                                except ValueError:
                                    pass
                        inputs = {
                            key: _Mapping(tuple(item.items())) if isinstance(item, dict) else item
                            for key, item in bound.arguments.items()
                            if item is not None
                        }
                        # A Host selector can supply a live array without exposing
                        # its allocation to the producer. Use only the declared
                        # port ABI here. Concrete resources retain their provenance.
                        for name, abi in host_array_inputs.get(callee, {}).items():
                            if name in bound.arguments and bound.arguments[name] is None:
                                inputs[name] = abi
                        # Host recipes retain choices until the selected operation is
                        # used. Expanding every element of a forwarded sequence here
                        # creates a Cartesian product of unrelated stages. Actual
                        # dispatch still resolves the correlated Kernel/receiver pair.
                        contexts = (inputs,) if resource_inventory is not None else _choice_contexts(inputs)
                        for context in contexts:
                            if callee in chain:
                                if (callee, tuple(sorted(context.items()))) not in visited:
                                    failures.append(
                                        f"{module}:{call.lineno}: recursive Kernel input forwarding changes its source context"
                                    )
                            else:
                                pending.append((callee, context, (*chain, callee),
                                                getattr(call, '_package_call_site', id(call))))


                for call in (part for part in nodes if isinstance(part, ast.Call)):
                    if id(call) in source_only_calls:
                        continue
                    if (
                        isinstance(call.func, ast.Attribute)
                        and call.func.attr == "dispatch"
                        and isinstance(value(call.func.value), _Graph)
                        and call.args
                    ):
                        kernel = value(call.args[0])
                        inputs = next((value(k.value) for k in call.keywords if k.arg == "template_args"), None)
                        for context in _choice_contexts(dict(kernel=kernel, inputs=inputs)):
                            kernel, inputs = context['kernel'], context['inputs']
                            if not isinstance(kernel, _Kernel):
                                if resource_inventory is not None:
                                    route = ' -> '.join(item.__qualname__ for item in chain)
                                    reasons = sorted({reason for item in chain for reason in iteration_failures.get(item, ())})
                                    detail = '; iteration source: ' + '; '.join(reasons) if reasons else ''
                                    failures.append(f"{module}:{call.lineno}: write inventory dispatch has no proven Kernel via {route}{detail}")
                                continue
                            parameters = kernels[kernel.function][2]
                            mapping = dict(inputs.items) if isinstance(inputs, _Mapping) else {}
                            if kernel.receiver is not None:
                                receiver = parameters[0]
                                if receiver in mapping and mapping[receiver] != kernel.receiver:
                                    mapping = {}
                                else:
                                    mapping[receiver] = kernel.receiver
                            # Graph also accepts ndarray/texture exemplars for
                            # ordinary symbolic arguments. They do not define
                            # the template input domain or new code families.
                            inputs = ({name: mapping[name] for name in parameters}
                                      if set(parameters) <= mapping.keys() else {})
                            record(kernel.function, inputs, call, module, chain)
                        continue
                    callee, receiver = target(call.func)
                    if callee not in kernels and callee not in functions:
                        callback = value(call.func)
                        if (isinstance(callback, _Choice)
                                and not any(isinstance(arg, ast.Starred) for arg in call.args)
                                and all(k.arg is not None for k in call.keywords)):
                            choices = list(_choice_contexts(dict(
                                callback=callback, args=tuple(value(arg) for arg in call.args),
                                kwargs=_Mapping(tuple((k.arg, value(k.value)) for k in call.keywords)))))
                            if all(isinstance(choice['callback'], (_Host, _Kernel)) for choice in choices):
                                for choice in choices:
                                    method = choice['callback']
                                    forward_call(method.function, method.receiver, call,
                                                 (choice['args'], choice['kwargs'].items))
                                continue
                        if resource_inventory is not None:
                            fact = value(call)
                            if id(call) in source_only_calls:
                                continue
                            if isinstance(fact, (_Mapping, _Record, _Kernel, _Host, _Resource, _Literal, _Graph,
                                                 _CallableMetadata, _ScopeReference, tuple)):
                                # Proven builtin/record projections expose no owner to
                                # an arbitrary callee. A Field lookup still contributes
                                # its conservative resource dependency.
                                if isinstance(fact, _Resource):
                                    inventory_input(fact)
                                continue
                            if isinstance(call.func, ast.Name) and call.func.id == 'super':
                                inventory_input(arguments.get('self'))
                            for expression in [*call.args, *(k.value for k in call.keywords)]:
                                inventory_input(value(expression))
                            if isinstance(call.func, ast.Attribute):
                                inventory_input(value(call.func.value))
                        continue
                    forward_call(callee, receiver, call)

        if resource_inventory is not None:
            inventory.update((element.identity, ()) for element in pending_elements.values())
            return inventory, list(dict.fromkeys(failures))

        if preparation_receivers is not None:
            from ._package_preparations import _declares_group

            def guarded_forward(function, node, callee, call):
                receivers = {name for name, _ in preparation_receivers[callee]}
                if len(receivers) != 1 or not _declares_group(functions[callee][1], callee.__globals__):
                    return False
                # The projected allocation entry wraps its entire body in the
                # existing preparation_groups owner/lease transaction. Only admit
                # direct, unchanged Host parameter forwarding to that checked entry.
                if any(isinstance(arg, ast.Starred) for arg in call.args) or any(k.arg is None for k in call.keywords):
                    return False
                try:
                    arguments = signature_of(callee).bind(*call.args, **{k.arg: k.value for k in call.keywords})
                except TypeError:
                    return False
                actual = arguments.arguments.get(next(iter(receivers)))
                if not isinstance(actual, ast.Name) or actual.id not in signature_of(function).parameters:
                    return False
                return not any(
                    isinstance(part, ast.Name)
                    and part.id == actual.id
                    and not isinstance(part.ctx, ast.Load)
                    or isinstance(part, (ast.Global, ast.Nonlocal))
                    and actual.id in part.names
                    or isinstance(part, ast.alias)
                    and (part.asname or part.name.split(".")[0]) == actual.id
                    or isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler))
                    and part.name == actual.id
                    for part in ast.walk(node)
                )

            # Use the same source flow as free Kernels, before new preparation
            # declarations exist. Numerical/input validation runs after this pass.
            for function, (module, node) in functions.items():
                for call in source_calls(node):
                    if id(call) in covered:
                        continue
                    callee = source_callable(call.func, function_namespace(function))
                    if inspect.isfunction(callee) and callee in preparation_receivers:
                        if guarded_forward(function, node, callee, call):
                            continue
                        raise ValueError(f"{module}:{call.lineno}: preparation call has no proven owner receiver")
            return {}, []

        # Free Kernel template domains must cover all direct uses. Prepared Field
        # borrows instead infer one allocation contract below and use the existing
        # binding boundary for caller-provided values; unknown calls are not proof
        # of that contract, nor do they require a second implementation.
        for (callee, call_site, known), message in deferred_inputs.items():
            if not any(set(known) <= set(context) for context in complete_inputs.get((callee, call_site), ())):
                failures.append(message)
                invalid.add(callee)
        for function, (module, node) in functions.items():
            for call in source_calls(node):
                if id(call) not in covered:
                    callee = source_callable(call.func, function_namespace(function))
                    if isinstance(call.func, ast.Attribute) and call.func.attr == "dispatch" and call.args:
                        callee = _source_value(call.args[0], function.__globals__)
                    if inspect.isfunction(callee) and callee in domains:
                        failures.append(f"{module}:{call.lineno}: free Kernel call has no proven receiver context")
                        invalid.add(callee)

        for entries in requested.values():
            for owner, name, item in entries:
                identities = binding_domains.get((owner, name), ())
                # Source-scope borrowing retains one known allocation role. All
                # proven contexts must agree; an unknown external caller adds no
                # source fact. Its actual Field still goes through the same borrow
                # binding contract before use. No evidence cannot infer an ABI.
                if len(identities) != 1:
                    failures.append(
                        f"{owner}.{name}: prepared Field input requires one definition-proven allocation contract; "
                        "use a typed external borrow for independent allocation sources"
                    )
                    continue
                source_type, source_member = next(iter(identities))
                private_source = "_forge_package_source_" + name
                item.update(
                    source_type=source_type, source_member=list(source_member), source_path=[private_source, *source_member]
                )
                del item["input_expression"]
                if item.get("optional_input"):
                    presence = "_forge_package_input_present_" + name
                    owners[owner][presence] = dict(
                        kind="static",
                        choices=[("bool", False), ("bool", True)],
                        kernel_only=False,
                        presence_field=name,
                    )
                    item["input_presence_attribute"] = presence
                    item["conditions"] = {**item.get("conditions", {}), presence: True}
                owners[owner][private_source] = dict(
                    kind="owner_input",
                    owner_type=source_type,
                    field_input=name,
                    binding_phase="preparation",
                    **({"conditions": item["conditions"]} if item.get("conditions") else {}),
                )

        result = {}
        for kernel, identities in domains.items():
            if kernel in invalid:
                continue
            module, definition, parameters = kernels[kernel]
            receivers = {receiver for _, receiver, _, _, _, _ in identities}
            if len(receivers) != 1:
                failures.append(f"{module}.{definition['name']}: template receiver position changes between definitions")
                continue
            receiver = next(iter(receivers))
            public_identity = kernel.__module__ + "." + kernel.__qualname__
            _bind_template(kernel_definitions[kernel], public_identity, receiver, parameters)
            for identity, _, values, resources, owner_inputs, field_inputs in sorted(identities, key=repr):
                result.setdefault(identity, []).append(
                    dict(
                        kernel=kernel,
                        definition=public_identity,
                        receiver=receiver,
                        templates=dict(values),
                        resources=dict(resources),
                        owner_inputs=dict(owner_inputs),
                        field_inputs={key: (dict(element=json.loads(path.element), ndim=path.ndim) if kind is None else
                                            dict(owner_type=kind, path=path)) for key, kind, path in field_inputs},
                        node=definition["node"],
                    )
                )
        return result, list(dict.fromkeys(failures))
    finally:
        build_context = member = inventory_input = attribute = None
