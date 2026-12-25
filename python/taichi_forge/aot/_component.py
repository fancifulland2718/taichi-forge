"""Component capture implementation behind the public ``ti.aot.Component``.

The declaration environment describes a component, not a kernel signature.
The normal frontend appends only captures that an entry actually references.
Dense SNode groups require the shared layout/instantiation contract and are
deliberately not converted to unrelated ndarrays here.
"""

import ast
import functools
import hashlib
import inspect
import json
import operator
import sys
import tokenize
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from math import prod
from types import BuiltinMethodType, CodeType, FunctionType, GetSetDescriptorType, MappingProxyType, MemberDescriptorType, ModuleType, SimpleNamespace
from typing import Final, get_origin

from taichi_forge import geometry as _geometry
from taichi_forge.geometry import _load_export as _load_geometry_export
from taichi_forge.lang import impl, kernel_arguments
from taichi_forge.lang._resource_declaration import (
    Extent,
    _source_members,
    evaluate_extent,
    extent_dependencies,
    freeze_extent,
    validate_extent,
)
from taichi_forge.lang.exception import TaichiCompilationError
from taichi_forge.lang.field import Field, ScalarField
from taichi_forge.lang.matrix import Matrix, MatrixField, MatrixType, Vector
from taichi_forge.lang.struct import StructType
from taichi_forge.lang.util import cook_dtype
from taichi_forge.types import primitive_types
from taichi_forge.types.ndarray_type import NdarrayType
from taichi_forge.types.ray_type import AccelerationStructureType
from taichi_forge.types.texture_type import TextureType, RWTextureType
from taichi_forge.types._argument_descriptor import describe_element_type
from taichi_forge_runtime._static_values import StaticDType, static_key


# Unbound, explicit-argument-only definitions do not have an application owner.
# This identity has no declarations or values and never enters the semantic key.
_STATELESS_OWNER = object()


class _DefinitionMissingResource(ValueError):
    """A package selection omits an input required on its reached branch."""

    def __init__(self, name, capture, *, materialized=True, proof=None):
        super().__init__(f"Numerical entry requires resource {name!r}")
        self.name = name
        self.static = dict(capture.static)
        self.objects = dict(capture.objects)
        self.materialized = materialized
        self.proof = proof

    @staticmethod
    def still_absent(component, name, observed):
        # Conditional fields may have a non-null layout witness.
        declaration = component.declarations.get(name)
        return declaration is not None and (
            observed.objects.get(name) is False or any(
                observed.static.get(guard) == ("bool", not expected) or observed.objects.get(guard) is (not expected)
                for guard, expected in getattr(declaration, "conditions", ())
            )
        )


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _struct_type_definition(value):
    if type(value) is not StructType:
        raise TaichiCompilationError("Captured Struct type was replaced by a different constructor")
    return (describe_element_type(value).structural_key(),
            tuple((name, _definition(method)) for name, method in sorted(value.methods.items())))


def _static_value(value):
    # No repr(), object IDs, getters or user-defined serialization in a key.
    try:
        if type(value) is StaticDType:
            raise ValueError("StaticDType is consumer configuration; a producer capture requires the actual DSL dtype")
        if type(value) is tuple:
            return ("tuple", tuple(_static_value(item) for item in value))
        if id(value) in primitive_types.type_ids and value is not int and value is not float and value is not bool:
            return static_key(StaticDType(str(value)))
        return static_key(value)
    except ValueError as error:
        raise TaichiCompilationError(str(error)) from error


def _final_global(function, name):
    """Read an explicit module Final role without evaluating annotations/getters.

    A lexical closure cannot borrow a same-named module declaration. Deferred
    annotations identify only the outer Final role; no annotation expression,
    type parameter, descriptor or subscription is evaluated.
    """
    return name not in function.__code__.co_freevars and _module_final(function.__globals__, name)


def _direct_annotation_sources(scope):
    direct = {
        node.target.id: node for node in scope.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    pending = list(scope.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and direct.get(node.target.id) is not node:
            direct.pop(node.target.id, None)
        elif isinstance(node, ast.stmt):
            pending.extend(ast.iter_child_nodes(node))
        elif isinstance(node, (ast.ExceptHandler, ast.match_case)):
            pending.extend(node.body)
    return {
        name: node.annotation.value if isinstance(node.annotation, ast.Constant) and isinstance(node.annotation.value, str)
        else ast.unparse(node.annotation)
        for name, node in direct.items()
    }


@functools.lru_cache(maxsize=64)
def _deferred_module_annotations(code, filename):
    # Python 3.14 may store only a lazy annotator. Reading __annotations__
    # then evaluates unrelated hints. Recover unconditional declarations from
    # matching source, without executing the annotator or any annotation.
    try:
        with tokenize.open(filename) as source:
            tree = ast.parse(source.read(), filename)
        compiled = compile(tree, filename, "exec", dont_inherit=True)
    except (OSError, SyntaxError, ValueError):
        return {}
    if code not in (item for item in compiled.co_consts if isinstance(item, CodeType)):
        return {}
    return _direct_annotation_sources(tree)


def _module_final(namespace, name):
    annotations = namespace.get("__annotations__")
    if annotations is None and sys.version_info >= (3, 14):
        annotator = namespace.get("__annotate__")
        if isinstance(annotator, FunctionType) and annotator.__code__.co_name == "__annotate__":
            annotations = _deferred_module_annotations(annotator.__code__, annotator.__code__.co_filename)
    if type(annotations) is not dict:
        return False
    annotation = annotations.get(name)
    if type(annotation) is str:
        try:
            expression = ast.parse(annotation, mode="eval").body
        except SyntaxError:
            return False
        if isinstance(expression, ast.Subscript):
            expression = expression.value
        if isinstance(expression, ast.Name):
            return namespace.get(expression.id) is Final
        if isinstance(expression, ast.Attribute) and isinstance(expression.value, ast.Name):
            module = namespace.get(expression.value.id)
            return module is sys.modules.get("typing") and expression.attr == "Final"
        return False
    return annotation is Final or get_origin(annotation) is Final


def _function(value):
    value = getattr(value, "__func__", value)
    if getattr(value, "_is_taichi_function", False):
        return value.func.func
    return value


def _module_path(node):
    """A lexical name followed only by literal attributes."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return (node.id, *reversed(parts))
    return ()


def _module_member(value, path):
    # Never call an application's __getattr__ while revalidating a binding.
    # The geometry facade publishes device helpers lazily. Resolve its own
    # declared exports identically before and after the first compilation.
    for part in path:
        if not isinstance(value, ModuleType):
            return None
        namespace = vars(value)
        if (part not in namespace and value is _geometry
                and namespace.get("__getattr__") is _load_geometry_export
                and part in namespace.get("__all__", ())):
            value = _load_geometry_export(part)
        else:
            value = namespace.get(part)
    return value


def _dsl_function(value):
    return getattr(value, "_is_taichi_function", False) or (
        inspect.isfunction(value) and value.__module__.startswith("taichi_forge.")
    )


_definition_digests = ContextVar("forge_package_definition_digests", default=None)


def _definition(value):
    value = _function(value)
    code = value.__code__
    memo = _definition_digests.get()
    if memo is None:
        digest = _digest(_code_definition(code))
    else:
        # Keep the immutable code alive for this build. Rebinding the
        # function, its name, or its __code__ is still observed on lookup.
        key = id(code)
        if key not in memo:
            memo[key] = code, _digest(_code_definition(code))
        digest = memo[key][1]
    return (value.__module__, value.__qualname__, digest)


def _code_definition(code):
    # marshal's reference/intern encoding can change when inspect/AST parsing
    # retains constants, even though the immutable code object did not change.
    # Hash semantic contents, not serializer reference bookkeeping or locations.
    def constant(value):
        if isinstance(value, CodeType):
            return ("code", _code_definition(value))
        if isinstance(value, tuple):
            return ("tuple", tuple(constant(item) for item in value))
        if isinstance(value, slice):
            # CPython folds literal slices into co_consts on newer versions.
            return ("slice", constant(value.start), constant(value.stop), constant(value.step))
        if isinstance(value, frozenset):
            return ("frozenset", sorted((constant(item) for item in value), key=lambda x: json.dumps(x)))
        if isinstance(value, bytes):
            return ("bytes", value.hex())
        if isinstance(value, complex):
            return ("complex", value.real.hex(), value.imag.hex())
        if value is Ellipsis:
            return ("ellipsis",)
        return _static_value(value)

    return (
        sys.implementation.cache_tag,
        code.co_code.hex(),
        tuple(constant(value) for value in code.co_consts),
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_flags,
        getattr(code, "co_exceptiontable", b"").hex(),
    )


_NO_MEMBER = object()


def _stored_member(owner, name):
    # A package owner can inherit many mixins. For an ordinary instance-only
    # name, inspect.getattr_static repeatedly scans each base's metaclass.
    # Read current class dictionaries once, without invoking a descriptor.
    cls = type(owner)
    if type(cls) is type and not issubclass(cls, type) and not name.startswith("__"):
        backing = None
        for base in cls.__mro__:
            namespace = base.__dict__
            if name in namespace:
                break
            slot = namespace.get("__dict__", _NO_MEMBER)
            if slot is not _NO_MEMBER:
                if type(slot) is not GetSetDescriptorType or slot.__objclass__ is not base or slot.__name__ != "__dict__":
                    break
                if backing is None:
                    backing = slot
        else:
            if backing is not None:
                value = dict.get(backing.__get__(owner), name, _NO_MEMBER)
                if value is not _NO_MEMBER:
                    return value
    return inspect.getattr_static(owner, name)


def _member(owner, name):
    # Deployment compilation must not execute arbitrary properties/descriptors.
    if type(owner) in (list, tuple):
        if not name.startswith("item_") or not name[5:].isdigit():
            raise TaichiCompilationError("Owner sequences only expose declared item positions")
        try:
            return owner[int(name[5:])]
        except IndexError as error:
            raise TaichiCompilationError("Owner sequence composition changed; rebuild its declaration") from error
    if type(owner) is SimpleNamespace and not name.startswith("__") and name in owner.__dict__:
        descriptor = owner.__dict__[name]
    else:
        descriptor = _stored_member(owner, name)
    if isinstance(descriptor, MemberDescriptorType):
        # Built-in slots read stored state; properties/custom descriptors can
        # execute arbitrary Python and remain outside the capture contract.
        return descriptor.__get__(owner, type(owner))
    if hasattr(descriptor, "__get__"):
        raise TaichiCompilationError(f"Component capture {name!r} uses a descriptor; declare plain state instead")
    return descriptor


@dataclass(frozen=True)
class _SourceScopeRequired:
    source: tuple


@dataclass(frozen=True)
class RuntimeValue:
    dtype: object
    affects_plan: bool = False
    kernel_only: bool = False

    def __post_init__(self):
        if type(self.affects_plan) is not bool:
            raise ValueError("Runtime value affects_plan must be bool")
        if type(self.kernel_only) is not bool:
            raise TypeError("Runtime value kernel_only must be bool")
        if self.kernel_only and not self.affects_plan:
            raise ValueError("Runtime value kernel_only requires affects_plan=True")
        if self.affects_plan and isinstance(self.dtype, MatrixType):
            raise ValueError("Plan-dependent runtime values currently require scalar types")

    @property
    def schema(self):
        if isinstance(self.dtype, MatrixType):
            return ("value", str(self.dtype.dtype), tuple(self.dtype.get_shape()))
        return ("value", str(cook_dtype(self.dtype)), ())

    def declare(self, name):
        if isinstance(self.dtype, MatrixType):
            return kernel_arguments.decl_matrix_arg(self.dtype, name, 0)
        return kernel_arguments.decl_scalar_arg(self.dtype, name, 0)

    @property
    def annotation(self):
        return self.dtype


@dataclass(frozen=True)
class _PlanDimension(RuntimeValue):
    # Keep the construction fact out of the numerical schema and cache keys.
    # A concrete Graph must still match the extent used by its constraints.
    plan_extent: int = 0


@dataclass(frozen=True)
class Array:
    dtype: object
    ndim: int
    shape: tuple = None
    resource_id: str = ""

    @property
    def schema(self):
        if type(self.ndim) is not int or self.ndim < 0:
            raise ValueError("Component array ndim must be a nonnegative integer")
        if self.shape is not None and (len(self.shape) != self.ndim or any(
            not (isinstance(x, str) and x) and not (type(x) is int and x >= 0) for x in self.shape
        )):
            raise ValueError("Component array shape requires declared dimensions or nonnegative extents")
        return ("ndarray", describe_element_type(self.dtype).structural_key(), self.ndim, self.shape, self.resource_id)

    def declare(self, name):
        from taichi_forge._lib import core

        return kernel_arguments.decl_ndarray_arg(
            describe_element_type(self.dtype).logical_type, self.ndim, name, False, core.BoundaryMode.UNSAFE,
            logical_element_type=self.dtype,
        )

    def validate(self, value, component=None, owner=None):
        from taichi_forge.lang._ndarray import Ndarray

        if not isinstance(value, Ndarray):
            raise TaichiCompilationError("Component Array requires a whole managed Ndarray; Fields require the SNode layout contract")
        if not describe_element_type(self.dtype).matches(value.get_type().element_type) or len(value.shape) != self.ndim:
            raise TaichiCompilationError("Component array dtype/rank does not match its declaration")
        if value.arr is None or value._runtime_prog is not impl.get_runtime().prog:
            raise TaichiCompilationError("Component array belongs to a retired or different Runtime")
        if getattr(value, "grad", None) is not None:
            raise TaichiCompilationError("Component array gradients require separate qualification")
        if component is not None and self.shape is not None:
            expected = tuple(_dimension_value(component, owner, dim) if isinstance(dim, str) else dim for dim in self.shape)
            if tuple(value.shape) != expected:
                raise TaichiCompilationError("Component array shape differs from its declared extent relation")

    @property
    def annotation(self):
        return NdarrayType(dtype=self.dtype, ndim=self.ndim)


@dataclass(frozen=True)
class _ConditionalArray(Array):
    conditions: tuple = ()


@dataclass(frozen=True)
class _InputPresence(RuntimeValue):
    """Definition-only immutable scalar; normal JIT keeps its Python object."""


@dataclass(frozen=True)
class _LayoutArray(Array):
    """Array with static layout conditions or binding-time presence requirements."""

    conditions: tuple = ()
    input_records: tuple = field(default=(), kw_only=True)

    @property
    def schema(self):
        schema = super().schema
        return (*schema, self.input_records) if self.input_records else schema


@dataclass(frozen=True)
class _OptionalArray(_LayoutArray):
    presence: str = ""

    @property
    def schema(self):
        return (*super().schema, self.presence)


@dataclass(frozen=True)
class _OptionalArrayReference:
    path: tuple

    def _ti_expr_init(self):
        return self

    def __bool__(self):
        raise TaichiCompilationError("An optional array reference requires an explicit comparison with None")


@dataclass(frozen=True)
class StaticValue:
    """Static code input, optionally with an explicit finite deployment domain.

    Choices are component admission policy, not additional numerical code
    dependencies. The frontend still specializes only actual captured values.
    kernel_only limits admission to exported numerical users; such a value
    must not control Python recording or a resource layout on its own.
    """

    choices: tuple = None
    kernel_only: bool = False

    def __post_init__(self):
        if type(self.kernel_only) is not bool:
            raise TypeError("Component static kernel_only must be a bool")
        if self.choices is not None:
            values = tuple(self.choices)
            keys = tuple(_static_value(value) for value in values)
            if not keys or len(set(keys)) != len(keys):
                raise ValueError("Component static choices must be nonempty and distinct typed values")
            object.__setattr__(self, "choices", values)

    def validate(self, value, name, entry):
        key = _static_value(value)
        if self.choices is not None and key not in tuple(_static_value(item) for item in self.choices):
            raise TaichiCompilationError(
                f"Component entry {entry}: static configuration {self._label(name)}={value!r} "
                f"is outside its declared domain {self.choices!r}"
            )
        return key

    def _label(self, name):
        return f"self.{name}"

    @property
    def schema(self):
        return ("static",)


@dataclass(frozen=True)
class RootOption(StaticValue):
    """Finite value of a normal recording argument, not an owner capture."""

    def __post_init__(self):
        super().__post_init__()
        if self.kernel_only:
            raise ValueError("Recording arguments cannot be kernel-only specializations")
        if self.choices is None:
            raise ValueError("Component recording options require finite choices")

    @property
    def schema(self):
        return ("root_option",)

    def _label(self, name):
        return f"recording argument {name!r}"


@dataclass(frozen=True)
class Dimension:
    """An explicitly named extent or active count on the normal owner."""

    kind: str = "extent"
    capacity: str = ""
    expression: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "expression", freeze_extent(self.expression) if self.expression else ())

    @property
    def schema(self):
        if self.kind not in ("extent", "active") or (self.kind == "extent" and self.capacity):
            raise ValueError("Dimension requires extent, or active with an optional capacity reference")
        base = ("dimension", "i32", self.kind, self.capacity)
        if self.expression:
            validate_extent(self.expression)
        return (*base, self.expression) if self.expression else base

    def declare(self, name):
        return kernel_arguments.decl_scalar_arg(primitive_types.i32, name, 0)

    @property
    def annotation(self):
        return primitive_types.i32


@dataclass(frozen=True)
class _ConditionalDimension(Dimension):
    """A query extent whose declaration requires an input presence guard."""

    conditions: tuple = ()


def _dimension_value(component, owner, name, visiting=(), *, values=None):
    if values is not None and name in values:
        return values[name]
    declaration = component.declarations.get(name)
    if not isinstance(declaration, Dimension) or name in visiting:
        raise TaichiCompilationError(f"Invalid or cyclic dimension declaration {name!r}")
    value = (
        evaluate_extent(
            declaration.expression,
            lambda dependency: _dimension_value(component, owner, dependency, (*visiting, name), values=values),
        )
        if declaration.expression
        else operator.index(component.read(owner, name))
    )
    minimum = 1 if declaration.kind == "extent" else 0
    if not minimum <= value <= 2**31 - 1:
        raise TaichiCompilationError(f"Dimension {name!r} is outside its declared i32 {declaration.kind} range")
    if name in component._derived_attributes and operator.index(component.read(owner, name)) != value:
        path = ".".join(component._paths[name])
        raise TaichiCompilationError(
            f"Derived dimension self.{path} does not match its normal attribute; "
            f"expected {value} from {declaration.expression!r}; declared at {component._sources.get(name)!r}"
        )
    if declaration.capacity:
        capacity = component.declarations.get(declaration.capacity)
        if not isinstance(capacity, Dimension) or capacity.kind != "extent":
            raise TaichiCompilationError(f"Active dimension {name!r} requires an extent capacity")
        if value > _dimension_value(component, owner, declaration.capacity, (*visiting, name), values=values):
            raise TaichiCompilationError(f"Active dimension {name!r} exceeds capacity {declaration.capacity!r}")
    if values is not None:
        values[name] = value
    return value


@dataclass(frozen=True)
class DenseField:
    dtype: object
    shape: tuple
    group: str

    @property
    def schema(self):
        if not self.group or not isinstance(self.shape, tuple):
            raise ValueError("DenseField requires a group ID and a tuple of extent declarations")
        if any(not (isinstance(x, str) and x) and not (type(x) is int and x > 0) for x in self.shape):
            raise ValueError("DenseField extents must be dimension IDs or positive static integers")
        return ("dense_field", RuntimeValue(self.dtype).schema, self.shape, self.group)

    def declare(self, name, *, runtime_affine=True):
        from taichi_forge._lib import core

        element = self.dtype.tensor_type if isinstance(self.dtype, MatrixType) else cook_dtype(self.dtype)
        reference = kernel_arguments.decl_ndarray_arg(
            element, len(self.shape), name, False, core.BoundaryMode.UNSAFE, runtime_affine=runtime_affine
        )
        # Preserve Field.dtype (the scalar component type, also for vector and
        # matrix Fields) on its lowered reference. The declaration/ABI already
        # guards this metadata. Static shape queries may also use literal
        # axes, while model dimensions and storage stay runtime inputs.
        reference.dtype = cook_dtype(self.dtype.dtype if isinstance(self.dtype, MatrixType) else self.dtype)
        reference._component_index_extents = self.shape
        reference._component_field_metadata = {"dtype": reference.dtype}
        if isinstance(self.dtype, MatrixType):
            shape = self.dtype.get_shape()
            reference.n, reference.m, reference.ndim = shape[0], shape[1] if len(shape) == 2 else 1, len(shape)
            reference._component_field_metadata.update(n=reference.n, m=reference.m, ndim=reference.ndim)
        return reference

    @property
    def annotation(self):
        return NdarrayType(dtype=self.dtype, ndim=len(self.shape))

    def validate(self, field):
        from taichi_forge.lang._storage_view import _describe_field_layout

        description = _describe_field_layout(field)
        if not description.supported or not (
            description.properties["ndarray_abi_compatible"]
            or description.properties["single_record_stride_compatible"]
            or (
                description.properties["element_contiguous"]
                and description.properties["compact_contiguous"]
                and not description.properties["has_negative_stride"]
                and description.properties["uniqueness"] == "kProvenUnique"
            )
        ):
            raise TaichiCompilationError("Dense component Field requires a qualified affine SNode member")
        return description


@dataclass(frozen=True)
class _ModelTensorField(DenseField):
    """Definition-derived model axes; fixed mathematical axes stay constants."""

    element_shape: tuple

    def validate(self, field):
        from taichi_forge.lang._storage_view import _describe_field_layout

        description = _describe_field_layout(field)
        if (
            not description.supported
            or description.properties["has_negative_stride"]
            or description.properties["uniqueness"] != "kProvenUnique"
        ):
            raise TaichiCompilationError(
                "Model tensor Field requires a qualified affine SNode member"
            )
        return description

    @property
    def schema(self):
        base = super().schema
        if isinstance(self.dtype, MatrixType) or not isinstance(self.element_shape, tuple) or not 1 <= len(self.element_shape) <= 2:
            raise ValueError("Model tensor Field requires a scalar dtype and one or two element axes")
        if any(not (isinstance(x, str) and x) and not (type(x) is int and x > 0) for x in self.element_shape):
            raise ValueError("Model tensor axes require dimension IDs or positive static integers")
        return ("model_tensor_field", *base[1:], self.element_shape)

    def declare(self, name, *, runtime_affine=True):
        from taichi_forge._lib import core
        from taichi_forge.lang.any_array import ModelTensorArray

        scalar = cook_dtype(self.dtype)
        reference = kernel_arguments.decl_ndarray_arg(
            scalar, len(self.shape) + len(self.element_shape), name, False,
            core.BoundaryMode.UNSAFE, runtime_affine=True,
        )
        return ModelTensorArray(reference, len(self.shape), self.element_shape, scalar, self.shape)

    @property
    def annotation(self):
        return NdarrayType(dtype=self.dtype, ndim=len(self.shape) + len(self.element_shape))


@dataclass(frozen=True)
class _ConditionalDenseField(DenseField):
    """A declaration-derived presence predicate with a complete layout witness.

    The package builder supplies the witness without executing a constructor.
    Presence affects only actual reads during ordinary compiler lowering; its
    dependencies use the existing StaticValue guards and code-family mechanism.
    """

    conditions: tuple


@dataclass(frozen=True)
class _ConditionalModelTensorField(_ModelTensorField):
    """A guarded view retains the original dynamic model element axes."""

    conditions: tuple


@dataclass(frozen=True)
class _ExternalField(Array):
    """Typed read-only input; storage remains in its supplying SNode group."""

    @property
    def schema(self):
        return ("external_field", *super().schema[1:])

    def declare(self, name):
        # A producer's compact member does not constrain the consumer's group.
        return DenseField(self.dtype, self.shape, "external").declare(name, runtime_affine=True)

    def validate(self, value, component=None, owner=None):
        from taichi_forge.lang.field import Field

        if not isinstance(value, Field):
            raise TaichiCompilationError("External Field input requires its original declared Field")
        scalar = self.dtype.dtype if isinstance(self.dtype, MatrixType) else self.dtype
        element_shape = tuple(self.dtype.get_shape()) if isinstance(self.dtype, MatrixType) else ()
        actual_element = ((value.n,) if value.ndim == 1 else (value.n, value.m)) if hasattr(value, "n") else ()
        if value.dtype != cook_dtype(scalar) or actual_element != element_shape or len(value.shape) != self.ndim:
            raise TaichiCompilationError("External Field input dtype/rank differs from its declaration")
        DenseField(self.dtype, self.shape, "external").validate(value)
        if component is not None:
            expected = tuple(_dimension_value(component, owner, dim) if isinstance(dim, str) else dim
                             for dim in self.shape)
            if tuple(value.shape) != expected:
                raise TaichiCompilationError("External Field input shape differs from its declared extent relation")


def _same_member_aliases(previous, current):
    old_aliases, new_aliases = {}, {}
    for name, new in current.items():
        old = previous[name]
        if old_aliases.setdefault(old, new) != new or new_aliases.setdefault(new, old) != old:
            return False
    return True


def _extent_invariant_compact_member(field, description):
    """Prove a narrow compact access family using native layout facts.

    A single Dense level whose children are all scalar places has a cell type
    independent of every declared extent. Its native byte stride therefore
    stays fixed when the same schema is instantiated with another size. Root
    siblings may move the member's base, which the ordinary group view handles.
    Never infer this from compact_contiguous alone: a one-element interleaved
    view can be compact at the producer but strided at the consumer.
    """
    from taichi_forge._lib import core

    # Qualify other layout compilers separately before enabling their fast path.
    if impl.current_cfg().arch.name not in ("x64", "arm64", "cuda"):
        return False
    descriptor = description.descriptor
    if not description.properties["element_contiguous"]:
        return False
    rank = len(descriptor.index_shape)
    if rank == 0:
        return True  # Only contiguous element lanes; no index strides exist.
    if rank != 1:
        return False
    leaf = field._get_field_members()[0].ptr.snode()
    parent = leaf.parent
    if parent.type != core.SNodeType.dense or parent.parent.type != core.SNodeType.root:
        return False
    if any(parent.get_ch(i).type != core.SNodeType.place for i in range(parent.get_num_ch())):
        return False
    element_bytes = core.data_type_size(descriptor.scalar_type) * prod(descriptor.element_shape)
    return tuple(descriptor.index_strides_bytes) == (element_bytes,)


@dataclass(frozen=True)
class FixedSNodeField:
    """Declared fixed tree schema; values and activation belong to an instance.

    Keep the original Field in frontend lowering. This is not an ndarray ABI.
    """

    dtype: object
    shape: tuple
    group: str
    model_shape: tuple = ()

    @property
    def storage_schema(self):
        if not self.group or not isinstance(self.shape, tuple) or any(type(x) is not int or x <= 0 for x in self.shape):
            raise ValueError("Fixed SNode fields require a group and positive static extents")
        return ("fixed_snode_field", RuntimeValue(self.dtype).schema, self.shape, self.group)

    @property
    def schema(self):
        # Track declared axes for reuse. Only an explicit .shape read adds
        # dimension bindings to the numerical contract.
        storage = self.storage_schema
        return (*storage, self.model_shape) if self.model_shape else storage

    def validate(self, field):
        from taichi_forge.lang.field import Field

        scalar = cook_dtype(self.dtype.dtype if isinstance(self.dtype, MatrixType) else self.dtype)
        element = tuple(self.dtype.get_shape()) if isinstance(self.dtype, MatrixType) else ()
        actual = ((field.n,) if field.ndim == 1 else (field.n, field.m)) if hasattr(field, "n") else ()
        if not isinstance(field, Field) or field.dtype != scalar or actual != element or tuple(field.shape) != self.shape:
            raise TaichiCompilationError("Fixed SNode Field type/shape differs from its normal declaration")


@dataclass(frozen=True, init=False)
class Record:
    """A declared plain record namespace, not a static Python object.

    Member dimension references are local to this record. Group identifiers
    remain component-wide so aliases across records can retain one SNode root.
    Only presence is static; actual leaves keep their own capture contracts.
    """

    optional: bool
    members: object

    def __init__(self, *, optional=False, **members):
        if type(optional) is not bool:
            raise TypeError("Record optional must be a bool")
        object.__setattr__(self, "optional", optional)
        object.__setattr__(self, "members", MappingProxyType(dict(members)))

    @property
    def schema(self):
        # Unused members must not become code dependencies.
        return ("record", self.optional)


@dataclass(frozen=True)
class _OwnerReference:
    target_path: tuple

    @property
    def schema(self):
        return ("owner_reference", self.target_path)

    def matches(self, component, owner, name):
        target = component.read(owner, _capture_id(self.target_path)) if self.target_path else owner
        return component.read(owner, name) is target


class _InputRecord(Record):
    def __init__(self, presence):
        super().__init__(optional=True)
        object.__setattr__(self, "presence", presence)

    @property
    def schema(self):
        return ("input_record", self.presence)


class _ConditionalRecord(Record):
    """A declared optional StructField namespace with a complete type witness."""

    def __init__(self, conditions, **members):
        super().__init__(optional=True, **members)
        object.__setattr__(self, "conditions", tuple(conditions))


class _ConditionalOwnerRecord(_ConditionalRecord):
    """A declared Host owner whose allocation guard admits required entries."""


class _ChoiceRecord(Record):
    """A child implementation selected by declared Host construction guards."""

    def __init__(self, guards, *, optional=False, conditions=()):
        super().__init__(optional=optional)
        object.__setattr__(self, "guards", tuple(guards))
        object.__setattr__(self, "conditions", tuple(conditions))


class _OwnerSequence(Record):
    """A fixed Host composition of declared owners; no device subscript ABI."""

    @property
    def schema(self):
        # A child Kernel only depends on its traversed namespace. Collection
        # length belongs to the recorded Graph's static admission contract.
        return ("owner_sequence",)

    def validate(self, value):
        if type(value) not in (list, tuple) or len(value) != len(self.members):
            raise TaichiCompilationError("Owner sequence composition changed; rebuild its declaration")


@dataclass(frozen=True)
class _RecordReference:
    path: tuple

    def _ti_expr_init(self):
        # This is a lexical declaration path, not a scalar or a Python owner.
        # Inline function arguments and local aliases retain that same path;
        # subsequent member access still goes through the capture contract.
        return self

    def __bool__(self):
        raise TaichiCompilationError("A declared record is a namespace; test its presence with 'is not None'")


class _InputRecordReference(_RecordReference):
    pass


class _AbsentOwnerReference(_RecordReference):
    """A statically absent owner forwarded to an inline helper for a presence test."""


@dataclass(frozen=True)
class _FieldReference:
    """A declared member selected for static type inspection or later access."""

    path: tuple

    def _ti_expr_init(self):
        return self


class _DenseStructFieldOperand:
    """Lower a whole record through its already captured member views."""

    def __init__(self, members, methods):
        self.members, self.methods = members, methods

    def __getitem__(self, indices):
        from taichi_forge.lang import impl
        from taichi_forge.lang.struct import _IntermediateStruct

        if not isinstance(indices, tuple):
            indices = (indices,)
        entries = {name: impl.subscript(None, view, *indices) for name, view in self.members.items()}
        entries["__struct_methods"] = self.methods
        return _IntermediateStruct(entries)


@dataclass(frozen=True)
class _ResourceTemplate:
    # Argument slot followed by static tuple indices. No live resource owner.
    slot: tuple
    name: str
    snode_depth: int = None


@dataclass(frozen=True)
class _PlacementNode:
    """An owner-local path to a declared field and its named ancestor."""

    field_path: tuple
    depth: int


@dataclass(frozen=True)
class _StaticTemplate:
    slot: tuple
    value: object


@dataclass(frozen=True)
class _UniformTemplate:
    # Producer-only provenance for a template expression crossing a callable
    # boundary. Never retain an Expr belonging to the caller's IR builder.
    expression: tuple
    dtype: object


def _used_template_signature(signature, used):
    """Project explicit static facts at the same AST reads as resource facts."""

    def project(fact, slot):
        kind, value = fact
        if kind == "static" and slot not in used:
            return ("unused_static", None)
        if kind == "tuple":
            return (kind, tuple(project(item, (*slot, index)) for index, item in enumerate(value)))
        return fact

    return (tuple((index, *project(fact, (index,))) for index, *fact in signature[0]), signature[1])


class _ComponentCandidateIndex:
    """Build-owned rejection index over immutable capture facts.

    Different branches can read different static/template slots. Index each
    dependency shape separately, then preserve the original candidate order.
    A hit still goes through the ordinary definition, resource and layout checks.
    """

    def __init__(self):
        self.groups = {}
        self.size = 0

    def add(self, code):
        self.add_variant(code.static_templates, code.call_signature, code.resource_templates, code.static, code)

    def add_variant(self, templates, signature, resource_templates, static, candidate):
        # Capture order keeps the predicate before members read only by its
        # selected branch. A lookup must not inspect an absent branch's values.
        names = tuple(static)
        resources = tuple(sorted(resource_templates))
        shape = templates, names, resources
        key = signature, tuple(resource_templates[name] for name in resources)
        choices = self.groups.setdefault(shape, {}).setdefault(key, {})
        for name in names:
            choices = choices.setdefault(static[name], {})
        choices.setdefault(None, []).append((self.size, candidate))
        self.size += 1

    def find(self, signature, resource_templates, layouts):
        matches, signatures = [], {}
        for (used, names, resources), choices in self.groups.items():
            if used not in signatures:
                signatures[used] = _used_template_signature(signature, used)
            key = signatures[used], tuple(resource_templates.get(name) for name in resources)
            selected = choices.get(key)
            for name in names:
                if selected is None:
                    break
                selected = selected.get(layouts.static_value(name))
            if selected is not None:
                matches.extend(selected.get(None, ()))
        return (code for _, code in sorted(matches, key=lambda item: item[0]))


def _capture_id(path):
    return path[0] if len(path) == 1 else "__record_" + "_".join(f"{len(part)}_{part}" for part in path)


def _dense_field_placement(field, placements):
    # Native expression identity preserves lane order and aliases, including a
    # wrapper whose list of field members was rebound between captures.
    expressions = tuple(member.ptr for member in field._get_field_members())
    previous = placements.get(expressions)
    if previous is not None and previous[0].live:
        return previous
    nodes = tuple(expr.snode() for expr in expressions)
    lifetime = impl.get_runtime().field_layout_lifetime(field)
    placement = lifetime, field.dtype, field.shape, nodes, tuple(node.id for node in nodes)
    # A manually assembled matrix may span trees. Let the topology check
    # handle it without caching a placement under another tree's lifetime.
    if len(nodes) == 1 or len({node.get_snode_tree_id() for node in nodes}) == 1:
        placements[expressions] = placement
    return placement


def _dense_group(component, owner, group, *, extent_values=None, projections=None, placements=None):
    """Project a real SNode group, using declared provenance for every axis.

    No byte layout is computed here. The native schema retains placements and
    calls the original SNode constructors/StructCompiler on instantiation.
    """
    members = {}
    bindings = []
    dimensions = {}
    tensors = {}
    tensor_layouts = {}
    tensor_roles = {}
    if extent_values is None:
        extent_values = {}

    def resolve_extent(extent):
        if not isinstance(extent, str):
            return extent
        if extent in dimensions:
            return extent_values[extent]
        dim = component.declarations.get(extent)
        if not isinstance(dim, Dimension) or dim.kind != "extent":
            raise TaichiCompilationError(f"Dense group {group!r} requires extent declaration {extent!r}")
        dimensions[extent] = dim.schema
        return _dimension_value(component, owner, extent, values=extent_values)

    declarations = component._dense_members.get(group, ())
    for name, declaration in declarations:
        field = component.read(owner, name)
        if not isinstance(field, Field):
            raise TaichiCompilationError(f"Dense resource {name!r} must be a Field")
        scalar_dtype = (
            declaration.dtype.dtype if isinstance(declaration.dtype, MatrixType) else cook_dtype(declaration.dtype)
        )
        element_shape = tuple(declaration.dtype.get_shape()) if isinstance(declaration.dtype, MatrixType) else ()
        if isinstance(declaration, _ModelTensorField):
            element_shape = tuple(resolve_extent(extent) for extent in declaration.element_shape)
        actual_element = ((field.n,) if field.ndim == 1 else (field.n, field.m)) if hasattr(field, "n") else ()
        if placements is not None and type(field) in (ScalarField, MatrixField):
            lifetime, dtype, shape, nodes, key = _dense_field_placement(field, placements)
        else:
            lifetime = None
            dtype, shape = field.dtype, field.shape
            nodes = tuple(var.ptr.snode() for var in field._get_field_members())
            key = tuple(node.id for node in nodes)
        if dtype != scalar_dtype or actual_element != element_shape:
            raise TaichiCompilationError(f"Dense resource {name!r} element type differs from its declaration")
        expected_shape = [resolve_extent(extent) for extent in declaration.shape]
        if tuple(shape) != tuple(expected_shape):
            raise TaichiCompilationError(f"Dense resource {name!r} shape differs from its declared extent relation")
        members[name] = nodes
        if projections is not None:
            bindings.append((name, declaration.shape, key))
        role = declaration.element_shape if isinstance(declaration, _ModelTensorField) else element_shape
        if tensor_roles.setdefault(key, role) != role:
            raise TaichiCompilationError(f"Aliased Dense members have conflicting tensor dimensions in group {group!r}")
        if isinstance(declaration, _ModelTensorField):
            names = tuple(extent if isinstance(extent, str) else "" for extent in declaration.element_shape)
            tensor = (nodes, element_shape, names)
            previous = tensors.setdefault(key, tensor)
            if previous[1:] != tensor[1:]:
                raise TaichiCompilationError(f"Conflicting tensor dimension provenance in group {group!r}")
            separated = (
                bool(getattr(field, "_aot_tensor_soa", False))
                or len({node.parent.id for node in nodes}) > 1
            )
            if tensor_layouts.setdefault(key, separated) != separated:
                raise TaichiCompilationError(
                    f"Conflicting tensor layout provenance in group {group!r}"
                )

    if bindings:
        # Finalized native nodes have immutable topology. Symbolic axis names,
        # selected lanes and model-tensor recipes also determine its projection.
        # Current Field types, shapes and dimension values were checked above.
        tensor_key = tuple((ids, shape, names, tensor_layouts[ids])
                           for ids, (_, shape, names) in tensors.items())
        cache_key = (lifetime or impl.get_runtime().field_layout_lifetime(field), tuple(bindings), tensor_key)
        cached = projections.get(cache_key)
        if cached is not None:
            recipe, paths, root_id = cached
            return recipe, paths, dimensions, root_id

    projected = _project_dense_topology(group, declarations, members, tensors, tensor_layouts)
    if bindings:
        projections[cache_key] = projected
    recipe, paths, root_id = projected
    return recipe, paths, dimensions, root_id


def _project_dense_topology(group, declarations, members, tensors, tensor_layouts):
    from taichi_forge._lib import core

    root = None
    axes = {}
    for name, declaration in declarations:
        nodes = members[name]
        for node in nodes:
            current_root = impl.get_runtime().prog.get_snode_root(node.get_snode_tree_id())
            if root is None:
                root = current_root
            if current_root.id != root.id:
                raise TaichiCompilationError(f"Resource group {group!r} must preserve one actual SNode root")
            parent = node.parent
            if declaration.shape and parent.type != core.SNodeType.dense:
                raise TaichiCompilationError(f"Resource {name!r} is not a simple dense member")
            physical_axes = node.get_physical_index_position()[: len(declaration.shape)]
            # order= builds one Dense level per axis. Keep each declaration
            # attached to the level that actually introduces that axis, using
            # native extractor facts rather than inferring it from equal sizes.
            axis_nodes = {}
            ancestor = parent
            while ancestor.type != core.SNodeType.root:
                if ancestor.type != core.SNodeType.dense:
                    raise TaichiCompilationError(f"Resource {name!r} requires only Dense ancestors")
                for axis in ancestor.get_local_dense_axes():
                    if axis in axis_nodes:
                        raise TaichiCompilationError(
                            f"Resource {name!r} repeats axis {axis}; tiled axes require non-affine addressing"
                        )
                    axis_nodes[axis] = ancestor
                ancestor = ancestor.parent
            for axis, extent in zip(physical_axes, declaration.shape):
                axis_node = axis_nodes[axis]
                key = (axis_node.id, axis)
                if key in axes and axes[key][1] != extent:
                    raise TaichiCompilationError(f"Conflicting dimension provenance in group {group!r}")
                axes[key] = (axis_node, extent)
    paths = {}

    def visit(node, path):
        paths[node.id] = path
        if node.type == core.SNodeType.dense:
            for axis in node.get_local_dense_axes():
                if (node.id, axis) not in axes:
                    raise TaichiCompilationError(f"Group {group!r} has an undeclared sibling extent at {path}")
        for index in range(node.get_num_ch()):
            visit(node.get_ch(index), (*path, index))

    visit(root, ())
    parameters = [(node, axis, extent) for (_, axis), (node, extent) in axes.items() if isinstance(extent, str)]
    if tensors:
        if any(tensor_layouts.values()):
            if not hasattr(core.DenseSNodeSchema, "capture_tensor_layout_members"):
                raise TaichiCompilationError(
                    "SOA model tensor Fields require the native tensor layout recipe capability"
                )
            schema, selectors = core.DenseSNodeSchema.capture_tensor_layout_members(
                root, parameters, list(tensors.values()), list(tensor_layouts.values())
            )
        else:
            schema, selectors = core.DenseSNodeSchema.capture_tensor_members(
                root, parameters, list(tensors.values())
            )
        member_paths = {
            name: ("schema_nodes", tuple(dict.fromkeys(selectors[node.id] for node in nodes)))
            for name, nodes in members.items()
        }
    else:
        schema = core.DenseSNodeSchema.capture(root, parameters)
        member_paths = {name: tuple(paths[node.id] for node in nodes) for name, nodes in members.items()}
    return schema.to_json(), member_paths, root.id


def _source_scope_alias(declarations, paths, source_paths, name, path, source_name):
    """Retain a visible allocation's authoritative layout and initialization path."""
    source = declarations[source_name]
    if not isinstance(source, DenseField):
        raise ValueError("source-scope borrowing currently requires a Dense Field")
    declarations[name], paths[name] = source, path
    source_paths[name] = paths[source_name]


class _DenseLayoutValidation:
    """Reuse native projections within one synchronous validation operation.

    A lowering transaction takes a fresh binding and extent snapshot at finish.
    A package build can reuse the immutable native topology of those bindings.
    Ordinary components and Graph recording use operation-local projections.
    """

    def __init__(self, component, owner, *, compilation=None):
        self.component, self.owner = component, owner
        self.projections = compilation.dense_projections if compilation is not None else None
        self.placements = compilation.dense_placements if compilation is not None else None
        self.member_access = compilation.dense_member_access if compilation is not None else None
        self.recipe_versions = compilation.dense_recipe_versions if compilation is not None else {}
        self.groups = {}
        self.extents = {}
        self.dimension_values = {}
        self.static_values = {}
        self.compact_groups = {}

    def matches_static(self, code):
        """Discard different algorithms before their complete ABI/layout check.

        Only a rejection filter: a surviving candidate still passes every
        dependency and binding check. Values live for this synchronous lookup,
        never across lowering, Graph callbacks or another owner's invocation.
        """
        return all(self.static_value(name) == expected for name, expected in code.static.items())

    def static_value(self, name):
        if name not in self.static_values:
            declaration = self.component.declarations.get(name)
            self.static_values[name] = (
                _static_value(self.component.read(self.owner, name))
                if isinstance(declaration, StaticValue) and self.component.available(self.owner, name)
                else None
            )
        return self.static_values[name]

    def dense(self, group):
        if group not in self.groups:
            projection = _dense_group(self.component, self.owner, group, extent_values=self.dimension_values,
                                      projections=self.projections, placements=self.placements)
            self.extents[group] = {name: self.dimension_values[name] for name in projection[2]}
            self.groups[group] = projection
        return self.groups[group]

    def allows_compact_access(self, group):
        if group not in self.compact_groups:
            recipe = self.dense(group)[0]
            if recipe not in self.recipe_versions:
                self.recipe_versions[recipe] = json.loads(recipe)["version"]
            self.compact_groups[group] = self.recipe_versions[recipe] == 1
        return self.compact_groups[group]

    def validate_dense_member(self, declaration, field, *, need_compact):
        # The numerical ABI depends on the ordered native lanes and the tensor
        # shape. Owner paths, aliases and symbolic extents are checked separately.
        key = None
        if self.member_access is not None and type(field) in (ScalarField, MatrixField) and type(declaration) in (
            DenseField, _ConditionalDenseField, _ModelTensorField, _ConditionalModelTensorField
        ):
            lanes = tuple(member.ptr for member in field._get_field_members())
            placement = self.placements.get(lanes)
            # Placement records exist only for members of one tree, and retire
            # with that tree. A rebound Field or reordered wrapper has other lanes.
            if placement is not None and placement[0].live:
                axes = (field.n, field.m, field.ndim) if type(field) is MatrixField else ()
                key = (placement[0], lanes, axes, type(declaration).validate)
                cached = self.member_access.get(key)
                if cached is not None:
                    return cached
        description = declaration.validate(field)
        if key is None and not need_compact:
            return None
        compact = _extent_invariant_compact_member(field, description)
        if key is not None:
            self.member_access[key] = compact
        return compact

    def matches_dense_access(self, contract):
        for name, access in contract.get("dense_access", ()):
            field = self.component.read(self.owner, name)
            declaration = self.component.declarations[name]
            compact = self.allows_compact_access(declaration.group) and self.validate_dense_member(
                declaration, field, need_compact=True)
            if compact != (access == "compact"):
                return False
        return True

    def validate_unchanged(self, current):
        for group, previous in self.groups.items():
            if current.dense(group) != previous or current.extents[group] != self.extents[group]:
                raise TaichiCompilationError("Resource group changed during compilation; retry")


def _fixed_snode_group(component, owner, group):
    """Query native construction/layout facts; never calculate sparse storage."""
    from taichi_forge._lib import core

    program = impl.get_runtime().prog
    root, tree_id, members = None, None, {}
    for name, declaration in component.declarations.items():
        if not isinstance(declaration, FixedSNodeField) or declaration.group != group:
            continue
        field = component.read(owner, name)
        declaration.validate(field)
        nodes = tuple(member.ptr.snode() for member in field._get_field_members())
        for node in nodes:
            current = node.get_snode_tree_id()
            if tree_id is None:
                tree_id, root = current, program.get_snode_root(current)
            if current != tree_id:
                raise TaichiCompilationError("Fixed SNode group must preserve one original root")
        members[name] = nodes
    paths = {}

    supported = {core.SNodeType.root, core.SNodeType.dense, core.SNodeType.pointer,
                 core.SNodeType.bitmasked, core.SNodeType.place}
    if impl.current_cfg().arch == core.vulkan:
        supported.update((core.SNodeType.hash, core.SNodeType.dynamic))

    def visit(node, path):
        if node.type not in supported:
            raise TaichiCompilationError(f"Fixed component SNode type {node.type} is not qualified at {path}")
        paths[node.id] = path
        for index in range(node.get_num_ch()):
            visit(node.get_ch(index), (*path, index))

    visit(root, ())
    schema = dict(kind="fixed_snode", version=1,
                  allocation=json.loads(program._fixed_snode_tree_layout(tree_id)),
                  access_fingerprint=program._snode_tree_layout_fingerprint(tree_id))
    dependency = tuple(program._snapshot_snode_tree_dependencies([tree_id])[0])
    return (schema, {name: tuple(paths[node.id] for node in nodes) for name, nodes in members.items()}, dependency)


class Component:
    """Immutable, component-wide declarations; currently an internal API.

    Attribute names are explicit declaration IDs in this initial flat namespace.
    ``compile(owner.entry, ...)`` uses the original decorated numerical entry.
    No owner is retained by the resulting code, and no per-entry binding table
    is supplied by the application. Graph export follows separately.
    """

    __slots__ = (
        "_declarations",
        "_dense_members",
        "_source_edges",
        "_has_owner_sequences",
        "_sources",
        "_paths",
        "_normal_owner_paths",
        "_borrowed_reads",
        "_source_scope_paths",
        "_derived_attributes",
        "_constraints",
        "_lexical_bindings",
        "_symbolic_dimensions",
    )

    def __init__(self, **declarations):
        flattened, paths = {}, {}

        def qualify(expression, prefix):
            op, *args = expression
            if op == "dim":
                return (op, _capture_id((*prefix, args[0])))
            return expression if op in ("const", "target_mask") else (op, *(qualify(arg, prefix) for arg in args))

        def add(members, prefix=()):
            if len(prefix) > 32:
                raise ValueError("Component record nesting exceeds the declaration depth limit")
            for name, declaration in members.items():
                if (
                    not name.isidentifier()
                    or name.startswith("__record_")
                    or name.startswith("__borrowed_")
                    or not isinstance(declaration, (RuntimeValue, Array, StaticValue, Dimension, DenseField, FixedSNodeField, Record, _OwnerReference))
                ):
                    raise TypeError("Component declarations require attribute IDs and supported declaration types")
                path = (*prefix, name)
                identity = _capture_id(path)
                if prefix:
                    if isinstance(declaration, RootOption):
                        raise TypeError("Recording options belong to the component root, not a record")
                    if isinstance(declaration, Dimension):
                        declaration = Dimension(
                            declaration.kind,
                            _capture_id((*prefix, declaration.capacity)) if declaration.capacity else "",
                            qualify(declaration.expression, prefix) if declaration.expression else (),
                        )
                    elif isinstance(declaration, DenseField):
                        changes = dict(shape=tuple(
                                _capture_id((*prefix, value)) if isinstance(value, str) else value
                                for value in declaration.shape
                            ))
                        if isinstance(declaration, _ModelTensorField):
                            changes["element_shape"] = tuple(
                                _capture_id((*prefix, value)) if isinstance(value, str) else value
                                for value in declaration.element_shape)
                        declaration = replace(declaration, **changes)
                    elif isinstance(declaration, Array):
                        declaration = Array(declaration.dtype, declaration.ndim,
                            None if declaration.shape is None else tuple(
                                _capture_id((*prefix, value)) if isinstance(value, str) else value
                                for value in declaration.shape),
                            _capture_id((*prefix, declaration.resource_id)) if declaration.resource_id else "")
                declaration.schema
                flattened[identity], paths[identity] = declaration, path
                if isinstance(declaration, Record):
                    add(declaration.members, path)

        add(declarations)
        self._set_declarations(flattened)
        self._paths = MappingProxyType(paths)
        self._normal_owner_paths = None
        self._sources = MappingProxyType({})
        self._borrowed_reads = MappingProxyType({})
        self._source_scope_paths = MappingProxyType({})
        self._source_edges = None
        self._derived_attributes = frozenset()
        self._constraints = MappingProxyType({})
        # Filled only by definition-based producer analysis. It does not alter
        # Python closure cells or the ordinary JIT specialization path.
        self._lexical_bindings = MappingProxyType({})
        self._symbolic_dimensions = False

    def _set_declarations(self, declarations):
        # Construction/borrow projection can extend the immutable environment.
        # Index only declaration facts, never owner Fields or concrete layouts.
        self._declarations = MappingProxyType(dict(declarations))
        groups = {}
        self._has_owner_sequences = False
        for name, declaration in self._declarations.items():
            if isinstance(declaration, DenseField):
                groups.setdefault(declaration.group, []).append((name, declaration))
            elif isinstance(declaration, _OwnerSequence):
                self._has_owner_sequences = True
        self._dense_members = MappingProxyType({group: tuple(members) for group, members in groups.items()})

    def read(self, owner, name):
        borrowed = self._borrowed_reads.get(name)
        if borrowed is not None:
            anchor_path, anchor_identity, member_identity, expected = borrowed
            for part in anchor_path:
                owner = _member(owner, part)
            try:
                members = _source_members(owner)
                if owner._logical_resource_declaration["identity"] != anchor_identity:
                    raise ValueError("source anchor identity changed")
                field = members[member_identity]
                if field._logical_resource_declaration != expected:
                    raise ValueError("source member declaration changed")
            except (AttributeError, KeyError, ValueError) as error:
                raise TaichiCompilationError(f"Borrowed resource {'.'.join(anchor_path)!r}: {error}") from error
            return field
        path = self._paths.get(name, (name,))
        if not self._has_owner_sequences:
            for part in path:
                owner = _member(owner, part)
            return owner
        prefix = ()
        for part in path:
            owner = _member(owner, part)
            prefix = (*prefix, part)
            declaration = self.declarations.get(_capture_id(prefix))
            if isinstance(declaration, _OwnerSequence):
                declaration.validate(owner)
        return owner

    def source_path(self, path):
        """Project attribute names and explicit integer sequence positions."""
        result = []
        for index, part in enumerate(path):
            parent = self.declarations.get(_capture_id(path[:index])) if index else None
            result.append(int(part[5:]) if isinstance(parent, _OwnerSequence) else part)
        return result

    def _validate_owner_sequences(self, owner):
        for name, declaration in self.declarations.items():
            if isinstance(declaration, _OwnerSequence) and self.available(owner, name):
                declaration.validate(self.read(owner, name))

    def _owner_sequence_snapshot(self, owner):
        self._validate_owner_sequences(owner)
        return {name: tuple(self.read(owner, name)) for name, declaration in self.declarations.items()
                if isinstance(declaration, _OwnerSequence) and self.available(owner, name)}

    def available(self, owner, name):
        for part in self._paths.get(name, (name,))[:-1]:
            owner = _member(owner, part)
            if owner is None:
                return False
        return True

    @property
    def declarations(self):
        return self._declarations

    @classmethod
    def from_owner(cls, owner, **values):
        """Project opt-in normal construction declarations, never a kernel list.

        Actual roots determine groups. Values come from normal explicit roles
        or caller declarations; no attribute dictionary is scanned for captures.
        """
        from taichi_forge.lang.matrix import MatrixType, VectorType

        impl.get_runtime().materialize(for_aot=True)
        declarations, sources, roots, fields, borrowed, arrays = {}, {}, {}, [], [], []
        inherited_dimensions, record_options, constraints, owner_sequences = {}, {}, {}, {}
        derived_attributes = set()
        namespaces, record_shapes, record_extents, array_declarations = {}, {}, {}, {}
        declared_owners, owner_references, referenced_dimensions, typed_inputs = [], [], [], []

        def root_of(field, name):
            nodes = tuple(member.ptr.snode() for member in field._get_field_members())
            root_ids = {node.get_snode_tree_id() for node in nodes}
            if len(root_ids) != 1:
                raise TaichiCompilationError(f"Normal resource {name!r} spans multiple SNode groups")
            return next(iter(root_ids))

        def collect(current, prefix=(), ancestors=(), registry=None):
            if any(current is ancestor for ancestor in ancestors) or len(prefix) > 32:
                raise TaichiCompilationError("Normal resource records must form a bounded acyclic declaration tree")
            if registry is None:
                registry = _member(current, "_forge_resource_declarations")
                if current is not None:
                    # A record describes selected members without acquiring the
                    # provider's allocation namespace or a second owning path.
                    declared_owners.append((current, prefix))
            namespaces[id(registry)] = prefix

            def qualify(expression):
                op, *args = expression
                if op == "dim":
                    return (op, _capture_id((*prefix, args[0])))
                return tuple(expression) if op in ("const", "target_mask") else (op, *(qualify(arg) for arg in args))

            for name, constraint in registry.get("constraints", {}).items():
                spec = constraint["spec"]
                constraints[_capture_id((*prefix, name))] = dict(
                    spec=dict(left=qualify(spec["left"]), right=qualify(spec["right"]),
                              when=_capture_id((*prefix, spec["when"]))),
                    source=constraint["source"],
                )
            occupied = set()
            for kind in ("fields", "arrays", "dimensions", "records", "borrowed", "values", "owner_sequences", "owner_references"):
                names = registry.get(kind, {}).keys()
                if occupied.intersection(names):
                    raise ValueError(f"Conflicting normal declaration roles: {sorted(occupied.intersection(names))!r}")
                occupied.update(names)
            members = {name: Dimension("active") for name in registry["dimensions"]}
            for name, declaration in registry.get("values", {}).items():
                members[name] = declaration["declaration"]
                sources[_capture_id((*prefix, name))] = declaration["source"]
            for name, expression in registry.get("derived_dimensions", {}).items():
                members[name] = Dimension("active", expression=expression)
                derived_attributes.add(_capture_id((*prefix, name)))
            for name, source in registry["dimensions"].items():
                sources[_capture_id((*prefix, name))] = source
            for name, expression in registry.get("inherited_dimensions", {}).items():
                inherited_dimensions[_capture_id((*prefix, name))] = ("dim", _capture_id((*prefix[:-1], expression[1])))
            for name, (reference, dimension) in registry.get("referenced_dimensions", {}).items():
                if reference not in registry.get("owner_references", {}):
                    raise TaichiCompilationError(f"Owner dimension {name!r} requires its declared owner reference")
                target = _member(current, reference)
                target_registry = _member(target, "_forge_resource_declarations")
                if dimension not in target_registry["dimensions"]:
                    raise TaichiCompilationError(f"Referenced owner dimension {reference}.{dimension} is no longer declared")
                referenced_dimensions.append((prefix, name, reference, dimension))
            for name, declaration in registry.get("arrays", {}).items():
                array = _member(current, name)
                if getattr(array, "_logical_resource_declaration", None) != declaration:
                    raise TaichiCompilationError(f"Normal array {name!r} was replaced without redeclaration")
                arrays.append((members, prefix, name, array, declaration))
                sources[_capture_id((*prefix, name))] = declaration["source"]
            for name, declaration in registry["fields"].items():
                field = _member(current, name)
                if getattr(field, "_logical_resource_declaration", None) != declaration:
                    raise TaichiCompilationError(
                        f"Normal resource declaration {'.'.join((*prefix, name))!r} was replaced without redeclaration"
                    )
                root_id = root_of(field, name)
                roots.setdefault(root_id, set()).add(".".join((*prefix, declaration["identity"])))
                fields.append((members, prefix, name, field, declaration, root_id))
            for name, declaration in registry.get("borrowed", {}).items():
                field = _member(current, name)
                path = (*prefix, name)
                root_id = root_of(field, name)
                borrowed.append((path, field, declaration, root_id))
                roots.setdefault(root_id, set()).add("borrow:" + ".".join((*prefix, declaration["group"])))
            for name, declaration in registry.get("typed_inputs", {}).items():
                value = _member(current, name)
                if value is None and declaration.get("optional"):
                    # An absent typed port still carries a semantic fact. Keep
                    # it in this component's admission instead of dropping the
                    # name and rejecting a legitimate `is None` branch later.
                    members[name] = StaticValue(choices=(None,))
                    continue
                typed_inputs.append(((*prefix, name), value,
                                     tuple(qualify(axis) for axis in declaration["shape"])))
            for name, source in registry.get("records", {}).items():
                sources[_capture_id((*prefix, name))] = source
                record_options[_capture_id((*prefix, name))] = registry.get("record_options", {}).get(name, False)
                members[name] = collect(
                    _member(current, name),
                    (*prefix, name),
                    (*ancestors, current),
                    registry.get("record_declarations", {}).get(name),
                )
            for name, declaration in registry.get("owner_sequences", {}).items():
                values = _member(current, name)
                if type(values) not in (list, tuple) or len(values) != declaration["length"]:
                    raise TaichiCompilationError("Owner sequence composition changed; redeclare before capture")
                path = (*prefix, name)
                owner_sequences[_capture_id(path)] = declaration["length"]
                sources[_capture_id(path)] = declaration["source"]
                if declaration.get("owning", True):
                    members[name] = {
                        f"item_{index}": collect(value, (*path, f"item_{index}"), (*ancestors, current))
                        for index, value in enumerate(values)
                    }
                else:
                    members[name] = {}
                    for index, value in enumerate(values):
                        item = f"item_{index}"
                        sources[_capture_id((*path, item))] = declaration["source"]
                        owner_references.append((members[name], path, item, value))
            for name, source in registry.get("owner_references", {}).items():
                target = _member(current, name)
                if target is None and registry.get("owner_reference_options", {}).get(name, False):
                    # An absent non-owning link uses the existing optional-record
                    # presence guard. No resource ownership or ABI is invented.
                    members[name] = {}
                    record_options[_capture_id((*prefix, name))] = True
                else:
                    owner_references.append((members, prefix, name, target))
                sources[_capture_id((*prefix, name))] = source
            return members

        declarations = collect(owner)
        reference_paths = {}
        for members, prefix, name, target in owner_references:
            paths = [path for candidate, path in declared_owners if candidate is target]
            if len(paths) != 1:
                raise TaichiCompilationError(
                    f"Owner reference {'.'.join((*prefix, name))!r} requires exactly one "
                    f"declared ownership path in this component root; found {len(paths)}")
            members[name] = _OwnerReference(paths[0])
            reference_paths[(*prefix, name)] = paths[0]
        for prefix, name, reference, dimension in referenced_dimensions:
            path = reference_paths.get((*prefix, reference))
            if path is None:
                raise TaichiCompilationError(f"Owner dimension {reference}.{dimension} has no ownership path")
            inherited_dimensions[_capture_id((*prefix, name))] = ("dim", _capture_id((*path, dimension)))
        # A visible allocation site names its group, regardless of aliases in
        # child records. Borrow-only components retain their existing identity.
        visible_dimensions, visible_roots = {}, {}
        for _, prefix, name, field, declaration, root_id in fields:
            namespace = getattr(field, "_logical_shape_namespace", None)
            if declaration.get("require_shape_source") and id(namespace) not in namespaces:
                raise TaichiCompilationError("A field_like allocation requires its original shape source in the component root")
            source_prefix = namespaces.get(id(namespace), prefix)
            # Allocation identity belongs to this member's owning path. The
            # shape namespace may belong to another owner (e.g. a checkpoint).
            visible_roots.setdefault(root_id, set()).add(".".join((*prefix, name)))
            # One physical root may contain fields allocated by several normal
            # owners. Equal leaf names do not give their dimensions one origin.
            dimensions = visible_dimensions.setdefault(root_id, {}).setdefault(source_prefix, {})
            for extent in declaration["shape"]:
                if isinstance(extent, Extent):
                    for dependency in extent_dependencies(extent.expression):
                        expression = ("dim", _capture_id((*source_prefix, dependency)))
                        if dimensions.setdefault(dependency, expression) != expression:
                            raise TaichiCompilationError("A source group has conflicting dimension declaration sites")
        roots.update(visible_roots)
        for members, prefix, name, array, declaration in arrays:
            namespace = getattr(array, "_logical_shape_namespace", None)
            if id(namespace) not in namespaces:
                raise TaichiCompilationError("Array dimensions require their original normal declaration scope")
            source_prefix = namespaces[id(namespace)]
            def qualify_array(expression):
                op, *args = expression
                if op == "dim":
                    return (op, _capture_id((*source_prefix, args[0])))
                return expression if op in ("const", "target_mask") else (op, *(qualify_array(arg) for arg in args))
            shape = []
            for extent in declaration["shape"]:
                if isinstance(extent, Extent):
                    expression = qualify_array(extent.expression)
                    identifier = "__extent_" + _digest(expression)
                    record_extents[identifier] = Dimension(expression=expression)
                    sources[identifier] = declaration["source"]
                    shape.append(identifier)
                else:
                    shape.append(extent)
            resource = Array(array.get_type().element_type, len(shape), tuple(shape),
                             _capture_id((*source_prefix, declaration["identity"])))
            members[name] = resource
            array_declarations[_capture_id((*prefix, name))] = resource
        fixed_roots = {item[5] for item in fields if item[4].get("storage") == "fixed_snode"}
        for members, prefix, name, field, declaration, root_id in fields:
            if name.startswith("__extent_"):
                raise ValueError("Normal resource IDs cannot use the reserved __extent_ prefix")
            sources[_capture_id((*prefix, name))] = declaration["source"]
            shape = []
            namespace = getattr(field, "_logical_shape_namespace", None)
            shape_prefix = prefix
            if namespace is not None:
                if id(namespace) not in namespaces:
                    raise TaichiCompilationError("Record Field dimensions require their original declaration scope")
                shape_prefix = namespaces[id(namespace)]

            def qualify_shape(expression):
                op, *args = expression
                if op == "dim":
                    return (op, _capture_id((*shape_prefix, args[0])))
                return expression if op in ("const", "target_mask") else (op, *(qualify_shape(arg) for arg in args))

            for extent in declaration["shape"]:
                if isinstance(extent, Extent):
                    expression = qualify_shape(extent.expression) if namespace is not None else extent.expression
                    identifier = "__extent_" + _digest(expression)
                    if namespace is not None:
                        record_extents[identifier] = Dimension(expression=expression)
                        sources[identifier] = declaration["source"]
                    else:
                        members[identifier] = Dimension(expression=expression)
                        sources[_capture_id((*prefix, identifier))] = declaration["source"]
                    shape.append(identifier)
                else:
                    shape.append(extent)
            dtype = field.dtype
            if hasattr(field, "n"):
                dtype = VectorType(field.n, dtype) if field.ndim == 1 else MatrixType(field.n, field.m, 2, dtype)
            # The normal declaration identity, not a tree/object/instance ID.
            group = "snode:" + min(roots[root_id])
            field_type = FixedSNodeField if root_id in fixed_roots else DenseField
            members[name] = field_type(dtype, tuple(shape), group)
            if namespace is not None:
                record_shapes[_capture_id((*prefix, name))] = tuple(shape)

        def complete(members, additions, prefix=()):
            result = {}
            for name, declaration in members.items():
                if isinstance(declaration, dict):
                    overlay = additions.get(
                        name, Record(optional=record_options.get(_capture_id((*prefix, name)), False))
                    )
                    if not isinstance(overlay, Record):
                        raise TypeError(f"Normal resource record {name!r} requires Record value declarations")
                    record_type = _OwnerSequence if _capture_id((*prefix, name)) in owner_sequences else Record
                    result[name] = record_type(
                        optional=overlay.optional, **complete(declaration, overlay.members, (*prefix, name))
                    )
                else:
                    if name in additions:
                        selected = additions[name]
                        if type(declaration) is StaticValue and type(selected) is StaticValue:
                            # Normal construction states the available policy;
                            # a component may qualify a smaller algorithm domain.
                            # This does not change a role or add code dependencies.
                            allowed = {_static_value(value) for value in declaration.choices}
                            if (
                                selected.choices is None
                                or not {_static_value(value) for value in selected.choices} <= allowed
                                or selected.kernel_only != declaration.kernel_only
                            ):
                                raise ValueError(f"Component static domain {name!r} must narrow its normal declaration")
                            declaration = selected
                        else:
                            raise ValueError(f"Duplicate normal component declaration {name!r}")
                    result[name] = declaration
            result.update((name, declaration) for name, declaration in additions.items() if name not in members)
            return result

        result = cls(**complete(declarations, values))
        result._normal_owner_paths = frozenset(path for _, path in declared_owners)
        flattened = dict(result.declarations)
        flattened.update(record_extents)
        flattened.update(array_declarations)
        result._paths = MappingProxyType({**result._paths, **{name: (name,) for name in record_extents}})
        for name, shape in record_shapes.items():
            field = flattened[name]
            flattened[name] = type(field)(field.dtype, shape, field.group)
        for name, expression in inherited_dimensions.items():
            flattened[name] = Dimension("active", expression=expression)
        result._set_declarations(flattened)
        visible_fields = [(field, _capture_id((*prefix, name))) for _, prefix, name, field, _, _ in fields]
        result._project_borrowed(borrowed, roots, sources, visible_dimensions, constraints, visible_fields, namespaces)
        # A typed view may describe storage already owned by this component.
        # Reuse that exact allocation and its initialization path. Independent
        # caller storage still uses the definition-package external-input ABI.
        if typed_inputs:
            flattened, paths = dict(result.declarations), dict(result._paths)
            aliases = dict(result._source_scope_paths)
            visible_names = {}
            for field, name in visible_fields:
                visible_names.setdefault(id(field), name)
            for path, field, expected_shape in typed_inputs:
                source_name = visible_names.get(id(field))
                if source_name is None:
                    continue  # An unused input is harmless; capture still rejects an undeclared use.
                source = flattened[source_name]
                if not isinstance(source, DenseField):
                    continue
                name = _capture_id(path)
                if len(source.shape) != len(expected_shape):
                    raise TaichiCompilationError(f"Typed view {'.'.join(path)!r} differs from its owned storage rank")
                _source_scope_alias(flattened, paths, aliases, name, path, source_name)
                for axis, (actual, expected) in enumerate(zip(source.shape, expected_shape)):
                    actual = ("dim", actual) if isinstance(actual, str) else ("const", actual)
                    if actual == expected:
                        continue
                    for side, left, right in (("source", actual, expected), ("view", expected, actual)):
                        key = "typed_view_" + _digest((path, axis, side))
                        constraints[key] = dict(spec=dict(left=left, right=right, when=name),
                                                source=sources.get(source_name))
            result._set_declarations(flattened)
            result._paths = MappingProxyType(paths)
            result._source_scope_paths = MappingProxyType(aliases)
        result._sources = MappingProxyType(sources)
        result._derived_attributes = frozenset(derived_attributes)
        result._constraints = MappingProxyType(constraints)
        return result

    def constraint_facts(self, owner, used, *, entry=None):
        """Project admission policy from actual uses without changing Kernel ABI."""
        from taichi_forge_runtime._dimensions import check_constraints, validate_constraints

        constraints = {name: item["spec"] for name, item in self._constraints.items() if item["spec"]["when"] in used}
        sources = {name: self._constraints[name]["source"] for name in constraints}
        dimensions = {}

        def depend(name):
            if name in dimensions:
                return
            declaration = self.declarations.get(name)
            if not isinstance(declaration, Dimension):
                raise TaichiCompilationError(f"Constraint requires declared dimension {name!r}")
            _dimension_value(self, owner, name)
            dimensions[name] = declaration.schema
            if declaration.capacity:
                depend(declaration.capacity)
            for child in sorted(extent_dependencies(declaration.expression)) if declaration.expression else ():
                depend(child)

        for spec in constraints.values():
            for name in sorted(extent_dependencies(spec["left"]) | extent_dependencies(spec["right"])):
                depend(name)
        validate_constraints(constraints, dimensions.keys(), used)
        # Definition export supplies shape witnesses, not a caller's model.
        # Preserve every constraint in the emitted contract, but evaluate
        # model-dependent inequalities only when actual inputs are bound.
        checked = {
            name: spec
            for name, spec in constraints.items()
            if not self._symbolic_dimensions
            or not (extent_dependencies(spec["left"]) | extent_dependencies(spec["right"]))
        }
        check_constraints(checked, lambda name: _dimension_value(self, owner, name), sources, entry=entry)
        return constraints, dimensions, sources

    def _project_borrowed(self, borrowed, roots, sources, visible_dimensions, constraints, visible_fields, namespaces):
        """Complete layout dependencies from source declarations, not a new ABI.

        Virtual members are used only by the existing native group capture.
        Numerical captures keep their normal target attribute/record paths.
        """
        from taichi_forge.lang.matrix import VectorType

        declarations, paths, reads, mappings = dict(self.declarations), dict(self._paths), {}, {}
        source_scope_paths = {}

        def rewrite(expression, mapping):
            op, *args = expression
            if op == "dim":
                return mapping[args[0]]
            return expression if op in ("const", "target_mask") else (op, *(rewrite(arg, mapping) for arg in args))

        for path, anchor, binding, root_id in sorted(borrowed, key=lambda item: item[0]):
            try:
                identity = anchor._logical_resource_declaration["identity"]
                if identity != binding["identity"]:
                    raise ValueError("source Field was replaced without redeclaration")
                if binding.get("external", False):
                    if root_id in visible_dimensions:
                        raise ValueError("External Field inputs cannot also own their source group")
                    source = anchor._logical_resource_declaration
                    dependencies = {dim for extent in source["shape"] if isinstance(extent, Extent)
                                    for dim in extent_dependencies(extent.expression)}
                    if dependencies != binding["dimensions"].keys():
                        raise ValueError(f"External member dimensions require {sorted(dependencies)!r}")
                    mapping = {key: rewrite(expression, {
                        dim: ("dim", _capture_id((*path[:-1], dim)))
                        for dim in extent_dependencies(expression)
                    }) for key, expression in binding["dimensions"].items()}
                    shape = []
                    for extent in source["shape"]:
                        if isinstance(extent, Extent):
                            expression = rewrite(extent.expression, mapping)
                            dimension = "__extent_" + _digest(expression)
                            declarations[dimension] = Dimension(expression=expression)
                            paths[dimension], sources[dimension] = (dimension,), binding["source"]
                            shape.append(dimension)
                        else:
                            shape.append(extent)
                    dtype = anchor.dtype
                    if hasattr(anchor, "n"):
                        dtype = VectorType(anchor.n, dtype) if anchor.ndim == 1 else MatrixType(anchor.n, anchor.m, 2, dtype)
                    name = _capture_id(path)
                    # The normal declaration names the port. Adding an unused
                    # alias later does not rename an already captured input.
                    resource_id = _capture_id((*path[:-1], binding["group"]))
                    declarations[name] = _ExternalField(dtype, len(shape), tuple(shape), resource_id)
                    paths[name], sources[name] = path, binding["source"]
                    continue
                source_scope = binding.get("source_scope", False)
                if source_scope and root_id not in visible_dimensions:
                    # This is an explicitly linked external resource, not an
                    # implicit capture. Unused links do not affect a smaller
                    # component's ABI; actual use needs the allocation scope.
                    name = _capture_id(path)
                    declarations[name] = _SourceScopeRequired(binding["source"])
                    paths[name], sources[name] = path, binding["source"]
                    continue
                source_name = next((name for field, name in visible_fields if field is anchor), None)
                if source_scope:
                    if source_name is None:
                        raise ValueError("source-scope borrow requires the original Field declaration in the root")
                    source_prefix = namespaces.get(id(getattr(anchor, "_logical_shape_namespace", None)))
                    source_mapping = visible_dimensions[root_id].get(source_prefix)
                    if source_mapping is None:
                        raise ValueError("source-scope borrow requires its original dimension declaration site")
                    dependencies = set(source_mapping)
                else:
                    members = _source_members(anchor)
                    dependencies = {
                        dim for field in members.values()
                        for extent in field._logical_resource_declaration["shape"]
                        if isinstance(extent, Extent) for dim in extent_dependencies(extent.expression)
                    }
                if (not source_scope and dependencies != binding["dimensions"].keys()) or (
                    source_scope and not binding["dimensions"].keys() <= dependencies
                ):
                    raise ValueError(
                        f"whole source group dimensions require {sorted(dependencies)!r}; "
                        f"received {sorted(binding['dimensions'])!r}"
                    )
                target_dimensions = {
                    name: ("dim", _capture_id((*path[:-1], name)))
                    for expression in binding["dimensions"].values()
                    for name in extent_dependencies(expression)
                }
                mapping = {
                    name: rewrite(expression, target_dimensions) for name, expression in binding["dimensions"].items()
                }
                if root_id in visible_dimensions:
                    source_prefix = namespaces.get(id(getattr(anchor, "_logical_shape_namespace", None)))
                    source_mapping = visible_dimensions[root_id].get(source_prefix)
                    if source_mapping is None:
                        raise ValueError("visible source group is missing its original dimension declaration site")
                    if set(source_mapping) != dependencies:
                        raise ValueError("visible source group has incomplete dimension provenance")
                    # The borrow declaration promises this relation; equality
                    # is checked, never inferred from producer integer values.
                    # Reuse the original source layout for both owners.
                    for dimension, expression in mapping.items():
                        source_expression = source_mapping[dimension]
                        if expression == source_expression:
                            continue
                        for side, left, right in (
                            ("source", expression, source_expression),
                            ("target", source_expression, expression),
                        ):
                            key = "borrow_" + _digest((path, dimension, side))
                            constraints[key] = dict(
                                spec=dict(left=left, right=right, when=_capture_id(path)),
                                source=binding["source"],
                            )
                    mapping = source_mapping
                if source_scope:
                    # The visible allocation already has its authoritative
                    # group, shape expressions and native layout validation.
                    # This also covers declared default-root Dense Fields;
                    # no inferred group membership or parallel recipe is needed.
                    name = _capture_id(path)
                    _source_scope_alias(declarations, paths, source_scope_paths, name, path, source_name)
                    sources[name] = binding["source"]
                    # Keep numerical access through the borrower, but expose
                    # initialization at the visible allocation site even when
                    # no kernel directly captures that site's attribute.
                    continue
                if root_id in mappings and mappings[root_id] != mapping:
                    raise ValueError("aliases of one source group have conflicting dimension relations")
                first = root_id not in mappings
                mappings[root_id] = mapping
            except (AttributeError, KeyError, ValueError) as error:
                raise TaichiCompilationError(f"Borrowed resource {'.'.join(path)!r}: {error}") from error

            group = "snode:" + min(roots[root_id])
            for member_identity, field in members.items():
                source = field._logical_resource_declaration
                shape = []
                for extent in source["shape"]:
                    if isinstance(extent, Extent):
                        expression = rewrite(extent.expression, mapping)
                        dimension = "__extent_" + _digest(expression)
                        declarations[dimension] = Dimension(expression=expression)
                        paths[dimension] = (dimension,)
                        sources[dimension] = binding["source"]
                        shape.append(dimension)
                    else:
                        shape.append(extent)
                dtype = field.dtype
                if hasattr(field, "n"):
                    dtype = VectorType(field.n, dtype) if field.ndim == 1 else MatrixType(field.n, field.m, 2, dtype)
                declaration = DenseField(dtype, tuple(shape), group)
                accessor = (path, identity, member_identity, dict(source))
                if first:
                    name = "__borrowed_" + _digest((group, member_identity))
                    declarations[name], paths[name], reads[name] = declaration, path, accessor
                if field is anchor:
                    name = _capture_id(path)
                    if name in declarations:
                        raise ValueError(f"Duplicate borrowed component declaration {'.'.join(path)!r}")
                    declarations[name], paths[name], reads[name] = declaration, path, accessor
                    sources[name] = binding["source"]
        self._set_declarations(declarations)
        self._paths = MappingProxyType(paths)
        self._borrowed_reads = MappingProxyType(reads)
        self._source_scope_paths = MappingProxyType(source_scope_paths)

    def _entry_owner_path(self, owner, entry_owner):
        if entry_owner is owner:
            return ()
        paths = [self._paths[name] for name, declaration in self.declarations.items()
                 if isinstance(declaration, Record) and self.available(owner, name)
                 and (self._normal_owner_paths is None
                      or self._paths[name] in self._normal_owner_paths)
                 and self.read(owner, name) is entry_owner]
        if len(paths) != 1:
            raise TaichiCompilationError(
                "A component entry owner requires exactly one declared resource record path; "
                f"found {len(paths)}"
            )
        return paths[0]

    def compile(self, entry, *args, owner=None, template_args=None):
        return self._compile(entry, args, owner, template_args)

    def _compile(self, entry, args, owner, template_args, *, cached_entry=None):
        from taichi_forge.lang.kernel_impl import _process_args, TaichiCallableTemplateMapper
        from taichi_forge.lang._ndarray import Ndarray

        kernel = getattr(entry, "_primal", None)
        bound_owner = getattr(entry, "_kernel_owner", None)
        owner = bound_owner if owner is None else owner
        if owner is None and not self.declarations:
            owner = _STATELESS_OWNER
        if kernel is None or owner is None:
            raise TypeError("Component.compile requires a decorated kernel and its declared owner")
        entry_owner = owner if bound_owner is None else bound_owner
        entry_path = self._entry_owner_path(owner, entry_owner)
        if kernel.autodiff_mode.name != "NONE":
            raise TaichiCompilationError("Component capture autodiff is not qualified")
        templates = {} if template_args is None else dict(template_args)
        slots = set(kernel.template_slot_locations)
        if bound_owner is not None:
            name = kernel.arguments[0].name
            if name in templates and templates[name] is not entry_owner:
                raise TaichiCompilationError("Component template owner differs from its bound method")
            templates[name] = entry_owner
        expected = {kernel.arguments[i].name for i in slots}
        if set(templates) != expected:
            raise TaichiCompilationError("Component template_args must exactly name the kernel's template parameters")
        explicit = tuple(arg for i, arg in enumerate(kernel.arguments) if i not in slots)
        if len(args) > len(explicit):
            raise TypeError("Too many explicit component arguments")
        call_args = list(_process_args(kernel, (), {**templates, **dict(zip((a.name for a in explicit), args))}))
        features, abi, template_facts = [], [], []
        portable = getattr(getattr(kernel, "_package_compilation", None), "portable", False)
        resource_templates = {}
        for i, (argument, value) in enumerate(zip(kernel.arguments, call_args)):
            if i in slots:
                call_args[i], fact = self._template_argument(
                    owner, entry_owner, entry_path, value, (i,), argument.name, resource_templates)
                template_facts.append((i, *fact))
                features.append(None)
            elif isinstance(argument.annotation, NdarrayType):
                if not isinstance(value, Ndarray):
                    raise TaichiCompilationError("Component explicit arrays require whole managed JIT ndarrays")
                feature = TaichiCallableTemplateMapper.extract_arg(value, argument.annotation, argument.name)
                if feature[2]:
                    raise TaichiCompilationError("Component explicit ndarray gradients are not qualified")
                features.append(feature)
                abi.append(("ndarray", str(feature[0]), feature[1], feature[2], str(feature[3]), feature[4]))
            elif isinstance(argument.annotation, (MatrixType, StructType)):
                features.append(None)
                abi.append(("value", describe_element_type(argument.annotation).structural_key()))
            elif isinstance(argument.annotation, RWTextureType):
                if not portable and impl.current_cfg().arch.name != "vulkan":
                    raise TaichiCompilationError("Component storage image inputs require Vulkan")
                feature = ((value.num_dimensions, value.fmt, value.lod) if portable and value is argument.annotation
                           else TaichiCallableTemplateMapper.extract_arg(value, argument.annotation, argument.name))
                features.append(feature)
                abi.append(("rw_texture", feature[0], feature[1].name, feature[2]))
            elif isinstance(argument.annotation, TextureType):
                if not portable and impl.current_cfg().arch.name not in ("cuda", "vulkan"):
                    raise TaichiCompilationError("Component sampled textures require CUDA or Vulkan")
                feature = ((value.num_dimensions,) if portable and value is argument.annotation
                           else TaichiCallableTemplateMapper.extract_arg(value, argument.annotation, argument.name))
                features.append(feature)
                # Sampling ABI depends on rank, not image size, pixels, sampler
                # identity or the producer's temporary texture allocation.
                abi.append(("texture", feature[0]))
            elif id(argument.annotation) in primitive_types.type_ids:
                features.append(None)
                abi.append(("value", str(argument.annotation)))
            elif isinstance(argument.annotation, AccelerationStructureType):
                if not portable and impl.current_cfg().arch.name != "vulkan":
                    raise TaichiCompilationError("Component acceleration structures require Vulkan")
                # The typed parameter has no geometry-dependent specialization.
                # Graph injection supplies None without allocating a dummy AS.
                features.append(None)
                abi.append(("acceleration_structure",))
            else:
                raise TaichiCompilationError(
                    "Component explicit arguments require scalar/vector/matrix/struct values, ndarrays, sampled textures, or Vulkan acceleration structures"
                )
        signature = (tuple(template_facts), tuple(abi))
        runtime = impl.get_runtime()
        runtime.materialize(for_aot=True)
        with runtime._kernel_compilation_lock:
            compilation = getattr(kernel, "_package_compilation", None)
            layouts = _DenseLayoutValidation(self, owner, compilation=compilation)
            index = compilation.candidate_indices[kernel] if compilation is not None else None
            if cached_entry is not None:
                symbol, digest = cached_entry
                if symbol is None:
                    compilation.capture_cache.reject_if_missing(
                        compilation.capture_scope, self, owner, kernel, signature, resource_templates, layouts,
                        expected=digest)
                    return None
                # A complete single-result exploration from a previous produce.
                # Keep the ordinary call ABI and dependency checks. A miss has
                # no frontend side effects and resumes ordinary exploration.
                code = compilation.capture_cache.restore_capture(
                    compilation, self, owner, kernel, signature, resource_templates, layouts, cached_entry=cached_entry)
                if code is not None:
                    kernel._component_candidates.append(code)
                    index.add(code)
                return code
            candidates = (index.find(signature, resource_templates, layouts)
                          if index is not None else kernel._component_candidates)
            for code in candidates:
                if (
                    code.call_signature == _used_template_signature(signature, code.static_templates)
                    and all(resource_templates.get(slot) == name for slot, name in code.resource_templates.items())
                    and layouts.matches_static(code)
                ):
                    if code.matches(self, owner, layouts=layouts):
                        code.validate_bindings(self, owner, layouts=layouts)
                        if (getattr(kernel, "_package_compilation", None) is not None
                                and any(code.capture_source_paths.get(name) != self._source_scope_paths.get(name)
                                        for name in code.dynamic)):
                            # Exact dependency/ABI/layout matching already
                            # proves this implementation. Its source member
                            # projection still belongs to the current binding.
                            import copy

                            bound = copy.copy(code)
                            bound.capture_source_paths = {
                                name: self._source_scope_paths[name]
                                for name in code.dynamic if name in self._source_scope_paths
                            }
                            bound._package_rebound_dense_slots = True
                            return bound
                        return code
                    if getattr(kernel, "_package_compilation", None) is not None:
                        bound = code.rebind_dense_slots(self, owner, layouts=layouts)
                        if bound is not None:
                            return bound
            if index is not None:
                bound = index.alternative(self, owner, layouts, signature, resource_templates)
                if bound is not None:
                    return bound
            if compilation is not None and compilation.capture_scope is not None:
                code = compilation.capture_cache.restore_capture(
                    compilation, self, owner, kernel, signature, resource_templates, layouts)
                if code is not None:
                    kernel._component_candidates.append(code)
                    index.add(code)
                    return code
                compilation.capture_cache.reject_if_missing(
                    compilation.capture_scope, self, owner, kernel, signature, resource_templates, layouts)
            context = _Capture(self, owner, kernel, signature, entry_path)
            # No self identity or runtime value enters the template mapper.
            key = (kernel.func, "component_" + str(len(kernel._component_candidates)), kernel.autodiff_mode)
            try:
                kernel.materialize(
                    key=key, args=call_args, arg_features=tuple(features), for_aot=True, deployment=context
                )
            except Exception as error:
                if context.missing_resource is not None:
                    proof = None
                    if compilation is not None and compilation.capture_scope is not None:
                        proof = compilation.capture_cache.remember_missing(compilation.capture_scope, context)
                    if (proof is None and compilation is not None and compilation.portable
                            and compilation.capture_cache is not None):
                        compilation.capture_cache.note_unreplayable_prefix(context)
                    if proof is None and index is not None:
                        index.remember_missing(context)
                    raise _DefinitionMissingResource(context.missing_resource, context, proof=proof) from error
                raise
            code = _ComponentCode(kernel, key, context)
            if compilation is not None and compilation.capture_scope is not None:
                code._cache_facts = compilation.capture_cache.capture_facts(code, self, owner)
            kernel._component_candidates.append(code)
            if index is not None:
                index.add(code)
            return code

    def _template_argument(self, owner, entry_owner, entry_path, value, slot, argument, resources):
        from taichi_forge.lang.field import Field
        from taichi_forge.lang._ndarray import Ndarray
        from taichi_forge.lang.snode import SNode

        if value is entry_owner:
            return value, ("owner", entry_path or None)
        if value is owner:
            # A child entry can receive the component root as an ordinary
            # template argument. Keep only its declaration path; the same
            # attribute lowering collects actual resource/static dependencies.
            return _RecordReference(()), ("root_owner", None)
        record = self._template_record(owner, value)
        if isinstance(value, (Field, SNode, Ndarray)):
            if isinstance(value, SNode):
                name, depth = self._template_snode(owner, value, argument)
            else:
                name, depth = self._template_resource(owner, value, argument), None
            resources[slot] = name if depth is None else (name, depth)
            return _ResourceTemplate(slot, name, depth), ("resource", None)
        if record is not None:
            resources[slot] = record
            return _ResourceTemplate(slot, record), ("record", None)
        if type(value) is tuple:
            elements = [self._template_argument(
                owner, entry_owner, entry_path, item, (*slot, index), f"{argument}[{index}]", resources)
                for index, item in enumerate(value)]
            # Keep old all-static signatures. Resource leaves are resolved only
            # when selected by the normal AST, not when len/iteration sees the
            # tuple. Unused resource identity/type must not contaminate the ABI.
            if all(fact[0] == "static" for _, fact in elements):
                return _StaticTemplate(slot, value), ("static", _static_value(value))
            return tuple(item for item, _ in elements), ("tuple", tuple(fact for _, fact in elements))
        return _StaticTemplate(slot, value), ("static", _static_value(value))

    def _template_record(self, owner, value):
        if value is None:
            return None  # Optional absence is an ordinary immutable template.
        names = [name for name, declaration in self.declarations.items()
                 if isinstance(declaration, Record) and self.available(owner, name)
                 and self.read(owner, name) is value]
        if len(names) > 1:
            raise TaichiCompilationError("A component template record requires exactly one declared resource record path")
        return names[0] if names else None

    def _template_resource(self, owner, value, argument):
        # Search only explicit declarations, never arbitrary owner attributes.
        # Identity is used to associate this call with a declared binding; no
        # Python object identity is retained in the code key or artifact.
        for name, declaration in sorted(self.declarations.items()):
            if not isinstance(declaration, (DenseField, FixedSNodeField, Array)):
                continue
            if name != _capture_id(self._paths[name]):
                # Borrow projection includes layout-only siblings. They are
                # not declared numerical entry points and must not hide the
                # original resource name from a Field template's contract.
                continue
            try:
                if self.available(owner, name) and self.read(owner, name) is value:
                    return name
            except (AttributeError, TaichiCompilationError):
                # An unused optional/missing declaration is not a candidate.
                # _member never executes a user property while resolving it.
                continue
        raise TaichiCompilationError(
            f"Component Field template {argument!r} must refer to a declared resource of this owner"
        )

    def _template_snode(self, owner, value, argument):
        # A SNode template is an actual ancestor of a declared fixed Field,
        # never a Python object address or a newly interpreted tree schema.
        for name, declaration in sorted(self.declarations.items()):
            if not isinstance(declaration, FixedSNodeField) or not self.available(owner, name):
                continue
            node = self.read(owner, name).snode
            depth = 0
            while node is not None:
                if node.ptr.id == value.ptr.id:
                    return name, depth
                node, depth = node.parent(), depth + 1
        raise TaichiCompilationError(
            f"Component SNode template {argument!r} must descend from a declared fixed resource group"
        )

    def compile_graph(self, record, *args, **kwargs):
        """Compile a normal Graph recording with automatic captured inputs.

        initializer= registers a normal recording on the root or a declared child owner.
        Its capture joins this root; numerical initialization belongs to the
        consumer instance, never to each newly prepared replay call.
        setup={name: normal_recording} optionally exports cold preparation
        entries before that final initializer, sharing the same instance.
        host_resources= selects declared Dense Fields needed by normal public
        state APIs even when no numerical entry accesses them. They keep native
        layout/initialization contracts and do not enter any Kernel ABI.
        """
        from taichi_forge.aot._component_graph import compile_component_graph

        return compile_component_graph(self, record, *args, **kwargs)


_LOCAL_TENSOR_INDEX = object()


class _Capture:
    def __init__(self, component, owner, kernel, call_signature, entry_path=()):
        self.component = component
        self.declarations = dict(component.declarations)
        self.model_dimensions = {
            axis for declaration in self.declarations.values() if isinstance(declaration, _ModelTensorField)
            for axis in declaration.element_shape if isinstance(axis, str)
        }
        # A declared extent can size local/shared storage without appearing in
        # a model tensor Field. Preserve its symbolic value in normal static
        # aliases/control, using the same runtime lowering and prepare checks.
        self.model_dimensions.update(
            name for name, declaration in self.declarations.items() if isinstance(declaration, Dimension)
        )
        # Plan-affecting integer values are immutable in a prepared descriptor,
        # like dimensions and input-presence flags; they are not device loads.
        self.model_dimensions.update(
            name
            for name, declaration in self.declarations.items()
            if isinstance(declaration, _InputPresence)
            or (
                isinstance(declaration, RuntimeValue)
                and declaration.affects_plan
                and declaration.dtype == primitive_types.i32
            )
        )
        pending = list(self.model_dimensions)
        while pending:
            declaration = self.declarations.get(pending.pop())
            if isinstance(declaration, Dimension) and declaration.expression:
                dependencies = extent_dependencies(declaration.expression) - self.model_dimensions
                self.model_dimensions.update(dependencies)
                pending.extend(dependencies)
        self.owner = owner
        self.kernel = kernel
        self.call_signature = call_signature
        self.used = {}
        self.expressions = {}
        self.dynamic = []
        self.static = {}
        self.static_objects = {}
        self._static_arms = {}
        self._inline_arms = set()
        self.numeric_static = set()
        self.objects = {}
        self.missing_resource = None
        self.resource_conditions = {}
        self.input_guards = []
        self.input_requirements = {}
        self.static_assertions = {}
        self.record_equalities = set()
        self.record_field_keys = {}
        self.field_metadata = {}
        self.owner_sequence_lengths = {}
        self.methods = {}
        self.method_paths = {}
        # These live objects exist only during lowering. Reusable code keeps
        # declaration paths and definition guards, never child owner instances.
        self._method_owners = []
        if entry_path:
            self._method_owners.append((component.read(owner, _capture_id(entry_path)), entry_path))
        self.functions = {}
        self.lexical = {}
        self.constants = {}
        self.struct_types = {}
        self.entry_definition = _definition(kernel.func)
        self.contract = None
        self.groups = {}
        self.member_paths = {}
        self.dense_access = {}
        self.resource_aliases = {}
        self.bound_group_roots = {}
        self.fixed_groups = {}
        self.fixed_members = {}
        self.fixed_dependencies = {}
        self.resource_templates = {}
        self.static_templates = set()
        self._layouts = _DenseLayoutValidation(
            component, owner, compilation=getattr(kernel, "_package_compilation", None))
        # Functions retain real call boundaries. Each callable has its own
        # parameter expressions while dependency facts remain in this capture.
        self._real_functions = {}
        self.outlined_values = set()
        self.inline_functions = set()
        self._current_real_function = None
        self.workspaces = {}
        self.shared_arrays = {}
        self.model_static_ranges = set()
        self.model_blocks = set()
        self.local_tensor_scope = None

    def model_static_range(self, ctx, value):
        from taichi_forge.lang._local_tensor import extent

        for bound in [*(bound for bounds in value.bounds for bound in bounds), *value.acc_dimensions]:
            expression = extent(bound)
            if expression is None:
                raise TaichiCompilationError("Model-sized static range requires a declared integer extent expression")
            expression = freeze_extent(expression)
            # First access assigns the hidden ABI slot. An extent can read
            # several dimensions and its dependency set has no stable order.
            for name in sorted(extent_dependencies(expression)):
                path = self.component._paths[name]
                self.attribute(ctx, path[-1], prefix=path[:-1])
            self.model_static_ranges.add(expression)

    def _require_model_workgroup(self):
        # A helper's internal loops are serial. Carry the requirement through
        # nested calls and check each invocation at the actual kernel boundary.
        if self._current_real_function is not None:
            self._current_real_function["model_shared"] = True
        elif self.local_tensor_scope is None:
            raise TaichiCompilationError("Model-sized SharedArray requires a parallel kernel range")

    def shared_array(self, dtype, shape):
        from taichi_forge._lib import core
        from taichi_forge.lang._local_tensor import extent

        compilation = getattr(self.kernel, "_package_compilation", None)
        arch = impl.current_cfg().arch
        portable = getattr(compilation, "portable", False)
        if arch not in (core.cuda, core.vulkan) and not portable:
            raise TaichiCompilationError("Model-sized SharedArray requires a CUDA or Vulkan workgroup")
        if self._current_real_function is not None and (arch != core.vulkan or portable):
            raise TaichiCompilationError("Model-sized SharedArray requires an inlined parallel kernel range")
        self._require_model_workgroup()
        dimensions = tuple(extent(size) for size in shape)
        if not dimensions or any(item is None for item in dimensions):
            raise TaichiCompilationError("Model-sized SharedArray extents require immutable declared dimensions")
        dtype = cook_dtype(dtype)
        if id(dtype) not in primitive_types.type_ids or dtype == primitive_types.u1:
            raise TaichiCompilationError("Model-sized SharedArray requires primitive scalar elements")
        allocation = len(self.shared_arrays)
        self.shared_arrays[allocation] = dict(dtype=str(dtype), shape=dimensions)
        return allocation

    def _local_tensor_slot(self):
        state = self._current_real_function
        if state is not None:
            if state["local_index"] is None:
                state["local_index"] = RuntimeValue(primitive_types.i32).declare("__local_tensor_index")
                self.dynamic.append(_LOCAL_TENSOR_INDEX)
            # Function loops are serial within the caller's logical work item.
            # Its allocation range is propagated at actual kernel call sites.
            return state["local_index"], ("const", 0)
        index, count = (0, ("const", 1)) if self.local_tensor_scope is None else self.local_tensor_scope
        if count is None:
            raise TaichiCompilationError("Model local tensors require a declared range/ndrange iteration domain")
        return index, count

    def _workspace_operand(self, name):
        if name not in self.expressions:
            self.expressions[name] = self.declarations[name].declare(name)
            self.dynamic.append(name)
        return self.expressions[name]

    def _workspace_range(self, name, count):
        count = freeze_extent(count)
        spec = self.workspaces[name]
        previous = spec["shape"][0]
        if previous == count or count == ("const", 0):
            return
        # Sequential call sites share the implementation and its workspace.
        # Only the allocation bound grows, not the real_func code identity.
        bound = count if previous == ("const", 0) else ("max", previous, count)
        spec["shape"] = (bound, *spec["shape"][1:])

    def local_tensor(self, dtype, shape):
        from taichi_forge.lang._local_tensor import LocalTensor, extent

        expressions = tuple(extent(size) for size in shape)
        if any(item is None for item in expressions):
            raise TaichiCompilationError("Model local tensor extents must be immutable declared dimensions or i32 captures")
        index, count = self._local_tensor_slot()
        dtype = cook_dtype(dtype)
        if id(dtype) not in primitive_types.type_ids or dtype == primitive_types.u1:
            raise TaichiCompilationError("Model local tensors require a primitive scalar element type")
        shapes = tuple(freeze_extent(item) for item in (count, *expressions))
        for expression in shapes:
            for name in sorted(extent_dependencies(expression)):
                if isinstance(self.declarations[name], Dimension):
                    self.dimension_dependency(name)
                    # A Field element gets its extent from the array descriptor,
                    # so the dimension may have no numerical scalar read. The
                    # invocation still needs it to prepare a matching workspace.
                    operand = self._workspace_operand(name)
                    operand._uniform_extent = ("dim", name)
                    if name in self.model_dimensions:
                        operand._model_uniform = True
        name = f"__local_tensor_{len(self.workspaces)}"
        if name in self.declarations:
            raise TaichiCompilationError("Component declaration uses a reserved local tensor name")
        declaration = Array(dtype, len(shapes))
        self.declarations[name] = declaration
        self.workspaces[name] = dict(dtype=str(dtype), shape=shapes)
        return LocalTensor(self, self._workspace_operand(name), index, shape, dtype)

    def _receiver_path(self, owner):
        if owner is self.owner:
            return ()
        return next((path for child, path in self._method_owners if child is owner), None)

    def producer_static_member(self, owner, path):
        prefix = self._receiver_path(owner)
        return prefix is not None and type(self.declarations.get(_capture_id((*prefix, *path)))) is StaticValue

    def snode_field_shape(self, ctx, value):
        # Physical Field objects are layout witnesses. Only explicit shape
        # reads need the declared extents in the numerical parameter list.
        for name in self.fixed_members:
            if self.expressions.get(name) is value:
                shape = self.declarations[name].model_shape
                if not shape:
                    break

                def resolve(axis):
                    if not isinstance(axis, str):
                        return axis
                    path = self.component._paths[axis]
                    return self.attribute(ctx, path[-1], prefix=path[:-1])

                return tuple(resolve(axis) for axis in shape)
        return value.shape

    def descriptor_shape_bound(self, ctx, subscript):
        """A constant axis of an ordinary argument descriptor needs no device read."""
        shape, axis = subscript.value, subscript.slice
        if not (isinstance(shape, ast.Attribute) and shape.attr == "shape"
                and isinstance(axis, ast.Constant) and type(axis.value) is int and axis.value >= 0):
            return False
        resource = shape.value
        base = resource.value if isinstance(resource, ast.Attribute) else resource
        if not isinstance(base, ast.Name):
            return False
        owner = ctx.get_var_by_name(base.id) if ctx.is_var_declared(base.id) else ctx.global_vars.get(base.id)
        if isinstance(resource, ast.Name):
            from taichi_forge._lib import core
            from taichi_forge.lang.any_array import AnyArray
            return type(owner) is AnyArray and axis.value < core.get_external_tensor_dim(owner.ptr)
        prefix = self._receiver_path(owner)
        if prefix is None:
            return False
        declaration = self.declarations.get(_capture_id((*prefix, resource.attr)))
        if type(declaration) is DenseField:
            return axis.value < len(declaration.shape)
        return type(declaration) in (Array, _ExternalField) and axis.value < declaration.ndim

    def call_real_function(self, function, args):
        state, args = self.materialize_function(function, args)
        if state.get("model_shared"):
            self._require_model_workgroup()
        values, arguments = [], []
        for name in state["captures"]:
            if name is _LOCAL_TENSOR_INDEX:
                values.append(self._local_tensor_slot()[0])
                arguments.append(kernel_arguments.KernelArgument(primitive_types.i32, "__local_tensor_index"))
                continue
            if name in self.workspaces:
                self._workspace_range(name, self._local_tensor_slot()[1])
                values.append(self._workspace_operand(name))
            else:
                path = self.component._paths[name]
                values.append(self.attribute(None, path[-1], prefix=path[:-1], _argument_binding=True))
            arguments.append(kernel_arguments.KernelArgument(self.declarations[name].annotation, "__capture_" + name))
        for section, destination in (("input_requirements", self.input_requirements),
                                     ("static_assertions", self.static_assertions)):
            for name, paths in state.get(section, {}).items():
                destination.setdefault(name, set()).update(tuple(self.input_guards) + path for path in paths)
        return function.func_call_rvalue(state["key"], args, capture_arguments=arguments, capture_values=values,
                                         inferred_return=state.get("inferred_return"))

    def materialize_function(self, function, args):
        """Lower the typed callee and its resource contract without emitting a caller."""
        from taichi_forge._lib import core
        from taichi_forge.lang._local_tensor import is_model_value

        arch = impl.current_cfg().arch
        compilation = getattr(self.kernel, "_package_compilation", None)
        if not core.arch_uses_llvm(arch) and arch != core.vulkan:
            raise TaichiCompilationError("real_func AOT requires an LLVM or Vulkan backend")
        args = list(args)
        for index in function.template_slot_locations:
            if is_model_value(args[index]):
                expression = getattr(args[index], '_uniform_extent', None)
                if expression is None:
                    raise TaichiCompilationError(
                        'A model template passed to real_func requires immutable scalar provenance; '
                        'use a typed scalar parameter for other runtime expressions')
                args[index] = _UniformTemplate(freeze_extent(expression), args[index].ptr.get_rvalue_type())
        function._ensure_real_function_cache_current_program()
        instance_id, features = function.mapper.lookup(args)
        track_dependencies = compilation is not None and compilation.function_library
        # A receiver can be the root in one entry and a child in another. Its
        # Python identity alone does not establish the captured declaration ABI.
        identity = (function, instance_id)
        if track_dependencies:
            receivers = tuple((index, self._receiver_path(args[index])) for index in function.template_slot_locations)
            if any(path is not None for _, path in receivers):
                # Package helpers capture these receivers through declaration
                # paths, not through the witness object's address. Preserve the
                # concrete receiver type and every other mapper feature: ordinary
                # templates and explicit array ABIs still distinguish calls.
                receiver_features = list(features)
                for index, path in receivers:
                    if path is not None:
                        receiver_features[index] = ("component_owner", type(args[index]), path)
                identity = (
                    function,
                    ("receiver_features", function.mapper._make_cache_key(tuple(receiver_features))),
                )
            identity = (*identity, function._real_function_compile_variant(), receivers)
        state = self._real_functions.get(identity)
        if state is None and track_dependencies:
            state = compilation.reuse_function(identity, self)
            if state is not None:
                self._real_functions[identity] = state
        captured_here = state is None
        if state is None:
            variant = function._next_real_function_variant_id
            function._next_real_function_variant_id += 1
            name = function.func.__name__
            if (compilation is not None and compilation.capture_cache is not None
                    and compilation.capture_cache.vulkan_values is not None
                    and function.is_real_function and not function.classfunc and not function.template_slot_locations):
                from ._package_export.compilation.vulkan_relink import value_symbol

                name = value_symbol(function.func.__module__, function.func.__qualname__)
            key = core.FunctionKey(name, function.func_id, variant)
            state = dict(key=key, compiling=True, recursive=False, captures=(), local_index=None,
                         definitions={(function, key.instance_id)})
            self._real_functions[identity] = state
            previous = (
                self.expressions,
                self.dynamic,
                self.resource_aliases,
                self.local_tensor_scope,
                self._current_real_function,
                self.input_guards,
                self.input_requirements,
                self.static_assertions,
            )
            self.expressions, self.dynamic, self.resource_aliases = {}, [], {}
            self.input_guards, self.input_requirements, self.static_assertions = [], {}, {}
            self.local_tensor_scope, self._current_real_function = (None, ("const", 0)), state
            previous_facts = _FunctionDependencies.isolate(self) if track_dependencies else None
            try:
                state["inferred_return"] = function.do_compile(key, args, features)
                state["captures"] = tuple(self.dynamic)
                state["input_requirements"] = self.input_requirements
                state["static_assertions"] = self.static_assertions
                if state["recursive"] and state["captures"]:
                    raise TaichiCompilationError(
                        "Recursive real_func captures require an explicit parameter contract; "
                        "pass runtime values and arrays as typed function arguments"
                    )
            except BaseException:
                self._real_functions.pop(identity, None)
                raise
            finally:
                if previous_facts is not None:
                    state["dependencies"] = _FunctionDependencies(function, self)
                    state["dependencies"].restore(self, previous_facts)
                (
                    self.expressions,
                    self.dynamic,
                    self.resource_aliases,
                    self.local_tensor_scope,
                    self._current_real_function,
                    self.input_guards,
                    self.input_requirements,
                    self.static_assertions,
                ) = previous
                state["compiling"] = False
        elif state["compiling"]:
            # SPIR-V checks direct tail returns on lowered IR, where the
            # actual result order and descriptor bindings are available.
            state["recursive"] = True
        if not captured_here and not state["compiling"] and "dependencies" in state:
            # Include a callee's transitive facts even when it was first
            # lowered outside this parent or in the preceding entry.
            state["dependencies"].merge(self)
        if self._current_real_function is not None:
            self._current_real_function["definitions"].update(state["definitions"])
        if (compilation is not None and compilation.capture_cache is not None
                and compilation.capture_cache.relinker is not None and not state["compiling"]):
            returns = state.get("inferred_return") or function.return_type
            if function.classfunc and "dependencies" in state:
                if "method_call_key" not in state:
                    from ._package_export.compilation.helper_relink import method_call_key
                    state["method_call_key"] = method_call_key(function, args, self, state)
                self.outlined_values.add((function, state["key"].instance_id, state["method_call_key"]))
            elif (not state["captures"] and returns and len(returns) == 1
                    and (id(returns[0]) in primitive_types.type_ids or isinstance(returns[0], MatrixType))
                    and all(id(arg.annotation) in primitive_types.type_ids or isinstance(arg.annotation, MatrixType)
                            for arg in function.arguments)):
                self.outlined_values.add((function, state["key"].instance_id, returns[0]))
        return state, args

    def resolve_template(self, ctx, value):
        if isinstance(value, _UniformTemplate):
            from taichi_forge.lang import ops

            def lower(expression):
                op, *arguments = expression
                if op == 'const':
                    return arguments[0]
                if op == 'target_mask':
                    return impl.call_internal("unified_target_matches", arguments[0], with_runtime_context=False)
                if op == 'dim':
                    path = self.component._paths[arguments[0]]
                    return self.attribute(ctx, path[-1], prefix=path[:-1])
                operations = {
                    'add': ops.add, 'sub': ops.sub, 'mul': ops.mul,
                    'floordiv': ops.floordiv, 'min': ops.min, 'max': ops.max,
                    'cmp_lt': ops.cmp_lt, 'cmp_le': ops.cmp_le, 'cmp_gt': ops.cmp_gt,
                    'cmp_ge': ops.cmp_ge, 'cmp_eq': ops.cmp_eq, 'cmp_ne': ops.cmp_ne,
                    'logical_and': ops.logical_and, 'logical_or': ops.logical_or, 'select': ops.ifte,
                }
                if op not in operations:
                    raise TaichiCompilationError(f'Unsupported model template expression {op!r}')
                return operations[op](*(lower(argument) for argument in arguments))

            result = ops.cast(lower(value.expression), value.dtype)
            result._model_uniform = True
            result._uniform_extent = value.expression
            return result
        if isinstance(value, _OptionalArrayReference) and not ctx.is_in_static_scope():
            return self.attribute(ctx, value.path[-1], prefix=value.path[:-1])
        if isinstance(value, _StaticTemplate):
            self.static_templates.add(value.slot)
            return value.value
        for child, path in self._method_owners:
            if value is child:
                for depth, part in enumerate(path):
                    self.attribute(ctx, part, prefix=path[:depth])
                return _RecordReference(path)
        if not isinstance(value, _ResourceTemplate):
            return value
        self.resource_templates[value.slot] = value.name if value.snode_depth is None else (value.name, value.snode_depth)
        return self._capture_resource(ctx, self.component._paths[value.name], value.snode_depth)

    def _capture_resource(self, ctx, path, snode_depth):
        # Record namespace presence just as the normal owner.record.field path
        # does, including optional records and borrowed source namespaces.
        for depth in range(1, len(path)):
            self.attribute(ctx, path[depth - 1], prefix=path[: depth - 1])
        field = self.attribute(ctx, path[-1], prefix=path[:-1])
        if snode_depth is None:
            return field
        node = field.snode
        for _ in range(snode_depth):
            node = node.parent()
        return node

    def dimension_dependency(self, name):
        declaration = self.declarations[name]
        _dimension_value(self.component, self.owner, name)
        self.used[name] = declaration.schema
        if declaration.capacity:
            self.dimension_dependency(declaration.capacity)
        # Derived dimensions enter the ordered capture maps. A separate
        # incremental worker need not share the producer's Python hash seed.
        for dependency in sorted(extent_dependencies(declaration.expression)) if declaration.expression else ():
            self.dimension_dependency(dependency)

    def attribute(self, ctx, name, *, prefix=(), _argument_binding=False, _source_edge=False):
        path = (*prefix, name)
        name = _capture_id(path)
        declaration = self.declarations.get(name)
        if isinstance(declaration, _SourceScopeRequired):
            raise TaichiCompilationError(
                f"Component entry {self.kernel.func.__qualname__}: resource self.{'.'.join(path)} "
                f"requires its declared allocation scope in the component root; "
                f"link declared at {declaration.source!r}. Include that scope or provide a complete dimension mapping."
            )
        if isinstance(declaration, RootOption):
            raise TaichiCompilationError(f"Component {name!r} is a recording option, not a numerical owner capture")
        if declaration is None:
            namespace = self.component.read(self.owner, _capture_id(prefix)) if prefix else self.owner
            value = inspect.getattr_static(namespace, path[-1], None)
            if isinstance(value, _PlacementNode):
                # A node-only operation still captures its field's owner,
                # guards and storage group, including in a real function.
                return self._capture_resource(ctx, (*prefix, *value.field_path), value.depth)
            if getattr(value, "_is_taichi_function", False):
                # Choosing a method depends on its implementation owner. Merely
                # traversing that owner to read compatible data does not. The
                # package retains construction/type admission separately from
                # the compiler's numerical ABI and dependency identity.
                for depth in range(1, len(path)):
                    record = self.declarations.get(_capture_id(path[:depth]))
                    if isinstance(record, _ChoiceRecord):
                        for guard, expected in record.guards:
                            guard_path = self.component._paths[guard]
                            if self.attribute(ctx, guard_path[-1], prefix=guard_path[:-1]) is not expected:
                                raise TaichiCompilationError("Child implementation differs from its construction guards")
                self.methods[name] = _definition(value)
                self.method_paths[name] = path
                if prefix and not any(child is namespace and source == prefix for child, source in self._method_owners):
                    self._method_owners.append((namespace, prefix))
                return value.__get__(namespace, type(namespace))
            raise TaichiCompilationError(
                f"Component entry {self.kernel.func.__qualname__}: undeclared capture self.{'.'.join(path)}; "
                "declare it as a runtime value, resource or static configuration"
            )
        self.used[name] = declaration.schema
        if not _argument_binding:
            for depth in range(1, len(path)):
                record = _capture_id(path[:depth])
                if isinstance(self.declarations.get(record), _InputRecord):
                    self.input_requirements.setdefault(record, set()).add(tuple(self.input_guards))
        if isinstance(declaration, _InputRecord):
            return _InputRecordReference(path)
        if isinstance(declaration, _OptionalArray):
            if ctx is not None and ctx.is_in_static_scope():
                return _OptionalArrayReference(path)
            if not _argument_binding:
                self.input_requirements.setdefault(name, set()).add(tuple(self.input_guards))
        if isinstance(declaration, _LayoutArray) and not _argument_binding:
            # A borrowed array can depend on a sibling's presence without
            # reading that predicate as a numerical kernel argument.
            for record in declaration.input_records:
                self.input_requirements.setdefault(record, set()).add(tuple(self.input_guards))
        # Allocation-conditioned declarations retain their existing static
        # layout contract. Typed optional inputs above use invocation presence.
        conditional_array = isinstance(declaration, _ConditionalArray) and (ctx is None or ctx.is_in_static_scope())
        layout_array = isinstance(declaration, _LayoutArray) and bool(declaration.conditions)
        conditional_choice = isinstance(declaration, _ChoiceRecord) and bool(declaration.conditions)
        if conditional_array or layout_array or conditional_choice or isinstance(
            declaration, (_ConditionalDenseField, _ConditionalModelTensorField, _ConditionalRecord, _ConditionalDimension)
        ):
            self.resource_conditions[name] = declaration.conditions
            present = True
            dynamic_record = False
            for condition, expected in declaration.conditions:
                predicate = self.declarations.get(condition)
                if isinstance(predicate, (_InputRecord, _InputPresence)):
                    if expected is not True or not isinstance(
                        declaration, (_ConditionalDenseField, _ConditionalRecord, _ConditionalDimension)
                    ):
                        raise TaichiCompilationError("Dynamic storage requires a whole present-only Dense group")
                    record_path = self.component._paths[condition]
                    self.attribute(
                        ctx, record_path[-1], prefix=record_path[:-1], _argument_binding=_argument_binding
                    )
                    if isinstance(declaration, _ConditionalRecord):
                        # A namespace access is not a buffer read. Its original
                        # Dense members record requirements at their use sites.
                        dynamic_record = True
                        continue
                    if isinstance(declaration, _ConditionalDenseField) and ctx is not None and ctx.is_in_static_scope():
                        return _OptionalArrayReference(path)
                    if not _argument_binding:
                        self.input_requirements.setdefault(condition, set()).add(tuple(self.input_guards))
                        if isinstance(declaration, _ConditionalDenseField):
                            # A present namespace can contain a late-allocated
                            # member used only by a narrower branch. Preserve
                            # the member's read requirement as well as presence.
                            self.input_requirements.setdefault(name, set()).add(tuple(self.input_guards))
                    continue
                if isinstance(predicate, Record) and predicate.optional and not getattr(predicate, "conditions", ()):
                    actual = self.attribute(ctx, condition) is not None
                elif isinstance(predicate, StaticValue):
                    sources = self.component._source_edges
                    actual = self.attribute(ctx, condition, _source_edge=sources and sources.get(name) == condition)
                else:
                    raise TaichiCompilationError(
                        "Conditional Field presence requires a declared boolean or optional record"
                    )
                if type(actual) is not bool or type(expected) is not bool:
                    raise TaichiCompilationError("Conditional Field presence requires boolean values")
                present = present and actual is expected
            if not present:
                if (
                    self.component._symbolic_dimensions
                    and ctx is not None
                    and not ctx.is_in_static_scope()
                    and isinstance(declaration, (_ConditionalDenseField, _ConditionalModelTensorField,
                                                 _ConditionalRecord, _ChoiceRecord, _LayoutArray))
                ):
                    if isinstance(declaration, (_ConditionalOwnerRecord, _ChoiceRecord)):
                        # Forwarding an owner does not read its data. Keep the
                        # declaration path until a test or a real member access.
                        return _AbsentOwnerReference(path)
                    self.missing_resource = name
                    raise TaichiCompilationError(f"Numerical entry requires resource or owner self.{'.'.join(path)}")
                return None
            if dynamic_record:
                if isinstance(declaration, _ConditionalOwnerRecord):
                    return _InputRecordReference(path)
                return _RecordReference(path)
        if isinstance(declaration, _OwnerReference):
            if not declaration.matches(self.component, self.owner, name):
                raise TaichiCompilationError(f"Component owner reference {'.'.join(path)!r} changed; rebuild declarations")
            return _RecordReference(declaration.target_path)
        if isinstance(declaration, Record):
            present = self.component.read(self.owner, name) is not None
            if not present and not declaration.optional:
                raise TaichiCompilationError(f"Required component record self.{'.'.join(path)} is absent")
            previous = self.objects.setdefault(name, present)
            if previous != present:
                raise TaichiCompilationError("Component record presence changed during compilation; retry")
            if not present and self.component._symbolic_dimensions and ctx is not None and not ctx.is_in_static_scope():
                self.missing_resource = name
                raise TaichiCompilationError(f"Numerical entry requires record self.{'.'.join(path)}")
            return _RecordReference(path) if present else None
        if isinstance(declaration, Dimension):
            self.dimension_dependency(name)
        if isinstance(declaration, StaticValue):
            value = self.component.read(self.owner, name)
            fact = declaration.validate(value, name, self.kernel.func.__qualname__)
            if name in self.static and self.static[name] != fact:
                raise TaichiCompilationError(f"Component static dependency {name!r} changed during compilation; retry")
            if not _source_edge:
                self.numeric_static.add(name)
            self.static[name] = fact
            self.static_objects[name] = value
            return self.static_objects[name]
        # A resource reference can be selected/aliased at compile time while
        # its storage, shape and contents remain runtime inputs. This matches
        # ordinary ti.static(Field/AnyArray). Proven model axes are lowered as
        # runtime control, never read from the construction witness. Other
        # scalar values cannot escape their declared runtime role.
        if (ctx is not None and ctx.is_in_static_scope()
                and not isinstance(declaration, (Array, DenseField, FixedSNodeField))
                and name not in self.model_dimensions):
            raise TaichiCompilationError(
                f"Component entry {self.kernel.func.__qualname__}: runtime capture self.{name} "
                "cannot be used in ti.static; its declaration is dynamic"
            )
        if name not in self.expressions:
            # dimension_dependency already resolved the declaration. A Field
            # shape can name a derived extent with no Python attribute.
            value = None if isinstance(declaration, Dimension) else self.component.read(self.owner, name)
            if isinstance(declaration, FixedSNodeField):
                schema, members, dependency = _fixed_snode_group(self.component, self.owner, declaration.group)
                previous = self.fixed_groups.setdefault(declaration.group, schema)
                if previous != schema or self.fixed_dependencies.setdefault(declaration.group, dependency) != dependency:
                    raise TaichiCompilationError("Fixed SNode group changed during compilation; retry")
                if any(other != declaration.group and bound[0] == dependency[0]
                       for other, bound in self.fixed_dependencies.items()):
                    raise TaichiCompilationError("Distinct component groups cannot split the same SNode root")
                self.fixed_members[name] = (declaration.group, members[name])
                self.expressions[name] = value
                return value
            if isinstance(declaration, Array):
                declaration.validate(value, self.component, self.owner)
                for dim in declaration.shape or ():
                    if isinstance(dim, str):
                        self.dimension_dependency(dim)
                if declaration.resource_id:
                    canonical = self.resource_aliases.setdefault(("ndarray", declaration.resource_id), name)
                    if canonical != name:
                        if self.component.read(self.owner, canonical) is not value:
                            raise TaichiCompilationError("Component array aliases must refer to the same allocation")
                        self.expressions[name] = self.expressions[canonical]
                        return self.expressions[name]
            elif isinstance(declaration, DenseField):
                dense_description = declaration.validate(value)
            if isinstance(declaration, DenseField):
                schema, members, dimensions, root_id = self._layouts.dense(declaration.group)
                other_group = self.bound_group_roots.setdefault(root_id, declaration.group)
                if other_group != declaration.group:
                    raise TaichiCompilationError("Distinct component groups cannot split the same SNode root")
                previous = self.groups.setdefault(declaration.group, schema)
                if previous != schema:
                    raise TaichiCompilationError("Resource group changed during compilation; retry")
                if getattr(self.kernel, "_package_compilation", None) is not None:
                    # The package allocates the whole group, but this numerical
                    # body binds only the selected member's descriptor.
                    dimensions = (axis for axis in (*declaration.shape, *getattr(declaration, "element_shape", ()))
                                  if isinstance(axis, str))
                for dim in dimensions:
                    self.dimension_dependency(dim)
                self.member_paths[name] = (declaration.group, members[name])
                canonical = self.resource_aliases.setdefault(self.member_paths[name], name)
                if canonical != name:
                    self.expressions[name] = self.expressions[canonical]
                    return self.expressions[name]
            self.dynamic.append(name)
            if isinstance(declaration, DenseField):
                # A model tensor can change the cell stride of fixed siblings
                # too. No member of that group may retain a producer stride.
                compact = (self._layouts.allows_compact_access(declaration.group)
                           and _extent_invariant_compact_member(value, dense_description))
                self.dense_access[name] = "compact" if compact else "affine"
                self.expressions[name] = declaration.declare("__capture_" + name, runtime_affine=not compact)
            else:
                self.expressions[name] = declaration.declare("__capture_" + name)
            if isinstance(declaration, Dimension) or (
                isinstance(declaration, RuntimeValue) and declaration.dtype == primitive_types.i32
            ):
                self.expressions[name]._uniform_extent = ("dim", name)
            if name in self.model_dimensions:
                self.expressions[name]._model_uniform = True
        return self.expressions[name]

    def optional_comparison(self, ctx, left, right, operation):
        from taichi_forge.lang import ops

        if ((isinstance(left, _AbsentOwnerReference) and right is None)
                or (isinstance(right, _AbsentOwnerReference) and left is None)):
            if operation in ("Is", "IsNot", "Eq", "NotEq"):
                return operation in ("Is", "Eq")
        references = (_OptionalArrayReference, _InputRecordReference)
        reference = left if isinstance(left, references) else right
        if not isinstance(reference, references):
            return None
        other = right if reference is left else left
        if other is not None or operation not in ("Is", "IsNot", "Eq", "NotEq"):
            raise TaichiCompilationError("Optional input references only support comparison with None")
        declaration = self.declarations[_capture_id(reference.path)]
        if isinstance(reference, _InputRecordReference) and operation in ("Eq", "NotEq"):
            raise TaichiCompilationError("Optional input records require 'is None' or 'is not None'")

        # A conditional field has no independent nullable pointer. Its
        # allocation is present iff all its owning groups are present.
        # Read their existing predicates without requiring field storage.
        if isinstance(declaration, _ConditionalDenseField):
            guards = declaration.conditions
        elif isinstance(declaration, _ConditionalOwnerRecord):
            # Static ancestors have already been resolved at attribute access.
            guards = ((key, expected) for key, expected in declaration.conditions
                      if isinstance(self.declarations[key], (_InputRecord, _InputPresence)))
        else:
            guards = ((declaration.presence, True),)
        positive = operation in ("IsNot", "NotEq")
        combine = ops.logical_and if positive else ops.logical_or
        result = None
        for name, expected in guards:
            predicate = self.declarations[name]
            if isinstance(predicate, _InputRecord):
                name = predicate.presence
            path = self.component._paths[name]
            value = self.attribute(ctx, path[-1], prefix=path[:-1])
            test = ops.cmp_ne(value, 0) if positive == expected else ops.cmp_eq(value, 0)
            result = test if result is None else combine(result, test)
        return result

    def _guard_expression(self, condition):
        from taichi_forge.lang._local_tensor import extent

        expression = extent(condition)
        if expression is not None and all(
            isinstance(self.declarations.get(name), _InputPresence)
            or (
                isinstance(self.declarations.get(name), RuntimeValue)
                and self.declarations[name].affects_plan
                and self.declarations[name].dtype == primitive_types.i32
            )
            for name in extent_dependencies(expression)
        ):
            return expression
        return None

    def prepare_assertion(self, cond, msg=None):
        """Defer only assertions whose failure depends on a package selection."""
        if not self.component._symbolic_dimensions or not (msg is None or type(msg) is str):
            return False
        failure = tuple(self.input_guards)
        if type(cond) in (bool, int):
            if cond or not failure and self._current_real_function is None:
                return False
        else:
            expression = self._guard_expression(cond)
            if expression is None:
                return False
            failure += ((expression, False),)
        self.static_assertions.setdefault(msg or "Static assertion failed", set()).add(failure)
        return True

    def input_condition(self, condition, truth):
        from contextlib import contextmanager

        @contextmanager
        def scope():
            expression = self._guard_expression(condition)
            if expression is not None:
                self.input_guards.append((expression, truth))
            try:
                yield
            finally:
                if expression is not None:
                    self.input_guards.pop()

        return scope()

    def static_operand(self, ctx, value):
        """Unroll only a declared fixed owner composition, never live Python objects."""
        from ._component_lexical import LexicalSequence, subscript

        if isinstance(value, LexicalSequence):
            return tuple(subscript(self, ctx, value, (index,)) for index in range(len(value)))
        if not isinstance(value, _RecordReference):
            return value
        name = _capture_id(value.path)
        declaration = self.declarations.get(name)
        if not isinstance(declaration, _OwnerSequence):
            return value
        self._record_owner_sequence_length(name, declaration)
        # Keep lexical paths and normal member lowering. Resources and scalar
        # values remain dynamic; only this explicitly iterated composition is static.
        return tuple(self.attribute(ctx, member, prefix=value.path) for member in declaration.members)

    def _record_owner_sequence_length(self, name, declaration):
        declaration.validate(self.component.read(self.owner, name))
        length = len(declaration.members)
        previous = self.owner_sequence_lengths.setdefault(name, length)
        if previous != length:
            raise TaichiCompilationError("Owner sequence length changed during compilation; retry")
        return length

    def owner_sequence_subscript(self, ctx, value, indices):
        """Resolve one compile-time member without capturing unused owners."""
        from ._component_lexical import LexicalSequence, subscript

        if isinstance(value, LexicalSequence):
            return True, subscript(self, ctx, value, indices)
        if not isinstance(value, _RecordReference):
            return False, None
        name = _capture_id(value.path)
        declaration = self.declarations.get(name)
        if not isinstance(declaration, _OwnerSequence):
            return False, None
        if len(indices) != 1 or type(indices[0]) is not int:
            raise TaichiCompilationError("A declared owner sequence is not an indexable device Field; use a compile-time integer")
        length = self._record_owner_sequence_length(name, declaration)
        index = indices[0]
        if not -length <= index < length:
            raise TaichiCompilationError("Declared owner sequence index is out of range")
        return True, self.attribute(ctx, f"item_{index % length}", prefix=value.path)

    def field_operand(self, ctx, value, *, for_loop=False):
        """Resolve a declared StructField into the ordinary member lowering.

        Member-first access remains lazy. Whole-record indexing builds the
        normal intermediate Struct from captured member references. Fixed
        SNode records retain the original Field lowering and activation rules.
        """
        if isinstance(value, (_FieldReference, _OptionalArrayReference)):
            return self.attribute(ctx, value.path[-1], prefix=value.path[:-1])
        if not isinstance(value, _RecordReference):
            return value
        from taichi_forge.lang.struct import StructField

        field = self.component.read(self.owner, _capture_id(value.path))
        if not isinstance(field, StructField):
            raise TaichiCompilationError("A declared record namespace is not an indexable or iterable Field")
        names = tuple(field.field_dict)
        declarations = [self.declarations.get(_capture_id((*value.path, name))) for name in names]
        if names and all(isinstance(declaration, DenseField) for declaration in declarations):
            # Struct members have one logical index domain. Traverse that
            # domain using the first member's dynamic descriptor; record loads
            # and stores use each member's own authoritative offset/stride.
            if for_loop:
                return self.attribute(ctx, names[0], prefix=value.path)
            members = {name: self.attribute(ctx, name, prefix=value.path) for name in names}
            return _DenseStructFieldOperand(members, field.struct_methods)
        if not names or not all(isinstance(declaration, FixedSNodeField) for declaration in declarations):
            raise TaichiCompilationError("Whole StructField indexing/traversal requires declared dense or fixed SNode members")
        for name in names:
            self.attribute(ctx, name, prefix=value.path)
        return field

    def record_field_members(self, value):
        """Read the declared StructField type, without capturing member storage."""
        from taichi_forge.lang.struct import StructField

        name = _capture_id(value.path)
        field = self.component.read(self.owner, name)
        declaration = self.declarations.get(name)
        if not isinstance(field, StructField) or not isinstance(declaration, Record):
            raise TaichiCompilationError("Field type introspection requires a declared StructField")
        keys = tuple(field.field_dict)
        if not all(
            isinstance(self.declarations.get(_capture_id((*value.path, key))), (DenseField, FixedSNodeField))
            for key in keys
        ):
            raise TaichiCompilationError("StructField introspection requires all members to be declared")
        previous = self.record_field_keys.setdefault(name, keys)
        if previous != keys:
            raise TaichiCompilationError("StructField member type changed during compilation; retry")
        return keys

    def field_type_check(self, args, keywords):
        """Qualify builtin Field categories on their lowered resource references."""
        from taichi_forge.lang.any_array import AnyArray, ModelTensorArray
        from taichi_forge.lang.field import Field, ScalarField
        from taichi_forge.lang.matrix import MatrixField
        from taichi_forge.lang.struct import StructField

        if keywords or len(args) != 2:
            raise TaichiCompilationError("Component isinstance requires a captured Field and builtin Field types")
        value, classes = args
        classes = classes if type(classes) is tuple else (classes,)
        if not classes or any(
            cls is not Field and cls is not ScalarField and cls is not MatrixField and cls is not StructField
            for cls in classes
        ):
            raise TaichiCompilationError("Component isinstance only supports builtin Field categories")
        if isinstance(value, _FieldReference) or (
            isinstance(value, _OptionalArrayReference)
            and isinstance(self.declarations[_capture_id(value.path)], DenseField)
        ):
            category = MatrixField if self.field_type_metadata(None, value, "matrix") else ScalarField
        elif isinstance(value, _RecordReference):
            self.record_field_members(value)
            category = StructField
        elif isinstance(value, ModelTensorArray):
            category = MatrixField
        elif type(value) is AnyArray and "_component_field_metadata" in vars(value):
            category = MatrixField if "n" in value._component_field_metadata else ScalarField
        elif isinstance(value, Field):
            # Fixed SNode fields already retain their original qualified ABI.
            category = type(value)
        else:
            raise TaichiCompilationError("Component isinstance requires a captured Field")
        return any(issubclass(category, cls) for cls in classes)

    def field_type_metadata(self, ctx, value, key):
        name = _capture_id(value.path)
        declaration = self.declarations[name]
        self.used[name] = declaration.schema
        matrix = isinstance(declaration, _ModelTensorField) or isinstance(declaration.dtype, MatrixType)
        scalar = cook_dtype(declaration.dtype.dtype if isinstance(declaration.dtype, MatrixType) else declaration.dtype)
        axes = (
            declaration.element_shape
            if isinstance(declaration, _ModelTensorField)
            else declaration.dtype.get_shape() if matrix else ()
        )
        metadata = dict(dtype=scalar, matrix=matrix)
        if matrix:
            metadata.update(n=axes[0], m=axes[1] if len(axes) == 2 else 1, ndim=len(axes))
        if key not in metadata:
            # Storage/shape/SNode operations use the existing reference and ABI.
            return getattr(self.field_operand(ctx, value), key)
        result = metadata[key]
        if key in ("n", "m") and isinstance(result, str):
            return getattr(self.field_operand(ctx, value), key)
        self.field_metadata[(name, key)] = str(result) if key == "dtype" else result
        return result

    def resource_path(self, ctx, owner, path):
        """Follow a static tuple of member names through the ordinary capture ABI."""
        if type(path) is not tuple or not path or not all(type(part) is str and part.isidentifier() for part in path):
            raise TaichiCompilationError("A static resource path requires a nonempty tuple of member names")
        for part in path:
            owner = self.named_attribute(ctx, (owner, part), {})
        return owner

    def named_attribute(self, ctx, args, keywords, *, presence=False):
        """Resolve builtin getattr through the same declared attribute path."""
        if keywords or len(args) not in ((2,) if presence else (2, 3)) or type(args[1]) is not str:
            raise TaichiCompilationError(
                "Component getattr requires a declared owner/record and a compile-time string name"
            )
        # A default is unused for an existing declared attribute. Resolve via
        # the normal capture path so neither undeclared values nor descriptors
        # can be hidden by a fallback. Optional absence is not implicit static
        # configuration; applications must declare that role explicitly.
        owner, name = args[:2]
        from taichi_forge.lang.any_array import AnyArray, ModelTensorArray

        if isinstance(owner, _AbsentOwnerReference):
            self.missing_resource = _capture_id(owner.path)
            raise TaichiCompilationError(f"Numerical entry requires owner self.{'.'.join(owner.path)}")
        if isinstance(owner, _FieldReference) or (
            isinstance(owner, _OptionalArrayReference)
            and isinstance(self.declarations[_capture_id(owner.path)], DenseField)
        ):
            # Element types are fixed by the declaration even when storage is
            # absent. Inspecting them must not acquire a presence requirement;
            # actual indexing still follows the optional resource binding.
            if presence:
                if name not in ("dtype", "n", "m", "ndim"):
                    raise TaichiCompilationError("Component Field introspection requires declared element metadata")
                return name == "dtype" or self.field_type_metadata(ctx, owner, "matrix")
            return self.field_type_metadata(ctx, owner, name)
        if isinstance(owner, ModelTensorArray):
            if name not in ("dtype", "n", "m", "ndim"):
                raise TaichiCompilationError("Component Field introspection requires declared element metadata")
            return True if presence else getattr(owner, name)

        if type(owner) is AnyArray and "_component_field_metadata" in vars(owner):
            if name not in ("dtype", "n", "m", "ndim"):
                raise TaichiCompilationError("Component Field introspection requires qualified static element metadata")
            metadata = owner._component_field_metadata
            if presence:
                return name in metadata
            if name in metadata:
                return metadata[name]
            if len(args) == 3:
                return args[2]
            raise TaichiCompilationError(f"Component scalar Field has no element metadata {name!r}")
        if presence:
            raise TaichiCompilationError("Component hasattr requires a captured Field's static element metadata")
        if owner is self.owner:
            return self.attribute(ctx, name)
        if isinstance(owner, _RecordReference):
            if name == "shape" and _capture_id((*owner.path, name)) not in self.declarations:
                from taichi_forge.lang.struct import StructField

                if isinstance(self.component.read(self.owner, _capture_id(owner.path)), StructField):
                    member = self.record_field_members(owner)[0]
                    if isinstance(self.declarations[_capture_id((*owner.path, member))], FixedSNodeField):
                        return self.snode_field_shape(ctx, self.attribute(ctx, member, prefix=owner.path))
            if name == "keys":
                from taichi_forge.lang.struct import StructField

                if isinstance(self.component.read(self.owner, _capture_id(owner.path)), StructField):
                    return list(self.record_field_members(owner))
            path = (*owner.path, name)
            declaration = self.declarations.get(_capture_id(path))
            if (
                ctx is not None
                and ctx.is_in_static_scope()
                and isinstance(declaration, DenseField)
                and not getattr(declaration, "conditions", ())
            ):
                return _FieldReference(path)
            return self.attribute(ctx, name, prefix=owner.path)
        raise TaichiCompilationError("Component getattr requires a declared owner or record")

    def lexical_name(self, ctx, node):
        from ._component_lexical import resolve

        function = ctx.func.func
        if (function, node.id) not in self.component._lexical_bindings:
            return False, None
        return True, resolve(self, ctx, function, node.id)

    def check_name(self, ctx, node):
        if node.id not in ctx.global_vars:
            return  # Builtins are checked at their call site.
        value = ctx.global_vars[node.id]
        if value is functools.reduce:
            return  # Only reduce(getattr, path, owner) is admitted at the call site.
        if isinstance(value, ModuleType):
            if value.__name__ == "taichi_forge" or value.__name__.startswith("taichi_forge."):
                return
            # Some consumers load this same package under the legacy public
            # import name. Qualify its actual package and frontend, not an
            # arbitrary module merely named "taichi" or re-exporting cast.
            frontend = sys.modules["taichi_forge"]
            if (
                value.__name__ == "taichi"
                and vars(value).get("__file__") == frontend.__file__
                and vars(value).get("lang") is frontend.lang
            ):
                return
        if not isinstance(value, ModuleType) and _dsl_function(value):
            self.functions[(ctx.func.func, node.id)] = _definition(value)
            return
        if id(value) in primitive_types.type_ids or isinstance(value, MatrixType):
            return
        if type(value) is StructType:
            key = _struct_type_definition(value)
            binding = (ctx.func.func, node.id)
            if self.struct_types.setdefault(binding, key) != key:
                raise TaichiCompilationError(f"Struct type {node.id!r} changed during compilation; retry")
            return
        if value is Matrix or value is Vector:
            return  # Built-in DSL constructors, also available through ti.Matrix/Vector.
        function = ctx.func.func
        if _final_global(function, node.id):
            key = _static_value(value)
            binding = (function, node.id)
            if self.constants.setdefault(binding, key) != key:
                raise TaichiCompilationError(f"Static global {node.id!r} changed during compilation; retry")
            return
        raise TaichiCompilationError(
            f"Component entry {self.kernel.func.__qualname__}: undeclared global/closure capture {node.id!r}; "
            "use a declared component value, an immutable module typing.Final, or a literal"
        )

    def resolve_module_function(self, ctx, node):
        """Resolve a qualified DSL helper without capturing its module as state."""
        path = _module_path(node)
        if not path or ctx.is_var_declared(path[0]):
            return False
        module = ctx.global_vars.get(path[0])
        if not isinstance(module, ModuleType):
            return False
        parent = _module_member(module, path[1:-1])
        if not isinstance(parent, ModuleType):
            return False
        fn = _module_member(parent, path[-1:])
        if not inspect.isfunction(fn) or not getattr(fn, "_is_taichi_function", False):
            return False
        node.value.ptr, node.ptr = parent, fn
        self.record_module_function(ctx, node)
        return True

    def record_module_function(self, ctx, node):
        """Track the same DSL definition for both f(...) and ti.submodule.f(...)."""
        if not inspect.isfunction(node.ptr) or not getattr(node.ptr, "_is_taichi_function", False):
            return
        path = _module_path(node)
        if path and not ctx.is_var_declared(path[0]) and isinstance(ctx.global_vars.get(path[0]), ModuleType):
            self.functions[(ctx.func.func, ".".join(path))] = _definition(node.ptr)

    def check_call(self, value, *, ctx=None, args=(), keywords=None):
        if getattr(value, "_is_taichi_function", False):
            return
        # The AST routes builtin print to ti_print/PrintStmt, never to a host
        # Python callback. Preserve diagnostics in original deployed kernels.
        if any(value is item for item in (range, len, min, max, abs, int, float, bool, enumerate, zip, print)):
            return
        # A power-of-two scan computes its stage count at specialization.
        # Admit only the exact integer builtin, never a model expression or an
        # overridable method on an application object.
        if (type(value) is BuiltinMethodType and type(value.__self__) is int
                and value.__name__ == "bit_length" and ctx is not None
                and ctx.is_in_static_scope() and not args and not keywords):
            return
        # Definition tables may use tuple queries while resolving a static
        # template. Both the receiver and query must be immutable: otherwise
        # equality/index conversions could execute arbitrary Python callbacks
        # or inspect device data during compilation. Normal Final capture guards
        # above still own the table's dependency identity.
        if (
            type(value) is BuiltinMethodType
            and type(value.__self__) is tuple
            and value.__name__ in ("index", "count")
        ):
            if ctx is None or not ctx.is_in_static_scope() or keywords:
                raise TaichiCompilationError("Component tuple queries require ti.static and immutable arguments")
            _static_value(value.__self__)
            for argument in args:
                _static_value(argument)
            return
        module = getattr(value, "__module__", None)
        if isinstance(module, str) and module.startswith("taichi_forge"):
            return
        raise TaichiCompilationError("Uncontrolled Python calls are not supported in component captures")

    def check_record_comparison(self, left, right, operation):
        if isinstance(left, _RecordReference) or isinstance(right, _RecordReference):
            if operation not in ("Is", "IsNot", "Eq", "NotEq") or left is not None and right is not None:
                raise TaichiCompilationError("Declared records only support presence comparisons with None")
            if operation in ("Eq", "NotEq"):
                record = left if isinstance(left, _RecordReference) else right
                self.record_equalities.add(record.path)
                value = self.component.read(self.owner, _capture_id(record.path)) if record.path else self.owner
                # Comparing a namespace proxy must not silently bypass a user
                # equality overload. Default object comparison is a presence test.
                for method in ("__eq__", "__ne__"):
                    if inspect.getattr_static(type(value), method) is not getattr(object, method):
                        raise TaichiCompilationError(
                            "Declared record equality requires default object comparison; use 'is not None'"
                        )

    def finish(self):
        self.component.constraint_facts(self.owner, self.used, entry=self.entry_definition[1])
        layouts = _DenseLayoutValidation(
            self.component, self.owner, compilation=getattr(self.kernel, "_package_compilation", None))
        self._layouts.validate_unchanged(layouts)
        mismatch = self.dependency_mismatch(self.component, self.owner, layouts=layouts)
        if mismatch:
            raise TaichiCompilationError(f"Component dependency changed during compilation: {mismatch}; retry")
        self.call_signature = _used_template_signature(self.call_signature, self.static_templates)
        self.contract = {
            "version": 1,
            "entry": self.entry_definition,
            "explicit_abi": self.call_signature[1],
            "templates": self.call_signature[0],
            "captures": [(name, ("local_tensor_workspace", self.workspaces[name]["dtype"])
                          if name in self.workspaces else self.used[name]) for name in self.dynamic],
            "static": sorted(self.static.items()),
            "groups": self.groups,
            "members": self.member_paths,
            "dimensions": {name: schema for name, schema in self.used.items() if schema[0] == "dimension"},
            "methods": sorted(self.methods.items()),
            "method_paths": sorted(self.method_paths.items()),
            "functions": sorted((name, definition) for (_, name), definition in self.functions.items()),
            "declaration_sources": {
                name: self.component._sources[name] for name in self.used if name in self.component._sources
            },
        }
        if self.workspaces:
            self.contract["local_tensor_workspaces"] = self.workspaces
        if self.shared_arrays:
            self.contract["model_shared_arrays"] = self.shared_arrays
        if self.model_static_ranges:
            self.contract["model_static_ranges"] = sorted(self.model_static_ranges, key=repr)
        if self.model_blocks:
            self.contract["model_blocks"] = sorted(self.model_blocks, key=repr)
        if self.objects:
            self.contract.update(
                objects=sorted(self.objects.items()),
                access_paths={name: self.component._paths[name] for name in self.used},
            )
        if self.resource_conditions:
            self.contract["resource_conditions"] = sorted(self.resource_conditions.items())
        if self.static_assertions:
            for message, paths in self.static_assertions.items():
                if () in paths:
                    raise TaichiCompilationError(message)
            self.contract["static_assertions"] = {
                msg: sorted(paths, key=repr) for msg, paths in sorted(self.static_assertions.items())
            }
        if self.input_requirements:
            self.contract["input_requirements"] = {
                name: sorted(paths, key=repr) for name, paths in sorted(self.input_requirements.items())
            }
        if self.record_equalities:
            self.contract["record_equalities"] = sorted(self.record_equalities)
        if self.record_field_keys:
            self.contract["record_field_keys"] = sorted(self.record_field_keys.items())
        if self.field_metadata:
            self.contract["field_metadata"] = sorted(
                (name, key, value) for (name, key), value in self.field_metadata.items()
            )
        if self.owner_sequence_lengths:
            self.contract["owner_sequence_lengths"] = sorted(self.owner_sequence_lengths.items())
        if self.dense_access:
            self.contract["dense_access"] = sorted(self.dense_access.items())
        references = sorted((name, schema[1]) for name, schema in self.used.items() if schema[0] == "owner_reference")
        if references:
            self.contract["owner_references"] = references
        if self.constants:
            self.contract["constants"] = sorted(
                (function.__module__, function.__qualname__, name, value)
                for (function, name), value in self.constants.items())
        if self.lexical:
            from ._component_lexical import contract

            self.contract["lexical_bindings"] = contract(self)
        if self.struct_types:
            self.contract["struct_types"] = sorted(
                (function.__module__, function.__qualname__, name, value)
                for (function, name), value in self.struct_types.items())
        if self.resource_templates:
            self.contract["resource_templates"] = [
                (path[0] if len(path) == 1 else path, binding)
                for path, binding in sorted(self.resource_templates.items())]
        if self.fixed_groups:
            self.contract.update(
                fixed_groups=self.fixed_groups,
                fixed_members=self.fixed_members,
                fixed_captures=[(name, self.declarations[name].storage_schema) for name in self.fixed_members],
            )

    def matches(self, component, owner, *, layouts=None):
        return self.dependency_mismatch(component, owner, layouts=layouts) is None

    def dependency_mismatch(self, component, owner, *, layouts=None, allocation_updates=None, fixed_bindings=None):
        from ._component_lexical import mismatch

        lexical_mismatch = mismatch(self, component)
        if lexical_mismatch:
            return lexical_mismatch
        if layouts is None:
            layouts = _DenseLayoutValidation(component, owner)
        if _definition(self.kernel.func) != self.entry_definition:
            return "entry definition"
        # A candidate can come from a different legal component configuration.
        # Check its captured declarations before reading paths that only exist
        # in that configuration (including optional record presence guards).
        for name, schema in self.used.items():
            declaration = component.declarations.get(name)
            if declaration is None or declaration.schema != schema:
                return f"declaration {name!r}"
            if isinstance(declaration, (DenseField, Record)) and getattr(
                declaration, "conditions", ()
            ) != self.resource_conditions.get(name, ()):
                return f"resource presence declaration {name!r}"
        for name, length in self.owner_sequence_lengths.items():
            declaration = component.declarations.get(name)
            if not isinstance(declaration, _OwnerSequence) or len(declaration.members) != length:
                return f"owner sequence length {name!r}"
            declaration.validate(component.read(owner, name))
        for name, present in self.objects.items():
            if (component.read(owner, name) is not None) != present:
                return f"record presence {name!r}"
        for path in self.record_equalities:
            value = component.read(owner, _capture_id(path)) if path else owner
            if any(inspect.getattr_static(type(value), method) is not getattr(object, method)
                   for method in ("__eq__", "__ne__")):
                return f"record equality {path!r}"
        for name, keys in self.record_field_keys.items():
            from taichi_forge.lang.struct import StructField

            value = component.read(owner, name)
            if not isinstance(value, StructField) or tuple(value.field_dict) != keys:
                return f"StructField members {name!r}"
        # A different static choice cannot reuse this candidate. Reject it
        # before inspecting dimensions and storage layouts, after declaration
        # and record guards have established that its capture paths exist.
        for name, value in self.static.items():
            if _static_value(component.read(owner, name)) != value:
                return f"static value {name!r}"
        arrays = {}
        for name in self.used:
            declaration = component.declarations[name]
            if isinstance(declaration, _OwnerReference) and not declaration.matches(component, owner, name):
                return f"owner reference {name!r}"
            if isinstance(declaration, Dimension):
                _dimension_value(component, owner, name, values=layouts.dimension_values)
            if isinstance(declaration, Array):
                value = component.read(owner, name)
                declaration.validate(value, component, owner)
                if declaration.resource_id and arrays.setdefault(declaration.resource_id, value) is not value:
                    return f"array alias {name!r}"
        roots = set()
        for group, schema in self.fixed_groups.items():
            actual, members, dependency = _fixed_snode_group(component, owner, group)
            if schema != actual:
                return f"fixed layout of group {group!r}"
            # Producer definitions retain physical Field bindings. They cannot
            # run on another owner just because the deployable schema matches.
            # This binding guard never enters the semantic code identity.
            if fixed_bindings is None:
                if self.fixed_dependencies[group] != dependency:
                    return f"source binding of fixed group {group!r}"
            else:
                if dependency in fixed_bindings.values():
                    return f"aliased source binding of fixed group {group!r}"
                fixed_bindings[group] = dependency
            for name, (member_group, paths) in self.fixed_members.items():
                if member_group == group and members.get(name) != paths:
                    return f"fixed member {name!r} in group {group!r}"
        for group, schema in self.groups.items():
            actual, members, _, root_id = layouts.dense(group)
            if root_id in roots:
                raise TaichiCompilationError("Distinct component groups cannot split the same SNode root")
            roots.add(root_id)
            if actual != schema and allocation_updates is None:
                return f"layout of group {group!r}"
            rebound = None
            for name, (member_group, paths) in self.member_paths.items():
                if member_group == group and members.get(name) != paths:
                    if allocation_updates is None:
                        return f"member {name!r} in group {group!r}"
                    # Fixed trees above retain their own physical layout.
                    # Moving a member of this descriptor-backed group only
                    # changes its binding, even in a kernel using both.
                    # Include unchanged members in the alias comparison too.
                    rebound = {
                        slot: (group, members.get(slot))
                        for slot, (source_group, _) in self.member_paths.items() if source_group == group
                    }
                    if (any(selector is None for _, selector in rebound.values())
                            or not _same_member_aliases(self.member_paths, rebound)):
                        return f"member aliases of group {group!r}"
                    break
            if actual != schema or rebound:
                allocation_updates[group] = (actual, rebound)
        for (function, name), value in self.constants.items():
            if not _final_global(function, name) or name not in function.__globals__:
                return f"static global declaration {name!r} in {function.__qualname__}"
            try:
                current = _static_value(function.__globals__[name])
            except TaichiCompilationError:
                return f"static global value {name!r} in {function.__qualname__}"
            if current != value:
                return f"static global value {name!r} in {function.__qualname__}"
        for name, definition in self.methods.items():
            path = self.method_paths[name]
            namespace = component.read(owner, _capture_id(path[:-1])) if len(path) > 1 else owner
            value = inspect.getattr_static(namespace, path[-1], None)
            if not getattr(value, "_is_taichi_function", False) or _definition(value) != definition:
                return f"method {name!r}"
        for (function, name), definition in self.struct_types.items():
            cells = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))
            try:
                value = cells[name].cell_contents if name in cells else function.__globals__.get(name)
                if _struct_type_definition(value) != definition:
                    return f"Struct type {name!r} in {function.__qualname__}"
            except (ValueError, TaichiCompilationError):
                return f"Struct type {name!r} in {function.__qualname__}"
        for (function, name), definition in self.functions.items():
            # getclosurevars only examines the outer code's co_names. A
            # comprehension can read a global helper solely from its nested
            # code object (e.g. matrix inverse's E), which the AST did capture.
            # Resolve that recorded name in the real lexical environment.
            cells = dict(zip(function.__code__.co_freevars, function.__closure__ or ()))
            try:
                root, *path = name.split(".")
                value = cells[root].cell_contents if root in cells else function.__globals__.get(root)
                value = _module_member(value, path)
            except ValueError:  # An emptied nonlocal cell invalidates the guard.
                return f"function {name!r} in {function.__qualname__}"
            if not _dsl_function(value) or _definition(value) != definition:
                return f"function {name!r} in {function.__qualname__}"
        return None


class _FunctionDependencies:
    """Plain capture facts for a build-owned function, with the existing guards.

    Each callee records its own transitive dependencies instead of inheriting
    unrelated facts from its first caller. No owner, AST or caller Expr is kept.
    """

    _maps = (
        "used", "static", "objects", "resource_conditions", "record_field_keys",
        "field_metadata", "owner_sequence_lengths", "methods", "method_paths",
        "functions", "lexical", "constants", "struct_types", "groups",
        "member_paths", "dense_access", "fixed_groups", "fixed_members",
        "fixed_dependencies", "resource_templates",
    )
    _sets = ("numeric_static", "record_equalities", "static_templates", "model_static_ranges", "model_blocks",
             "outlined_values", "inline_functions", "_inline_arms")

    @classmethod
    def isolate(cls, context):
        previous = {name: getattr(context, name) for name in (*cls._maps, *cls._sets)}
        for name in cls._maps:
            setattr(context, name, {})
        for name in cls._sets:
            setattr(context, name, set())
        previous["static_objects"], context.static_objects = context.static_objects, {}
        return previous

    def __init__(self, function, context):
        self.kernel = function
        self.entry_definition = _definition(function.func)
        for name in self._maps:
            setattr(self, name, dict(getattr(context, name)))
        for name in self._sets:
            setattr(self, name, frozenset(getattr(context, name)))
        self.capture_paths = {name: context.component._paths.get(name) for name in self.used}
        self.symbolic_dimensions = context.component._symbolic_dimensions

    def restore(self, context, previous):
        static_objects = context.static_objects
        for name, value in previous.items():
            setattr(context, name, value)
        context.static_objects.update(static_objects)
        self.merge(context)

    def merge(self, context):
        for name in self._maps:
            target = getattr(context, name)
            for key, value in getattr(self, name).items():
                if key in target and target[key] != value:
                    raise TaichiCompilationError("Function capture dependency changed during compilation; retry")
                target[key] = value
        for name in self._sets:
            getattr(context, name).update(getattr(self, name))

    def reusable(self):
        # These contracts carry task-local allocations or producer IR bindings.
        # Keep their established per-entry lowering until they can be rebound.
        return not (self.fixed_groups or self.resource_templates or self.static_templates
                    or self.model_static_ranges or self.model_blocks)

    def matches(self, context):
        if self.symbolic_dimensions != context.component._symbolic_dimensions:
            return False
        if any(context.component._paths.get(name) != path for name, path in self.capture_paths.items()):
            return False
        if _Capture.dependency_mismatch(self, context.component, context.owner, layouts=context._layouts) is not None:
            return False
        for name, access in self.dense_access.items():
            declaration = context.declarations[name]
            value = context.component.read(context.owner, name)
            description = declaration.validate(value)
            compact = (context._layouts.allows_compact_access(declaration.group)
                       and _extent_invariant_compact_member(value, description))
            if access != ("compact" if compact else "affine"):
                return False
        return True


class _ComponentCode:
    @staticmethod
    def contract_key(contract):
        identity = {key: value for key, value in contract.items() if key != "declaration_sources"}
        if "model_shared_arrays" in identity:
            # Capture uses integer allocation slots; a stored JSON contract has
            # string keys. Hash both in the original numerical slot order.
            identity["model_shared_arrays"] = {
                int(slot): array for slot, array in identity["model_shared_arrays"].items()
            }
        return _digest(identity)

    @staticmethod
    def _package_contract(contract):
        # Normalize the mutable observations once, as for an ordinary JSON
        # export. Dense recipes are already immutable strings shared by the
        # layout projection. Keep each binding map private to this entry.
        if any(type(name) is not str or type(value) is not str for name, value in contract["groups"].items()):
            return json.loads(json.dumps(contract))
        snapshot = json.loads(json.dumps(dict(contract, groups={})))
        snapshot["groups"] = dict(contract["groups"])
        return snapshot

    def __init__(self, kernel, key, context):
        self.kernel = kernel
        self.key = key
        self.call_signature = context.call_signature
        self.runtime = kernel.runtime
        compilation = getattr(kernel, "_package_compilation", None)
        self._function_states = dict(context._real_functions) if compilation else {}
        if compilation and compilation.portable and compilation.capture_scope is not None:
            self._helper_observations = context.outlined_values, context.inline_functions
            self._static_arms = context._static_arms
            if context._inline_arms:
                # outlined_values only tracks relocatable signatures. A
                # template or resource-bearing callee can also own code,
                # including through a previously materialized real function.
                outlined = {fn.func for state in context._real_functions.values()
                            for fn, _ in state["definitions"]}
                self._inline_arms = {row for row in context._inline_arms if row[0].func not in outlined}
        self.semantic_key = self.contract_key(context.contract)
        # Copy plain dependency facts, never the lowering context/owner/Exprs.
        self.entry_definition = context.entry_definition
        self.used = dict(context.used)
        self.capture_paths = {name: context.component._paths[name] for name in context.used}
        self.capture_source_paths = {
            name: context.component._source_scope_paths[name]
            for name in context.dynamic if name in context.component._source_scope_paths
        }
        self.static = dict(context.static)
        self.source_selectors = ()
        sources = context.component._source_edges
        if sources and context.member_paths and not context.fixed_groups:
            guards = {sources[n] for n in context.resource_conditions if n in sources}
            self.source_selectors = tuple(k for k in self.static if k in guards and k not in context.numeric_static)
        self.objects = dict(context.objects)
        self.resource_conditions = dict(context.resource_conditions)
        self.record_equalities = frozenset(context.record_equalities)
        self.record_field_keys = dict(context.record_field_keys)
        self.owner_sequence_lengths = dict(context.owner_sequence_lengths)
        self.methods = dict(context.methods)
        self.method_paths = dict(context.method_paths)
        self.functions = dict(context.functions)
        self.lexical = dict(context.lexical)
        self.constants = dict(context.constants)
        self.struct_types = dict(context.struct_types)
        self.groups = dict(context.groups)
        self.member_paths = dict(context.member_paths)
        self.fixed_groups = dict(context.fixed_groups)
        self.fixed_members = dict(context.fixed_members)
        self.fixed_dependencies = dict(context.fixed_dependencies)
        self.dynamic = tuple(context.dynamic)
        self.workspaces = dict(context.workspaces)
        self.model_static_ranges = tuple(context.model_static_ranges)
        self.resource_templates = dict(context.resource_templates)
        self.static_templates = frozenset(context.static_templates)
        if compilation and compilation.portable:
            self._contract = self._package_contract(context.contract)
        else:
            self._contract = json.dumps(context.contract)
        self._bind_arguments(context.declarations)

    def _bind_arguments(self, declarations):
        kernel = self.kernel
        self.explicit_arguments = tuple(
            arg for i, arg in enumerate(kernel.arguments) if i not in kernel.template_slot_locations
        )
        self.arguments = self.explicit_arguments + tuple(
            kernel_arguments.KernelArgument(declarations[name].annotation, "__capture_" + name)
            for name in self.dynamic
        )

    matches = _Capture.matches
    dependency_mismatch = _Capture.dependency_mismatch

    @property
    def contract(self):
        if isinstance(self._contract, dict):
            # A restored producer entry only needs a private mutable copy if
            # it is rebound (or its ordinary Component accessor is invoked).
            self._contract = json.dumps(self._contract)
        return json.loads(self._contract)

    def validate_bindings(self, component, owner, *, layouts=None):
        component.constraint_facts(owner, self.used, entry=self.entry_definition[1])
        for name in self.static:
            component.declarations[name].validate(component.read(owner, name), name, self.kernel.func.__qualname__)
        for name in self.dynamic:
            if name in self.workspaces:
                continue
            declaration = component.declarations[name]
            if isinstance(declaration, Dimension):
                continue
            value = component.read(owner, name)
            if isinstance(declaration, DenseField) and layouts is not None and layouts.member_access is not None:
                layouts.validate_dense_member(declaration, value, need_compact=False)
            elif isinstance(declaration, (Array, DenseField)):
                declaration.validate(value)

    def rebind_dense_slots(self, component, owner, *, layouts):
        """Reuse a private package implementation with a new allocation contract.

        Dense captures already lower to descriptor slots. Their source group,
        member selectors and extent relations belong to each binding, whereas
        element/rank, compact-versus-affine ABI and alias topology constrain the
        implementation. Rebuild those allocation facts without lowering the
        numerical body. No producer AST, owner or Field survives this operation.

        Explicit dimension slots keep their original symbolic extents. Model
        tensors retain their separate workspace and launch contracts.
        Ordinary Component/JIT candidates keep their original ownership rules.
        """
        import copy

        if not self.dynamic or self.fixed_groups:
            return None
        if self.workspaces or self.model_static_ranges:
            # Scratch extents and model-sized loops retain the original hidden
            # ABI. Only relocate the Dense allocation, as in incremental replay.
            # The ordinary matcher checks every declaration, method and alias.
            updates = {}
            if (any(component._paths.get(name) != path for name, path in self.capture_paths.items())
                    or self.dependency_mismatch(component, owner, layouts=layouts, allocation_updates=updates)
                    or not updates):
                return None
            contract = self.contract
            if not layouts.matches_dense_access(contract):
                return None
            bound = copy.copy(self)
            bound.groups, bound.member_paths = self.groups.copy(), self.member_paths.copy()
            for group, (layout, members) in updates.items():
                bound.groups[group] = layout
                if members:
                    bound.member_paths.update(members)
            bound.validate_bindings(component, owner, layouts=layouts)
            bound.capture_source_paths = {
                name: component._source_scope_paths[name] for name in self.dynamic if name in component._source_scope_paths
            }
            contract.update(groups=bound.groups, members=bound.member_paths,
                            declaration_sources={name: component._sources[name] for name in self.used
                                                 if name in component._sources})
            bound._contract = contract
            bound._package_rebound_dense_slots = True
            return bound
        if any(self.used[name][0] not in ("dense_field", "dimension", "value", "ndarray") for name in self.dynamic):
            return None
        has_value_slots = any(self.used[name][0] != "dense_field" for name in self.dynamic)
        fields = {name for name, schema in self.used.items() if schema[0] == "dense_field"}
        if fields != self.member_paths.keys():
            return None  # A metadata-only Field has no proved descriptor/alias slot.
        used = {}
        axes, reverse_axes = {}, {}
        for name, schema in self.used.items():
            if schema[0] == "dimension" and not has_value_slots:
                continue  # Rebuilt below from the current allocation relations.
            declaration = component.declarations.get(name)
            if declaration is None or component._paths[name] != self.capture_paths[name]:
                return None
            if name not in fields:
                if declaration.schema != schema:
                    return None
            else:
                if not isinstance(declaration, DenseField) or isinstance(declaration, _ModelTensorField):
                    return None
                actual = declaration.schema
                if actual[0:2] != schema[0:2] or len(actual[2]) != len(schema[2]):
                    return None
                if has_value_slots and actual[2] != schema[2]:
                    return None  # Preserve dimensions that may also be used in expressions.
                for old, new in zip(schema[2], actual[2]):
                    if isinstance(old, str) and isinstance(new, str):
                        if axes.setdefault(old, new) != new or reverse_axes.setdefault(new, old) != old:
                            return None
                    elif old != new:
                        return None
            if getattr(declaration, "conditions", ()) != self.resource_conditions.get(name, ()):
                return None
            used[name] = declaration.schema

        # Most candidates differ in element/rank or a static algorithm choice.
        # Reject those before parsing the full allocation contract or querying
        # native layouts, just as the ordinary dependency matcher does.
        for name, value in self.static.items():
            if _static_value(component.read(owner, name)) != value:
                return None
        contract = self.contract
        if contract.get("model_shared_arrays") or contract.get("model_blocks"):
            return None

        bound = copy.copy(self)
        bound.used, bound.groups, bound.member_paths = used, {}, {}

        def dimension(name):
            declaration = component.declarations[name]
            _dimension_value(component, owner, name, values=layouts.dimension_values)
            if name in used:
                return
            used[name] = declaration.schema
            if declaration.capacity:
                dimension(declaration.capacity)
            for dependency in sorted(extent_dependencies(declaration.expression)) if declaration.expression else ():
                dimension(dependency)

        access = dict(contract.get("dense_access", ()))
        for name in sorted(fields):
            declaration = component.declarations[name]
            value = component.read(owner, name)
            description = declaration.validate(value)
            schema, members, _, _ = layouts.dense(declaration.group)
            bound.groups[declaration.group] = schema
            bound.member_paths[name] = (declaration.group, members[name])
            for axis in declaration.shape:
                if isinstance(axis, str):
                    dimension(axis)
            if name in self.dynamic:
                compact = (layouts.allows_compact_access(declaration.group)
                           and _extent_invariant_compact_member(value, description))
                if access.get(name) != ("compact" if compact else "affine"):
                    return None
        # Multiple names may have lowered to one argument. Keep both equality
        # and inequality of those native member selectors, including aliases
        # that were omitted from dynamic after their first use.
        if not _same_member_aliases(self.member_paths, bound.member_paths):
            return None
        bound.capture_paths = {name: component._paths[name] for name in used}
        bound.capture_source_paths = {
            name: component._source_scope_paths[name] for name in self.dynamic if name in component._source_scope_paths
        }
        if not bound.matches(component, owner, layouts=layouts):
            return None
        bound.validate_bindings(component, owner, layouts=layouts)
        contract.update(
            captures=[(name, used[name]) for name in self.dynamic],
            groups=bound.groups,
            members=bound.member_paths,
            dimensions={name: schema for name, schema in used.items() if schema[0] == "dimension"},
            declaration_sources={name: component._sources[name] for name in used if name in component._sources},
        )
        if "access_paths" in contract:
            contract["access_paths"] = bound.capture_paths
        bound._contract = json.dumps(contract)
        bound._package_rebound_dense_slots = True
        return bound

    def export(self, module, name):
        """Export this compiled entry and its capture projection, without state.

        This low-level entry hook will also serve component-root/Graph closure
        export; it does not require a decorated wrapper or recompiling an owner.
        """
        if not isinstance(name, str) or not name or "\0" in name:
            raise ValueError("Component entry requires a nonempty name without NUL")
        if impl.get_runtime() is not self.runtime or self.key not in self.kernel.compiled_kernels:
            raise RuntimeError("Component code belongs to a retired Runtime")
        if module._runtime is not self.runtime:
            raise ValueError("Component entry and export Module belong to different Runtimes")
        if module._arch != impl.current_cfg().arch:
            raise ValueError("Component entry target must match its compilation Runtime")
        compiled = self.kernel.compiled_kernels[self.key]
        if not module._check_kernel_export(name, compiled):
            if module._component_entries.get(name, {}).get("semantic_key") != self.semantic_key:
                raise ValueError("Existing entry was not exported with this component contract")
            return
        try:
            module._aot_builder.add(name, compiled)
            actual = set(module._aot_builder._used_snode_tree_ids([name]))
            declared = {dependency[0] for dependency in self.fixed_dependencies.values()}
            if not actual <= declared:
                raise TaichiCompilationError("Generic component entry retains an undeclared fixed Field dependency")
            if self.fixed_dependencies:
                live = {tuple(dependency) for dependency in self.runtime.prog._snapshot_snode_tree_dependencies(sorted(actual))}
                if not live <= set(self.fixed_dependencies.values()):
                    raise TaichiCompilationError("Component fixed Field lifetime changed before export")
        except BaseException:
            # Native builders cannot roll back partially added code. Preserve
            # the same fail-closed publication rule as existing Graph export.
            module._graph_export_failed = True
            raise
        module._component_entries[name] = {
            "version": 1,
            "entry": name,
            "target": module._arch.name,
            "semantic_key": self.semantic_key,
            # A private package code and its sealed entry share a snapshot,
            # just as on restoration. The public accessor still returns a copy.
            "contract": self._contract if isinstance(self._contract, dict) else self.contract,
            "initialization": {"group_storage": "zero", "model_data": "consumer",
                               **({"fixed_snode": "empty_activation_and_zero_values"} if self.fixed_groups else {})},
        }
        module._exported_kernels[name] = compiled
        module._kernels.append(self.kernel)
        module._content.extend(("kernel:" + name, "component_entry:" + name))

    def run(self, component, owner, *args):
        if impl.get_runtime() is not self.runtime or self.key not in self.kernel.compiled_kernels:
            raise RuntimeError("Component code belongs to a retired Runtime")
        layouts = _DenseLayoutValidation(component, owner)
        if not self.matches(component, owner, layouts=layouts):
            raise ValueError("Component bindings do not match the compiled declaration/static dependencies")
        self.validate_bindings(component, owner, layouts=layouts)
        if len(args) != len(self.explicit_arguments):
            raise TypeError("Wrong number of explicit component arguments")
        from taichi_forge.lang._storage_view import ndarray_view, _scalarized_ndarray_view
        from taichi_forge_runtime._dimensions import check_model_static_ranges, local_workspace_shape

        # Launch and range checks consume the same dimensions that matched the
        # layout, including expressions computed from the current owner.
        captured = {
            name: layouts.dimension_values[name] if name in layouts.dimension_values else component.read(owner, name)
            for name in self.dynamic if name not in self.workspaces
        }
        check_model_static_ranges(self.model_static_ranges, captured.__getitem__)
        workspaces = {
            name: impl.ndarray(getattr(primitive_types, spec["dtype"]), local_workspace_shape(
                spec["shape"], captured.__getitem__))
            for name, spec in self.workspaces.items()
        }

        values = tuple(
            (
                workspaces[name] if name in workspaces else
                _scalarized_ndarray_view(captured[name])
                if isinstance(component.declarations[name], _ModelTensorField)
                else ndarray_view(captured[name])
                if isinstance(component.declarations[name], (DenseField, _ExternalField))
                else captured[name]
            )
            for name in self.dynamic
        )
        return self.kernel.launch_kernel(
            self.kernel.compiled_kernels[self.key], *args, *values, _arguments=self.arguments
        )
