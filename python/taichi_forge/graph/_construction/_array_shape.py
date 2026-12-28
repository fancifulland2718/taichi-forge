"""Logical array requirements that belong to a Graph, independent of its physical plan."""

from dataclasses import dataclass

from taichi_forge._lib import core
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang._storage_view import DenseNdarrayView
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.types._argument_descriptor import describe_element_type

from ._requirements import _parallel_storage_description


def recorded_symbols(nodes):
    symbols = {}
    for node in nodes:
        for dispatch in getattr(node, "recording_dispatches", ()):
            for arg in dispatch.args:
                if arg.name not in node.fixed_runtime_args:
                    symbols.setdefault(arg.name, []).append(arg)
    return symbols


def resolve_symbol(value, symbols, api):
    def signature(arg):
        if (arg.tag != core.ArgKind.NDARRAY or arg.element_shape
                or describe_element_type(arg.element_dtype()).category != "scalar"):
            raise TypeError(f"{api} expects a scalar ndarray port, got {arg.name!r}")
        return str(arg.dtype()), arg.field_dim

    if not isinstance(value, core.Arg):
        raise TypeError(f"{api} expects a Graph ndarray Arg")
    expected = signature(value)
    matches = symbols.get(value.name)
    if not matches or any(signature(arg) != expected for arg in matches):
        raise ValueError(f"Unresolved or inconsistent {api} port {value.name!r}")
    return expected


def describe_array(name, value, signature):
    source = value._source if type(value) is DenseNdarrayView else value
    if type(source) is not ScalarNdarray:
        raise TypeError("expected program-owned scalar ndarray storage")
    fact, description = _parallel_storage_description(name, value)
    if not fact.supported or fact.owner_status != "kNone" or not fact.compact_contiguous or fact.element_shape:
        raise ValueError("expected live contiguous scalar ndarray storage")
    if signature and signature != (str(source.dtype), len(fact.index_shape)):
        raise ValueError(f"wrong dtype or rank for {name!r}")
    return fact, description


@dataclass(frozen=True)
class ArrayShape:
    name: str
    dtype: str
    record_bytes: int
    axes: tuple
    exact: bool

    def layout(self, name):
        return dict(
            kind="array_layout", array=name, dtype=self.dtype,
            element_shape=[], record_bytes=self.record_bytes, alignment=self.record_bytes,
            **{"exact_shape" if self.exact else "minimum_shape": list(self.axes)},
        )

    def validate(self, arguments):
        try:
            fact, _ = describe_array(self.name, arguments[self.name], (self.dtype, len(self.axes)))
            actual = fact.index_shape
            if actual != self.axes and (self.exact or any(x < n for x, n in zip(actual, self.axes))):
                raise ValueError(f"got {actual}")
        except Exception as exc:
            mode = "exact" if self.exact else "minimum"
            raise TaichiRuntimeError(
                f"Graph array {self.name!r} requires {self.dtype} {mode} shape {self.axes}: {exc}"
            ) from exc


def shape_request(port, exact, minimum):
    if (exact is None) == (minimum is None):
        raise ValueError("require_shape expects exactly one of exact or minimum")
    axes = exact if exact is not None else minimum
    if not isinstance(axes, (list, tuple)) or not axes or len(axes) > core.get_max_num_indices():
        raise ValueError("require_shape expects a nonempty tuple or list of supported rank")
    if any(type(axis) is not int or not 0 <= axis <= 0x7fffffff for axis in axes):
        raise ValueError("require_shape dimensions must be nonnegative i32 integers")
    return port, tuple(axes), exact is not None


def _merge(name, first, second, record_bytes):
    a, fixed_a = first
    b, fixed_b = second
    if len(a) != len(b):
        raise ValueError(f"Incompatible shape ranks for {name!r}: {a} and {b}")
    axes = tuple(max(x, y) for x, y in zip(a, b))
    if (fixed_a and a != axes) or (fixed_b and b != axes):
        raise ValueError(f"Conflicting shape requirements for {name!r}: {a} and {b}")
    # The native descriptor uses signed index axes and a uint64 byte span.
    size = record_bytes
    for axis in axes:
        size *= axis
        if size > 0xffffffffffffffff:
            raise ValueError(f"Array {name!r} shape {axes} overflows native storage size")
    return axes, fixed_a or fixed_b


def freeze_shapes(symbols, requests):
    shapes = {}
    for port, axes, exact in requests:
        dtype, rank = resolve_symbol(port, symbols, "require_shape")
        if rank != len(axes):
            raise ValueError(f"Array {port.name!r} has rank {rank}, incompatible with shape {axes}")
        if dtype not in ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f16", "f32", "f64"):
            raise TypeError(f"Unsupported require_shape dtype {dtype} for {port.name!r}")
        size = core.data_type_size(port.dtype())
        prior = shapes.get(port.name)
        previous = (prior.axes, prior.exact) if prior else ((0,) * rank, False)
        axes, exact = _merge(port.name, previous, (axes, exact), size)
        shapes[port.name] = ArrayShape(port.name, dtype, size, axes, exact)
    return tuple(shapes[name] for name in sorted(shapes))


def check_export_shapes(declarations, constraints):
    # A source binding or recipe may impose a stricter layout on the same
    # public name. Keep those rules intact, but reject impossible intersections.
    merged = {}
    for rule in constraints:
        if rule["kind"] != "array_layout" or rule["array"] not in declarations:
            continue
        name = rule["array"]
        exact = "exact_shape" in rule
        axes = tuple(rule["exact_shape" if exact else "minimum_shape"])
        current = merged.get(name, ((0,) * len(axes), False))
        merged[name] = _merge(name, current, (axes, exact), rule["record_bytes"])
