"""User-declared storage pairs, independent of physical recipe requirements."""

from dataclasses import dataclass

from taichi_forge._lib import core
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang._storage_view import DenseNdarrayView, analyze_storage_alias
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.types._argument_descriptor import describe_element_type

from ._requirements import _parallel_storage_description


@dataclass(frozen=True)
class _Port:
    # Stable recording coordinates, never Python addresses, define fixed ports.
    key: tuple
    owner: object = None
    signature: tuple = ()

    def value(self, arguments):
        return self.owner if self.owner is not None else arguments[self.key[1]]

    def binding(self, context):
        if self.owner is None:
            return context.binding(self.key[1])
        return context.retained_arrays.require(self.owner)


def _signature(arg):
    if (arg.tag != core.ArgKind.NDARRAY or arg.element_shape
            or describe_element_type(arg.element_dtype()).category != "scalar"):
        raise TypeError(f"require_disjoint expects a scalar ndarray port, got {arg.name!r}")
    return str(arg.dtype()), arg.field_dim


def freeze_pairs(nodes, requests):
    """Resolve only actual ports. Recording a declaration must never create a binding."""
    if not requests:
        return ()
    from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable

    symbols = {}
    fixed = {}

    def retain(owner, position):
        if type(owner) is ScalarNdarray:
            fixed.setdefault(id(owner), _Port(("fixed", position), owner))

    for index, node in enumerate(nodes):
        executable = getattr(node, "executable", None)
        if isinstance(executable, RetainedDispatchExecutable):
            for name, owner in executable._arrays.items():
                retain(owner, f"node {index}/{name}")
        for step, dispatch in enumerate(getattr(node, "recording_dispatches", ())):
            for arg_index, arg in enumerate(dispatch.args):
                if arg.name in node.fixed_runtime_args:
                    retain(node.fixed_runtime_args[arg.name], f"node {index}/dispatch {step}/arg {arg_index}")
                else:
                    symbols.setdefault(arg.name, []).append(arg)

    def resolve(value):
        if type(value) is ScalarNdarray:
            port = fixed.get(id(value))
            if port is None:
                raise ValueError("require_disjoint array is not a recorded dispatch or retained array")
            return port
        if not isinstance(value, core.Arg):
            raise TypeError("require_disjoint expects a Graph ndarray Arg or a live scalar ndarray")
        signature = _signature(value)
        matches = symbols.get(value.name)
        if not matches or any(_signature(arg) != signature for arg in matches):
            raise ValueError(f"Unresolved or inconsistent require_disjoint port {value.name!r}")
        return _Port(("argument", value.name), signature=signature)

    pairs = {}
    for request in requests:
        a, b = sorted(map(resolve, request), key=lambda port: port.key)
        if a.key == b.key:
            raise ValueError(f"Cannot require disjoint storage for one port {a.key[1]!r}")
        pairs[a.key, b.key] = (a, b)
    result = tuple(pairs[key] for key in sorted(pairs))
    validate_pairs(tuple(pair for pair in result if all(p.owner is not None for p in pair)), {})
    return result


def validate_pairs(pairs, arguments):
    """Validate a complete frame at publication or before dispatch of a raw mapping."""
    descriptions = {}

    def storage(port):
        if port.key not in descriptions:
            value = port.value(arguments)
            source = value._source if type(value) is DenseNdarrayView else value
            if type(source) is not ScalarNdarray:
                raise TypeError("expected program-owned scalar ndarray storage")
            fact, description = _parallel_storage_description(port.key[1], value)
            if not fact.supported or fact.owner_status != "kNone" or not fact.compact_contiguous or fact.element_shape:
                raise ValueError("expected live contiguous scalar ndarray storage")
            if port.signature and port.signature != (str(source.dtype), len(fact.index_shape)):
                raise ValueError(f"wrong dtype or rank for {port.key[1]!r}")
            descriptions[port.key] = description
        return descriptions[port.key]

    for a, b in pairs:
        message = f"Graph requires disjoint storage for {a.key[1]!r} and {b.key[1]!r}"
        try:
            alias = analyze_storage_alias(storage(a), storage(b))
        except Exception as exc:
            raise TaichiRuntimeError(f"{message}: {exc}") from exc
        if alias != "kProvenDisjoint":
            raise TaichiRuntimeError(f"{message}: {alias}")


def export_pairs(spec, context):
    """Resolve retained arrays after lowering has assigned their actual Plan names."""
    for a, b in spec.declared_disjoint:
        left, right = sorted((a.binding(context), b.binding(context)))
        if left == right:
            raise TaichiRuntimeError(f"Disjoint ports {a.key[1]!r} and {b.key[1]!r} resolve to {left!r}")
        context.binding_constraints.append(dict(kind="disjoint", left=left, right=right))
