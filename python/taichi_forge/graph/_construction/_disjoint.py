"""User-declared storage pairs, independent of physical recipe requirements."""

from dataclasses import dataclass

from taichi_forge.lang._storage_view import analyze_storage_alias
from taichi_forge.lang.exception import TaichiRuntimeError

from ._array_shape import ARRAY_OWNERS, ArraySignature, describe_array, resolve_symbol


@dataclass(frozen=True)
class _Port:
    # Stable recording coordinates, never Python addresses, define fixed ports.
    key: tuple
    owner: object = None
    signature: ArraySignature = None

    def value(self, arguments):
        return self.owner if self.owner is not None else arguments[self.key[1]]

    def binding(self, context):
        if self.owner is None:
            return context.binding(self.key[1])
        return context.retained_arrays.require(self.owner)


def freeze_pairs(nodes, requests, symbols):
    """Resolve only actual ports. Recording a declaration must never create a binding."""
    if not requests:
        return ()
    from taichi_forge.graph._operators._retained_kernel import RetainedDispatchExecutable

    fixed = {}

    def retain(owner, position):
        if type(owner) in ARRAY_OWNERS:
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

    def resolve(value):
        if type(value) in ARRAY_OWNERS:
            port = fixed.get(id(value))
            if port is None:
                raise ValueError("require_disjoint array is not a recorded dispatch or retained array")
            return port
        signature = resolve_symbol(value, symbols, "require_disjoint")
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
            _, description = describe_array(port.key[1], value, port.signature)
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
    covered = {shape.name for shape in spec.declared_shapes}
    for a, b in spec.declared_disjoint:
        # Even without a size request, diagnose tensor mismatches by public
        # name at preparation. Retained sources already carry an exact layout.
        for port in (a, b):
            signature = port.signature
            if signature and signature.element_shape and port.key[1] not in covered:
                context.binding_constraints.append(signature.layout(port.binding(context), (0,) * signature.rank, False))
                covered.add(port.key[1])
        left, right = sorted((a.binding(context), b.binding(context)))
        if left == right:
            raise TaichiRuntimeError(f"Disjoint ports {a.key[1]!r} and {b.key[1]!r} resolve to {left!r}")
        context.binding_constraints.append(dict(kind="disjoint", left=left, right=right))
