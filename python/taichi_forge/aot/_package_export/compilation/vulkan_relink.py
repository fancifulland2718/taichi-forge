"""Relink independent numeric functions without materializing their Vulkan callers."""

from taichi_forge.aot._component import _definition
from taichi_forge.lang._build_cache import value_digest
from .capture_cache import PriorValueSyntax, _callable, _syntax
from .helper_relink import _local_formula


def value_symbol(module, qualified):
    # The identity survives body edits, but two equal implementations in
    # different lexical slots must remain independently replaceable.
    return "$ti.value." + value_digest((module, qualified))


def _eligible(function):
    from taichi_forge._lib import core

    return (function.is_real_function and not function.classfunc
            and function.arguments and not function.template_slot_locations
            and function.return_type and len(function.return_type) == 1
            and isinstance(function.return_type[0], core.DataType)
            and all(isinstance(arg.annotation, core.DataType) for arg in function.arguments)
            and _local_formula(function))


def observe(code, facts, syntax):
    values = {}
    for ref in sorted(set(code.functions.values())):
        function = _callable(*ref[:2]).func
        if _eligible(function):
            values[value_symbol(*ref[:2])] = _syntax(function._definition, syntax)
    if values:
        facts["vulkan_values"] = values


def changes(code, facts, syntax):
    # Collect the complete edit before rebinding any references. Unchanged
    # functions can be callers or siblings with arbitrary resource contracts.
    values = facts["vulkan_values"]
    edits, previous = {}, {}
    for old in set(code.functions.values()):
        name = old[:2]
        wrapper = _callable(*name)
        current = _definition(wrapper)
        if old == current:
            continue
        symbol = value_symbol(*name)
        if symbol not in values or not _eligible(wrapper.func):
            return None
        witness = values[symbol]
        if not isinstance(witness, list) or len(witness) != 2:
            return None
        previous[name] = PriorValueSyntax(witness[0], tuple(witness[1]))
        edits[old] = current
    if not edits:
        return None
    # matches() checks the signature, effective options, globals, caller
    # syntax and resources. The original native object remains the base for
    # every edit, so retain earlier replacements in the same receipt.
    objects = facts.setdefault("vulkan_objects", {})
    for old in edits:
        symbol = value_symbol(*old[:2])
        function = _callable(*old[:2]).func
        values[symbol] = _syntax(function._definition, syntax)
        objects[symbol] = ""
    for key, ref in code.functions.items():
        if ref in edits:
            code.functions[key] = edits[ref]
    for row in facts["maps"]["functions"]:
        if tuple(row[-1]) in edits:
            row[-1] = list(edits[tuple(row[-1])])
    return previous, None


def compile_value_function(helper, opt_level):
    """Get one production shader via the normal backend, without exporting its entry."""
    import taichi_forge as ti

    function = helper.func
    slots = {f"arg{i}": arg.annotation for i, arg in enumerate(function.arguments)}
    inputs = ti.types.struct(**slots)
    names = tuple(slots)
    result = function.return_type[0]

    @ti.kernel(opt_level=opt_level)
    def invoke(args: inputs) -> result:
        return helper(*[args[name] for name in ti.static(names)])

    kernel = invoke._primal
    key = kernel.ensure_compiled(inputs(), _for_aot=True)
    return kernel.compiled_kernels[key]


def restore(builder, symbol, native, code, facts, compiled):
    keys = facts["vulkan_objects"]
    refs = {value_symbol(*ref[:2]): ref for ref in code.functions.values()}
    if not keys or not keys.keys() <= refs.keys() or not keys.keys() <= facts["vulkan_values"].keys():
        return False

    def resolve(name):
        wrapper = _callable(*refs[name][:2])
        variant = wrapper, code.kernel.opt_level
        if variant not in compiled:
            try:
                compiled[variant] = compile_value_function(*variant)
            except (RuntimeError, SyntaxError, TypeError, ValueError):
                # A transient argument struct may be unavailable for this
                # ABI. Ordinary entry compilation remains authoritative.
                compiled[variant] = None
        return compiled[variant]

    linked = builder._relink_vulkan_value_functions(symbol, native, resolve, keys)
    if not linked:
        return False
    facts["vulkan_objects"] = linked
    return True
