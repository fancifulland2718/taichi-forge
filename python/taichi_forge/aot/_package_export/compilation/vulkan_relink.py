"""Relink a saved Vulkan caller when its sole typed value dependency changes."""

from taichi_forge.aot._component import _definition
from .capture_cache import _callable, _syntax
from .helper_relink import _local_formula


def _value_function(code):
    from taichi_forge._lib import core

    # The final SPIR-V contains no source names. Only a unique outlined
    # dependency is unambiguous without shipping an additional symbol table.
    refs = set(code.functions.values())
    if len(refs) != 1 or code.methods:
        return None
    ref, = refs
    wrapper = _callable(*ref[:2])
    function = wrapper.func
    if (not function.is_real_function or not function.arguments or function.template_slot_locations
            or not function.return_type or len(function.return_type) != 1
            or not isinstance(function.return_type[0], core.DataType)
            or not all(isinstance(arg.annotation, core.DataType) for arg in function.arguments)
            or not _local_formula(function)):
        return None
    return wrapper


def observe(code, facts, syntax):
    wrapper = _value_function(code)
    if wrapper is not None:
        facts["vulkan_value"] = _syntax(wrapper.func._definition, syntax)[0]


def changes(code, facts, syntax):
    previous = facts["vulkan_value"]
    old, = set(code.functions.values())
    wrapper = _callable(*old[:2])
    current = _definition(wrapper)
    if old == current:
        return None
    if _value_function(code) is None:
        return None
    # matches() will still check the signature, effective options, globals,
    # caller syntax, resource declarations and lexical owner before compilation.
    for key in code.functions:
        code.functions[key] = current
    for row in facts["maps"]["functions"]:
        row[-1] = list(current)
    facts["vulkan_value"] = _syntax(wrapper.func._definition, syntax)[0]
    facts["vulkan_object"] = ""
    return {old[:2]: previous}, None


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
    key = facts["vulkan_object"]
    link = builder._relink_vulkan_value_function
    if key and link(symbol, native, None, key):
        return True
    wrapper = _value_function(code)
    if wrapper is None:
        return False
    variant = wrapper, code.kernel.opt_level
    if variant not in compiled:
        try:
            compiled[variant] = compile_value_function(*variant)
        except (RuntimeError, SyntaxError, TypeError, ValueError):
            # The transient argument struct may be unavailable for this ABI.
            # The ordinary caller is still the authority on compilability.
            compiled[variant] = None
    if compiled[variant] is None:
        return False
    facts["vulkan_object"] = link(symbol, native, compiled[variant], "")
    return bool(facts["vulkan_object"])
