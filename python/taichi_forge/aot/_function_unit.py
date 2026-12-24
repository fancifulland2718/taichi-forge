"""Typed arguments and native emission shared by independently built device functions."""


def parameter_type(descriptor):
    import taichi_forge as ti

    if isinstance(descriptor, str):
        return getattr(ti, descriptor, None)
    if not isinstance(descriptor, list) or len(descriptor) != 3:
        return None
    structure = descriptor[0]
    if structure[0] != "matrix" or structure[1][0] != "tensor":
        return None
    _, dtype, shape, _ = structure[1]
    if len(shape) == 1:
        return ti.types.vector(shape[0], getattr(ti, dtype))
    if len(shape) == 2:
        return ti.types.matrix(*shape, getattr(ti, dtype))
    return None


def emit_function_unit(function, instance):
    from taichi_forge._lib import core
    from taichi_forge.lang import impl

    cfg = impl.current_cfg()
    sources = core._get_compile_option_sources(cfg)
    derived = sources.get("compile_tier") == "frontend_default" and sources.get("advanced_optimization") == "derived"
    simplify = not cfg.debug and cfg.llvm_opt_level > 0 and (cfg.advanced_optimization or derived)
    return function.taichi_functions[instance]._emit_unified_value_function(simplify)


def compile_bound_unit(source, operands, component, owner, kernel, signature, accepts_contract):
    """Compile the existing capture ABI with a declaration owner and no caller expression."""
    import json

    from taichi_forge.lang import impl
    from taichi_forge.lang._function_library import outlined_function
    from taichi_forge.lang.kernel_arguments import KernelArgument

    from ._component import _Capture

    slots, inputs, copy_values, inline, thread_local = operands
    if (slots[0][2:] != [type(owner).__module__, type(owner).__qualname__]
            or not source.return_type or len(inputs) != len(source.arguments)
            or len(source.template_slot_locations) != len(slots)):
        return None
    arguments = []
    args = [None] * len(inputs)
    for i, (param, dtype) in enumerate(zip(source.arguments, inputs)):
        if i in source.template_slot_locations:
            if dtype != "template":
                return None
            arguments.append(param)
        else:
            annotation = parameter_type(dtype)
            if annotation is None:
                return None
            arguments.append(KernelArgument(annotation, param.name, param.default))
    for i, slot in zip(source.template_slot_locations, slots):
        args[i] = owner if slot[0] == "owner" else slot[1]

    function = outlined_function(source, arguments, source.return_type, copy_values=copy_values)
    function._backend_inline_function = inline
    compilation = kernel._package_compilation
    function._array_descriptor_arguments = compilation.array_descriptor_arguments
    capture = _Capture(component, owner, kernel, signature)
    runtime = impl.get_runtime()
    before = runtime.inside_kernel, runtime.current_kernel, kernel._deployment_context, compilation.thread_local_call
    try:
        runtime.inside_kernel, runtime.current_kernel, kernel._deployment_context = True, kernel, capture
        compilation.thread_local_call = thread_local
        state, _ = capture.materialize_function(function, args)
        if "method_call_key" in state:
            contract = state["method_call_key"]
        else:
            from ._package_export.compilation.helper_relink import method_call_key
            contract = method_call_key(function, args, capture, state)
        if (contract is None or contract[1] is None or json.loads(contract[1]) != operands
                or not accepts_contract(contract[0])):
            return None
        return emit_function_unit(function, state["key"].instance_id)
    finally:
        runtime.inside_kernel, runtime.current_kernel, kernel._deployment_context, compilation.thread_local_call = before
        # The archive owns the emitted bytes. This private callable never goes
        # through PackageCompilation.compile(), which retires ordinary captures.
        for definition in function.taichi_functions.values():
            definition._retire_definition()
