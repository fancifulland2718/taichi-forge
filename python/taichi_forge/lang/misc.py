import atexit
import functools
import os
import shutil
import sys
import tempfile
import warnings
from copy import deepcopy as _deepcopy

from taichi_forge._lib import core as _ti_core
from taichi_forge._lib.utils import (
    configure_startup_profile,
    startup_profile_mark,
)
from taichi_forge.lang import impl
from taichi_forge.lang._compile_profile import python_compile_profile_event
from taichi_forge.lang.expr import Expr
from taichi_forge.lang.impl import axes, get_runtime
from taichi_forge.profiler.kernel_profiler import get_default_kernel_profiler
from taichi_forge.types.primitive_types import f32, f64, i32, i64, u32, u64

from taichi_forge import _logging, _snode, _version_check

warnings.filterwarnings("once", category=DeprecationWarning, module="taichi_forge")

# ----------------------
i = axes(0)
"""Axis 0. For multi-dimensional arrays it's the direction downward the rows.
For a 1d array it's the direction along this array.
"""
# ----------------------

j = axes(1)
"""Axis 1. For multi-dimensional arrays it's the direction across the columns.
"""
# ----------------------

k = axes(2)
"""Axis 2. For arrays of dimension `d` >= 3, view each cell as an array of
lower dimension d-2, it's the first axis of this cell.
"""
# ----------------------

l = axes(3)
"""Axis 3. For arrays of dimension `d` >= 4, view each cell as an array of
lower dimension d-2, it's the second axis of this cell.
"""
# ----------------------

ij = axes(0, 1)
"""Axes (0, 1).
"""
# ----------------------

ik = axes(0, 2)
"""Axes (0, 2).
"""
# ----------------------

il = axes(0, 3)
"""Axes (0, 3).
"""
# ----------------------

jk = axes(1, 2)
"""Axes (1, 2).
"""
# ----------------------

jl = axes(1, 3)
"""Axes (1, 3).
"""
# ----------------------

kl = axes(2, 3)
"""Axes (2, 3).
"""
# ----------------------

ijk = axes(0, 1, 2)
"""Axes (0, 1, 2).
"""
# ----------------------

ijl = axes(0, 1, 3)
"""Axes (0, 1, 3).
"""
# ----------------------

ikl = axes(0, 2, 3)
"""Axes (0, 2, 3).
"""
# ----------------------

jkl = axes(1, 2, 3)
"""Axes (1, 2, 3).
"""
# ----------------------

ijkl = axes(0, 1, 2, 3)
"""Axes (0, 1, 2, 3).
"""
# ----------------------

# ----------------------

x86_64 = _ti_core.x64
"""The x64 CPU backend.
"""
# ----------------------

x64 = _ti_core.x64
"""The X64 CPU backend.
"""
# ----------------------

arm64 = _ti_core.arm64
"""The ARM CPU backend.
"""
# ----------------------

cuda = _ti_core.cuda
"""The CUDA backend.
"""
# ----------------------

amdgpu = _ti_core.amdgpu
"""The AMDGPU backend.
"""
# ----------------------

metal = _ti_core.metal
"""The Apple Metal backend.
"""
# ----------------------

opengl = _ti_core.opengl
"""The OpenGL backend. OpenGL 4.3 required.
"""
# ----------------------

gles = _ti_core.gles
"""The OpenGL ES backend. OpenGL ES 3.1 required.
"""
# ----------------------

vulkan = _ti_core.vulkan
"""The Vulkan backend.
"""
# ----------------------

dx11 = _ti_core.dx11
"""The DX11 backend.
"""
# ----------------------

dx12 = _ti_core.dx12
"""The DX11 backend.
"""
# ----------------------

gpu = [cuda, metal, vulkan, opengl, dx11, dx12, gles, amdgpu]
"""A list of GPU backends supported on the current system.
Currently contains 'cuda', 'metal', 'opengl', 'vulkan', 'dx11', 'dx12', 'gles', 'amdgpu'.

When this is used, Taichi automatically picks the matching GPU backend. If no
GPU is detected, Taichi falls back to the CPU backend.
"""
# ----------------------

cpu = _ti_core.host_arch()
"""A list of CPU backends supported on the current system.
Currently contains 'x64', 'x86_64', 'arm64'.

When this is used, Taichi automatically picks the matching CPU backend.
"""
# ----------------------


def timeline_clear():
    return impl.get_runtime().prog.timeline_clear()


def timeline_save(fn):
    return impl.get_runtime().prog.timeline_save(fn)


extension = _ti_core.Extension
"""An instance of Taichi extension.

The list of currently available extensions is ['sparse', 'quant', \
    'mesh', 'quant_basic', 'data64', 'adstack', 'bls', 'assertion', \
        'extfunc'].
"""


def is_extension_supported(arch, ext):
    """Checks whether an extension is supported on an arch.

    Args:
        arch (taichi_python.Arch): Specified arch.
        ext (taichi_python.Extension): Specified extension.

    Returns:
        bool: Whether `ext` is supported on `arch`.
    """
    return _ti_core.is_extension_supported(arch, ext)


def reset():
    """Resets Taichi to its initial state.
    This will destroy all the allocated fields and kernels, and restore
    the runtime to its default configuration.

    Example::

        >>> a = ti.field(ti.i32, shape=())
        >>> a[None] = 1
        >>> print("before reset: ", a)
        before rest: 1
        >>>
        >>> ti.reset()
        >>> print("after reset: ", a)
        # will raise error because a is unavailable after reset.
    """
    impl.reset()
    global runtime
    runtime = impl.get_runtime()


class _EnvironmentConfigurator:
    def __init__(self, kwargs, _cfg):
        self.cfg = _cfg
        self.kwargs = kwargs
        self.keys = []

    def add(self, key, _cast=None):
        _cast = _cast or self.bool_int

        self.keys.append(key)

        # TI_OFFLINE_CACHE=   : no effect
        # TI_OFFLINE_CACHE=0  : False
        # TI_OFFLINE_CACHE=1  : True
        name = "TI_" + key.upper()
        value = os.environ.get(name, "")
        if key in self.kwargs:
            self[key] = self.kwargs[key]
            if isinstance(self.cfg, _ti_core.CompileConfig):
                _ti_core._set_compile_option_source(self.cfg, key, "init_keyword")
            if value:
                _ti_core.warn(f'Environment variable {name}={value} overridden by ti.init argument "{key}"')
            del self.kwargs[key]  # mark as recognized
        elif value:
            self[key] = _cast(value)
            if isinstance(self.cfg, _ti_core.CompileConfig):
                _ti_core._set_compile_option_source(self.cfg, key, "environment")

    def __getitem__(self, key):
        return getattr(self.cfg, key)

    def __setitem__(self, key, value):
        setattr(self.cfg, key, value)

    @staticmethod
    def bool_int(x):
        return bool(int(x))


class _SpecialConfig:
    # like CompileConfig in C++, this is the configurations that belong to other submodules
    def __init__(self):
        self.log_level = "info"
        self.gdb_trigger = False
        self.short_circuit_operators = True
        self.print_full_traceback = False
        # Opt-in development diagnostics, shared with inlined functions.
        # Zero disables collection as well as warnings; no semantic limit.
        self.unrolling_limit = 0
        self.unrolling_kernel_warning_limit = 0
        # P3.a — hard stop for a single ti.static(for ...) unroll. 0 = disabled.
        # When > 0 and a static-for would emit more than this many iterations,
        # compilation aborts with TaichiCompilationError instead of running to
        # completion (which can take tens of seconds on nested unrolls).
        self.unrolling_hard_limit = 0
        # P3.a — hard stop for the cumulative unroll iteration count within
        # a single kernel/function compile. 0 = disabled. Catches pathological
        # nested ti.static loops (e.g. 27^3 = 19683) that individually fall
        # under unrolling_hard_limit but collectively explode the IR.
        self.unrolling_kernel_hard_limit = 0
        # P3.b — hard stop for the @ti.func inline recursion depth. 0 = disabled.
        # Counts nested non-real @ti.func calls; raises when the chain would
        # inline more than this many frames deep.
        self.func_inline_depth_limit = 0
        # Experimental reuse of scalar ti.func IR within one kernel compilation.
        self.inline_ir_cache = False
        self.jit_function_library = False
        # R4.a — toggle the PyTaichi.materialize() fast path on the kernel
        # hot call path. Default ON; set to False to restore the
        # vanilla-style behavior of running the full validate/check sequence
        # on every kernel call (useful as a fallback if a user codepath ever
        # bypasses the dirty markers).
        self.materialize_fast_path = True
        # Positive runtime budget for compiled @ti.kernel specializations.
        # Stable C++ Kernel pointers make transparent Graph-safe eviction
        # unavailable, so new cache misses fail clearly at this boundary.
        self.kernel_specialization_limit = 1024


def prepare_sandbox():
    """
    Returns a temporary directory, which will be automatically deleted on exit.
    It may contain the taichi_python shared object or some misc. files.
    """
    tmp_dir = tempfile.mkdtemp(prefix="taichi-")
    atexit.register(shutil.rmtree, tmp_dir)
    print(f"[Taichi] preparing sandbox at {tmp_dir}")
    os.mkdir(os.path.join(tmp_dir, "runtime/"))
    return tmp_dir


def check_require_version(require_version):
    """
    Check if installed version meets the requirements.
    Allow to specify <major>.<minor>.<patch>.<hash>.
    <patch>.<hash> is optional. If not match, raise an exception.
    """
    # Extract version number part (i.e. toss any revision / hash parts).
    version_number_str = require_version
    for c_idx, c in enumerate(require_version):
        if not (c.isdigit() or c == "."):
            version_number_str = require_version[:c_idx]
            break
    # Get required version.
    try:
        version_number_tuple = tuple([int(n) for n in version_number_str.split(".")])
        major = version_number_tuple[0]
        minor = version_number_tuple[1]
        patch = 0
        if len(version_number_tuple) > 2:
            patch = version_number_tuple[2]
    except:
        raise Exception(
            "The require_version should be formatted following PEP 440, "
            "and inlucdes major, minor, and patch number, "
            "e.g., major.minor.patch."
        ) from None
    # Get installed version
    versions = [
        int(_ti_core.get_version_major()),
        int(_ti_core.get_version_minor()),
        int(_ti_core.get_version_patch()),
    ]
    # Match installed version and required version.
    match = major == versions[0] and (minor < versions[1] or minor == versions[1] and patch <= versions[2])

    if not match:
        raise Exception(
            f"Taichi version mismatch. Required version >= {major}.{minor}.{patch}, installed version = {_ti_core.get_version_string()}."
        )


def _commit_init_config(prepared):
    """Install a validated configuration after retiring the old runtime."""
    cfg = impl.default_cfg()
    sources = _ti_core._get_compile_option_sources(prepared)
    for key in dir(prepared):
        attribute = getattr(type(prepared), key, None)
        if not isinstance(attribute, property) or attribute.fset is None:
            # Backend-discovered properties are read-only, not init options.
            continue
        if sources.get(key) == "unspecified":
            # reset() already installed the native defaults. Assigning an
            # unspecified compiler option would falsely make it explicit.
            continue
        setattr(cfg, key, getattr(prepared, key))
        if key in sources:
            _ti_core._set_compile_option_source(cfg, key, sources[key])
    impl.get_runtime().set_default_fp(cfg.default_fp)
    impl.get_runtime().set_default_ip(cfg.default_ip)
    return cfg


def init(
    arch=None,
    default_fp=None,
    default_ip=None,
    _test_mode=False,
    enable_fallback=True,
    require_version=None,
    startup_profile=None,
    execution_mode=None,
    aot_package_paths=(),
    **kwargs,
):
    """Initializes the Taichi runtime.

    This should always be the entry point of your Taichi program. Most
    importantly, it sets the backend used throughout the program.

    Reinitialization prepares the Python configuration before replacing the
    current runtime. A failure during that preparation leaves existing data
    and compiled calls usable. Successful initialization still resets them.

    Args:
        arch: Backend to use. This is usually :const:`~taichi_forge.lang.cpu` or :const:`~taichi_forge.lang.gpu`.
        default_fp (Optional[type]): Default floating-point type.
        default_ip (Optional[type]): Default integral type.
        require_version (Optional[string]): A version string.
        execution_mode: ``jit`` (default) or ``hybrid``. Hybrid uses ordinary
            imports for discovered AOT libraries and keeps script kernels JIT
            on the same Program. Select before importing numerical libraries.
            Defaults to ``FORGE_EXECUTION_MODE`` when omitted.
        aot_package_paths: Optional definition-package search directories for
            hybrid execution; installed packages and import paths are searched
            automatically. ``ti.reset()`` retires the mixed session.
        **kwargs: Taichi provides highly customizable compilation through
            ``kwargs``, which allows for fine grained control of Taichi compiler
            behavior. Below we list some of the most frequently used ones. For a
            complete list, please check out
            https://github.com/taichi-dev/taichi/blob/master/taichi/program/compile_config.h.

            * ``cpu_max_num_threads`` (int): Sets the number of threads used by the CPU thread pool.
            * ``debug`` (bool): Enables the debug mode, under which Taichi does a few more things like boundary checks.
            * ``print_ir`` (bool): Prints the CHI IR of the Taichi kernels.
            *``offline_cache`` (bool): Enables offline cache of the compiled kernels. Default to True. When this is enabled Taichi will cache compiled kernel on your local disk to accelerate future calls.
            *``random_seed`` (int): Sets the seed of the random generator. The default is 0.
            *``startup_profile`` (bool): Enables or disables low-frequency import/init timing checkpoints. Set ``TI_STARTUP_PROFILE=1`` before import to include native loading.
    """
    if execution_mode is None:
        execution_mode = os.environ.get("FORGE_EXECUTION_MODE", "jit")
    if execution_mode not in ("jit", "hybrid"):
        raise ValueError("ti.init execution_mode must be 'jit' or 'hybrid'")
    if execution_mode == "hybrid":
        enable_fallback = False
    elif aot_package_paths:
        raise ValueError("aot_package_paths requires execution_mode='hybrid'")
    if startup_profile is not None:
        if not isinstance(startup_profile, bool):
            raise TypeError("ti.init(startup_profile=...) must be bool or None")
        configure_startup_profile(startup_profile)
    startup_profile_mark("ti_init.total.begin")
    # Check version for users every 7 days if not disabled by users.
    _version_check.start_version_check_thread()

    # FIXME(https://github.com/taichi-dev/taichi/issues/4811): save the current working directory since it may be
    # changed by the Vulkan backend initialization on OS X.
    current_dir = os.getcwd()

    # Check if installed version meets the requirements.
    if require_version is not None:
        check_require_version(require_version)

    if "default_up" in kwargs:
        raise KeyError("'default_up' is always the unsigned type of 'default_ip'. Please set 'default_ip' instead.")
    # Make a deepcopy in case these args reference to items from ti.cfg, which are
    # actually references. If no copy is made and the args are indeed references,
    # ti.reset() could override the args to their default values.
    default_fp = _deepcopy(default_fp)
    default_ip = _deepcopy(default_ip)
    kwargs = _deepcopy(kwargs)
    # Parse into an independent native configuration. Invalid options must
    # not retire the current Program, its resources or compiled kernels.
    cfg = _ti_core.CompileConfig()
    cfg.offline_cache = True  # Enable offline cache in frontend instead of C++ side
    # Shipped Python packages favor edit/run latency. Keep this frontend
    # default independent of the internal C++ CompileConfig constructor.
    cfg.compile_tier = "fast"
    _ti_core._set_compile_option_source(cfg, "compile_tier", "frontend_default")

    spec_cfg = _SpecialConfig()
    env_comp = _EnvironmentConfigurator(kwargs, cfg)
    env_spec = _EnvironmentConfigurator(kwargs, spec_cfg)
    check_out_of_bound_explicit = (
        "check_out_of_bound" in kwargs
        or bool(os.environ.get("TI_CHECK_OUT_OF_BOUND", ""))
    )
    advanced_optimization_explicit = (
        "advanced_optimization" in kwargs
        or bool(os.environ.get("TI_ADVANCED_OPTIMIZATION", ""))
    )

    # configure default_fp/ip:
    # TODO: move these stuff to _SpecialConfig too:
    env_default_fp = os.environ.get("TI_DEFAULT_FP")
    if env_default_fp:
        if default_fp is not None:
            _ti_core.warn(
                f'Environment variable TI_DEFAULT_FP={env_default_fp} overridden by ti.init argument "default_fp"'
            )
        elif env_default_fp == "32":
            default_fp = f32
        elif env_default_fp == "64":
            default_fp = f64
        elif env_default_fp is not None:
            raise ValueError(f"Invalid TI_DEFAULT_FP={env_default_fp}, should be 32 or 64")

    env_default_ip = os.environ.get("TI_DEFAULT_IP")
    if env_default_ip:
        if default_ip is not None:
            _ti_core.warn(
                f'Environment variable TI_DEFAULT_IP={env_default_ip} overridden by ti.init argument "default_ip"'
            )
        elif env_default_ip == "32":
            default_ip = i32
        elif env_default_ip == "64":
            default_ip = i64
        elif env_default_ip is not None:
            raise ValueError(f"Invalid TI_DEFAULT_IP={env_default_ip}, should be 32 or 64")

    if default_fp is not None:
        impl._validate_default_fp(default_fp)
        cfg.default_fp = default_fp
    if default_ip is not None:
        impl._validate_default_ip(default_ip)
        cfg.default_ip = default_ip
        cfg.default_up = u32 if default_ip == i32 else u64

    # submodule configurations (spec_cfg):
    env_spec.add("log_level", str)
    env_spec.add("gdb_trigger")
    env_spec.add("short_circuit_operators")
    env_spec.add("print_full_traceback")
    env_spec.add("unrolling_limit", int)
    env_spec.add("unrolling_kernel_warning_limit", int)
    env_spec.add("unrolling_hard_limit")
    env_spec.add("unrolling_kernel_hard_limit")
    env_spec.add("func_inline_depth_limit")
    env_spec.add("inline_ir_cache")
    env_spec.add("jit_function_library")
    env_spec.add("materialize_fast_path")
    env_spec.add("kernel_specialization_limit", int)

    if spec_cfg.kernel_specialization_limit <= 0:
        raise ValueError(
            "kernel_specialization_limit must be a positive integer, got "
            f"{spec_cfg.kernel_specialization_limit}"
        )

    # compiler configurations (ti.cfg):
    for key in dir(cfg):
        if key in ["arch", "default_fp", "default_ip"]:
            continue
        _cast = type(getattr(cfg, key))
        if _cast is bool:
            _cast = None
        env_comp.add(key, _cast)

    # An explicit tier selects its usual IR pipeline unless the caller also
    # selects advanced_optimization. Keyword/environment overrides retain the
    # same precedence as every other ti.init option.
    if not advanced_optimization_explicit:
        cfg.advanced_optimization = cfg.compile_tier != "fast"
        _ti_core._set_compile_option_source(cfg, "advanced_optimization", "derived")

    unexpected_keys = kwargs.keys()

    if len(unexpected_keys):
        raise KeyError(f'Unrecognized keyword argument(s) for ti.init: {", ".join(unexpected_keys)}')

    # These queries validate the remaining Python-side selections without
    # mutating the live session. Program/device creation still follows reset.
    if not _test_mode:
        _logging.is_logging_effective(spec_cfg.log_level.lower())
    env_arch = os.environ.get("TI_ARCH")
    if env_arch is not None:
        _logging.info(f"Following TI_ARCH setting up for arch={env_arch}")
        arch = _ti_core.arch_from_name(env_arch)
    cfg.arch = adaptive_arch_select(arch, enable_fallback)
    if not _test_mode:
        # This setter performs native bool conversion. Apply it only after
        # configuration preparation, but before retiring the live Program so
        # an invalid value cannot destroy its resources. reset() does not
        # change this process-wide flag.
        _ti_core.set_core_trigger_gdb_when_crash(spec_cfg.gdb_trigger)
    startup_profile_mark("ti_init.configuration_ready")

    startup_profile_mark("ti_init.reset.begin")
    reset()
    startup_profile_mark("ti_init.reset.end")
    cfg = _commit_init_config(cfg)
    _ti_core._set_check_out_of_bound_explicit(check_out_of_bound_explicit)

    # dispatch configurations that are not in ti.cfg:
    if not _test_mode:
        impl.get_runtime().short_circuit_operators = spec_cfg.short_circuit_operators
        impl.get_runtime().print_full_traceback = spec_cfg.print_full_traceback
        impl.get_runtime().unrolling_limit = spec_cfg.unrolling_limit
        impl.get_runtime().unrolling_kernel_warning_limit = spec_cfg.unrolling_kernel_warning_limit
        impl.get_runtime().unrolling_hard_limit = spec_cfg.unrolling_hard_limit
        impl.get_runtime().unrolling_kernel_hard_limit = spec_cfg.unrolling_kernel_hard_limit
        impl.get_runtime().func_inline_depth_limit = spec_cfg.func_inline_depth_limit
        impl.get_runtime().inline_ir_cache = spec_cfg.inline_ir_cache
        impl.get_runtime().jit_function_library = spec_cfg.jit_function_library
        impl.get_runtime()._materialize_fast_path = spec_cfg.materialize_fast_path
        impl.get_runtime().kernel_specialization_limit = spec_cfg.kernel_specialization_limit
        _logging.set_logging_level(spec_cfg.log_level.lower())

    startup_profile_mark("ti_init.backend_selected")
    print(f"[Taichi] Starting on arch={_ti_core.arch_name(cfg.arch)}")

    if _test_mode:
        startup_profile_mark("ti_init.total.end")
        return spec_cfg

    get_default_kernel_profiler().set_kernel_profiler_mode(cfg.kernel_profiler)

    # create a new program:
    startup_profile_mark("ti_init.program_create.begin")
    impl.get_runtime().create_program()
    startup_profile_mark("ti_init.program_create.end")

    _logging.trace("Materializing runtime...")
    startup_profile_mark("ti_init.runtime_materialize.begin")
    impl.get_runtime().prog.materialize_runtime()
    startup_profile_mark("ti_init.runtime_materialize.end")
    algorithms_module = sys.modules.get("taichi_forge.algorithms._algorithms")
    if algorithms_module is not None and hasattr(
        algorithms_module, "initialize_native_primitive_dispatch"
    ):
        startup_profile_mark("ti_init.primitive_capabilities.begin")
        algorithms_module.initialize_native_primitive_dispatch(impl.get_runtime().prog)
        startup_profile_mark("ti_init.primitive_capabilities.end")

    impl._root_fb = _snode.FieldsBuilder()

    if cfg.debug:
        impl.get_runtime()._register_signal_handlers()

    # Recover the current working directory (https://github.com/taichi-dev/taichi/issues/4811)
    os.chdir(current_dir)
    if execution_mode == "hybrid":
        from taichi_forge_runtime import ExecutionSession

        session = ExecutionSession(mode="hybrid", arch=_ti_core.arch_name(cfg.arch), package_paths=aot_package_paths)
        try:
            session.__enter__()
        except BaseException:
            session.close()
            reset()
            raise
        impl.get_runtime()._package_execution_session = session
    startup_profile_mark("ti_init.total.end")
    return None


def no_activate(*args):
    """Deactivates a SNode pointer."""
    assert isinstance(get_runtime().compiling_callable, _ti_core.Kernel)
    for v in args:
        get_runtime().compiling_callable.no_activate(v._snode.ptr)


def block_local(*args):
    """Hints Taichi to cache the fields and to enable the BLS optimization.

    Please visit https://docs.taichi-lang.org/docs/performance
    for how BLS is used.

    Args:
        *args (List[Field]): A list of sparse Taichi fields.
    """
    if impl.current_cfg().opt_level == 0:
        _logging.warn("""opt_level = 1 is enforced to enable bls analysis.""")
        impl.current_cfg().opt_level = 1
    for a in args:
        for v in a._get_field_members():
            get_runtime().compiling_callable.ast_builder().insert_snode_access_flag(
                _ti_core.SNodeAccessFlag.block_local, v.ptr
            )


def mesh_local(*args):
    """Hints the compiler to cache the mesh attributes
    and to enable the mesh BLS optimization,
    only available for backends supporting `ti.extension.mesh` and to use with mesh-for loop.

    Related to https://github.com/taichi-dev/taichi/issues/3608

    Args:
        *args (List[Attribute]): A list of mesh attributes or fields accessed as attributes.

    Examples::

        # instantiate model
        mesh_builder = ti.Mesh.tri()
        mesh_builder.verts.place({
            'x' : ti.f32,
            'y' : ti.f32
        })
        model = mesh_builder.build(meta)

        @ti.kernel
        def foo():
            # hint the compiler to cache mesh vertex attribute `x` and `y`.
            ti.mesh_local(model.verts.x, model.verts.y)
            for v0 in model.verts: # mesh-for loop
                for v1 in v0.verts:
                    v0.x += v1.y
    """
    for a in args:
        for v in a._get_field_members():
            get_runtime().compiling_callable.ast_builder().insert_snode_access_flag(
                _ti_core.SNodeAccessFlag.mesh_local, v.ptr
            )


def cache_read_only(*args):
    for a in args:
        for v in a._get_field_members():
            get_runtime().compiling_callable.ast_builder().insert_snode_access_flag(
                _ti_core.SNodeAccessFlag.read_only, v.ptr
            )


def assume_in_range(val, base, low, high):
    """Hints the compiler that a value is between a specified range,
    for the compiler to perform scatchpad optimization, and return the
    value untouched.

    The assumed range is `[base + low, base + high)`.

    Args:

        val (Number): The input value.
        base (Number): The base point for the range interval.
        low (Number): The lower offset relative to `base` (included).
        high (Number): The higher offset relative to `base` (excluded).

    Returns:
        Return the input `value` untouched.

    Example::

        >>> # hint the compiler that x is in range [8, 12).
        >>> x = ti.assume_in_range(x, 10, -2, 2)
        >>> x
        10
    """
    return _ti_core.expr_assume_in_range(
        Expr(val).ptr, Expr(base).ptr, low, high, _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    )


def loop_unique(val, covers=None):
    if covers is None:
        covers = []
    if not isinstance(covers, (list, tuple)):
        covers = [covers]
    covers = [x.snode.ptr if isinstance(x, Expr) else x.ptr for x in covers]
    return _ti_core.expr_loop_unique(
        Expr(val).ptr, covers, _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    )


def _parallelize(v):
    """Sets the number of threads to use on CPU."""
    get_runtime().compiling_callable.ast_builder().parallelize(v)
    if v == 1:
        get_runtime().compiling_callable.ast_builder().strictly_serialize()


def _serialize():
    """Sets the number of threads to 1."""
    _parallelize(1)


def _block_dim(dim):
    """Set the number of threads in a block to `dim`."""
    from taichi_forge.lang._local_tensor import extent, is_model_value

    if isinstance(dim, Expr):
        deployment = getattr(get_runtime().current_kernel, "_deployment_context", None)
        if deployment is None or not is_model_value(dim) or extent(dim) is None:
            raise ValueError("A runtime block size requires an immutable AOT model expression")
        deployment.model_blocks.add(extent(dim))
        get_runtime().compiling_callable.ast_builder().model_block_dim(dim.ptr)
        return
    get_runtime().compiling_callable.ast_builder().block_dim(dim)


def _block_dim_adaptive(block_dim_adaptive):
    """Diagnose the legacy no-op without mutating global compilation state."""
    _logging.warn(
        "loop_config(block_dim_adaptive=False) has no effect and is deprecated. "
        "Use parallelize/serialize for CPU worker control or block_dim for GPU blocks."
    )


def _bit_vectorize():
    """Enable bit vectorization of struct fors on quant_arrays."""
    get_runtime().compiling_callable.ast_builder().bit_vectorize()


def loop_config(
    *,
    block_dim=None,
    serialize=False,
    parallelize=None,
    block_dim_adaptive=True,
    bit_vectorize=False,
):
    """Sets directives for the next loop

    Args:
        block_dim (int): The number of threads in a block on GPU
        serialize (bool): Whether to let the for loop execute serially, `serialize=True` equals to `parallelize=1`
        parallelize (int): The number of threads to use on CPU
        block_dim_adaptive (bool): Legacy no-op; passing False emits a compile-time deprecation warning.
        bit_vectorize (bool): Whether to enable bit vectorization of struct fors on quant_arrays.

    Examples::

        @ti.kernel
        def break_in_serial_for() -> ti.i32:
            a = 0
            ti.loop_config(serialize=True)
            for i in range(100):  # This loop runs serially
                a += i
                if i == 10:
                    break
            return a

        break_in_serial_for()  # returns 55

        n = 128
        val = ti.field(ti.i32, shape=n)
        @ti.kernel
        def fill():
            ti.loop_config(parallelize=8, block_dim=16)
            # If the kernel is run on the CPU backend, 8 threads will be used to run it
            # If the kernel is run on the CUDA backend, each block will have 16 threads.
            for i in range(n):
                val[i] = i

        u1 = ti.types.quant.int(bits=1, signed=False)
        x = ti.field(dtype=u1)
        y = ti.field(dtype=u1)
        cell = ti.root.dense(ti.ij, (128, 4))
        cell.quant_array(ti.j, 32).place(x)
        cell.quant_array(ti.j, 32).place(y)
        @ti.kernel
        def copy():
            ti.loop_config(bit_vectorize=True)
            # 32 bits, instead of 1 bit, will be copied at a time
            for i, j in x:
                y[i, j] = x[i, j]
    """
    if block_dim is not None:
        _block_dim(block_dim)

    if serialize:
        _parallelize(1)
    elif parallelize is not None:
        _parallelize(parallelize)

    if not block_dim_adaptive:
        _block_dim_adaptive(block_dim_adaptive)

    if bit_vectorize:
        _bit_vectorize()


def global_thread_idx():
    """Returns the global thread id of this running thread,
    only available for cpu and cuda backends.

    For cpu backends this is equal to the cpu thread id,
    For cuda backends this is equal to `block_id * block_dim + thread_id`.

    Example::

        >>> f = ti.field(ti.f32, shape=(16, 16))
        >>> @ti.kernel
        >>> def test():
        >>>     for i in ti.grouped(f):
        >>>         print(ti.global_thread_idx())
        >>>
        test()
    """
    return impl.get_runtime().compiling_callable.ast_builder().insert_thread_idx_expr()


def mesh_patch_idx():
    """Returns the internal mesh patch id of this running thread,
    only available for backends supporting `ti.extension.mesh` and to use within mesh-for loop.

    Related to https://github.com/taichi-dev/taichi/issues/3608
    """
    return (
        impl.get_runtime()
        .compiling_callable.ast_builder()
        .insert_patch_idx_expr(_ti_core.DebugInfo(impl.get_runtime().get_current_src_info()))
    )


def is_arch_supported(arch):
    """Checks whether an arch is supported on the machine.

    Args:
        arch (taichi_python.Arch): Specified arch.

    Returns:
        bool: Whether `arch` is supported on the machine.
    """

    arch_table = {
        cuda: _ti_core.with_cuda,
        amdgpu: _ti_core.with_amdgpu,
        metal: _ti_core.with_metal,
        opengl: functools.partial(_ti_core.with_opengl, False),
        gles: functools.partial(_ti_core.with_opengl, True),
        vulkan: _ti_core.with_vulkan,
        dx11: _ti_core.with_dx11,
        dx12: _ti_core.with_dx12,
        cpu: lambda: True,
    }
    with_arch = arch_table.get(arch, lambda: False)
    try:
        return with_arch()
    except Exception as e:
        arch = _ti_core.arch_name(arch)
        _ti_core.warn(
            f"{e.__class__.__name__}: '{e}' occurred when detecting "
            f"{arch}, consider adding `TI_ENABLE_{arch.upper()}=0` "
            f" to environment variables to suppress this warning message."
        )
        return False


def adaptive_arch_select(arch, enable_fallback):
    if arch is None:
        return cpu
    if not isinstance(arch, (list, tuple)):
        arch = [arch]
    failures = []
    for a in arch:
        if a == vulkan and not enable_fallback:
            try:
                _ti_core.check_vulkan()
            except RuntimeError as error:
                failures.append(f"Vulkan: {error}")
                continue
            return a
        if is_arch_supported(a):
            return a
    if not enable_fallback:
        detail = " (" + "; ".join(failures) + ")" if failures else ""
        raise RuntimeError(f"Arch={arch} is not supported{detail}")
    _logging.warn(f"Arch={arch} is not supported, falling back to CPU")
    return cpu


def get_host_arch_list():
    return [_ti_core.host_arch()]


def _normalize_compile_kernel_task(item):
    if isinstance(item, tuple):
        if len(item) == 0:
            raise TypeError("compile_kernels: empty kernel task")
        if len(item) > 3:
            raise TypeError("compile_kernels: task must be kernel, (kernel, args), or (kernel, args, kwargs)")
        kernel_obj = item[0]
        args = item[1] if len(item) >= 2 else ()
        kwargs = item[2] if len(item) == 3 else {}
    else:
        kernel_obj = item
        args = ()
        kwargs = {}

    if args is None:
        args = ()
    elif isinstance(args, tuple):
        pass
    elif isinstance(args, list):
        args = tuple(args)
    else:
        args = (args,)
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise TypeError("compile_kernels: kwargs must be a dict")

    if hasattr(kernel_obj, "_kernel_owner") and hasattr(kernel_obj, "_primal"):
        if not getattr(kernel_obj, "_is_staticmethod", False):
            args = (kernel_obj._kernel_owner,) + tuple(args)
        kernel_obj = kernel_obj._primal
    elif hasattr(kernel_obj, "_primal") and not hasattr(kernel_obj, "ensure_compiled"):
        kernel_obj = kernel_obj._primal
    if not hasattr(kernel_obj, "ensure_compiled"):
        raise TypeError(f"compile_kernels: expected a Taichi kernel, got {type(kernel_obj).__name__}")

    if kwargs:
        from taichi_forge.lang.kernel_impl import _process_args  # pylint: disable=import-outside-toplevel

        args = tuple(_process_args(kernel_obj, tuple(args), kwargs))
    else:
        args = tuple(args)
    return kernel_obj, args


def compile_kernels(kernels):
    """Precompile a batch of kernels without launching them.

    Each task is either ``kernel``, ``(kernel, args)``, or
    ``(kernel, args, kwargs)``. The Python frontend still materializes each
    specialization on the calling thread because AST transformation mutates
    frontend runtime state. The backend compile submission is batched through
    ``Program.compile_kernels`` and can use backend worker threads when the
    active C++ runtime supports them.

    Returns the number of kernel specializations submitted.
    """
    from taichi_forge.lang import impl as _impl

    specs = []
    for item in kernels:
        kernel_obj, args = _normalize_compile_kernel_task(item)
        name = getattr(getattr(kernel_obj, "func", None), "__name__", type(kernel_obj).__name__)
        with python_compile_profile_event(f"python.parallel_compile.materialize:{name}"):
            key = kernel_obj.ensure_compiled(*args)
            specs.append(kernel_obj.compiled_kernels[key])

    if not specs:
        return 0

    prog = _impl.get_runtime().prog
    with python_compile_profile_event("python.parallel_compile.submit"):
        prog.compile_kernels(prog.config(), specs)
    return len(specs)


def parallel_compile(kernels):
    """Alias for :func:`compile_kernels` matching the D4 planning name."""
    return compile_kernels(kernels)


__all__ = [
    "i",
    "ij",
    "ijk",
    "ijkl",
    "ijl",
    "ik",
    "ikl",
    "il",
    "j",
    "jk",
    "jkl",
    "jl",
    "k",
    "kl",
    "l",
    "x86_64",
    "x64",
    "dx11",
    "dx12",
    "arm64",
    "cpu",
    "cuda",
    "amdgpu",
    "gles",
    "gpu",
    "metal",
    "opengl",
    "vulkan",
    "extension",
    "loop_config",
    "global_thread_idx",
    "assume_in_range",
    "block_local",
    "cache_read_only",
    "init",
    "mesh_local",
    "no_activate",
    "reset",
    "mesh_patch_idx",
    "compile_kernels",
    "parallel_compile",
]
