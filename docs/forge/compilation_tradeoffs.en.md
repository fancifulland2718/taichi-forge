# Compilation and Advanced-Optimization Trade-offs

[中文](compilation_tradeoffs.zh.md)

> Scope: current source documentation. Check [version and installation guidance](index.en.md#versions-and-installation) for your installed release.

The CPU O1 policy, nested reverse-AD cleanup and CPU/CUDA scalar-shaped Matrix
assignment changes below, including the Vulkan pre-AD preparation, are
[pending source fixes F070-3–F070-6](pending_fixes.en.md),
not behavior included in the published 0.7.0 packages.

This guide explains how to shorten Taichi Forge cold compilation without
quietly trading away production throughput, numerical confidence, or
autodiff coverage. It complements the [compile and cache guide](cache_compile.en.md),
which focuses on reuse, and [Forge options](forge_options.en.md), which is the
canonical option inventory.

## Fast compilation by default, runtime optimization on demand

Python `ti.init()` defaults to `compile_tier="fast"` and
`advanced_optimization=False`. The default balances time to first result with
the cost of running the compiled kernel. For example, CPU `fast` keeps LLVM O1.
When evaluating a pass for the default, measure a short run, a workload that
frequently creates new specializations, and a workload that reuses the same
specialization enough to benefit. If the gain requires many calls to recover
the compilation cost, applications can opt in for those workloads. The fastest
execution tier depends on the kernel and backend.

| Workload need | Initialization | Reason to choose it |
| --- | --- | --- |
| Development, short tasks, frequent new specializations | `ti.init(arch=ti.cuda)` | Keep the default `fast` policy to control cold compilation cost |
| Repeated simulation or rendering | `ti.init(arch=ti.cuda, compile_tier="balanced")` | Enable advanced IR optimization and retain configured backend levels; compare actual execution time |
| Hotspots with measured gains beyond `balanced` | `ti.init(arch=ti.cuda, compile_tier="full")` | Also allow advanced global simplification to reach a fixed point; explicit options remain in force |
| Advanced IR while retaining the fast backend policy | `ti.init(arch=ti.cuda, compile_tier="fast", advanced_optimization=True)` | Evaluate high-level optimization separately from backend optimization levels |

The same initialization options work with `ti.cpu` and `ti.vulkan`; measure each
backend separately. Select one configuration per launch, before creating fields
and compiling kernels. `advanced_optimization=True` is a supported independent
switch. Combined with `fast`, it retains fast LLVM levels and skips the external
SPIR-V optimizer on Vulkan, so it is not equivalent to `balanced`. An explicit
`advanced_optimization=False` remains effective with `balanced` or `full`.

All tiers, including the default `fast`, use the device's native Vulkan buffer
atomic min/max for `f32` when available. On devices with subgroup arithmetic
that need a software atomic, Forge can combine updates to one scalar field
within each subgroup. This applies to a fixed range of at least 65,536
iterations and a workgroup of at least 32 threads, when the atomic is
unconditional, its old value is unused, and the task has no other atomic or
access to the target. It needs one dispatch and no temporary buffer.
Exceptional inputs or destinations use the per-lane operation, preserving the
device's handling of signed zeros, subnormals, infinities and NaNs.

In the current CPU backend, `full` with advanced IR optimization also hoists
top-level scalar arguments passed by value out of inner loops. This lets the
compiler move dependent invariant expressions, such as the sine and cosine of
a viewing angle, out of a ray-marching loop. Each kernel invocation uses its
own argument values. Global memory caching has a separate
`cache_loop_invariant_global_vars` option.

Advanced optimization does **not necessarily increase total compilation time**.
LICM, CSE, CFG and algebraic simplification cost time, but smaller IR can reduce
later LLVM, code generation and driver work. The current pipeline avoids repeated
scans and bounds the global simplification batches in `balanced`. Older overhead
estimates may no longer apply; small kernels also do not establish the cost of
large static expansions. `full` permits more optimization work without promising
a runtime improvement over `balanced`.

Measure cold compilation, first execution and complete steady steps with the
runtime profiler disabled. Check state, gradients and application error bounds
after changing configuration: floating-point evaluation and atomic accumulation
order can change. If extra compilation cost is ΔC and time saved per step is ΔT,
both positive, break-even is approximately ΔC / ΔT steps. Offline caching can
avoid subsequent compilation for matching configurations, but not the first
cache miss. `ti.compile_profile()` exports stage timings; parent and child events
overlap and must not all be added together.

Benchmark reports should distinguish default and explicitly tuned configurations
and record their options. A default comparison does not establish the best
runtime available from every configuration. See below for per-kernel inheritance.

## Recommended decision order

Use this order for production work:

1. Preserve correctness, memory safety, and backend consistency.
2. Preserve steady-state throughput and latency that matter to the workload.
3. Reduce cold compilation with cache reuse, precompilation, and local tiering.
4. Disable broad optimization only as a measured diagnostic or an explicitly
   validated deployment profile.

Do not compare only first-launch wall time. A setting that saves 30 seconds
once but slows a long simulation by 10 percent is usually a loss; the same
setting can be a win for a short CLI tool or an interactive edit-run loop.

## The controls are not interchangeable

| Control | Scope | Main benefit | Main cost or risk |
| --- | --- | --- | --- |
| `offline_cache=True` | Matching backend and compile configuration | Avoids recompiling unchanged artifacts in later processes | First run still compiles; changed source, shape, layout, backend, or keyed configuration causes a miss |
| `ti.compile_kernels(...)` | Selected specializations | Moves compilation before the hot loop | Does not make compilation cheaper; requires representative arguments |
| `compile_tier='fast'` | Python `ti.init()` default, or one kernel through `@ti.kernel(opt_level='fast')` | Uses LLVM O1 on CPU to retain basic runtime optimization, an O1 safety floor on CUDA/AMDGPU, and skips SPIR-V optimization | Can reduce kernel throughput and change floating-point rounding; benchmark the steady workload |
| `compile_tier='balanced'` | Explicit Program or per-kernel selection | Production-oriented compromise; LLVM/SPIR-V retain their configured optimization levels | Adds optimization work; total compilation time also depends on the smaller downstream IR |
| `compile_tier='full'` | Program or selected kernels | Lets Forge global IR simplification run to fixed point when the default cap is unchanged | May add compile time without a runtime gain; use for measured hotspots |
| `advanced_optimization=False` | Broad Taichi IR pipeline | Can dramatically shorten pathological IR simplification and helps isolate optimizer failures | Disables the general advanced pipeline; basic simplification, bounded preparation for nested reverse AD, and fast LLVM local CSE remain |
| `debug=True` and bounds/AD validation | Program | Better diagnostics and safety checks | Changes generated code and runtime cost; keep separate debug and release measurements |
| `kernel_profiler=True` | Runtime measurement | Attributes device time to kernels | Profiling can add synchronization or instrumentation overhead; do not use profiler-on numbers as release latency without qualification |

`compile_tier`, `advanced_optimization`, debug state, backend optimizer levels,
and other code-generating options are included in Forge offline-cache identity.
Changing them should compile or load a separate artifact rather than reuse an
incompatible one.

CPU `fast` now uses O1 instead of O0. This adds some cold compilation work
to remove repeated address and aggregate operations from simulation loops;
it does not enable advanced Taichi IR optimization. To diagnose LLVM O0
explicitly, use `compile_tier='balanced', advanced_optimization=False,
llvm_opt_level=0`. Old offline-cache entries are invalidated by the compiler
schema change. CUDA, AMDGPU and SPIR-V optimization levels are unchanged.

O1 trades compilation work for runtime optimization; it does not make every
kernel faster. Measure representative improvements and regressions, cold JIT,
and actual application duration. The explicit O0 configuration above remains
available for diagnosis.

With advanced IR optimization disabled, nested reverse-mode loops containing
local variables still receive one local CFG dataflow cleanup and algebraic
simplification before differentiation. This avoids turning redundant control
state into AD stack operations. On Vulkan, this preparation also runs one
advanced simplification batch before differentiation, combining conditional
field reads before they become separate gradient atomic updates. The number of
global pass batches is capped at one; existing AD memory guards and `fast_math` remain
in force. `cfg_optimization=False` disables this preparation. Primal kernels,
forward mode and non-nested loops do not take this path; later lowering keeps
the requested tier. CPU/CUDA retain local-only CFG cleanup. The additional
Vulkan preparation can cost compilation time and does not promise a speedup
for every AD workload. Its cache-schema update invalidates earlier artifacts.

On CPU/CUDA outside AD recording, assigning a standalone Python `ti.Matrix` value to a
zero-dimensional homogeneous f32/f64 matrix field (`field[None] = value`)
reuses array transfer instead of retaining one scalar writer kernel per
component. Mixed dtypes, host-access aliases and AD contexts retain the
element-wise path. Vulkan also retains scalar assignment: the measured bulk
path increased host memory despite reducing compilation artifacts.
Large matrices still incur static expansion; this change
reduces artifacts from whole-value host assignment, without changing matrix
arithmetic inside simulation kernels.

For CUDA and AMDGPU, the effective kernel LLVM level and fast-math setting now
travel with the compiled module through cloning, offline caching and delayed
JIT registration. A kernel's `opt_level='fast'` or `'full'` therefore reaches the
GPU LLVM optimizer instead of being replaced by the Program tier. The kernel
tier still inherits the Program's `advanced_optimization` choice; it does not
independently turn that Boolean on. CUDA artifact-level regression checks cover
both Program tiers and cache reload; AMDGPU execution needs separate hardware
validation. Existing cache entries are invalidated by the compiler schema change.

Advanced load/address reuse respects opaque-call and sparse-lifetime barriers;
CFG optimization
conservatively retains accesses whose memory effects it cannot model.

Whole-kernel CSE rewrites indexed direct users and batches statement removal.
This reduces optimizer work without disabling the pass or adding kernel-size
cutoffs. Default tiers remain unchanged.

SPIR-V redundancy elimination keeps values along the active dominator path,
with scope rollback, instead of copying an accumulated map for every block.
It retains the existing elimination rules and optimization-level selection.

CFG store/load forwarding indexes scalar local definitions by address instead
of repeatedly scanning entire blocks and incoming definitions. Control-flow
joins, visibility and unknown definitions still govern forwarding; matrix and
global accesses keep their alias checks. The incoming-definition directory is
shared across the CFG; each node filters only the addresses it queries against
its reaching-definition bitset. Definition order and rewritten operands remain
visible to forwarding. No size limit or pass bypass is added.

CFG dataflow kill analysis groups direct local tensor components by their
owning allocation. A component query checks only that allocation's candidates,
retaining the original alias predicate for constant and dynamic offsets.
Whole-tensor overlap is not treated as definite equality; nested and nonlocal
pointers keep the existing fallback. This reduces unrelated address comparisons
without limiting program size or changing the optimization tiers.

In the current Taichi Forge source, `debug=True` enables bounds checks only
when `check_out_of_bound` was not explicitly selected. Passing
`check_out_of_bound=False`, or setting `TI_CHECK_OUT_OF_BOUND=0`, isolates the
bounds-check cost while retaining the other debug behavior. This is a targeted
diagnostic or application-contract control, not a general production tuning
default: an invalid index is backend-undefined once the check is disabled.

## Nested static loops

Nested `ti.static` loops still expand during the fast tier. An `8 x 8` loop is
supported normally; compile cost also depends on the body and further nesting.
AST lowering, constant folding and atomic demotion batch their IR replacements
to avoid repeated block scans. Expansion itself and downstream code generation
still cost time proportional to the generated program, or more in other passes.

The frontend also reuses formatted source snippets when expansion revisits a
source position, including across copies of an inlined function template. The
cache belongs to that source template and keeps text rather than AST nodes or
specialization values. Error locations and carets retain their original format.
This saves diagnostic formatting work without changing the generated program.

`unrolling_limit` and `unrolling_kernel_warning_limit` are opt-in development
diagnostics, both defaulting to `0`. Default compilation creates no expansion
diagnostic collector or its counters. To inspect expansion during development,
use, for example, `ti.init(unrolling_limit=32, unrolling_kernel_warning_limit=1024)`.
The cumulative source-statement count is shared across inlined functions in a materialization.
It counts visited statements, so static breaks and skipped branches do not
contribute hypothetical iterations. The warning names the callable and source
location and never changes loop semantics. It is an estimate, not native IR size
or a performance verdict. Both opt-in hard limits remain `0` by default.

## Where `real_func` fits

Keep `@ti.func` as the normal helper for portable CPU/CUDA/Vulkan code and
autodiff. Use `@ti.real_func` explicitly for LLVM workloads that need runtime
recursion or repeatedly expand a substantial, shared function body. The
[original proposal](https://github.com/taichi-dev/taichi/issues/602) addressed
IR duplication and recursion. Faster AST visits and IR rewrites reduce the
cost of expansion, but do not remove either need.

Forge caches a real function's frontend and Taichi IR by specialization and
compile tier within a Program, rebuilding them after `ti.reset()`. JIT and AOT
now share the LLVM function-unit cache: compatible, task-independent functions
can reuse serialized bitcode across calling modules. Direct SNode relocations,
recursive closures and task-local dependencies retain ordinary emission.
Each final kernel is self-contained and still undergoes backend optimization;
this does not compile machine code only once across all kernels. Static loops inside the function
still expand, and distinct `ti.template()` arguments still specialize it.
Graph replay reduces repeated kernel submission work and complements this
within-kernel function boundary.

CPU and CUDA use LLVM. Vulkan supports explicit `@ti.real_func` calls with
values and whole ndarrays, nested calls, compatible tail and mutual
recursion, and selected integer reductions. See [Vulkan device packages](aot_deployment_profiles.en.md#vulkan-device-packages)
for model-sized workgroup arrays and their restrictions. Gradient kernels
reject real functions. Function bodies execute serially within
each calling thread, and device calls, argument buffers and recursion stacks
can increase runtime cost. A small pure-scalar or recursion check does not
qualify Field or ndarray argument paths. The CUDA template-Field root-binding
bug has been fixed. Regression coverage
includes nested/recursive calls, return values, separate Field trees and Graph
replay with dependency retirement. Validate the actual argument forms and
lifetime patterns before adopting this route.

Leave `auto_real_function=False`. Its promotion is one-way and based on
cumulative frontend expansion time. Check the effect on the actual workload
before enabling it. Measure explicit
`real_func` changes with cold precompilation, first launch, and warm completed
work separately; use `@ti.func` for small helpers unless evidence favors a change.

### Optional late-inlined JIT function units

Further JIT/AOT work is limited to [protocol comparison and convergence](../design/jit_aot_protocol.en.md).
Request, function, artifact and consumption semantics are aligned in meaning; caches,
storage and lifetimes remain independent. Full implementation unification is deferred.

`ti.init(jit_function_library=True)` (or `TI_JIT_FUNCTION_LIBRARY=1`) opts into
the package builder's existing typed function boundaries for ordinary `@ti.func`.
The default is `False`. CPU/CUDA/Vulkan non-AD compilation can lower an eligible
body once per kernel specialization, then compose it with callers. CPU/CUDA
inline during LLVM optimization. Vulkan emits one typed SPIR-V function body per
task module, references it with `OpFunctionCall`, and supplies an inline hint to
the SPIR-V optimizer or driver. It does not change the original decorator
or enable the one-way `auto_real_function` policy.

This first scope includes typed returns and unannotated terminal returns of
scalar/vector/matrix value parameters. Value arguments retain private-copy
semantics. Extraction requires a per-thread call context and known numerical
dependencies; unknown Python callbacks, attribute-read effects, unsupported
return inference and kernel-root parallel helpers retain ordinary expansion.
AD and other backends retain that path. Vulkan shared boundaries support scalar
and fixed vector/matrix values, tuple returns and template-bound fields/owners.
Array/reference parameters stay inline; this does not expand explicit
`real_func` support on Vulkan. Eligibility is evaluated during
compilation, with no new check or dispatch on warm calls. Compile profiling is
optional; `function_body_emit` and `function_unit_reuse` distinguish LLVM body
generation from imported units; `cpp.compile.spirv.function_body_emit` records
Vulkan function body emission.

Reusable LLVM units are owned by the Program. Vulkan currently shares within
one task module, without a cross-module SPIR-V code cache. Neither path creates
a new disk cache or a JIT TCM package. Cross-kernel frontend sharing and general SNode relocation are not
provided. Late inlining can still increase final code size, and truly different
static arguments/types still specialize. Compare cold compilation plus first
completed call, warm completed work and memory on the actual workload before
enabling it broadly.

## When to use `advanced_optimization=False`

Taichi's official settings guide says that disabling advanced optimization can
save compile time and reduce possible errors. Its debugging guide also
recommends the switch to determine whether an optimizer caused a compilation
failure. Forge's Python default `fast` also uses this setting for a smaller
compilation budget; runtime performance is not guaranteed to stay the same:

- Use it to isolate a compiler crash, invalid IR, or an extreme cold-compile
  outlier.
- It can be a valid deployment profile for kernels that are cold, serial,
  launch-bound, or dominated by I/O, after measurement.
- For long-running solvers, renderers, sparse traversal or reductions, compare
  with advanced optimization enabled on the target backend instead of assuming
  the default has the best runtime performance.
- Re-run numerical and gradient checks. Removing optimization should preserve
  language semantics, but different instruction selection and floating-point
  reassociation opportunities can change rounding and tolerance requirements.

## Select a tier for individual hotspots

Start with the Python default `fast`, then select a stronger tier for kernels
whose measured runtime improvement justifies the additional compilation:

```python
import taichi_forge as ti

ti.init(arch=ti.cuda, compile_tier='fast', offline_cache=True)

@ti.kernel(opt_level='fast')
def import_once(dst: ti.types.ndarray()):
    for i in dst:
        dst[i] = 0

@ti.kernel(opt_level='full')
def long_running_solver_step():
    # Use full only after a representative benchmark proves a runtime win.
    pass
```

Per-kernel tiers have separate cache identities. They are preferable when a
few very large specializations dominate startup but the main timestep still
benefits from optimized code.

Here, `opt_level='full'` still inherits the Program's
`advanced_optimization=False`; it does not enable advanced IR on its own. Enable
that switch in `ti.init()`, or initialize with `balanced/full`, when advanced IR
is needed. The switch is Program-wide: a per-kernel tier cannot turn it on or off
locally. The example only demonstrates tier overrides.

## Other compile settings

- `num_compile_threads` controls the outer precompile worker budget.
  Oversubscribing LLVM and SPIR-V workers can make wall time worse and increase
  peak RAM; begin near the physical-core count and measure.
- `compile_dag_scheduler=True` prevents nested compile pools from multiplying
  each other during batched compilation. Keep it enabled unless diagnosing the
  scheduler itself.
- `spirv_parallel_codegen=True` changes scheduling, not intended results. Test
  peak host memory as well as wall time.
- Keep application-level Vulkan optimization control on `compile_tier`.
  `spv_opt_level` is rejected, while `external_optimization_level` is a raw
  implementation field and should not be exposed by an engine.
- Leave compiler implementation fields at defaults. They are not supported
  application tuning APIs; see the [configuration migration notes](forge_options.en.md#29-retired-compatibility-only-and-validation-only-settings).
- Remove retired/no-op settings such as `use_fused_passes`,
  `vulkan_listgen_lite_barrier`, and `vulkan_launch_buffer_pool` from
  application configuration instead of carrying version-specific branches.
- `ti.init()` defaults to `fast_math=False` on CPU to support reference computations with a fixed traversal order.
  GPU defaults are unchanged. Explicit `fast_math` takes precedence over
  `TI_FAST_MATH`, and both override the device default. This setting neither
  orders concurrent atomic additions nor guarantees bitwise equality across
  devices or compiler versions.
- `fast_math=True` may use faster floating-point transformations. Disable it
  when strict IEEE behavior, exceptional values, or tight cross-backend
  agreement is more important than throughput.
- Prefer expansion warnings when diagnosing compile-time growth. Unroll and
  inline hard limits are opt-in and disabled by default; an explicitly selected
  limit fails clearly rather than silently changing the algorithm.

## Graph replay

Graph replay has backend-specific capacity, lifetime, failure-recovery,
diagnostic, and memory policies. In particular, Vulkan uses bounded in-flight replay storage, while CUDA distinguishes structural capture rejection from
transient failures and context-fatal errors.

These policies and the public `Graph.execution_stats()`
schema are maintained in
[Graph runtime and optimization](graph_runtime_optimization.en.md). Keeping
the details there avoids making this general compilation guide a second,
potentially divergent graph specification.
Dense Field-specific compile scaling, prewarming, and static-binding trade-offs
are in [Dense Field Graph](dense_field_graph.en.md).

## Numerical and autodiff validation

For each deployment profile, choose relevant checks for the backends and features you use:

- Primal outputs on the deployed backends against a trusted reference with stated
  absolute and relative tolerances;
- long-horizon drift, invariants, NaN/Inf behavior, and deterministic seeds;
- reverse- and forward-mode gradients used by the application, including
  finite-difference checks around non-smooth cases;
- the explicit primal-only Graph boundary: active Tape/FwdMode must fail
  clearly, while manually dispatched grad-kernel Graphs run outside AD;
- sparse activation/deactivation, atomics, reductions, and graph replay;
- release settings separately from `debug=True` or profiler-enabled settings.

An optimizer setting is not an application-level synchronization mechanism.
Async simulation/rendering still needs snapshot, slot, fence, or another clear
producer-consumer ownership protocol.

### Check the stored bits before testing subnormal arithmetic

After initializing the target backend, compare the two input paths using NumPy as `np`.

```python
x = ti.ndarray(ti.f32, 1)
x[0] = 2.0**-130
print(x.to_numpy().view(np.uint32)[0])
x.from_numpy(np.array([1 << 19], np.uint32).view(np.float32))
print(x.to_numpy().view(np.uint32)[0])
```

Both lines should print 524288 (`0x00080000`) on the CPU, CUDA and Vulkan
configurations tested. The first line used to print 0. With host flush-to-zero
enabled, narrowing from `f64` to `f32` in `Ndarray::write_float` lost the value
before transfer. For magnitudes below the smallest normal `f32`, scalar stores
now round in units of `2**-149` and preserve the sign bit. They cannot recover
a value already flushed to zero by the caller.

Keep the raw upload as an independent control when testing numerical guards.
Even with `fast_math` disabled, multiplication can still flush a subnormal
to zero after a bit-preserving store.

## Measurement protocol

Use fresh processes for cold samples and separate warm processes or iterations
for runtime samples. Record source revision, wheel revision, backend, GPU/CPU,
driver, compile settings, cache state, dimensions, and specialization count.
Report median and p95 rather than one best run. Validate outputs before
accepting a speedup.

The Taichi community has repeatedly shown why workload structure matters:
dynamic indexing reduced one unrolled FEM compile example from 70 seconds to
2.5 seconds, while runtime discussions show that scheduling and block shape
can dominate backend comparisons. Restructuring pathological static unrolling
or specialization is often a better fix than globally weakening optimization.

References:

- [Taichi global settings](https://docs.taichi-lang.org/docs/global_settings)
- [Taichi debugging guide](https://docs.taichi-lang.org/docs/debugging)
- [Taichi v0.9.0 discussion: dynamic indexing and compile time](https://github.com/taichi-dev/taichi/discussions/4362)
- [Taichi issue 8526: runtime measurement and scheduling discussion](https://github.com/taichi-dev/taichi/issues/8526)
