# Compile and Cache Guide

> Scope: current source documentation. Check [version and installation guidance](index.en.md#versions-and-installation) for your installed release.

Forge separates safe frontend reuse from backend-specific compiled artifacts.
The goal is to reduce repeated compile overhead without changing runtime
semantics or letting one backend overwrite another backend's cache entries.

For a module-oriented API reference covering compile helpers and CLI entry
points, see [Forge API reference](forge_api_reference.en.md).

## Public APIs

| API | Purpose |
| --- | --- |
| `ti.compile_kernels(kernels)` | Materialize and precompile kernels before the hot loop. Tasks can be kernels or `(kernel, args)` pairs. |
| `ti.parallel_compile(kernels)` | Alias for `compile_kernels(...)`. |
| `ti.compile_profile()` | Context manager for Python and backend compile-time profiling. |
| `ti cache warmup script.py [-- script_args]` | Run a script once with offline cache enabled to populate disk cache entries. |
| `@ti.kernel(opt_level="fast"\|"balanced"\|"full")` | Per-kernel compile-tier override. |
| `ti.init(compile_tier=...)` | Program-level compile-tier selection. |

## Default block selection for ordinary GPU kernels

CUDA/Vulkan select blocks for constant or source-bounded ordinary ranges during compilation,
without enabling CompileIQ. Starting from the existing default, the compiler
halves the block down to subgroup width only while all workgroups still fit in
one compute-unit wave. This is a static heuristic, not measured occupancy or a
guarantee of optimal performance. With 128 compute units and 32-lane subgroups,
4096 independent iterations can use 128 groups of 32 instead of 32 groups of
128. Larger workloads are never truncated or rejected.

- CUDA reuses the SM count already queried at initialization. Vulkan uses its
  subgroup properties and available `VK_NV_shader_sm_builtins` or
  `VK_AMD_shader_core_properties2` property queries. These optional extensions
  supply performance hints, not shader features or deployment requirements.
- `ti.ndrange`, `ti.grouped`, dense Field loops lowered to ranges, inlined code and
  DSL helpers share final-task analysis. Existing source bounds such as `min/max`
  can prove a dynamic upper bound at compile time: `ti.ndrange(ti.min(n, 64), 64)`
  has at most 4096 iterations, while its actual count still follows `n`.
  Any possible intermediate i32 overflow prevents this inference, even before a later clamp.
- Unknown unit counts allow only trimming ranges whose upper bound fits one block.
  Unknown scalar/ndarray extents retain their block and are not guessed from the first
  invocation or given extra shape specializations. Host-range grid clipping remains
  independent; this selection changes no runtime loops, argument evaluation or submissions.
- Explicit `ti.loop_config(block_dim=...)`, task policies and non-default global
  `default_gpu_block_dim` values remain unchanged. Kernel optimization specs without
  a block request still use default selection. Complete task plans preserve each
  task's explicit workgroup while allowing defaults for unspecified tasks. Frozen
  code is not rewritten, and CPU scheduling is unchanged.
- Explicit blocks still benefit from existing empty-group elision and compiler
  optimizations that preserve their grouping contract. Only proven idle lanes
  in independent short loops produce cold-stage advice; a heuristic preference
  neither overrides the configuration nor proves a severe performance problem.
  Dense Field loops lowered to ranges retain explicit blocks instead of clipping
  them to the element count.
- Shared memory, barriers, physical-thread indexing, random numbers, unknown
  calls, TLS/BLS and atomic reductions retain their block sizes. Empty-group
  elision alone does not establish safety for changing block size.
- JIT/Graph use current-device cold hints. Ordinary portable AOT clears the
  producer's compute-unit and subgroup hints and uses conservative portable
  selection; explicit task plans retain their own geometry. Both adapters use
  the same selector, but different effective requests may select different sizes.
- The result controls both emitted code and task metadata. Hints participate in
  cache identity and a schema bump invalidates old entries. No candidate artifact
  variants are generated; replay neither queries devices nor repeats selection.

Inspect actual sizes with `kernel.task_manifest(...)`. The compile profiler
reports `cpp.ir.exec.select_default_gpu_block_size`. This default rule neither
reads CompileIQ tuning records nor enables automatic search.

CPU execution keeps the existing thread pool and contiguous inner loops. For
static ranges with proven safe partition arithmetic, the compiler removes empty
trailing chunks while preserving productive chunks, `parallelize` requests and
`serialize` semantics. Ordinary dynamic ranges reuse the bounds evaluated
for each launch, including graph replay and prepared AOT calls. With the
512-element minimum chunk size, 513 elements need two chunks when at
least two are available. An empty range skips the parallel job. Computing
its bounds and running other tasks still cost time. The compiler keeps
the original worker range for separate thread or block callbacks and
when partition arithmetic could wrap. `parallelize` limits available
workers without guaranteeing work for every worker.
The legacy `loop_config(block_dim_adaptive=False)` option has no consumer. It now
emits a compile-time deprecation warning instead of mutating unused global state.
Use `parallelize/serialize` on CPU and `block_dim` on GPU.

## Cache Reuse Rules

Static-expansion warnings are summarized when the frontend transform finishes.
They point to the outer `ti.static` loop contributing the most visited source
statements, including nested loops and inlined functions, instead of the helper
statement that happened to cross the threshold. Failed transforms report partial
counts; these are not native IR sizes. Expansion semantics do not change, and
setting both warning thresholds to zero disables accounting.

With `offline_cache=True`, each cacheable kernel publishes its complete `.tic`
artifact through an atomic rename of a temporary file in the same directory as
soon as compilation finishes, without waiting for reset or normal exit. The
index is still merged at finalization; a new process can recover complete,
unindexed artifacts and recompile corrupt files. I/O failure does not prevent
execution but loses that cache entry. This covers successfully published
artifacts, not interrupted compilation or power-loss durability.

After `ti.init()`, `ti.lang.impl.current_cfg().offline_cache_file_path` reports
the effective path. `TI_OFFLINE_CACHE_FILE_PATH` is honored, with explicit init
arguments taking precedence; the reported empty-path issue was not reproduced.
Immediate publication is not in the released 0.7.0 package; see
[F070-13](pending_fixes.en.md).

Forge only reuses data that is safe under the current program, arch, dtype,
shape, layout, and compile configuration.

- Source-template parsing can be reused for the same Python function source
  within a program lifetime.
- Backend compiled artifacts are keyed by backend and compile configuration.
- Backend switches do not reuse another backend's binary artifact.
- `ti.reset()` invalidates program-lifetime frontend state.
- Runtime values are not reused through cache unless the API explicitly treats
  them as stable metadata.

The source template cache can be disabled with `TI_SOURCE_TEMPLATE_CACHE=0` when
diagnosing frontend behavior.

Repeated inline `ti.func` calls reuse a copy layout of the parsed Python AST.
Each expansion receives independent AST nodes and child lists, including during
recursive expansion and after a compilation error. Globals and closure cells
are read again, and static Python callbacks still execute on each expansion.
The layout contains syntax only, with no Field, expression or native IR handles.
This reduces AST preparation overhead; it does not deduplicate lowered function
bodies or introduce device function calls. No function-size or call-count limit
is added. The `python.frontend.<name>.ast_parse` profile event includes both
initial parsing/layout construction and subsequent AST instantiation.

### Inline function IR reuse

Ordinary JIT reuses eligible scalar `ti.func` frontend IR within one kernel
materialization by default. Set `ti.init(inline_ir_cache=False)` or
`TI_INLINE_IR_CACHE=0` to disable it. Its benefit depends on how much
compilation time is spent repeatedly lowering eligible helpers; it does not
reduce the size of the expanded backend IR.
The AST copy-layout optimization above remains enabled independently.
Disabling `TI_SOURCE_TEMPLATE_CACHE` also bypasses IR reuse for diagnosis.

The initial subset accepts scalar value arguments/results, primitive static
arguments and captures, local arithmetic/branches, static loops, and selected
math intrinsics. Specializations distinguish argument types, static values and
live captured values. Python callbacks, resource accesses, matrices, runtime
loops, recursion and calls to other user functions keep ordinary expansion.
Eligible helpers called from those ordinary expansions can still benefit.
Python constant returns retain their compile-time behavior. Explicit unrolling
hard limits and `auto_real_function` retain their existing path.

Each eligible body is lowered once, then cloned with independent locals and
rebound arguments during kernel AST lowering, before autodiff and offloading.
No device calls are introduced. Templates belong to the native kernel, retire
with its definition, and are never stored in the Python source cache. Even with
offline caching disabled, body contents participate in kernel cache identity.
Function dependencies are serialized in call-ID order so their addresses do
not change cache identity or obscure a different call order.
This reduces repeated frontend work; the expanded backend IR can still grow
with the number of calls. There is no new size or call-count limit.

Use `ti.compile_profile()` to inspect `python.func.inline_ir_build:<name>` and
`python.func.inline_ir_call:<name>`; the former includes template preparation and
initial native lowering. Compare cold compilation and warm execution on the
target backend before enabling this option in an application.

### Diagnosing large kernels

Measure a real application kernel before choosing an optimization. A small mesh
can still compile slowly when each vertex update contains material, contact,
friction and line-search code. Increasing the number of mesh elements need not
increase compiled code size; static expansion and specialization can.

Separate frontend materialization, native compilation, first launch plus
`ti.sync()`, and warm execution. First launch may include LLVM-to-PTX compilation
and CUDA driver module loading, or Vulkan pipeline creation. Measuring only
`ti.compile_kernels(...)` can miss those costs. Compile-profile parent scopes
include their children: do not add inclusive timers to their nested timers.
Record cache settings as well. In the current Vulkan implementation,
`offline_cache=False` does not disable the separate RHI pipeline cache.

For repeated inline helpers, check whether `inline_ir_build`/`inline_ir_call`
events actually occur. Matrix/resource-heavy methods may use ordinary expansion
throughout, so enabling the option alone does not establish a speedup.

If a heavy body repeats inside `ti.static(range(...))` but the loop does not
require a compile-time index or Python side effects, explicitly test a normal
`range(...)` loop. This can reduce work throughout native and driver compilation.
It is an application-level choice: Forge does not silently rewrite static loops
or impose a new expansion limit. Validate acceptance/rejection behavior and
compare warm direct/Graph execution on each backend. Different generated code
can change floating-point rounding even when iteration order is preserved.

Sparse-grid scatter is another useful case to profile: unrolling a small stencil
can duplicate substantial node-activation and atomic-update code. Compare a
runtime stencil loop with the same neighbors, weights and bounds checks. For
small local matrices, explicit selection among constant-index entries can avoid
introducing dynamic local-array accesses when removing the unrolling.

A faster Forge compilation tier does not guarantee the shortest first launch.
An inexpensive IR pipeline can leave more work for LLVM or the device driver.
Compare the complete compile-and-load path before changing optimization defaults;
reducing repeated code at its source can improve both stages.

With `advanced_optimization=False` and `opt_level>0`, Forge's LLVM pipeline also
performs local value numbering after field-access lowering, within each basic
block. Exact typed expressions and eligible
field-address operations share their previous result; loads and calls are not
value-numbered. Control-flow and unknown effects stop lookup reuse. This pass
walks definitions and uses once and removes duplicates in batches, without a
global fixed-point loop or a size threshold. Static expansion semantics remain
unchanged. This pass is not enabled for SPIR-V backends: downstream driver costs
did not show a consistent benefit in the motivating workloads. Backend and
driver work can still dominate after this cleanup.

## Recommended Usage

For repeated simulation or rendering loops:

```python
ti.init(arch=ti.cuda, compile_tier="balanced")

ti.compile_kernels([
    (step_kernel, (state,)),
    (render_kernel, (image,)),
])
```

Python `ti.init()` defaults to `compile_tier="fast"` and
`advanced_optimization=False`, including packaged installations. Explicit
`balanced` or `full` initialization enables advanced IR optimization unless
the caller separately overrides that flag. `full` allows more global
simplification iterations without guaranteeing faster execution than `balanced`.
Alternatively, `compile_tier="fast", advanced_optimization=True` enables advanced
IR while retaining the fast backend policy. See [compilation tradeoffs](compilation_tradeoffs.en.md)
for workload-based selection, compilation costs and numerical boundaries.

## Metadata Lock Lifetime

Offline-cache metadata uses an operating-system advisory lock. The corresponding
empty `.lock` file is persistent and may remain in the cache directory after a
clean shutdown. File existence does not mean that another process owns the lock.
The owner keeps an OS file handle open only while loading or dumping metadata;
normal unlock and abnormal process termination both release ownership through
the operating system. A later process can therefore reuse a lock file left by a
terminated process without deleting the compiled cache.

While a live process owns the advisory lock, another process skips that
metadata load/dump and reports that the lock is busy; it does not treat the
file's mere existence as ownership. After the owner exits or is killed, the
next process can acquire the same persistent file.

This change applies only to metadata coordination. Compiled cache artifacts
retain their existing exclusive-create publication protocol, so two writers
cannot silently overwrite the same artifact.

Do not manually remove lock files while Forge processes are running. `ti cache
clean -p <path>` remains an explicit idle-cache maintenance command, not a lock
recovery requirement.

## Boundaries

- Cache reuse is not an incremental compiler for arbitrary source edits. If a
  code change changes IR, specialization, dtype, shape, layout, or backend
  configuration, the affected compiled artifact must be rebuilt.
- Backend-specific native libraries and shader artifacts are part of the backend
  cache layer, not the frontend parse layer.
- Safe reuse must not introduce runtime performance loss or stale semantics.

## Local cache trust

Use a private directory owned by your account. Forge checks owner and write
permissions (including Windows DACLs), rejects links and checks the opened
artifact before decoding it. Normal loads and recovery without an index
require a separate compiler receipt in `%LOCALAPPDATA%/.taichi-forge-local-builds`
or `$HOME/.taichi-forge-local-builds`. The receipt binds the absolute path,
backend, schema, key, LLVM version, length and contents. Keep this directory
private and local. Do not restore or distribute it. Removing it causes cold
recompilation. Neither the index nor a checksum shipped beside a cache is
trusted provenance. No external signature authority is configured, so shared
or imported entries are unsupported. An unsafe cache path falls back to
compilation without writing there. In-process reuse needs no filesystem check.
