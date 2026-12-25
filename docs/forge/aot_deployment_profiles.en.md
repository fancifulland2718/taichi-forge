# Choosing AOT deployment artifacts

[中文](aot_deployment_profiles.zh.md) · [SDK API and resource contracts](aot_sdk.en.md)

Choose the artifact format when producing an application package. It determines
where backend compilation happens. Numerical optimization settings, Graph
structure, supported providers and resource ownership remain separate choices.

## Choose a target profile

| Target | Public `artifact_format` | Existing encoding / legacy alias |
| --- | --- | --- |
| x64 CPU (x86-64) | `x64-bitcode` | `bc` |
| arm64 CPU (AArch64) | `arm64-bitcode` | `bc` |
| CUDA | `cuda-bitcode` | `bc` |
| x64 CPU / CUDA, shared helper units | `x64-bitcode-library` / `cuda-bitcode-library` | `bc-library` |
| CUDA PTX / machine code | `cuda-ptx` / `cuda-cubin` | `ptx` / `cubin` |
| Vulkan SPIR-V | `vulkan-spirv` | Omit the format on Vulkan |
| Portable numerical library | `unified-bitcode-library` | `unified-bc-library` |

These names are accepted by `ti.aot.Module` and `ti.aot.export_package`.
A device-qualified name must match the export target; it does not select a new
backend or enable cross-compilation. The old spellings remain valid. Archive
markers, cache keys and default compiler options are unchanged; switching aliases
can reuse the same package cache. Low-level archive inspection still reports the
existing encoding together with its target metadata.

CPU bitcode uses the native target's data layout and lowered runtime ABI.
`x64` means x86-64, not 32-bit x86; there is no x86 backend. `arm64-bitcode`
names the existing native arm64 path, not cross-compilation from x64. Shared
bitcode libraries currently support x64 and CUDA, so there is no
`arm64-bitcode-library` yet. Architecture names do not replace the platform,
ABI, capabilities and runtime compatibility checks in the archive.

Device bitcode still needs consumer LLVM compilation. PTX moves that work to
export, but retains driver compilation; cubin moves assembly to the producer
as well. Vulkan produces SPIR-V and leaves pipeline creation to the driver.
Unified bitcode is captured before target lowering; consumers restore its
logical IR and compile for an allowed backend. The current unified capture and
consumer target set is x64/CUDA/Vulkan; the name does not promise every operation
on every device. See the [IR lifecycle investigation](aot_format_ir_lifecycle.md).

The general CPU/CUDA default remains bitcode. For a fixed CUDA deployment whose
target has been qualified, cubin can move application compilation to the producer.
PTX remains a candidate when its target contract better suits the deployment.
Select the deployment target explicitly; the producer's GPU is not the package's
target specification. See the [SDK format contracts](aot_sdk.en.md) for target
compatibility and load-time checks.

Cubin consumers need no assembler. The producer needs an external NVIDIA `ptxas`
supporting the selected target and generated PTX; configure `TI_CUDA_PTXAS_PATH`
or `PATH`. The package contains no implicit PTX fallback. The standard CUDA
runtime still initializes its own execution module and uses LLVM for bootstrap.
Application cubin therefore does not remove all initialization or driver costs.

## Keep one application module

Use one producer `Module` for the application entries that belong in the same
TCM. For example, after constructing `solve_graph` and `render_graph` in a CUDA
Program:

```python
# Application-owned configuration; 120 identifies this deployment's GPU target.
deployment = {"artifact_format": "cuda-cubin", "cuda_compute_capability": 120}

module = ti.aot.Module(
    artifact_format=deployment["artifact_format"],
    caps=[f"cuda_compute_capability={deployment['cuda_compute_capability']}"],
)
module.add_execution_plan("solve", solve_graph, snapshot_state=True)
module.add_execution_plan("render", render_graph, snapshot_state=True)
module.archive("geophys.tcm")
```

Each Graph must satisfy the ordinary execution-plan export contracts. Bind
external arrays by name where appropriate; snapshot only the state that belongs
to the exported module. Multiple entries do not automatically couple their
simulation state or combine their submissions.

Keep the source Graphs, Field roots and their application owners alive until the
combined `archive()`/`save()` finishes. Do not close an entry's renderer or solver
immediately after exporting it and then construct another entry: closing may
destroy Field roots, and a later object can reuse the same tree ID with a different
generation and layout. Those roots cannot share one module's initial state.
Use the application's `ExitStack` or `try/finally` to retire sources after archiving
and on failure, while keeping snapshots of shared roots consistent.

The deployment dictionary above is application data, not a new Forge parser or
runtime API. An application manifest can record its backend, format, required
target, artifact hash, entry arguments and dependency profile. Forge validates
the authoritative target and launch metadata stored in the TCM. Prepare calls
and resolve dependencies before the repeated execution loop.

Keep package ownership explicit:

- `taichi-forge-runtime` owns the native core and its runtime support files.
- The application owns its host interface, documentation, assets and application
  TCM. It does not copy Forge's native core or create a second runtime TCM.
- Vendor libraries and Python dependencies are independently installed through
  the application's dependency profiles. Producer-only tools such as `ptxas`
  are not consumer payload.
- A generic SDK that specializes previously unseen scenes still uses the
  independently installed `taichi-forge` frontend where specialization is
  required. A fixed TCM covers its declared entries and static configuration.

## Qualify cost and behavior separately

### Reuse boundaries for new scenes and execution instances

Separate scene inputs from static specialization. Within a fixed capacity,
layout, type and algorithm configuration, applications can export upload entries
for initial values, coefficients and active counts, then replay the existing
solve plan. Reusing an `ExecutionPlan` shares its description; preparation still
creates instance-private plan resources. Field roots belong to the loaded
`Module`: preparing twice does not duplicate its Field state. Load separate
modules for independent Field scenes, retaining independent resource owners.

```python
first = runtime.load_module("engine.tcm")
plan = first.execution_plan("solve")  # Read once during cold setup.
second = runtime.load_module("engine.tcm")
solve_a = first.prepare_execution(plan, arguments_a)
solve_b = second.prepare_execution(plan, arguments_b)
# Set inputs through each module's exported upload entries, then replay.
```

For changed capacities, types, static materials or preconditioners, the SDK must
validate the deployment entry's contract. Matching argument names do not permit
reusing old addresses or an incompatible plan. Reject layout mismatches before
upload, then select another qualified artifact or the existing JIT specialization
path. The application defines upload entries and input completeness validation;
Forge does not infer a general scene importer from an initial-state snapshot.

Additional Windows CUDA qualification uses the installed compiled-host SAP
interface. Two-contact and one-contact inputs with changed coefficients and
initial values reuse one fixed-capacity Graph without kernel recompilation.
A changed preconditioner creates a new specialization; an incompatible image
capacity is rejected before upload. A runtime-only consumer forbids DSL, NumPy
and private GeoPhys imports. It uses two modules from the same TCM, explicit
upload entries and one plan description to verify isolated state, data updates
and continued execution after closing the other module. This is forward SAP
qualification, not SAP autodiff, shared cross-instance code registrations or
qualification of other platforms.

### Measurement stages

Keep the scene, numerical settings, target and Graph structure fixed when
comparing formats. Measure these stages separately:

1. Graph construction, export and archive generation. Native formats move work
   into archive generation; report that work as producer compilation cost.
2. Runtime initialization, module loading and preparation of each entry. Use
   separate empty driver caches for cold comparisons; report repeated-module
   results separately.
3. Host submission and submission-to-completion under the application's normal
   call sequence. A different sequence or power/scheduling state can distort
   short measurements. Neither number alone is GPU kernel execution time.
4. TCM bytes, wheel bytes, installed bytes and process/device memory. Compressed
   TCM entries can make an outer wheel larger even when the TCM itself shrinks.
   Compact code does not imply proportional savings in runtime memory.

Verify outputs, parameter updates, independent module state and retirement.
For differentiable entries, export and test their actual reverse kernels and
gradient bindings. Artifact format does not create derivatives for operations
that lack them. Qualify external provider dependencies separately.

Windows RTX 5090 qualification includes a fixed four-contact SAP solve and a
two-box compute-rendering entry in one module, using BC, PTX and sm120 cubin.
The same installed components also qualify small mixed ordinary/differentiable
plans in standalone and borrowed runtimes. This establishes those routes, not
all solver/material/renderer combinations or other deployment devices.

Format selection does not change global JIT defaults. If you also tune
`compile_options`, qualify that change independently on the intended backend;
omitted export options inherit the existing Program/kernel settings.
For `unified-bc-library`, standalone prepare uses the `balanced` compilation
tier by default. An explicit tier from `ti.init`, the kernel or the export
overrides that default. The package records the resolved tier and simplification
budget per entry, including an explicit iteration cap of one.

### Experimental exact products on CUDA

Set `TI_AOT_EXPERIMENTAL_EXACT_PRODUCTS=1` before loading a
`unified-bc-library` on CUDA to try this Prepare optimization. The default
is off. Each loaded module and its storage instances retain the setting
used at load time. To compare results, load the same artifact again with the
variable unset or set to `0`.

Prepare may compute an FP64 multiply in FP32 when both integer-derived
operands fit a combined 24 significant bits. The input types can suffice on
their own. A shape fixed by Prepare can also supply a tighter bound. The
initial implementation covers products stored to fields or arrays, returned
or compared directly. With `fast_math=False` it also recognizes a private
FP64 sum of exact integer products initialized from a literal or scalar
argument. Mixed expressions keep their original contraction choices. Two
widened FP16 operands qualify when all uses of the product are floating-point
comparisons, where the NaN payload is unobservable. The result is widened
back to FP64 for its consumers, including FP64 accumulators. Check warm step
time and the cost of Prepare at the intended workload size. This experiment
applies to CUDA consumption of the shared artifact.

## CPU and CUDA device packages

Device bitcode, PTX and cubin packages use schema 23 in `aot_metadata.json`.
Re-export older LLVM device packages with the matching producer. The portable
unified bitcode library keeps its own format.

Within one `code.tcm`, `metadata.tcb` stores ordered signatures, Graph effects
and task templates in separate tables. Entries reference these independently
and retain their task symbols, task order, tree dependencies and register limits.
On open, the loader checks the checksum, all table references and resource
dependencies. It assembles each launch contract on lookup. Range selection
checks need only task records. Sharing an ABI does not merge executable code
or bind model resources.

## Vulkan device packages

A standalone `vulkan-spirv` package owns its entries, resource contracts and
shader code within one `code.tcm`. Deploy the complete package directory.
Produce generates SPIR-V. Prepare can still fold arguments from instance
bindings, reuse specialized code and create pipelines through the driver.

The following boundaries apply to `ti.aot.export_package`.

| Path | Supported use | Conditions |
| --- | --- | --- |
| Public kernels | Scalars, vectors, matrices, structs and ndarrays | Specify array element types and ranks. Component capture excludes autodiff and gradient-bearing array arguments |
| Graphics resources | Sampled textures, storage images and acceleration structures | Declare target capabilities. Ray queries require device support |
| Helpers | Explicit `@ti.real_func` and eligible typed helpers | Pass values, whole ndarrays, sampled textures, storage images and acceleration structures. Keep texture collections at the kernel boundary |
| Graphs and instances | Record and replay exported entries, update live arguments and create multiple models from a package | Respect instance bindings and lifetimes. Bound static choices at export |
| Incremental exports | Whole package reuse and eligible entry object reuse with offline caching | Sources, resource contracts, targets and compiler configuration affect reuse. Shader fragment sharing alone does not guarantee that all callers survive a helper body edit |

Vulkan JIT and device packages support `ti.types.texture`, `ti.types.rw_texture`
and `ti.types.acceleration_structure` arguments to `@ti.real_func`. Nested calls
follow the actual kernel bindings. Match the dimensions, format and mip level
of storage images. A single binding cannot combine comparison sampling and
ordinary filtered sampling. The device must support the graphics features used.

With `build_cache` and offline caching enabled, an entry can call several pure
scalar `@ti.real_func` helpers directly or through unchanged intermediate
functions. Produce distinguishes helpers by module and qualified name, so two
initially identical bodies can change independently. For local arithmetic edits,
Produce compiles each changed helper once per compilation policy and applies
all required replacements to each cached caller. Later edits retain previous
replacements. Comment-only changes reuse existing objects. A missing helper
object can be rebuilt on its own. If the target shader already imports
`GLSL.std.450`, the linker can reuse it for supported scalar operations
such as `ti.sqrt`, `ti.abs`, `ti.sin` and `ti.cos`.

The linker checks signatures, dependencies and resource contracts, preserves
caller constants and validates each modified SPIR-V module. Changed signatures,
inlined calls, ambiguous dependencies or missing caller objects can require
rebuilding the affected entries. Link symbols stay in the producer cache.
Deployment does not require that cache.

Helpers can use conditionals,
serial `range` and `while` loops, `break`, `continue`, shape queries, loads,
stores and supported atomics. Nested calls preserve the caller's descriptor
paths. Distinct paths can require separate SPIR-V functions for one helper.

Produce can lower a tail call such as `return fold(a, n - 1, acc + a[n - 1])`
to a loop when the caller forwards the results unchanged and in order.
Mutually recursive functions share a loop. When parameter lists differ,
the compiler assigns slots by scalar type and preserves each caller's
argument order. Different return layouts use the private stack described
below. Each caller extracts its callee's result type. Recursive calls may
reorder or alias whole ndarrays, as in `return walk(b, b, n - 1)`. Only
reachable binding states are generated. Each retains its shapes and access
effects. To bound shader growth, one recursive expansion admits at most
1 + N² states for a function with N descriptor parameters. The shader contains no recursive calls.

Calls such as `return n + sum_to(n - 1)` can also use a loop accumulator
when each level combines one `i32` result with a scalar parameter or constant
using the same addition, multiplication or bitwise XOR.

A single top-level self-call can also be followed by floating-point math
or resource writes. One or more `i32` counters may each advance by their own
nonzero constant step. Keep all other scalars and array bindings fixed. A
second loop restores the counters at each level and runs the straight-line code
in return order without a call stack. For example, after
`v = fold(src, dst, n - 1) + src[n - 1]`, store `v` in `dst[n - 1]` and
return it. Void functions can exit early using `return`. Strict mode
preserves rounding at each addition or subtraction.

For branching recursion and earlier reads that must survive a call, Vulkan
JIT and Prepare can also use a private stack, as can SPIR-V Produce. The
compiler saves arguments and live values, including private scalars and
fixed-size local tensors. A vector index can vary at runtime. The caller
resumes with its own buffer bindings. A single return location is implicit.
If there is nothing else to save, only a depth counter is needed.
By default the compiler targets 4 KiB of private storage per invocation
per recursive group, with room for at least 64 suspended calls. One saved
32-bit value allows 1,024 calls. Two sites sharing two 32-bit columns
need a third word for the return location, allowing 341 calls. Actual
device allocation may differ. Synchronization reports overflow with the
group's depth limit.
Discard the failed dispatch's outputs. Earlier writes are not rolled back.
The stack-free loops above have no such depth limit. Even when another
branch needs a frame, a proven tail call forwarding the same result type
can reuse the current return location without another frame. Calls inside serial
`range` and `while` loops can suspend. The caller resumes at the statement
after the call in the same iteration. Keep pointers and shared allocations
out of suspended state. A unified numerical unit can encode recursive peers
with void, scalar and ordered numeric tuple returns together. Its consumer
chooses the backend lowering.

Use `ti.init(arch=ti.vulkan, vulkan_stack_limit=8192)` to budget 8 KiB
per invocation per recursive group. The unit is bytes. Zero selects the
adaptive default. A positive budget allows as many complete frames as
fit, even below 64. For example, one saved `f32` at a single return
location allows 2,048 calls with 8 KiB. Compilation fails if one frame
cannot fit. Stack-free paths do not consume this budget.

- JIT and `vulkan-spirv` export use the active program's configuration.
  An explicit keyword overrides `TI_VULKAN_STACK_LIMIT` set before
  initialization. Re-export a device package to change its budget.
  Its shaders already contain the array lengths.
- A unified package generates its shaders during Vulkan Prepare. Set
  `TI_VULKAN_STACK_LIMIT` before creating the standalone compiler, or
  use the active program's configuration with a borrowed runtime.
- Changing the budget changes the Vulkan compilation cache key and can
  affect driver memory use and occupancy.

Ordinary Vulkan JIT can access dense fields inside a real function. Package
export can turn declared model resources into explicit arguments. With Vulkan
sparse support enabled, ordinary JIT and low-level `ti.aot.Module` real functions
can access pointer, bitmasked, hash and dynamic fields. They can query and
change activity on hash entries, append to a dynamic list, read its length
and clear it. Changes in nested calls invalidate affected cached lists. The
kernel still owns sparse traversal.

Definition packages can place model fields on a pointer node or its
bitmasked child through `ResourceScope`. A `vulkan-spirv` package can use
constant extents or finite positive integer choices. For example, declare
`scope.static("rows", choices=(3, 257))`, then use `(self.rows, 5)` on the
pointer and `(self.rows * 2, 10)` on its field. Produce specializes the
required tree layouts and entries. Each instance selects one of these
layouts. More choices can increase package size.
Field shapes are checked axis by axis. For example,
a `(3, 5)` pointer grid with a bitmasked child of width 2 on each axis has
shape `(6, 10)`. Each model selects the layout for its optional fields and
owns its active cells and values. The runtime identifies each tree through
a field reader and binds numerical entries on demand. Instances share the
specialized code.

Each root pointer axis can use a constant, a finite static choice or a
`scope.dim` extent. Use an ordered subset of `i`, `j`, `k` and `l`, such as `ti.ik`. For
example, declare `scope.dim("rows")` and `scope.dim("cols")`, use
`(self.rows, self.cols)` for the pointer and `(self.rows * 2, self.cols * 2)`
for the field. All grid sizes with the same static layout share code.
Field `.shape` reads in kernels and real functions return the instance's
actual shape.

A root pointer can own a chain of bitmasked blocks with fields on the
innermost block. Each level can introduce axes or split existing ones.
Field shape includes only the axes in use, in physical axis order.
Multiply extents along the same axis. For example, with
`self.blocks = ti.root.pointer(ti.k, self.cols)` and
`self.blocks.bitmasked(ti.i, self.rows)`, use shape `(self.rows, self.cols)`.
This layout also works in unified packages on x64 and CUDA.

Each axis at each level can use
a constant, a static choice or a `scope.dim` extent. For outer blocks of
`(self.h, self.w)` and inner blocks of `(self.x, self.y)`, declare the field
shape as `(self.rows * self.h * self.x, self.cols * self.w * self.y)`.
Produce fixes field types, member offsets and the leaf element size.
Binding computes aligned strides from the inside out, including the mask
at each level. Re-export packages that used the older variable block format.

The constructor fixes the dimensions. Each instance sizes its slots,
payload pool and traversal list accordingly. The shader derives the slot
count from the root buffer length. Each variable axis except physical
axis `i` occupies four bytes at the end of the slot table. If any block
varies, each level adds two four-byte words for its cell count and aligned stride.
Binding writes these values once. Each block has one mask word per group
of up to 32 cells. Pointer deactivation clears the whole block.
This layout requires an independent pool with deterministic slots and an
ambient zero cell. Extents must be positive and fit shader addressing and
device buffer limits.

A `vulkan-spirv` package can also place fields directly on a root bitmasked
node, a fixed-capacity hash table or a dynamic list. For example, use
`self.table = ti.root.hash(ti.i, 64, capacity=8)` with a field of shape
`(64,)`, or `self.queue = ti.root.dynamic(ti.i, 16, chunk_size=4)` with a
field of shape `(16,)`. Use constants or positive integer `scope.static`
choices for these extents. The integer options `capacity`, `expected_active`,
`max_active` and `chunk_size` also accept expressions over these choices.
For example, declare `scope.static("slots", choices=(64, 256))` and use
`capacity=self.slots`. Pick the options for the model and target device.
Each storage group selects layouts only for its own dependencies. Table masks
and list strides are compiled into the shader, so use static choices for them
and keep `hash_load_factor` a numeric literal.
The list length and hash occupancy are instance state. Calling
`ti.append(self.queue, [], value)` or `ti.length(self.queue, [])` captures
the owning field group even without indexing a field. Synchronization
reports overflow. `deactivate_all()` also works in recorded graphs.

For one list per group, use a pointer, hash or bitmasked parent. For
example, `self.bins = ti.root.pointer(ti.i, self.rows)` followed by
`self.queue = self.bins.dynamic(ti.j, 8, chunk_size=2)` gives a field of
shape `(self.rows, 8)`. Append and read lengths with the parent index.
The list adds one independent axis and has a fixed capacity per group. A root
pointer can use `scope.dim("rows")` to share one layout across group counts.

Hash tables and dense blocks can add axes or split existing ones.
For example, use `self.cells = self.bins.hash(ti.j, 8, capacity=4)`
and `self.lanes = self.cells.dense(ti.k, 2)` for a field of shape
`(self.rows, 8, 2)`. Each group holds up to four keys with two values
per key. Traversal reserves space for the physical slots and returns
logical keys. The flattened logical coordinate must fit in one unsigned
32-bit word. Re-export older packages with nested hash tables.

In a `vulkan-spirv` package, a parallel kernel range can call a
`@ti.real_func` that declares a `ti.simt.block.SharedArray`, directly or
through another helper. The shape can be fixed or use immutable model
dimensions such as `(2, self.scratch + 1)`. Produce traces the extent through
each call to the entry's scalar arguments. Prepare evaluates it per instance
and checks the device's shared memory limit. Repeated calls to the same
specialization in one shader share one allocation per declaration. Each
entry assigns its own allocation IDs.

All lanes must reach workgroup barriers in the same order. Keep parallel
dispatch in the kernel. Model-sized allocations exclude serial callers,
lane-dependent extents and recursive calls through the allocating helper.

Produce shares equal ABI and dispatch records, instruction-aligned declarations
and ordered lists of shader fragments within that package. Each task retains
its name and distinct literals. Loading reconstructs the original SPIR-V words.
Prepare still applies the selected specialization values and resource bindings
for each instance. No other target package is needed.
