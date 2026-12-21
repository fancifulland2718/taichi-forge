# Taichi Forge release notes

[中文](release_notes.zh.md) · [Documentation](index.en.md)

This page summarizes user-visible changes and upgrade considerations.
Use the documentation at your release tag for version-specific API details.

## Quick index

| Version | Main additions |
| --- | --- |
| [0.7.3](#073) | Geometry, sparse solvers, GPU algorithms, execution diagnostics, JIT reuse and incremental AOT |
| [0.7.2](#072) | Selective AOT rebuilds, JIT and array fixes, numerical algorithms, autodiff and Vulkan graphics |
| [0.7.1](#071) | Portable definition-based AOT libraries, consumer specialization, incremental builds and JIT fixes |
| [0.7.0](#070) | Compilation improvements, AOT coverage and backend/autodiff fixes |
| [0.6.3](#063) | Complete Graph recipes, hardware rendering, reusable operations and basic ROCm/HIP |
| [0.6.2](#062) | Execution plans, dynamic work, Graph storage and solver improvements |
| [0.6.1](#061) | Task policies/labels, device worklists, SNode lifecycle and Graph telemetry |
| [0.6.0](#060) | Structured Graph control, operators/solvers, driver-only CUDA primitives and interop |
| [0.5.0](#050) | Dense Field Graph, asynchronous runtime safety and completion tickets |
| [0.4.25](#0425) | GGUI event handling and frame lifecycle |
| [0.4.23](#0423) | Split runtime/shim packaging and device checks |
| [0.4.1](#041) | Graph/native replay, PrimitiveSequence, DisplayFrame and compile helpers |
| [0.4.0](#040) | Native algorithms and StructNdarray paths |
| [0.3.13](#0313) | Experimental Hash SNode |
| [0.3.0](#030)–[0.3.12](#0312) | Vulkan sparse/quantized support and sparse-runtime improvements |
| [0.2.4](#024) | Compile/cache and memory diagnostics |
| [0.1.0](#010)–[0.1.3](#013) | Forge package/import identity and toolchain |

<a id="073"></a>

## 0.7.3

Forge 0.7.3 brings shared mesh, curve and differential geometry tools to simulation and rendering. Unified AOT libraries can leave more choices to model preparation and reuse compiled code after local edits. Execution diagnostics distinguish host submission, Graph replay and device work.

[Detailed changelog](changelog_0_7_3.en.md) · [Commit index](changes_0_7_3.md)

### Geometry, meshes and numerics

- **Meshes and spatial queries.** [`ti.geometry`](geometry_integration.md) brings together Mesh, cell connectivity and position bindings while retaining `ti.Mesh`. Bulk transfers of reordered fields preserve logical vertex order. Fixed topologies can reuse surface extraction, triangle bindings, material interpolation and load transfer. Closest-point, finite ray and occlusion queries can use a Morton BVH. Refit the bounds after moving vertices.
- **Curve and surface differentials.** [`ti.geometry.curve`](geometry_integration.md#discrete-curves) provides oriented 3D segments, turning vectors and their forward and reverse products. At a straight segment the vector remains differentiable although the unsigned angle has no unique derivative. `turning_angle` remains available. [Signed dihedrals](geometry_integration.md#local-geometry) distinguish raw and relative angle branches. Principal stretches recover the smaller stretch from the area and the larger stretch.
- **Projection and sampling.** New tools cover fixed-side cylinder paths, forward lens distortion, perspective correction, box intervals, grid rays and trilinear interpolation. Local projections can explicitly select double precision. Inverse projection, sliding, Tri3 and hinge caches, and world surfaces remain [experimental](geometry_integration.md#experimental-geometry-inventory). Terrain, convex decomposition and continuous collision research includes internal prototypes. See the [geometry guide](geometry_integration.md#other-opt-in-functions) for scope.
- **Numerical tools.** Kernels can reuse [rotations and poses](rotation.md), [small matrix operators](small_operators.md) and stable increments. These include scalar-first quaternions, fixed-size factorizations and solves, signed SVD, quadratic roots and small changes to norms and determinants.
- **Precision and autodiff.** Two explicit rounding rules handle ties. Fixes cover complex arithmetic, integer remainder, bit operations, negative bases with integral exponents and small matrices at extreme scales. Tape preserves value arguments and changed ArgPacks. Repeated reverse passes and branch gradients are corrected. Vulkan adds loop histories for reverse mode, 64-bit random words and double sampling. Seed mixing has changed, so sequences may differ after upgrading.

### Sparse solvers, parallel algorithms and Graphs

- [Fixed-pattern BSR](physics_sparse_solver_selection.en.md) supports square blocks of size 2–12. `SmallBlockInverseBuilder` supports partial pivoting, diagonal regularization and per-block status for f32 blocks of size 1–12. Invertible nonsymmetric blocks can serve as fixed right preconditioners. A five-species finite-volume example reuses GMRES across coefficient changes. CUDA fixed BSR construction requires cuSPARSE 12.6.3 or later with `cusparseCreateBsr`.
- New operations cover workgroup scans, whole-run and partial-prefix reservations on device worklists, batched vector-row packing and grouped reductions. CUDA reductions and Vulkan scans, radix sorting and sparse node recycling have been updated. Vulkan selects eligible paths according to device subgroup capabilities.
- Vulkan prefix sums and Graph radix sorting no longer assume 32-lane subgroups. Devices without native floating-point atomic add can also run f32 scatter-add and grouped sums on the GPU. See [native algorithms](native_algorithms.en.md) for ordinary and standalone AOT paths. Dedicated `GraphBuilder` recipes for `reduce`, `segmented_scan`, `segmented_reduce` and `keyed_reduce` still require CUDA.
- Graphs and frozen plans track array signatures, task parameters and resource lifetimes. Fixes cover sparse Graph reuse, dynamic extent binding and retirement during asynchronous submission. Borrowed objects keep required parents alive.
- Fixed residual verification at batched CG completion and BiCGSTAB warm starts. Vulkan Graphs can run eligible flat branches and masked loops on device. Synchronous CUDA host uploads complete before nonblocking Graph consumers run.

### JIT, AOT and standalone deployment

- Ordinary JIT now [reuses eligible scalar function IR](cache_compile.en.md#inline-function-ir-reuse) within one frontend kernel compilation. Use `ti.init(inline_ir_cache=False)` to opt out. Fixes cover Python 3.14 assertion messages, tensor indexing under different integer widths, temporary views and reads through aliased arrays. Equivalent NumPy views can share GPU transfers. CPU bindings that overlap but require independent staging are rejected.
- [Unified AOT exports](package_aot.en.md) resolve imported functions, kernels and static dependencies by class and module. They support rebinding independent owner sequences, inherited configuration, omitted arguments and conditional layouts. Prepare resolves model sizes and eligible static choices, reducing redundant variants during export.
- With `source_root` and a directory cache, exports try a local rebuild first. Arithmetic edits can replace eligible function implementations in isolation. Adding or removing modules in an isolated subpackage can trigger a local relink. Changes to return structure or resource bindings revisit affected entries. Set `TI_AOT_BUILD_LOG=1` to inspect the scope.
- Prepare considers each argument's strides, the shape values actually read and selected scalars. Vulkan can reuse shaders across layout changes that leave selected tasks unaffected. The standalone Vulkan Runtime enables offline caching by default. Set `TI_OFFLINE_CACHE_FILE_PATH` to choose a directory or `TI_OFFLINE_CACHE=0` to disable caching. Each instance still binds its own arrays and Graph resources.
- Fixed a Vulkan shader compilation failure when a conditional branch calls an empty helper in a unified AOT library. Live assignments in the same branch are preserved.
- For eligible incremental builds, the exporter relinks affected callers when you extract or rename a local device helper in a bound kernel family.

### Window input and graphics

- GGUI events expose the device, physical code, scancode and modifier state at the time of the event. More function keys, keypad keys and mouse buttons are available. Opt in to text and repeated keys with `window.set_input_events(text=True, repeat=True)`.
- If `window.show()` polls events for your loop, call `window.get_events(poll=False)` once per frame to avoid polling twice. Use `window.is_pressed()` for continuous movement.
- Fixed the lifetime of the Linux display connection when a visible window follows a headless Vulkan session.
- Fixed widget retention and depth readback on compatible resizes, particle projection, texture channels and upload ordering. PIL uploads and NumPy vertex staging for direct raster passes are available.

### Backend reliability and diagnostics

- Shared integer multiplication preserves Vulkan pointer types. CPU shared atomic multiplication now lowers through the existing serial workgroup path. Vulkan AOT errors identify missing capabilities, failing tasks and descriptor counts.
- Vulkan offers independent, opt-in controls for StorageBuffer CAS32 seeding and 64-bit Workgroup atomics. Set `TI_VULKAN_DISABLE_SHARED_ATOMIC64=1` before creating a device on drivers with known shared atomic errors. See the [compatibility notes in Chinese](vulkan_atomic_compatibility.zh.md).
- Some drivers on Windows and [Linux](https://forums.developer.nvidia.com/t/595-99-02-vkcreatedevice-segfaults-in-libcuda-so-1-with-vk-khr-acceleration-structure-when-cuda-devices-are-hidden/390912) can crash in `vkCreateDevice` when CUDA devices are hidden and Vulkan acceleration structures are enabled. On affected systems set `TI_VULKAN_DISABLE_RAY_TRACING=1` before creating the Runtime to retain Vulkan compute and disable acceleration structures and dependent features. By default Forge uses Vulkan extensions and feature bits without inferring policy from the vendor or `CUDA_VISIBLE_DEVICES`.
- Vulkan fixes cover same-thread field read-after-write visibility, alignment of 64-bit atomic accesses, sparse node queries and small block inverse pipelines on affected Radeon devices. CUDA PTX target selection accounts for synchronized warp instructions. Use `TI_CUBLAS_LIBRARY_PATH` and `TI_CUSPARSE_LIBRARY_PATH` to select specific libraries.
- [Execution diagnostics](execution_diagnostics.en.md) correlate submissions, completion tickets and tasks. Reports include the first observed fault, sampling intervals and coverage gaps. Profiling reuses CUDA events and batches Vulkan timestamps. JIT, standalone AOT, the CLI and C API provide more context for argument, driver, compilation, transfer and archive errors. Collect the diagnostic report before resetting the Runtime.

### Upgrading from 0.7.2

[Install the matching frontend and Runtime](install_release.en.md#published) and restart Python. Replace same-version development builds with the release files. Re-export Vulkan AOT kernels if a thread writes and then reads the same field within one invocation. Allow time for caches to rebuild on first use.

The private ABI is **226**, persistent execution-plan version **29**, compiled-cache schema **108** (CPU **111**) and GFX metadata **24**.

[Five runnable examples](showcase.en.md) · [Full comparison](https://github.com/fancifulland2718/taichi-forge/compare/forge-v0.7.2...forge-v0.7.3)

<a id="072"></a>

## 0.7.2

0.7.1 made it possible to ship one unified AOT numerical library for x64, CUDA and Vulkan. 0.7.2 reduces the work required to export that library again after a source edit. It also updates JIT code generation, array transfers, numerical solvers, automatic differentiation, Vulkan graphics and PyTorch interop.

### What has to recompile after an edit?

- An ordinary `ti.aot.export_package` can use the last successful export as its next baseline. Adding or editing an independent kernel can rebuild just that entry. If a shared helper is stored separately and its typed call sites are known, an arithmetic edit compiles one replacement per affected concrete signature. Callers can reuse their existing code. Changes to argument or result types, layouts or static branches cause the exporter to revisit affected callers or configuration families and widen the rebuild when necessary.
- Edits confined to Host scheduling, examples or packaging guides can reuse device code with a suitable recipe. A `FrozenBuildCache.for_unified` recipe that tracks all build inputs can also reuse the entire definition package on an unchanged request. In a Windows GeoPhys engine build, repeating the request with the same sources, environment and cache took **3.85 seconds** and produced the same 85.10 MB numerical payload byte for byte. Set `TI_AOT_BUILD_LOG=1` to distinguish a whole-package hit, a selective rebuild and a full declaration pass. [Incremental export and build logs](package_aot.en.md)
- A unified archive can group related LLVM variants into compressed blocks that the consumer opens on first use. Prepare honors per-entry compilation budgets, and eligible CPU kernels can be reused across dispatch extents. CUDA also has an opt-in exact-product experiment. Set `TI_AOT_EXPERIMENTAL_EXACT_PRODUCTS=1` before loading the module to allow eligible FP64 products to run in FP32 when their operands and uses permit it. Accumulation can retain FP64 precision. [Deployment formats and precision options](aot_deployment_profiles.en.md)

### JIT, arrays and numerical algorithms

- CPU JIT uses phased execution for supported workgroup code and covers the last iterations of uneven `struct-for` partitions. CUDA and Vulkan can parallelize independent dense grid cells before differentiation. Vulkan preserves array strides through helper calls and respects device dispatch limits for independent grid-stride loops.
- Fortran-order NumPy arrays can receive results directly. CPU calls preserve shared storage across supported contiguous views. Python `float` and `int` ndarray annotations follow the active runtime defaults. External arrays are checked against their declared rank, scalar type and vector or matrix dimensions. Accessing an old ndarray, Field or SNode after `ti.reset()` reports that its storage has been retired. [Array migration guide](python_array_migration.en.md)
- Prepared native radix sorts support stable sorting over a selected range of key bits. CUDA reuses temporary key/value buffers, and Vulkan simplifies partitions with uniform digits. Segmented scans and reductions respect logical Field origins. Matrix-free Krylov solvers can reuse field-bound workspaces, BiCGSTAB can pair independent dot products, and eligible CUDA field right-hand sides stay on device for cuDSS solves. [Native algorithms](native_algorithms.en.md) · [Linear solvers](linear_operator.en.md)
- Reverse-mode gather saves the indices used in the forward pass so gradients reach the original elements even after an index overwrite. Tape recording stays within the owning differentiation scope, and successive transforms that overwrite an output consume its adjoint correctly. Automatically promoted device functions can be inlined in differentiated callers. Forward-mode differentiation accepts external coefficient inputs.

### Vulkan graphics, async execution and external tensors

- Vulkan ndarray readbacks can be batched and completed when the host needs their contents. On capable devices, procedural AABB acceleration structures can be built and updated for ray queries with shader-defined intersections. AOT consumers can reconstruct these scenes. Texture sampling supports capability-checked MIN/MAX reduction, and mip generation preserves odd edges and one-dimensional tails. [Vulkan ray queries](native_ray_programs.en.md) · [Hardware interfaces](external_hardware_providers.en.md)
- CUDA releases dynamic argument references after specialization, retires temporary DLPack borrows as stream work completes, and allocates random state on demand during Prepare. Torch and Vulkan can share buffers on compatible devices and prepare reusable zero-copy aliases. Program compute Graphs can replay within an active borrow scope. The gswarp training workload exercised repeated tensor rebinding and memory retirement on these paths. [Zero-copy interop and stream ordering](zero_copy_interop.en.md) · [Graph bindings](graph_recipe_integration.en.md)

### Installation and upgrade

For standard 64-bit CPython 3.10–3.14 on Windows x64 or Linux x86_64 (glibc ≥ 2.35), run `python -m pip install --upgrade taichi-forge==0.7.2`. The frontend pins `taichi-forge-runtime==0.7.2`. For GitHub downloads, choose both 0.7.2 wheels for your OS and match the frontend wheel to your Python version. Unified libraries using the new compressed blocks require a runtime that reads unified LLVM index v3. CUDA release builds use Toolkit 12.8.1 and retain the OptiX 9.0 / 9.1 driver routing already available in 0.7.1 GitHub build 2.

Forge CI checks the source identities of the installed frontend and Runtime and runs CPU regressions on the Linux wheel candidate. GPU execution requires a runner with the corresponding device. [Release qualification and wheel checks](../design/pypi_release.en.md)

The frontend/runtime private ABI is **226**. The runtime reads up to persistent execution-plan version **29**. The base compiled-cache schema **106** has a CPU-specific revision of **109**. GFX metadata **24** applies to this release. [Full comparison between release tags](https://github.com/fancifulland2718/taichi-forge/compare/forge-v0.7.1...forge-v0.7.2)

<a id="071"></a>

## 0.7.1

**GitHub wheel build 2.** Install both build 2 wheels to use OptiX on R580. Forge tries OptiX 9.1 (ABI 118) and can use OptiX 9.0 (ABI 105) on compatible drivers. The Vulkan field layout fixes from runtime build 1 are included. [Installation guide](https://github.com/fancifulland2718/taichi-forge/blob/b9dafb2acd9a7cf44b541b9c92283da16938f7ee/docs/forge/install_release.en.md)

### Ship a numerical library from Python definitions

- **Produce.** `ti.aot.export_package` exports numerical entry points, shared functions, and readable Python for construction and scheduling from one or more modules. Target one backend or select `artifact_format="unified-bc-library"` to produce one portable LLVM library for x64, CUDA, and Vulkan. Device-specific operations still require the corresponding hardware and providers. [Package export](package_aot.en.md)
- **Prepare.** The runtime uses the selected device, model dimensions, resource layouts, and workgroup capabilities to compile portable code and shared helpers into device executables. Eligible entries defer inlining to this stage. Each instance owns its mutable state. Array contents and ordinary arguments can change between calls. Vulkan consumers can reuse compatible compiled kernels across processes. First-use costs depend on the entry and device. [Production and consumption](package_aot.en.md)
- **Perform.** Applications can select `ti.init(execution_mode="hybrid")` to keep script JIT and call packaged computations through normal Python imports. An application with only the compatible Forge runtime can use `ExecutionSession(mode="aot")`. Stable bindings and native Graphs can be reused. Supported pointer-block and bitmasked sparse layouts are rebuilt per model instance, with each instance tracking its own active nodes. [Calling examples](package_aot.en.md)
- **Incremental builds.** Keep the previous successful output, reuse the producer's `build_cache`, and export to a new directory. Unaffected definitions can reuse capture and compilation results. Distribute the export directory and its declared dependencies. The build cache stays on the producer. [Using the cache](package_aot.en.md)

### Other user-visible changes

- The CPU fast tier uses LLVM O1. Individual offline kernel cache entries can reach disk before process exit. Graph configuration reaches nested sequential and WHILE regions. Vulkan fixes cover RNG seed handling and concurrent RNG state updates. Selected reverse-mode paths on CPU, CUDA and Vulkan reduce redundant state and gradient operations. [Fixes and backend coverage](pending_fixes.en.md)
- `ti.solve` and `Matrix.inverse()` support additional fixed square dimensions through partial-pivot elimination. Tested sizes include dimension 32 on CPU and CUDA, and dimension 32 in f32 on Vulkan. Compile cost at larger dimensions depends on the device. [Local matrix solves](local_matrix_solve.en.md)
- Default Vulkan device selection prefers an eligible discrete adapter. Supported hardware rendering paths can call external providers such as OptiX through the runtime. Driver, adapter and resource requirements depend on the device and operation. [External hardware providers](external_hardware_providers.en.md)

The frontend/runtime private ABI is **226**. The runtime reads up to persistent execution-plan version **29**. The 0.7.1 PyPI wheels and GitHub wheel build 2 write cache schema **104** and use GFX metadata **24**.

**Upgrading from 0.7.0.** Use Forge frontend and runtime version 0.7.1. Entries sharing the same numerical code can specialize different scalar bindings. Ordinary scalar inputs stay live. Re-export packages from source to use the new format or resource capabilities. Ship the complete export directory, including `code.tcm`, `package.json`, `host/`, and required assets. The next section describes the published 0.7.0 release. [Deployment profiles](aot_deployment_profiles.en.md)

<a id="070"></a>

## 0.7.0

0.7.0 reduces compilation work and memory overhead for large kernels and Graphs,
expands AOT deployment, and fixes autodiff and backend execution issues.

### Highlights

- **Compilation and memory:** Less redundant work in static-loop expansion, repeated
  inlining and optimization passes. Large Graphs share immutable dispatch metadata;
  demand loading and artifact deduplication reduce unnecessary storage and preparation.
- **Launch configuration:** CUDA/Vulkan select block sizes at compile time for eligible
  loops and reduce empty workgroups when bounds are known. This covers `ti.ndrange`,
  `ti.grouped` and dense Fields lowered to range tasks. Explicit user settings are
  preserved, without benchmark searches.
- **AOT deployment:** Broader CPU/CUDA/Vulkan support for arguments, returns, ArgPack,
  ndarray gradient bindings and fixed Graph export. Described native algorithms and
  provider resources can be reconstructed; vendor libraries remain separate dependencies.
- **Graphs and concurrency:** Independent CUDA/Vulkan execution domains support
  per-submission parameters, GPU timing and completion-set waits. Eligible CUDA
  preprocessing, device WHILE and finalization can use a single native graph launch.
- **Rendering:** Improved Vulkan pipeline caching and resource reuse, SPIR-V scalar
  specialization, and traversal-time face filtering for OptiX batch queries.
  Python and native windows expose `get_scroll_delta()`.
- **Correctness:** Fixes for Vulkan SPIR-V/Struct cursors, autodiff, sparse storage,
  asynchronous resource retirement and window resize/close. Backend, layout and resource
  requirements are documented in the detailed references.

### Upgrading and compilation settings

- Upgrade `taichi-forge` and `taichi-forge-runtime` together and re-export old AOT packages.
  Old compiled caches rebuild automatically. The runtime remains Python-version-independent;
  the main package supplies the CPython-specific extension.
- Defaults remain `compile_tier="fast"` and `advanced_optimization=False`.
  **CompileIQ autotuning is disabled by default.** Compile-time launch defaults do not require it.
- OptiX now requires **9.1 (ABI 118, NVIDIA R590+ driver)**; the 8.1/9.0 adapters are removed.
  Release builds use CUDA Toolkit 12.8.1 / PTX 8.7. Official wheels do not require a local Toolkit.

The private ABI is **226**, persistent execution-plan version **27**, and compiled-cache schema **91**;
LLVM AOT metadata is **19/20**, GFX metadata **16**.

```sh
python -m pip install --upgrade taichi-forge==0.7.0
```

[Full changelog](changelog_0_7_0.en.md) · [Compilation options](cache_compile.en.md) ·
[AOT deployment](aot_deployment_profiles.en.md) · [Execution domains](cuda_execution_domains.en.md)


<a id="063"></a>

## 0.6.3

### Graph search and reusable execution

- Public `freeze → search_recipes → materialize` workflow for complete Graph
  execution plans with the maintained CompileIQ fork.
- External recipe providers, staged search, explicit budgets and repeated
  evaluation, checkpoint continuation and cross-process selection resolution.
- JSON and Markdown reports with measurements, failures, Pareto trade-offs,
  selection reasons and reuse context. Search does not change runtime defaults.
- Stable execution identity separated from live resource instances and memory
  observations; selection reuse does not serialize Python executables or AOT binaries.
- Broader eligible template/dense-Field recipes and clearer candidate-generation
  and execution-path diagnostics.
- Independent mixed-control materialization and transactional close/reset
  lifetimes; zero-task CUDA dispatches can be captured as no-ops.
- Optional compressed nested CUDA conditional recipes for supported control
  shapes, alongside the existing expanded alternatives.
- Public build-time execution selection and binding-admission diagnostics;
  opt-in GPU stage timing for supported cached Graph paths. Timing scope and
  unavailable measurements remain explicit rather than inferred from replay labels.

### Hardware and data integration

- Standard Windows/Linux runtime wheels include the optional basic ROCm/HIP
  backend (`ti.amdgpu`). Users supply HIP, its driver and linker. Default backend
  selection is unchanged; advanced Graph/rendering features are not included.
  See the [ROCm guide](rocm_backend.en.md) for requirements and build inputs.
- Public capability, provider status, execution and memory reports, with explicit
  operation-specific Graph/search support.
- Prepared and recorded matmul, sparse operations, FFT and contraction regions
  backed by user-provided libraries; optional Vulkan FFT/Parallel Sort and
  Toolkit source addons.
- Texture sampling/storage and Graph binding improvements, typed ray-hit outputs,
  dense-storage ray bindings and Vulkan acceleration-structure arguments.
- Managed texture mip/subresource views, raster device outputs/prepared draws and
  explicit Vulkan SPD plans.
- Vulkan gradient/mip sampling, anisotropy and LOD controls; depth comparison
  sampling and depth-only passes for shadow-map consumers.
- Vulkan graphics supports multiple color attachments, per-attachment blend
  equations and depth state, including floating-point and integer targets.
  The convenience `RasterPass` remains RGBA8; use the low-level graphics API for HDR.
- Native Vulkan/OptiX ray programs, compact occlusion queries, alpha-mask
  filtering and imported opacity micromaps within documented device/provider
  limits. These do not supply an application renderer or transparency algorithm.
- Public GPU display-target borrowing and opt-in consumer completion support
  bounded asynchronous source reuse. Existing Graph-to-Canvas device ordering
  remains distinct from permission to overwrite an in-flight source.
- Prepared sort, compact/unique and operator plans for fixed-binding reuse.
- Device-resident cuSOLVERDn Cholesky and AmgX data paths within their documented
  dtype, layout and lifetime contracts.

### Fixes and upgrade notes

- Updated HIP ABI handling, Windows AMDGPU builds/binary linking and separate
  CUDA/AMDGPU allocation ownership. Inclusion in the wheel does not mean every
  AMD GPU/driver combination has been qualified on hardware.
- Corrected Vulkan storage-texture writes and preservation of storage image
  formats, mixed Graph submission boundaries and texture transitions.
- Corrected retired Graph error handling, materialized-executor retirement,
  rejected-observation cleanup and reporting of linked graphics capability.
- Corrected lock ordering for texture creation versus Graph submission and
  concurrent compute/display recording; minimized windows continue pumping
  events. Completion tracking does not require a default global synchronization.
- Reduced repeated binding/preparation work and improved control/solver execution;
  actual benefit remains workload-dependent.
- Deferred CPU argument-upload storage is reported separately from device memory.
- Use a compatible runtime/shim pair; equal source commits are not required.
  Complete-recipe search requires the maintained CompileIQ fork, not the base package.
- Old physical identity schemas or changed provider/evaluation contracts can
  require renewed measurements. Rebuild equivalent definitions and check
  applicability instead of copying live execution handles.
- Optional vendor libraries remain user-managed. OptiX uses Forge adapters/PTX
  with the application's compatible driver/vendor runtime. Installing a library
  does not automatically change an algorithm.
- Unsupported capture, dtype/layout or numerical combinations must not be
  treated as supported because a capability probe or ordinary kernel succeeded.

Usage: [Graph execution](graph_runtime_optimization.en.md),
[recipe integration](graph_recipe_integration.en.md),
[hardware/providers](external_hardware_providers.en.md) and
[API reference](forge_api_reference.en.md). For rendering, see
[native ray programs](native_ray_programs.en.md) and
[display ownership/completion](display_frame.en.md).

## 0.6.2

- Expanded Graph-private storage, bounded/ordered physical dispatch and execution
  plans, active worklists and deterministic reduction choices.
- Improved reusable dense SNode executables, Graph replay/bindings, workspace
  ownership and nested telemetry.
- Expanded LinearOperator/SolvePlan composition, direct Field use and
  device-convergent execution for supported providers.
- Isolated the runtime/shim native link boundary and improved wheel compatibility.
- Added experimental limited MUSA support; this is not general CUDA parity.

Check operation-specific provider tables when upgrading; a backend being
available does not imply every solver, graph or hardware operation is supported.

## 0.6.1

- Added task manifests, explicit task-launch policies and dispatch labels for
  correlation with Graph/kernel diagnostics.
- Expanded device-resident worklists, bounded and nested Graph execution and
  submission telemetry.
- Improved SNode creation/destruction, dense binding reuse and sparse runtime
  lifetime behavior.
- Expanded solver-plan/recordable operator composition, direct Field bindings
  and workspace-lane submission.
- Improved native CUDA primitives and runtime/JIT resource handling.

## 0.6.0

- Added structured Graph while/if/switch, bounded nested control, explicit
  telemetry and Vulkan device-written indirect dispatch.
- Added runtime-bound LinearOperator, experimental SolvePlan/batch plans and
  provider-specific Krylov solvers with fixed-pattern value updates.
- Added managed dense storage views, DLPack/external-allocation interoperability
  and CUDA–Vulkan shared display paths.
- Standard CUDA primitives use driver-only providers; ordinary execution does
  not require CUB/CUDART or a local Toolkit.
- Improved cache coordination, runtime lifetimes, numeric/AD handling and UI layout.

When upgrading, use public `method="auto"` or documented explicit methods,
not development-only `cuda_cub*` references. Query backend capabilities for
indirect/control features and recheck numerical tolerances. Runtime and shim
distribution versions must be compatible; commit equality is not the criterion.

## 0.5.0

- Added dense scalar/vector/matrix Field Graph bindings and definition-time
  `template_args`.
- Hardened asynchronous compute/display submission, backend failure handling,
  graph/resource lifetimes and reset behavior.
- Added public runtime statistics/trace and Graph execution diagnostics,
  completion tickets and strict runtime argument contracts.
- Added native capability descriptors, consecutive RLE/unique and reusable
  segmented reduction/scan layouts.
- Reduced retained runtime memory for small applications.

Native algorithms, the original Graph modernization, PrimitiveSequence,
DisplayFrame and compile profiling were already available in earlier releases;
they were not introduced in 0.5.0.

## 0.4.25

- Added `poll=False` to GGUI event-reading APIs and prevented redundant
  per-frame native-cursor updates, so `window.show()` can remain the only
  event pump in asynchronous render loops.
- Balanced empty ImGui frame lifecycles with `EndFrame()` and skipped
  unnecessary ImGui draw submission.


## 0.4.24

- Packed common CUDA/Vulkan Field and ndarray images to RGBA8 on the device,
  and used a direct host path for contiguous `uint8` RGBA NumPy images.
- Reduced render-only frame overhead and corrected package/version metadata.


## 0.4.23

- Split the platform-native runtime into `taichi-forge-runtime` while keeping
  a small per-CPython `taichi-forge` shim.
- Fixed repeated Vulkan ArgPack updates and dense CPU/CUDA native-field access
  after sparse SNode creation.
- Added device-side numeric checks/metrics and native Graph result nodes.
- Hardened Vulkan ArgPack mapping, small-integer SPIR-V, CUDART linkage,
  version propagation, and release workflows.
- Retired obsolete compile/runtime switches; consult the options guide when migrating old configuration.


## 0.4.2

- Fixed ArgPack allocation lifetime, Vulkan small-integer fields,
  Vector/Matrix ndarray release, and the internal PrefixSum warning.
- Fixed hidden/offscreen GGUI window teardown and early Vulkan sparse-SNode
  inactive-read/full-activation failures.


## 0.4.1

- Added `ti.compile_kernels()`, `ti.parallel_compile()`, expanded
  `ti.compile_profile()`, compile tiers, and offline-cache sharding/locking.
- Modernized Graph execution below the existing GraphBuilder/CGraph API and
  added Forge native replay nodes and `PrimitiveSequence`.
- Added `ti.ui.DisplayFrame`, `Canvas.submit_frame()`, display statistics,
  direct packed-u32 Vulkan rendering, texture upload, and bounded in-flight
  frame handling.
- Optimized native primitive plans, workspace reuse, dense-field routes, and
  GGUI staging.


## 0.4.0

- Added the stable Forge sort dispatcher plus CPU/CUDA/Vulkan sort, scan,
  compact, reduce, histogram, transform, gather, scatter, scatter-add,
  bucket-builder, and grouped-reduce paths.
- Added reusable native plans/workspaces, capability-based `method="auto"`
  fallback, multi-dtype support, and Vulkan shader implementations.
- Added StructNdarray opaque payload and scalar/tensor member-view paths.
- Added Vulkan offscreen support and Linux/GCC wheel-build fixes.


## 0.3.13

- Added experimental fixed-capacity Hash SNodes on CPU, CUDA, and Vulkan.
- Added optional active lists, compact child pools, probe/list-generation
  telemetry, tests, and benchmarks.


## 0.3.12

- Added deterministic CUDA pointer slots, fast reset, sparse-list reuse, and
  safer pool lifetime management.
- Improved Vulkan list-generation reuse, descriptor/resource caches,
  task-adaptive SPIR-V optimization, lazy submit, and runtime statistics.
- Made GGUI windows retire during reset and added pipeline-cache persistence.


## 0.3.11

- Added per-SNode CUDA sparse-pool auto-sizing with `element_list` budget
  tracing and LLVM runtime diagnostics.


## 0.3.9

- Used `vk_max_active` as an explicit capacity hint for Vulkan pointer SNodes
  and CUDA sparse-pool sizing.
- Completed the first broadly usable public Vulkan sparse-SNode line.


## 0.3.7

- Reverted unsafe implicit CUDA sparse-pool auto-sizing and restored the
  conservative behavior while measurements continued.


## 0.3.5

- Added intermediate-list-generation controls, ballot/grid-dimension
  improvements, and explicit CUDA sparse-pool tuning knobs.


## 0.3.4

- Added clear-on-deactivate behavior for bitmasked nodes.
- Fused two-level sparse deactivation and fixed index validation.


## 0.3.2

- Added deterministic-slot pointer activation to remove the full-activation
  CAS/spin device-loss path.
- Kept a documented fallback for layouts that cannot use deterministic slots.


## 0.3.1

- Made inactive Vulkan pointer-cell reads return the dtype zero value through
  an ambient zone.
- Hardened pointer allocation, freelists, nested SNode list generation, and
  allocator metadata.


## 0.3.0

- Introduced experimental Vulkan `pointer`, `bitmasked`, and `dynamic`
  SNode support, including SPIR-V list generation and pointer allocation.
- Introduced the experimental Vulkan quantized-field gate. Unsupported
  quantized operations continued to reject rather than silently miscompile.


## 0.2.4

- Expanded per-kernel optimization levels, compile profiling, materialization
  fast paths, source/backend cache separation, and atomic cache writes.
- Added cached/parallel SPIR-V code generation and optimizer reuse while
  preventing nested compiler-pool oversubscription.
- Added memory-pool statistics, Vulkan buffer pooling, compiler telemetry, and
  updated MSVC/UTF-8/toolchain dependencies.


## 0.1.3

- Established the `taichi-forge` distribution and `taichi_forge` import
  identity on the LLVM 20/scikit-build-core toolchain.
- Added the first compile profiling, cache warmup, compiler-tier, and
  backend-separated cache controls.
- Published the Python 3.10-3.14 Windows/Linux wheel line.


## 0.1.2

- Fixed remaining Python import/rewrite issues.
- Exposed the CUDA compile option in the release build path.


## 0.1.1

- Renamed the Python import tree from `taichi` to `taichi_forge`.
- Fixed scikit-build-core install paths, manifests, package data, examples,
  and internal imports for the new package identity.


## 0.1.0

- Migrated the Python build to scikit-build-core and established the initial
  `taichi-forge` distribution identity.
- Began the Forge-specific build/toolchain and compiler-configuration line
  while retaining the upstream Taichi DSL model.
