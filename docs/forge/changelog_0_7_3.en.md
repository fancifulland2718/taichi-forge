# Taichi Forge 0.7.3 changelog

[中文](changelog_0_7_3.zh.md) · [Upgrade notes](release_notes.en.md#073) · [Commit index](changes_0_7_3.md)

This guide groups changes since 0.7.2 by workflow. Each section covers new functionality, corrections and relevant limits. The index also lists test, example, documentation and build changes.

## Meshes, queries and moving geometry

- [Geometry](geometry_integration.md) now owns Mesh and MeshTaichi and retains the language aliases. Connectivity uses logical indices. Reordered field transfers, copies, vertex loops and gradients preserve that order. Proxies expire with their backing fields.
- Cells and surfaces can share live positions, oriented boundaries, physical triangle supports and corner attributes. Closest-point queries expose projection residuals and weights for material sampling, reverse scatter and contact loads. Explicit precision choices preserve double inputs.
- Finite rays, closed segments, occlusion and distance queries distinguish endpoints, ties and degenerate features. Fixes address thin triangles, nearly parallel axes, near-tangent round sections and near-surface roots. Local geometry includes signed distances, surface points, normals and clipping.
- Morton BVHs support device rebuilds and level refits in Graph replay. Tree depth, workgroup size and active rows guide refits and queries. Indices can reuse sort bindings, leaf rows and query order. Refit after moving vertices and rebuild after topology changes.
- Local forward and reverse differentials cover discrete curves, surfaces and hinges. The smooth turning vector works on straight chains. Unsigned turns, dihedral branch cuts and closest-feature changes still need explicit handling. Additions include fixed-side cylinder paths, perspective correction, lens distortion, grid traversal and trilinear interpolation.

## Experimental interfaces and research scope

- Opt-in work covers world-local surfaces, triangle and hinge caches, fixed-support sliding and picking derivatives, shells, tetrahedral embedding, material points, radius neighborhoods, open chains and tubes. Reuse depends on the relevant topology, position, support or cell revisions.
- Research code also explores volume and inertia integrals, seam and topology diagnostics, contour extraction, shared instances, convex partitions and compounds, posed distance bounds, grid and terrain queries, and vertex–face, segment and sphere sweeps. Some methods return intervals or unresolved results and require host review. See the [geometry guide](geometry_integration.md#other-opt-in-functions) for public entry points and limits.

## Numerics and automatic differentiation

- [Rotations and poses](rotation.md), [small solves](small_operators.md) and stable increments cover scalar-first quaternions, Euler axis order, signed SVD, eigensystems, pivot checks, quadratic roots, and determinant and norm changes. Fixes address extreme scales, zero perturbations and explicit f64 under f32 defaults.
- Callers can choose ties-to-even or ties-away rounding. Fixes cover complex division, roots, logs and powers, negative bases with integral exponents, `frexp`, nonfinite classification, vector rounding and signed zero. Host and device fixes cover truncating integer division, remainder, narrow comparisons, bit counts and unsigned transfers.
- Tape retains kernel value arguments, changed ArgPacks and index maps. Corrections cover adjoint resets across loss storage, repeated reverse passes, masks and shared branches, dynamic tensor components, mesh vertices, quotients, tangent and `atan2`. Vulkan reverse loops use invocation-local histories. Gather adjoints account for scatter atomic support.
- Vulkan mixes invocation seeds and adds 64-bit random words, double uniform draws and normal sampling. Individual draws may differ across versions. The offline cache refresh targets kernels containing random draws.

## Sparse solvers, parallel algorithms and Graphs

- Fixed-topology BSR accepts block sizes 2–12. Small f32 block inversion supports sizes 1–12, partial pivoting, regularization and per-block status. Nonsymmetric blocks can serve as fixed right preconditioners. GMRES can reuse setup after coefficient changes. See the [solver guide](physics_sparse_solver_selection.en.md) for CUDA library requirements.
- [Krylov solvers](field_krylov_numerics.md) check residuals against the stored solution. Fixes cover BiCGSTAB warm starts, scale breakdown and batched CG completion. PCG pins approved preconditioner generations. Async sessions retain resources until work completes.
- Device queues can reserve whole runs or writable prefixes. Additions include workgroup scans, batched vector packing and grouped reductions. CUDA changes cover warp reductions, radix passes and payload movement. Vulkan accounts for subgroup support, scratch space and atomics in prefixes, tails, sorting, compaction and f32 scatter. Some specialized Graph reductions remain CUDA-only.
- Graphs and frozen plans check bindings, dynamic dimensions, write inventories and live storage signatures. Vulkan handles eligible flat branches on device and chunks masked loops. Independent domains accept per-submit floats. Execution queues, completion tickets and borrowed resources have clearer lifetimes.

## JIT, arrays and unified AOT

- JIT reuses eligible scalar frontend IR within a single kernel compilation by default. Template keys preserve types and floating bit patterns. Fixes cover Python 3.14 assertions, default integer widths, temporary views, rank-zero array padding and fractional index bounds.
- GPU transfers can be shared across equivalent NumPy views and preserve reads through aliased arguments. CPU rejects overlapping bindings that need separate staging. Fixes cover full tensor transfers, 64-bit field fills, sparse node recycling and contended hash tombstone retries.
- [Unified export](package_aot.en.md) tracks dependencies by defining module, owner and caller. It handles inherited methods, qualified calls, optional members, nested types, sequence lengths and transactional rebinding of independent sequences. Fixed layouts and guards prune impossible variants. Model-dependent loops, assertions and resource choices can wait until Prepare.
- With a source root and directory cache, local builds reuse declarations, captures and unchanged numerical code. Eligible formula edits, helper extraction or renaming, and isolated subpackage changes can replace bodies or relink callers. Completed captures can survive recoverable errors. Unproven dependencies or layouts can still require broader rebuilding.
- Prepare checks per-argument strides, shapes, scalars and selected allocations. Vulkan can reuse shaders across irrelevant layout changes and the standalone Runtime enables offline caching by default. Fixes cover retirement of temporary storage and dependent calls, conditional borrows, nested ArgPacks, separate forward and reverse bitcode entries, C++ result bindings, classic Graph metadata and texture collections.

## Graphics, display and input

- GGUI events carry device, physical code, scancode and modifiers. More function keys, keypad keys and mouse buttons are available. Text and repeats are opt-in. Interactive examples drain the queue once per frame when `show()` polls. Held-state queries remain available.
- Compatible resizes preserve pending widgets and depth readback follows framebuffer size. Fixes cover the Linux display connection during Vulkan teardown, classic GUI font lookup and cleanup after initialization failures. Borrowed AOT programs can serve GGUI and shared display operations release the GIL.
- Fixes cover particle radii under orthographic and perspective cameras, texture channels, upload ordering, disjoint mip transfers and paired readback. PIL uploads and staged NumPy vertices for direct raster passes are available. Fluid examples share buffers and display the frame just written by the Graph.

## Devices, diagnostics and distribution

- Vulkan fixes cover same-thread field accesses, storage visibility at workgroup barriers, ArgPack write ordering, reflected descriptor slots, pool rotation and 64-bit atomic alignment. Eligible value-only real functions are supported. Interop considers device features and queues. See the upgrade notes for shared atomic, CAS32 seed and ray tracing controls.
- CUDA fixes cover ordering between synchronous host uploads and nonblocking Graph consumers, replay slots, stream context and warp instruction targets. cuBLAS and cuSPARSE paths are configurable. Device and loading errors include target, task, launch dimensions and driver context. The Linux VkFFT provider narrows symbol exports.
- [Execution diagnostics](execution_diagnostics.en.md) correlate preparation, submission, tickets, tasks and first faults. CUDA reuses events on submission streams and Vulkan batches timestamps. Reports separate measured intervals from coverage gaps. Save reports before reset. CLI, C API, LLVM, archive and device initialization errors retain more original context.
- Manual Runtime builds can reuse compiler objects and independently validate wheel origins and dependencies. Installation, migration and qualification guides and [five examples](showcase.en.md) have been updated. Release assets include sources and documentation. Hardware-dependent paths still need validation on the deployment device.
