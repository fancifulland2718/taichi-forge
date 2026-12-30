# Taichi Forge documentation

[中文](index.zh.md)

The [0.7.3 concise reference](reference.en.md) covers installation, JIT, Graph and AOT execution, performance settings and upgrades.

## Versions and installation

**Taichi Forge 0.7.3.** Try [discrete curves](geometry_integration.md#discrete-curves), [local surface geometry](geometry_integration.md#local-geometry), [block preconditioning](physics_sparse_solver_selection.en.md) and [execution diagnostics](execution_diagnostics.en.md).
[Install 0.7.3](install_release.en.md#published) · [Changes and AOT compatibility](release_notes.en.md#073)

**Published version.** Install from PyPI below or use the [GitHub release wheels](install_release.en.md#published). See [release notes](release_notes.en.md) and [fix records](pending_fixes.en.md) for previous versions.

```bash
python -m pip install --upgrade taichi-forge==0.7.3
python -c "import taichi_forge as ti; print(ti.__version__); print(ti.__file__)"
```

Import `taichi_forge`, not `taichi`. Pip installs the compatible native runtime
dependency; do not require runtime and Python shim Git commits to match.
Ordinary CUDA needs a driver, not a local CUDA Toolkit. Vendor libraries and
Vulkan shader-compilation addons have explicit extra requirements.
Standard Windows and Linux wheels include basic `ti.amdgpu` support. HIP,
its driver and linker remain user-installed and are optional for other backends.
See [external providers](external_hardware_providers.en.md),
[Linux setup](linux_revalidation.en.md) and [source builds](build_wheels.en.md).

Release artifacts, source archives and maintainer steps: [release process](../design/pypi_release.en.md).

### API labels during beta

Use `experimental` for a released interface whose intended functionality is
still incomplete. Once implemented, use the regular name and document the
verified backends, data types, execution modes and remaining limits separately.
Check the support tables for [primitives](native_algorithms.en.md) and
[solver plans](linear_operator.en.md). Compatibility aliases reflect older naming.

## Choose a task

| Task | Start here |
| --- | --- |
| Run a kernel and reuse a Graph | [Quick start](quickstart.en.md) |
| Compute curve and surface derivatives or query a mesh | [Geometry guide](geometry_integration.md), [compatibility and limits](geometry_integration.md#geometry-compatibility-and-limits) |
| Understand branch variable merging | [Language semantics](language_semantics.en.md) |
| Migrate Python ndarray annotations and NumPy inputs | [Array compatibility](python_array_migration.en.md) |
| Track public Python API findings and individual fixes | [Issue inventory (Chinese)](python_api_issue_inventory.md) |
| Solve local square systems inside kernels | [Local matrix solves](local_matrix_solve.en.md) |
| Deploy AOT without Python | [Standalone C/C++ SDK](aot_sdk.en.md) |
| Export a Python numerical module and call it on x64, CUDA or Vulkan | [Definition-package AOT walkthrough (development builds)](package_aot.en.md#export-and-call-a-numerical-module) |
| Schedule CUDA/Vulkan compute domains; configure CUDA/Vulkan association | [Execution domains](cuda_execution_domains.en.md), [experimental CiG initialization and limits](cuda_vulkan_cig.en.md), [Vulkan external buffers](vulkan_external_buffers.en.md) |
| Wait for any JIT/AOT completion | [Completion sets, timeout and cancellation](completion_wait_sets.en.md) |
| Choose an application AOT format and package layout | [Deployment profiles](aot_deployment_profiles.en.md) |
| Select the basic AMD GPU backend | [ROCm/HIP setup and limits](rocm_backend.en.md) |
| Find a public symbol or supported input | [API reference](forge_api_reference.en.md) |
| Choose initialization/compile settings | [Options](forge_options.en.md), [compile/cache](cache_compile.en.md), [trade-offs](compilation_tradeoffs.en.md) |
| Migrate a Taichi Graph | [Migration](graph_migration_guide.en.md), [dense Field Graph](dense_field_graph.en.md) |
| Bind, submit, wait, close or diagnose a Graph | [Graph execution](graph_runtime_optimization.en.md) |
| Trace host work, profile tasks or share an error report | [Execution diagnostics](execution_diagnostics.en.md) |
| Search, report and restore a complete recipe | [Recipe integration](graph_recipe_integration.en.md) |
| Sort, scan, reduce or reuse a primitive plan | [Native algorithms](native_algorithms.en.md), [sort](sort_api.en.md) |
| Use a field/view without staging | [Storage views](storage_views.en.md), [interop](zero_copy_interop.en.md) |
| Choose sparse storage | [Layout selection](sparse_layout_selection.en.md), [Vulkan sparse](sparse_snode_on_vulkan.en.md), [hash](hash_snode.en.md) |
| Solve a linear system | [Operator/SolvePlan](linear_operator.en.md), [sparse API](sparse_runtime_and_linear_algebra.en.md), [solver selection](physics_sparse_solver_selection.en.md) |
| Use optional GPU libraries, ray, texture or graphics | [Hardware/providers](external_hardware_providers.en.md), [hardware API](forge_api_reference.en.md) |
| Present an image | [DisplayFrame](display_frame.en.md) |
| Use native raster/ray programs and Graph consumers | [Native programs](native_ray_programs.en.md) |

## Reading contracts — humans and agents

- A capability query, explicit execution, Graph recording and recipe search are
  different support levels. Check the operation's backend, dtype, layout and
  lifetime requirements, not just whether its module can be imported.
- Use public symbols and examples. Underscored modules, implementation class
  names and private environment switches are not integration APIs.
- Prepare fixed layouts/bindings outside the repeated loop. Data may change in
  place only where the API permits it; structural changes require re-preparation.
- Wait before CPU consumption or unsafe resource reuse. `close()` and
  `ti.reset()` invalidate retained execution objects; rebuild rather than retry
  with stale handles.
- Search metrics are caller-defined. Measure the complete useful operation,
  retain failures and memory costs, and distinguish setup from steady execution.
  A correct selected recipe is not a universal performance guarantee.
- Search uses the [maintained CompileIQ fork](https://github.com/fancifulland2718/CompileIQ).
  It evaluates complete recipes; it does not tune individual CUDA kernel parameters.
- For an issue report, include package/backend versions, the public call,
  declared resource shapes and a minimal reproducer. Do not post private data.

The [language tutorials](../lang/articles/about/overview.md) explain the inherited
Taichi programming model. [Contributor documentation](../lang/articles/contribution/contributor_guide.md)
serves source development, not the application API contract.
