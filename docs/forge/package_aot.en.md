# Definition-based AOT packages

[中文](package_aot.zh.md) · [Standalone AOT SDK](aot_sdk.en.md)

Export a distributable library from existing decorated Python definitions. The producer uses the Forge frontend. Applications can run with the matching runtime alone. Supported entries depend on their resource layouts, device operations and providers.

## Resource declarations and storage views

Current source accepts `ti.ResourceScope(self)` and `ti.ndarray_view(field)`.
With `from taichi_forge import ResourceScope as Scope, ndarray_view as view`,
call `Scope(self)` and `view(field)` directly in host code. The previous
`ti.experimental.ResourceScope` and `ti.experimental.ndarray_view` spellings
remain available. The exporter lowers calls. It rejects returning the constructors
themselves to the standalone Runtime. Package host views accept whole storage
only. See [storage views](storage_views.en.md) for other uses.

Supply a value in the declared domain when calling `scope.static`. If all
reads of another static member on the same owner share a proven branch,
Prepare reads and validates that member only in that branch. For example,
if `self.child` is used only inside `if ti.static(self.mode == 1)`, it can
be absent after switching to another mode. Switching back to mode 1 checks
for missing and out-of-domain values again. A bound Graph keeps its snapshot.

Packages that record these guards require a Runtime supporting definition
package format 107. Guards cover direct boolean tests, negation, and equality
or inequality with boolean or integer literals on boolean and i32 options.
Keep the declared attributes for reflective reads, differing guards or
unresolved calls.

## Export and call a numerical module

Use a Forge frontend and matching runtime build that include definition-package export. Save this ordinary kernel as `src/small_engine.py`.

```python
import taichi_forge as ti


@ti.kernel
def twice(x: ti.i32) -> ti.i32:
    return 2 * x
```

**Produce.** Make `src` importable in the producer process and run the following from the project directory. Choose a new output directory outside `src` for each build. The default unified target set is x64, CUDA and Vulkan.

```python
import small_engine
import taichi_forge as ti

ti.aot.export_package(
    small_engine, "dist/small-engine", artifact_format="unified-bitcode-library",
    build_cache="build/producer-cache",
)
```

For a **device-specific** build, use `arch="cuda", artifact_format="cuda-bitcode-library"`, `arch="x64"`, or `arch="vulkan"` in place of the unified format. In the **unified** format, passing `arch` restricts the allowed consumers. The archive carries portable numerical code and compatible shared helpers. Prepare lowers that code for the selected device. Device-specific operations still require the corresponding capabilities and providers.

Target-qualified names and their legacy aliases are listed in the [artifact format guide](aot_deployment_profiles.en.md). CPU bitcode distinguishes `x64` (x86-64) from `arm64`; `cpu` still selects the native architecture.

A unified archive can store variants of one definition in a shared compressed block. Archives using these blocks require a Forge Runtime that reads unified LLVM index version 3. The runtime decompresses the block on demand when it first needs the code for an entry. Each variant keeps its own content hash.

Distribute the whole output directory. `code.tcm` holds numerical code and execution contracts, `host/` holds readable Python for construction and scheduling, and `package.json` maps imports to entries and records payload identity. Include any assets emitted by the exporter. Install the compatible Forge runtime separately.

For incremental exports, keep the previous output and select a new destination. Supported formats use the configured offline cache by default. Set `build_cache` to a directory to choose a producer workspace, or to `None` to disable package caching for this export. The cache stays on the build machine.

With `source_root` and a directory cache, unified exports use the last successful build record by default. An unchanged tree, compiler and request can reuse the package before declaration analysis. Local changes first select affected functions and entries. Adding or removing a module in an isolated, fully exported subpackage can rebuild just that subtree and relink it. Shared dependencies and resource changes can widen the scope. Set `TI_AOT_BUILD_LOG=1` to see the selected path and timings.

When switching configurations, retain a separate output directory for each one. The frozen index checks the latest build and up to three earlier receipts. It verifies the requested tree or copies a retained tree to a fresh destination while checking file digests. The index keeps build metadata and producer references. It cannot restore deleted outputs on its own. Eviction leaves application directories untouched. Local edits still use the latest published baseline.

The producer keeps a complete current declaration file. When a new build is published, the index can store older declarations of at least 1 MiB as exact byte ranges from a retained file plus the remaining bytes, if this saves space. A whole-package hit does not expand them. The first edit after a switch can reconstruct a file and checks its digest against the receipt before reuse. A missing or damaged reference invalidates that shortcut. Before evicting a referenced file, the index restores any surviving records that depend directly on it. These files stay in the build cache.

For native object reuse, keep both the offline cache and the local build
receipts in private user directories. Changing `build_cache` alone does
not move device objects. If other users can replace files through an ancestor
directory, native reuse is refused and the producer recompiles missing code.
A static family receipt selects objects directly. Without it, the producer
checks candidate dependencies individually. For device-specific exports,
`TI_AOT_BUILD_LOG=1` reports successful direct restores and attempts as
`restored native capture objects`. Whole-package reuse and relinking are
separate paths.

Direct reuse assumes deterministic inputs from the source tree and active Forge toolchain. Keep the cache and output outside that tree. Use the explicit recipe below for additional configuration files, external installations or generators.

The frozen cache ignores the scratch directory variables `TEMP`, `TMP` and `TMPDIR`, and the stream encoding `PYTHONIOENCODING`. Workers still inherit these settings. If your generator uses any of them to select content, include the values in the recipe's `settings` and declare the files it reads in `inputs`.

If the only change to `sys.path` after cache creation is prepending the declared `source_root` once, the unified request matches one created after that setup. Pre-import recipe checks still use the original path. The worker's actual import order, targets, capabilities and compiler options remain part of the request.

A deterministic freeze recipe can reuse its entire definition tree before importing the frontend. Create `taichi_forge_build.FrozenBuildCache(cache_dir, inputs=[...], toolchain=[...], settings=...)` for each attempt. Declare all source, configuration and external files read by the producer. Call `reuse(output)` before exporting. On a miss, run the normal export at a fresh destination and call `record(destination)` after it succeeds. Keep the last published directory for restoration to another destination. Wheel-only examples and guides can then be packaged independently.

For a version 2 public Python Host wheel, call `cache.public_host_wheel(staged_spec, fresh_output_dir)` after the frozen build has checked its inputs. It returns the path to the wheel for final assembly. Stage the wheel recipe, project metadata, examples and guides together in a private directory, with the declared Python module sources outside it. Changes confined to numerical definitions can then reuse the verified Host wheel. Changes to a public module, an example, the recipe or the declared toolchain cause it to be rebuilt.

For a deterministic unified library, pass the recipe directly to the exporter. Create a new recipe for each request, retain the last successful output and choose a fresh destination.

```python
from taichi_forge_build import FrozenBuildCache

recipe = FrozenBuildCache.for_unified(".cache/producer", src, inputs=[config],
                                      settings=build_settings)
ti.aot.export_package(modules, destination, source_root=src,
                      artifact_format="unified-bitcode-library", build_cache=recipe)
```

Keep the cache outside the source and toolchain directories. For production, create a dedicated environment outside the source tree with `python -m venv .producer`. Use its Python to install the project's producer requirements and run the export. A virtual environment with `--system-site-packages` includes the shared installation in every input scan.

The factory tracks the interpreter, Forge, visible `site-packages`, explicit `PYTHONPATH` overlays and active directories or archives named on path lines in `.pth` files. An editable install can also resolve imports through executable Python in a `.pth` file or a custom import hook. If the build uses such a checkout, pass its source directory in `toolchain`. Put additional build script inputs in `inputs`, including data read from outside the tracked directories. If the cache falls inside a tracked directory, the factory returns `None` and the export can proceed without a frozen recipe.

The exporter checks the requested roots, targets, capabilities and compile options. A shared calculation can use an ordinary module-level `@ti.func`, for example `step(alpha: ti.f32) -> ti.f32` returning `alpha * 0.5`. When the unified library stores that function separately and records its typed calls, changing the factor compiles one replacement per concrete signature and reuses the caller entries. A new independent kernel can establish the first such call during an incremental export. The resulting package is the baseline for the next edit.

Suppose the library already contains a separately compiled `geometry.point` function. To use it in an existing module-level kernel in `sampling`, add `from geometry import point as make_point` on its own line and call `make_point` in the kernel. Adding or removing this import and its calls can rebuild just the affected independent kernels when the module inventory stays fixed, only those kernels use the binding, and the producer can verify their typed calls. The exporter checks the source import graph again. Use `consumers("geometry.point")` to find the current callers. Other readers of the name, inlined calls or missing dependency records may require a wider build.

The indexed build cache can restrict declaration records for local relinking to the sources visited by the export and the projected Host modules. Input validation still covers the full declared recipe. Changes to inputs outside the package can also invalidate a retained result.

For a device method that reads fields through `self`, the captured resources are also part of its call interface. For supported floating-point coefficient edits to an independently stored `@ti.func` or `@ti.real_func` method, the unified producer can compile the body using its recorded argument types, return types and field bindings, then relink existing entries. Changing the field being read or the return type requires revisiting the affected calls.

An independent arithmetic edit can leave caller code and its original import keys intact. Use `implementations` to find the selected function body. The linker omits the original body only when every importing entry is known to use a replacement. Reverting the formula can restore the original body without rebuilding those entries. A clean build may give the same computation different caller symbols. When a change affects resources or invalidates the proof of local arithmetic, the producer checks the affected callers again. An independent route can be established again once all earlier uses are replaced and the new typed calls are covered.

Changes to argument or result types, or edits to a helper already inlined into a caller, can require rebuilding affected entries. Class kernel edits can reuse recorded receiver and template bindings. Resource declarations and template choices can require a full build. If the recipe fixes the entire invocation, it can call `recipe.reuse(previous_output)` before importing the engine. On a miss, pass the same recipe to the exporter at the new destination. Recipes that use numerical source text or annotations to configure other entries should pass a cache directory for those builds.

A Host loop can enumerate legal template combinations as immutable tuples. With template parameters `scale` and `negate` and an ordinary scalar `x`, these calls declare two combinations.

```python
def collect(self, x):
    result = []
    for row in ((2, True), (3, False), (2, True)):
        scale, negate = row
        result.append(self.evaluate(x, scale, negate))
    return result
```

All three calls execute in order. A Host method receiving a whole row can unpack it at the same arity or read a fixed index. Unless another call declares `(2, False)`, the package rejects it. Swapping the two distinct rows' flags changes the allowed combinations even though each column has the same set of values. Multiple legal combinations can share a numerical implementation.

Changing only `self.evaluate(5, 2, True)` to `self.evaluate(7, 2, True)` in a Host method can update just Host code and provenance. The exporter verifies the previous package, compares the whole module syntax tree with the old literal restored, and checks the ordinary scalar type by parameter name in each published implementation. This works for positional and keyword arguments. A change to a template value, an ambiguous receiver or inconsistent argument types requires checking the declarations again.

Edits can span public roots. With a stable module inventory, the unified linker can rebuild existing modules together with consumers of their compile-time bindings. The `rebuilt_modules` producer statistic lists the selection. A Host-only projection keeps the complete `code.tcm` unchanged. A private update can contribute zero numerical entries. The published package still requires at least one supported kernel. A change to shared storage, cross-module dispatch or the import scope can still require the full producer.

A unified recipe may pass `wheel_sources=("scene/loader.py",)` for public Python files shipped from the numerical source tree. Use this for modules whose source the recipe reads exclusively for wheel assembly unless they are part of the exported definition closure. The Host wheel tracks their contents. The numerical export tracks file additions and removals, and also tracks contents when the exported definitions include the module. Declare files read directly by build scripts, including dynamic reads of configuration, in `inputs`.

Unified builds, CPU bitcode builds and Vulkan builds can reuse a static configuration family when its capture records cover every visit. The producer checks the current entry, helpers and resource layout, including the reason a configuration lacked a required resource. If a record is missing or its dependencies changed, the producer explores that family again. Unified builds also reuse eligible Host bindings. The cache stays with the producer across successive edits and whole-package hits.

**Watch an export.** Set `TI_AOT_BUILD_LOG=1` in the build environment (PowerShell: `$env:TI_AOT_BUILD_LOG = "1"`, shell: `export TI_AOT_BUILD_LOG=1`). Run the usual command. Progress is written live to stderr. Use `2> build.log` to save it. Logging is off by default and its setting is excluded from the frozen recipe's build identity.

On a whole-package hit the recipe reports `up to date`. A selective rebuild lists affected definitions. An incremental producer that must revisit all declarations reports `full declaration scope`. For each numerical definition, the log shows its source position in the work list, its entry number within that source, and elapsed time. These counts describe scheduled definitions; a single definition can expand to many configurations. Unified exports also report the number of roots restored before capture (`restored`), reused after capture (`native-reused`), or newly compiled (`emitted`). Request times include the worker. Entry times are part of the producer stage that contains them.

**Prepare and perform.** Start a fresh process in the project directory with the exported package available. Select hybrid mode before importing the library if the calling script also uses Forge JIT.

In hybrid mode, retained Host code can use the current Program's GGUI window, layout and input APIs. Keep window creation, events, drawing and destruction on the main thread. A worker may submit or wait through a borrowed Runtime. Stop and join that worker before teardown. Standalone AOT has no desktop frontend, even if Forge is installed. Use offscreen rendering there.

For a temporary view of a persistent simulation, create `scope = package.storage_scope()` on the loaded package. Use `with scope.capture():` around construction and any later allocations the view owns. Retained Host functions can get the same factory with `getattr(ti, "package_storage_scope", None)`. Capture records newly allocated package Fields and ndarrays in the current context. Keep shared allocations outside it. Stop users of these buffers and retire their graphs before calling `scope.close()`. Closing drains the Runtime once for the group, drops affected call bindings and retires its storage. Other owners and the loaded module remain usable.

By default, `package.dense_storage_snapshot()` includes every live dense root in the package. A simulation that monitors its own storage can call `scope.check_empty(baseline)` with its package snapshot before the first capture, then use `package.dense_storage_snapshot(exclude_scopes=(scope,))` for subsequent checks. Only roots captured by the specified scopes are omitted. A scope from another package is rejected. Closing the view retires its roots and leaves the simulation baseline unchanged.

```python
import taichi_forge as ti

ti.init(arch=ti.cpu, execution_mode="hybrid", aot_package_paths=["dist/small-engine"])
from small_engine import twice

assert twice(7) == 14
ti.reset()
```

For a standalone Python application with the Runtime installed, use the same package and public import.

```python
from taichi_forge_runtime import ExecutionSession

with ExecutionSession(mode="aot", arch="x64", package_paths=["dist/small-engine"]):
    from small_engine import twice

    assert twice(9) == 18
```

These calls prepare eligible entries automatically. Prepare binds instance resources, specializes supported dimensions and layouts, and materializes executable code. Perform submits the work with current argument values and array contents. Measure first use, including prepare, separately from warm calls to completion. Producer export time belongs to the build.

Unified libraries specialize on array dimensions the kernel reads and on supported integer scalars explicitly selected for binding. Vulkan reuses code according to the layout words read across the specialized tasks. For example, changing the row width of an array used only in a removed branch can reuse the prepared code. Bind the full signature for each call. Storage and graph resources remain instance-specific.

With `fast_math` enabled, CUDA and Vulkan Prepare can evaluate branches on bound integers before inlining large nested helpers. For example, when a fixed flag disables a computation, Prepare still verifies its dependencies but can skip expanding its body. A flag supplied at run time keeps both paths available, including their writes.

The numerical policy comes from the exported signature. With `fast_math`, changing the inlining order can let the device compiler regroup sums or fuse a multiply and an add. For example, a dot product can round differently even when the same elements contribute. If a color channel crosses a quantization boundary, its integer value can change. If a calculation relies on separate product rounding, export it with `fast_math=False`. Strict floating-point and exact-product paths retain their original inlining order.

The standalone Vulkan Runtime uses the Forge offline cache by default. Set `TI_OFFLINE_CACHE_FILE_PATH` to choose a local directory or `TI_OFFLINE_CACHE=0` to disable it before launching the process. A borrowed Runtime follows the existing Program configuration. Only kernels with a persistent identity can reuse device code across processes. Array bindings, offsets and graphs still belong to the current instance.

Standalone CPU and CUDA runtimes keep Forge compilation results in memory by default. To reuse them across processes, set both `TI_OFFLINE_CACHE=1` and `TI_OFFLINE_CACHE_FILE_PATH` before creating the Runtime. Give each application a trusted, writable local directory. It holds executable code. Checksums detect damage or misplaced files but cannot authenticate writers. You can delete the cache and prepare again from the package.

The runtime still verifies the new payload and the selected dependencies. For immutable packages with all inputs present and no instance storage dependencies, an entry can reuse LLVM bitcode and the following compilation results across release directories.

- CPU entries retain unlinked object code for matching host features. Each process still resolves symbols and relocates the object.
- CUDA entries retain LLVM-generated PTX for the current target and features. Provider selection, driver module loading and resource binding still run on the current device. The driver manages its own cache and may compile PTX again on a miss. Experimental exact-product lowering bypasses this Forge cache.

The key covers the selected implementation, signature, specialized facts, effective compiler configuration, target and toolchain. Dynamic values still come from each submission. Instances, bindings and handles remain local. New records are written on normal Runtime shutdown. Early exit can require recompilation. Debug builds, mutable directories and ineligible entries keep their existing paths. The consumer cache is separate from `code.tcm` and the producer cache.

For Vulkan entries in immutable archives without SNode storage or absent resources, Prepare can summarize shape, layout and stride accesses along the selected helper calls. Loading still verifies the root and the helpers it uses. When the accesses are resolved, the compiler can look up device code before inlining helpers and rebuilding numerical IR. Unresolved forwarding and raw pointer access use the full reader.

See [Producing and consuming a package](#producing-and-consuming-a-package) for multiple source roots, target capabilities and incremental build details.

## Producing and consuming a package

### Inspect and deliver a unified library

Unified package exports write an indexed directory (version 5 with an explicit distribution, version 4 otherwise). Deploy the whole directory with a matching runtime. The same directory works with ordinary imports in an AOT execution session and with explicit loading. Existing version 2 directories can still be opened or migrated.

For a unified export with an explicit `distribution` and `source_root`, pass
a module name or a list of module names as the first argument. For example,
discover `["solver", "sampling.backend"]` and publish only `["solver", "sampling"]`
if clients import the solver and the sampling package. The package must be a
discovered Host module. Export submodules individually when clients import
them directly. A package *discovery* root includes its descendants.

The caller does not need to import the application or change its search path.
The producer still runs the application imports when needed. Use exact names
from the source tree. Existing calls with imported modules remain valid.
Keep one form per call. Check the public contract in `base.distribution` of
the `files_only=True` result. The sorted discovery inputs are available from
`open_indexed_library(path).build_metadata()["module_roots"]`.

Both spellings of the unified format use the same producer, index and incremental records. The return value of `export_package` remains a logical manifest. Its file inventory now includes the section objects. Use `files_only=True` to package files without expanding definitions. Use `taichi_forge_build.export_indexed_library` when the small descriptor itself is the desired return value.

```python
import small_engine
import taichi_forge as ti

ti.aot.export_package(
    small_engine, "dist/indexed", source_root="src",
    arch=["x64"], build_cache="build/indexed-cache",
    artifact_format="unified-bitcode-library", files_only=True,
)
```

For a subsequent edit, run in a fresh process with the same cache and a new output path. Retain previous outputs for verified whole-package hits. Declare additional recipe inputs with `FrozenBuildCache.for_unified` when required. A Host argument change can update only Host files and provenance. A compatible typed edit can update the archive and provenance while preserving the caller definitions. A changed binding can require rebuilding callers. The selected compiler may use a temporary unified slice. If a local update is declined, the producer can rebuild the full package. Set `TI_AOT_BUILD_LOG=1` to distinguish those paths.

**Migration.** If you already have a complete unified version 2 directory, keep it for comparison and rollback and publish from it instead.

```python
from taichi_forge_build import publish_indexed_library

publish_indexed_library("dist/small-engine", "dist/indexed")
```

Ship the resulting directory including `catalog.json`, `objects/`, `host/` and `code.tcm`. Use the normal `load_package(runtime, "dist/indexed")` context with a runtime that supports indexed version 4. Existing unified packages still load directly. Older runtimes and tools that parse the unified JSON structure should use the original directory.

The runtime can also inspect the package before opening a device.

The provenance section stores the minimum definition package version for
each emitted source module. Replacing a whole module recomputes the highest
requirement across the resulting library. A method update retains the
module's prior minimum because it sees only part of that module. Missing or
inconsistent version evidence requires full production for a module replacement.

Open `catalog.json` to browse modules, classes, methods and functions. The `variants` count includes shared physical entries. Several classes can refer to the same entry. Each `id` is local to one distribution. Use qualified names across builds. The `browse` method reads only the descriptor and catalog. Request `trace` to inspect implementations and admission rules.

The catalog groups concrete owners only when the input family declares the relationship. An `inputs` count on a class gives its number of concrete owners. Use `library.input_bindings(class_name)` for the input records. Pass the selected record’s `owner` to `trace` to inspect its layouts. A method shared by multiple inputs counts each distinct symbol once.

```python
from taichi_forge_runtime.aot import open_indexed_library

library = open_indexed_library("dist/indexed")
print(library.browse()["exports"])
print(library.browse("small_engine"))
entry = library.trace("small_engine.twice", "x64")
print(entry["implementations"], entry["contracts"])
```

For a method, pass the concrete schema name as `owner=` to inspect target layouts, provider paths and field groups. Each logical entry uses its own owner bindings along the full capture path, including child choices and owners supplied as arguments. Ambiguous paths stay unresolved. A missing declaration can indicate an external or dynamic binding. Actual inputs and resource presence are checked during preparation. `source_consumers(qualified_name)` groups recorded source dependencies by revision. `consumers(qualified_name)` reports typed routes in the archive. A source observation can be inlined or have no separately recorded implementation. After a typed replacement the original source observation can remain intact. Check the selected digest under `implementations` for the effective typed body. Neither query authorizes incremental reuse.

Use `symbol=` on `implementations`, `trace` or `storage` to select a physical variant within the definition. The example takes the first symbol for inspection. It makes no prediction about dispatch. The trace keeps logical aliases of that variant and the surrounding selection rules.

```python
name = "small_engine.twice"
symbol = next(iter(library.implementations(name)))
detail = library.trace(name, "x64", symbol=symbol)
storage = library.storage(name, symbol=symbol)
print(storage["imports"], storage["unindexed"])
print(sum(record["size"] for record in storage["records"].values()))
```

With native capture evidence, the producer records imported units once per distinct root. `storage` follows these references and the active typed replacements per symbol. `unindexed` lists symbols without a recorded import set, including older exports. For those symbols only roots and recorded typed calls are known. An empty import list by itself cannot establish that a kernel is a leaf.

The byte total counts distinct local records in `code.tcm`, including compressed data and local headers. Several units may share one block. This excludes the directory, contracts, resources and Host files. The first lookup verifies the entire archive. These ranges alone cannot be executed.

For shared entry contracts, `contract_imports` maps each recorded symbol to its physical records. An empty list means that all sections are inline. A missing symbol means the edges are unknown. Sum `size` in `contract_records` to count distinct external contract bytes separately from code. This excludes the inline entry document and its block. On relink the same edges keep shared sections live. The linker copies a retained block only if the new entries cover its entire byte range in order. Without these edges it recovers references from the previous entry documents.

The descriptor addresses eight sections by digest. Definitions use ordered references to shared argument and capture slots. Logical bindings retain their overrides. Opening verifies the payloads and keeps source discovery data compressed until `package.manifest` is requested. That property materializes the complete mutable view and may use substantially more memory.

To update a migrated distribution, publish a completed export to another fresh path with `previous="dist/indexed"`. Publication checks each previous section against the new serialized records and regenerates missing or damaged objects. It still reads the unified manifest, checks the round trip and copies the payloads. The new directory is self-contained. Retire an older distribution only after consumers have switched. Publishing an incomplete producer slice cannot supply missing application modules.

On opening a unified library, the runtime verifies all payloads, including Host modules that have yet to be imported. Imports execute on demand from the verified source snapshot. This avoids a second source read and retains a copy of the Host source in memory while the package is open. In-package timestamp bytecode cannot replace the verified source.

To reuse Host bytecode across releases, run `python -X pycache_prefix=/path/to/private-cache app.py`. Keep a trusted, writable directory outside the releases for each application. This Python setting is independent of the Forge numerical code cache. Verified source can reuse bytecode after a directory move or timestamp change. The cache key includes the source digest and retains Python's bytecode filename, cache tag and optimization suffix. Each package executes the module in its own namespace. Tracebacks use the current source path. The first run pays for writing bytecode. Restrict write access to trusted processes because the cache contains executable code.

#### Delivering an update between indexed releases

On the producer, keep the exact previous release directory and finish the new export first. Both indexed libraries must use format version 4 or later and be supported by the runtime. Write the packet to a new path outside both directories on a filesystem supporting hard links.

```python
from taichi_forge_runtime.aot import open_indexed_library

current = open_indexed_library("dist/current")
stats = current.write_update("dist/previous", "out/step.update")
print(stats["size"], stats["native_bytes"])
```

Transfer the packet over a trusted channel. The receiver needs the matching installation and a runtime with update support. Choose a fresh destination outside the previous installation.

```python
from taichi_forge_runtime.aot import open_indexed_library

installed = open_indexed_library("releases/previous")
installed.apply_update("inbox/step.update", "releases/current")
```

The installer accepts update versions 1 through 3. Compressed section ranges and batched archive offsets require version 2 or later. The installer copies the compressed bytes directly. Changes to the source inventory can reuse an unchanged import audit.

An update that copies an unchanged prefix or suffix of a Host Python file requires version 3. The writer uses this option only for a file at the same path in both releases when the estimated compressed savings cover the range description. Installation verifies even the replaced bytes of the old file and writes an ordinary complete Python file. This affects only the update packet. Ship the full directory if the installer cannot read the packet version.

Open `releases/current` normally. Installation verifies the previous files and the reconstructed target before publishing a complete independent directory. Keep space for both releases until consumers switch. The packet contains changed Host and index objects, plus instructions for copying matching native records and the remaining literal bytes. `size` measures the whole packet on disk. `native_bytes` counts literal archive bytes before packet compression.

Digests check integrity and do not authenticate a publisher. Keep both inputs immutable during publication and installation. A mismatched or damaged base requires the correct base or a full distribution. The procedure reduces transfer when records survive a rebuild. It still reads complete releases, writes a complete installation and preserves normal opening checks.

When the native archive changes, both the writer and the installer verify the entire previous archive while reading reusable ranges. Verification includes skipped and retired bytes. Reordered records can require additional range reads. A frozen update limited to Host files or provenance also verifies replaced and retired files while staging only the final contents. A later cache hit still checks the retained directory.

For a release with a separate Host wheel, check client imports against one explicit indexed distribution before starting a device. Run the existing inventory tool in the Forge checkout with the matching Runtime available.

```sh
python python/taichi_forge/tools/_host_inventory.py --spec host.json --library dist/indexed --consumer example.py --fail-on-missing
```

Repeat `--consumer` for other scripts. In a pure AOT session an exported top-level name reserves its subtree. A wheel file or a private dependency alone cannot provide a public path there. A namespace such as `engine` with only `engine.solve` published supplies children, so `from engine import Solver` needs a real parent providing that attribute. Publish the parent when that is the intended API. An ordinary module attribute can itself point to another module. Use direct module imports to test path revocation.

The audit checks static absolute imports without executing the clients. Only blocked paths set the strict exit status. Optional branches can appear in the results. Review dynamic imports, relative paths, wildcard imports and module attributes in an independent consumer. Paths outside the reserved roots use normal Python lookup and can still fail. This check does not validate the whole wheel or authorize additional exports.

### One LLVM library for x64, CUDA and Vulkan

For the unified format, pass the imported application roots and
the list of consumer targets to the same export call. For example, to produce
a clean baseline and then rebuild after editing one of its definitions,

```python
def build(output):
    return ti.aot.export_package(
        roots, output, arch=["x64", "cuda", "vulkan"],
        source_root="path/to/src", artifact_format="unified-bitcode-library",
        build_cache="build/unified-cache",
    )

build("build/unified-v1")
# Edit an application definition, then run the next build in a fresh process.
build("build/unified-v2")
```

Start with an empty cache for the first build and keep its output directory.
Give each new build its own output path. Omitting `arch` enables all three
consumer backends. Passing one backend or a list limits the allowed consumers
and produces the same portable numerical units. Supply any target-specific
capabilities using `caps`.

In version 2, **produce** writes one LLVM root per numerical implementation and
stores its shared helpers by content hash in `code.tcm`. Supported static
device predicates remain in the bitcode. The producer cache can restore a
captured entry with its signature and helper dependencies. **Prepare** resolves
the predicates for the actual device, specializes for the bound resources and
compiles the resulting code with that device's backend. **Perform** submits
that executable with live input. All three consumers open the same package.
An entry that uses an external provider still requires that provider on the device.

With `offline_cache=True`, Vulkan prepare can reuse compiled SPIR-V across processes for
unified kernels without bound SNode trees. The key covers the root and helper closure,
signature, substituted integer facts, compiler version, effective configuration and
device capabilities. Each binding still applies its descriptor layout and creates or
reuses a driver pipeline. These shaders occupy the consumer's local compiler cache.

In a unified library, one declared model dimension can supply both
`ti.loop_config(block_dim=self.width)` and `ti.simt.block.SharedArray((self.width,), dtype)`.
Produce records the width expression, local lane index and synchronization operations once.
Prepare binds the width and scratch extents for the instance. CUDA and Vulkan use native
workgroups. On x64, a CPU worker executes a logical group with its own scratch array.
When a cooperative parallel range omits its width, x64 uses the consuming
Program's `default_cpu_block_dim`. A serialized range without a width uses one lane.
At each execution barrier the worker finishes the current phase for every active lane
before running the next phase. Ordinary CPU ranges retain their existing scheduling.

The x64 lowering supports branches within a phase and scalar values live across
barriers. Multi-lane execution barriers must be at the top level of the workgroup
loop body. Cooperative nested loops and device-specific subgroup instructions have
separate support requirements. Widths can vary by instance, and each call reads live data.
The logical group's local index starts at zero. The global invocation index on x64
counts active lanes from the beginning of the parallel range. CUDA-only block vote
operations require a CUDA device branch.

Ordinary x64 JIT kernels use the same logical workgroup lowering for
fixed-size `SharedArray` and block operations in a parallel range or an
inlined `@ti.func`. A JIT kernel gets its width when it compiles the loop.
A unified package can bind a declared model width at prepare time.

### Checking application declarations

During development, optionally use
`ti.aot.check_package(module, arch="cuda", source_root="path/to/src")`
to inspect the exporter's declarations without constructing application
models, compiling numerical kernels or writing artifacts. Normal imports and
backend initialization still occur. The JSON-serializable report lists source
hashes, decorated definitions/types, template/owner requirements, target
selections, input sources and closures. Unsupported declarations raise the same
`PackageExportError` as export instead of disappearing. A passed declaration
check leaves compilation, Host projection and consumption marked `not_run`;
module checks must still be followed by final complete export and consumption.
This inspection is never called automatically by ordinary export or consumption.
Export performs its own necessary declaration resolution; a separate inspection
before every export would repeat that work.

Pass the same `build_cache="path/to/build-cache"` to checks and exports to
reuse import scans and resource factory name lookups. Forge stores the name
paths in `preflight.sqlite3` in the build directory and resolves them against
the current modules and bindings on each run. Import-only scans skip parsing
on a cache hit. Declaration snapshots still parse the current source. During
unified relinking, grouping by definition uses entry headers so unchanged
contract fragments can be copied directly. The consumer needs only the
exported package.

During export, Forge generates the retained Host Python against the current
declarations. Its build cache records which projected texts have passed Python
syntax validation and where to insert device entry symbols. An edited device
helper can reuse this record even when its final symbol changes. For a Host
scheduling edit, the unified exporter can reuse `code.tcm` when the device
code and execution contracts have the same link inputs.

Declaration discovery deduplicates functions with their complete input-source
contexts before analyzing their bodies, including repeated Graph calls. Every
preparation call site still receives its coverage check, and different owner or
resource sources remain distinct. Deduplication is local to one discovery pass;
it does not reuse facts across declaration updates or add consumer-side checks.

### Producing for one backend

Export an imported source package, selecting the backend explicitly:

```python
import taichi_forge as ti
import my_engine

ti.aot.export_package(my_engine, "dist/my_engine_cuda", arch="cuda")
```

## Template arguments from model calls

Suppose a model kernel `read(self, x: ti.i32, policy: ti.template(), diagnostics: ti.template())`
reads a field on the model. Its only calls in the package come from these Host methods.

```python
def report(self, x):
    return self.read(x, 1, True)

def step(self, x):
    return self.read(x, 3, False)
```

The unified package gets the pairs `(1, True)` and `(3, False)` directly from
these calls. The export script needs no separate list of choices. The value
of `x` can vary on each call. The package checks the template arguments as a
pair, so it rejects `model.read(x, 3, True)`. To use that pair, include the
corresponding call in the model.

For a Host method that calls `self.read(5, 1, True)`, changing only `5` to
`7` can reuse the numerical library without starting a producer worker.
The incremental exporter checks the previous package, restores the old
literal to compare the complete source syntax, and verifies that every
published implementation takes `x` as an ordinary `ti.i32` value. It then
updates the Host call and the manifest. The same check applies to a named
argument such as `x=5`. Changing a template argument requires checking the
call domain again. If the receiver or the parameter binding is ambiguous,
the exporter uses normal declaration discovery.

Suppose you replace `value` with `value * 2` in an assignment inside
`if ti.static(diagnostics)` in `read`. The incremental producer can restore
the capture for `step` if it verifies the old expression and all its bindings
and every expansion of `read` for `step` skipped the edit. A shared inline helper
called with both choices in one kernel must account for both paths.
Changing the condition requires a fresh check.

A Host loop can express the same two pairs. For example, you can replace
`report` and `step` with these methods.

```python
def collect(self, x):
    result = []
    for row in ((1, True), (3, False), (1, True)):
        result.append(self.dispatch(x, row))
    return result

def dispatch(self, x, row):
    policy, diagnostics = row
    return self.read(x, policy, diagnostics)
```

The loop calls `read` three times in order. The repeated pair shares one
specialization. For a row of scalar literals, the helper can unpack the
parameter directly or use fixed positions such as `row[0]` and `row[1]`.
Keep the row immutable and match the unpacking width. If an input comes
from runtime data, the exporter cannot use this loop alone to establish
all the template choices.

This example relies on calls in the model definition. Running JIT examples or passing
`template_args` to `Module.add_kernel` does not declare a free function's
open template domain for `export_package`.

## Model inputs and resources

Use `scope.value("mask", ti.u32, affects_plan=True, kernel_only=True)` for a
plan parameter read exclusively by kernels. A sort that reads the mask still
checks the recorded value. Other components on the same owner can bind
independently. Record the sort again after changing the mask. The numeric
argument remains a Prepare input. Keep the default `kernel_only=False` when
Python uses the value to select operations or determine their count.

Use `scope.dim("steps", affects_plan=True)` when a nonnegative i32 count determines
the number of recorded operations. A definition package carries the symbolic
dimension into Prepare. Each concrete Graph records the selected count. When
exporting an already recorded Component, the compiler fixes this plan value and
its extent, so changing the input size cannot silently extend the recorded plan.

For a binary reduction, declare `width = scope.dim("count")` and
`levels = scope.dim("steps", affects_plan=True)`. After declaring the table,
use `scope.require_le("fits", width, levels.exp2(), when="table")` and the
reverse inequality if all levels are required. The exponent must be in
`[0, 30]` for an i32 extent. Specify `affects_plan` as a literal boolean.
These new dimension declarations require definition package version 105.
Existing declarations and frozen constant constraints keep their earlier format.

When an owner constructs device storage and a view of that storage, declare both children.
For example, assign `scope.buffer = Storage(n)` followed by `scope.view = View(self.buffer)`.
The view can declare `scope.owner_reference("source", source)`. Export retains the types and
reference paths required by managed parents so the standalone runtime can validate child
identity and roll back failed construction. Independent host compositions remain eligible
for projection when they have no such dependencies.

An owner can declare how two resource options depend on each other. After
`scope.static("adaptive", choices=(False, True))`, use
`scope.static("history", choices=(True,) if self.adaptive else (False, True))`
when adaptive mode always allocates history and other modes may also use it.
The constructor checks the selected domain. During export Forge can skip the
unreachable combination before capturing kernels and retain all three legal configurations.

A conditional domain can depend on several previously declared unconditional booleans.
For example, `scope.static("grouped", choices=(True,) if self.plastic or self.liquid else (False,))`
preserves all four input combinations and derives the grouping flag. A conjunction works
the same way. Use `not` on individual flags or the whole condition. For example,
`scope.static("single", choices=(False, True) if self.enabled and not self.robust else (False,))`
allows single precision only when enabled and outside robust mode. Each arm supplies a
nonempty sequence of distinct boolean literals. Keep one connective (`and` or `or`) per condition.

After binding `scope.source = source`, a condition can also read a declared boolean static
through the input owner. For example, `scope.static("use_extra", choices=(False, True) if self.source.storage.heavy else (False,))`
allows an optional read only for storage that provides it. Both domains must differ. The restriction
applies only to this consumer. If storage exists only when `self.source.present` is true, use
`self.source.present and self.source.storage.heavy`. Export checks reads in Python short-circuit
order and rejects the reverse order because it reads storage before proving its presence.

Planning code and resource declarations can share a plain module-level function. For example, define
`def allowed(enabled, robust): return enabled and not robust` and declare
`scope.static("single", choices=(False, True) if allowed(self.enabled, self.robust) else (False,))`.
Construction calls the function normally. Export analyzes a single return statement under the same
boolean rules. Call the function by name with positional arguments, use each parameter once and
omit decorators, defaults and closures. Python evaluates every argument before entering the function.
For multiple arguments, use unconditional boolean statics directly on the current owner. The first
argument cannot guard a read in the second. A single argument can follow an input path whose
presence is already established before the call.

For a fixed restriction on a typed input, a consumer can declare
`scope.owner_static("source", "storage.adaptive", choices=(False,))`.
The path follows unconditional owner links to an existing static option. Construction
checks the value and the producer narrows that consumer's choices before numerical capture.
Other consumers keep the source's full domain. Use this for actual input constraints.
Leave adjustable iteration budgets and live parameters in the normal preparation or call API.

Declare fields, dimensions and ownership at their normal allocation sites. Device code reads current scalar and array values on each invocation. Compatible models can share code and bind their own storage. Static control, element type and layout specialize the entries that depend on them. Active nodes in supported pointer-block and bitmasked sparse layouts belong to the model instance.

Stable bindings can reuse a prepared call. Include code generation and pipeline creation in first-use measurements. Measure steady-state time from submission through completion. Follow the runtime ownership contract for asynchronous work, rebinding and retirement. [Standalone runtime](aot_sdk.en.md) · [Deployment profiles](aot_deployment_profiles.en.md)
