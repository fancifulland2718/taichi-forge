# Vulkan field coherence

Read/write qualifiers cost the most in this test when neighboring threads
repeatedly read the same dense input. The old qualifier covered an entire
SNode root even when the kernel wrote only a separate output field.

The compiler now records the union of accesses to each scalar place in an
offloaded task. It omits Coherent on a read/write root only when all
tracked accesses are direct dense scalar field accesses with matching
types and no place requires ordinary read/write visibility. The eligible
types are signed and unsigned 8-, 16-, 32- and 64-bit integers and
16-, 32- and 64-bit floats, subject to device capabilities. Overlap keeps
all bindings accessing that place coherent, including across loop iterations.
On Vulkan, a place accessed exclusively by native atomic instructions
uses their own memory scope. Any ordinary load or store on the same
place keeps protection, even if it uses another typed alias. CAS loops
may issue ordinary loads and still count as both reads and writes. The
runtime always sees both effects for every atomic. Atomic instructions,
memory barriers and dispatch ordering are unchanged.

## Mixed roots on Vulkan

Codegen checks which scalar places each typed binding actually uses.
A binding touching only independent places needs neither Coherent nor an
extra descriptor, even if another binding on the same root has a hazard.
The decision uses the final effects of each place across all its aliases.
Indirect or otherwise unclassified access keeps the whole root protected
when it is read and written.

When one place overlaps, another place on the same binding can still
be read-only. After seeing the whole task, codegen redirects only direct
loads of those proven read-only places to a separate NonWritable storage
binding with its own SPIR-V block type. Each view uses the storage width
and array stride of the original typed binding. Both reference the same
allocation and retain the root's full read/write effects for dispatch
barriers. There is no buffer copy or extra dispatch.

An unclassified access to the root, including an indirect component,
packed or sparse access, disables splitting. Tasks with separate helper
functions, textures, acceleration structures or chunked descriptors also
keep the original bindings. For JIT and portable AOT the pass counts all
buffer binds against the Vulkan core minimum of four storage descriptors
per stage and skips a new view when the budget is full. This places no new
limit on the original kernel. The Vulkan cache key covers the new binding
and shader together. Re-export AOT packages to enable this optimization.

On an RTX 5090 with Windows driver 610.88, giving a second descriptor
the same block type as the coherent variable left the application slowdown
in place. A fresh block type restored the benefit without a Restrict
decoration. In the `mixed` microbenchmark, nine neighboring reads of x
feed an in-place update of y. The shared-type and distinct-type variants
both retained one Coherent decoration and matched NumPy. Median batch
means were 33.86 and 26.58 µs respectively, versus 26.48 and 26.71 µs
for the store/reload control. This comparison used 2,097,152 elements,
20 measured rounds and 64 calls per batch. These are local measurements.

The mixed-root test checks the load and store targets, descriptor metadata,
late writes, atomics, dynamic components and the descriptor budget. It
also reloads an AOT module and checks results across multiple dispatches.

## Packed storage and regression coverage

Bit-structure and quantized-array stores preserve other bits in the same
physical word. Both plain read-modify-write and atomic compare-exchange
therefore record a read and a write, even for a kernel that only assigns
one subfield. This keeps Coherent on the typed root and tells the runtime
about the write when planning dependencies across dispatches. Rebuild
existing AOT modules to update their access metadata and shaders.

Run `TI_WANTED_ARCHS=vulkan python -m pytest tests/python/storage/test_field_read_after_write.py`
in a Vulkan-enabled build. The packed tests keep the observer in another
root so an ordinary store cannot mask a missing write. They verify immediate
reloads, a later dispatch, untouched neighbors, the binding's access mask
and the SPIR-V decoration on that binding. The mixed-width tests check
the array strides on the read-only descriptors. The 64-bit packed cases
require integer atomics at that width.

## Fast Vulkan tensor reads

With fast math enabled, the fast compilation path can fold a dense f32
vector or matrix field multiplied by a constant tensor of zeros before
scalarization. This applies the zero-product rule used by the algebraic
simplifier to expressions such as `ti.zero(v[i])`. Strict floating-point
mode keeps the multiplication, including its NaN and infinity behavior.
Index side effects still execute. The regression in
`tests/python/vulkan/test_vulkan_dense_tensor_access.py` checks the emitted loads,
mixed nonzero lanes and an index computed by an atomic operation.

The fast path can also reuse a whole dense f32, i32 or u32 tensor after
an in-place binary update in the outer block of an offloaded task.
The update must read the same field, tensor type and index operands
as the store and the following load. Only pure
arithmetic, constants, tensor construction and inactive pointer creation
may intervene. A branch, loop, call, atomic or component store ends the
search. The initial read and field store are preserved. Plain overwrites
keep the original reload path. Remaining reads and writes still
go through the usual coherence and dispatch dependency analysis.

## Repeated dense reads in fast Vulkan kernels

Static loop expansion can create a new global pointer at every use of a
particle field. Before lowering, the non-advanced Vulkan path matches an
exact field, SSA index tuple and load type in the outer offloaded block.
For direct dense f32, i32 and u32 accesses it can reuse a read across
stores and atomic updates under a different dense parent. Siblings may
be components of the same tensor and remain conservative. Control flow,
unknown side effects and indirect writes end reuse. The pass preserves
the first load and all atomic instructions, including their return values.
Debug and unoptimized compilation keep the existing lookup policy.

## Local address and literal reuse

After access lowering, the fast Vulkan path shares repeated dense lookups,
linearized indices and a subset of i32 and u32 arithmetic inside one basic
block. It compares f32, i32 and u32 constants by type and bit pattern, so
positive and negative floating-point zero remain distinct. This pass never
merges floating-point computations, loads or atomics. Control flow and
unknown effects clear available expressions.

Debug, opt-level zero and advanced optimization retain their existing
policies. Kernels containing a random draw skip this local pass. Changes
in invocation timing can affect how the random counter is distributed.
The Vulkan cache key versions this policy separately from read reuse.
The tests in `test_field_read_after_write.py` check repeated indices,
branch results, signed zeros and the random draw exclusion.

## Historical measurements on RTX 4060 Laptop

Windows, RTX 4060 Laptop, driver 621.47, Vulkan only, offline cache off.
Three resident Python workers loaded the pre-fix runtime (2329fd93),
the blanket fix (f8f5c72f2 branch state) and this revision. The same Python
frontend ran all three. Execution order rotates and reverses across batches.
Each cell is p50 / p90 in microseconds over 30 warm batches of 64 calls,
after two untimed rounds. Each batch includes host submission and one final
sync. Initialization, compilation, upload and readback are outside timing.
These are amortized wall times, not device timestamps or frame latency.

| 2,097,152 f32 elements | Pre-fix | Blanket | Selective |
| --- | ---: | ---: | ---: |
| Separate roots, copy + 1 | 42.29 / 50.19 | 42.89 / 50.19 | 42.27 / 52.66 |
| Shared root, copy + 1 | 42.06 / 49.46 | 41.55 / 50.44 | 42.54 / 52.15 |
| Nine neighboring reads | 55.29 / 66.21 | 88.54 / 102.88 | 54.63 / 62.20 |
| Permuted gather | 105.15 / 121.29 | 101.21 / 120.48 | 103.06 / 117.11 |
| In-place increment | 42.85 / 49.47 | 40.05 / 48.48 | 40.36 / 53.00 |
| Store then reload | **incorrect** | 51.73 / 62.02 | 51.74 / 59.24 |
| Two periodic 2D Jacobi steps | 70.23 / 79.22 | 89.43 / 104.23 | 69.16 / 79.34 |

At 262,144 elements the nine-read medians were 27.54 / 32.84 / 27.19 µs
and two Jacobi steps took 33.80 / 34.76 / 33.48 µs. A second large run
with an intermediate pre-fix build reproduced both differences (blanket
vs selective 87.26 vs 53.22 µs and 87.29 vs 68.68 µs). Small differences
in the controls and unchanged shaders vary across runs.

The pre-fix store/reload failed at every index on the initial sentinel check.
Both corrected builds passed all numerical checks. AOT inspection found
two Coherent decorations across the two Jacobi tasks with the blanket fix
and zero with the selective fix. The in-place and reload shaders each kept
one. No speedup is inferred for workloads that still require coherence.

## Reproduce

Use ABI-compatible native runtime directories with the same frontend.
The script checks the loaded paths, compares against NumPy before timing,
counts decorations in separate AOT exports and saves raw JIT batch means.

```sh
python benchmarks/vulkan_field_coherence.py OLD ALL SELECTIVE --rounds 30 --out large.json
python benchmarks/vulkan_field_coherence.py OLD ALL SELECTIVE --rounds 30 --n 262144 --out small.json
TI_WANTED_ARCHS=vulkan python -m pytest -q tests/python/storage/test_field_read_after_write.py \
  tests/python/algorithms/test_scan.py::test_scan tests/python/algorithms/test_scan.py::test_scan_with_offset \
  tests/python/algorithms/test_sort.py tests/python/algorithms/test_scan_compatibility.py tests/python/vulkan/test_vulkan_quantized_stores.py
```

### Follow-up on sparse Graph registration

The same sparse execution-domain regression failed on CUDA and Vulkan.
It compared registrations after warming direct calls to registrations
after borrowing the Graph for the first time. Direct contiguous ndarrays
and symbolic runtime-stride arrays select different specializations.
The fixture had already compiled all eight handles for four dispatches.
First preparation registered the four selected Graph handles without
compiling anything new. This did not establish a leak.

In the two backend traces, registrations went from 1 (weight writer)
to 5 after direct calls and 9 after preparation. Across 32 additional prepare, submit and close
cycles alternating the sign of the input, registrations stayed at 9 and
the gradient alternated between 18 and −18. Destroying the sparse tree returned to 1.
Four retired handles remained referenced until dropping the clients and
collecting garbage, then zero remained. The regression now checks these
lifetimes relative to its own baseline, including a pending submission
and rejection of submissions after retirement. The runtime still uses
separate specializations and retains their memory while both are live.
