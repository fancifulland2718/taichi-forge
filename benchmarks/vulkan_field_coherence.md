# Vulkan field coherence on RTX 4060 Laptop

Read/write qualifiers cost the most in this test when neighboring threads
repeatedly read the same dense input. The old qualifier covered an entire
SNode root even when the kernel wrote only a separate output field.

The compiler now records the union of accesses to each scalar place in an
offloaded task. It omits Coherent on a read/write root only when all
tracked accesses are direct dense f32, i32 or u32 field accesses with
matching types and the read and write sets are disjoint. One overlapping
place keeps every typed binding of the root coherent. This includes
dependencies across loop iterations. Indirect components, packed and
sparse storage, unknown accesses and atomics retain conservative handling.
Other buffer classes and runtime barrier metadata are unchanged. A SPIR-V
cache key revision prevents reuse of the earlier shaders. Existing AOT
packages need re-export to gain the optimization.

## Measurements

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
TI_WANTED_ARCHS=vulkan python -m pytest -q tests/python/test_field_read_after_write.py \
  tests/python/test_scan.py::test_scan tests/python/test_scan.py::test_scan_with_offset \
  tests/python/test_sort.py tests/python/test_scan_compatibility.py tests/python/test_vulkan_quantized_stores.py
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
