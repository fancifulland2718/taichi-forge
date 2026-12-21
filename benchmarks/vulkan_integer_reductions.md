# Vulkan grid-stride integer reductions

A large static range can update a single integer many times. Forge now
carries a private accumulator along each invocation's grid-stride loop.
Only the last iteration on that lane executes the original memory barrier
and device-scope atomic. A 32-bit sum wraps modulo 2^32. Subtraction adds
the operands locally and subtracts the combined operand once. Min and max
use signed or unsigned comparisons and the corresponding type limits.
Bitwise AND starts with all bits set. OR and XOR start at zero.

The minimum length is 524,288. The advisory grid has 131,072 threads and
the shader advances by the actual grid size. The logical range and field
layout stay intact. The contribution of a partial last stride is included.
There is no new subgroup feature requirement. The Vulkan cache key includes
the new lowering.

## Eligibility

The loop body must be straight-line with one unobserved native i32 or u32
atomic to a dense scalar field or an aligned global temporary. Other data
loads must be direct, non-scalar dense field reads. The compiler rejects
scatter, old-value consumers, extra memory effects, external arrays,
randomness, calls, control flow, dynamic bounds and special launch modes.
Blocks smaller than 32, negative starts and upper bounds above INT32_MAX / 2
also keep the original path. Floating-point operations are never reassociated
by this optimization.

## Reproduction

Use an installed Forge Python package and two ABI-compatible runtime
directories. Pin both to the same Vulkan device. Run each comparison twice
with the runtime arguments reversed and separate output files.

```sh
python -m pytest tests/python/test_vulkan_integer_reductions.py
python benchmarks/vulkan_integer_reductions.py old/native new/native --n 8388611 --rounds 24 --batch 16 --out ab.json
python benchmarks/vulkan_integer_reductions.py new/native old/native --n 8388611 --rounds 24 --batch 16 --out ba.json
```

The benchmark checks the loaded library paths, records SHA-256 digests and
compares results with NumPy. Two workers alternate timed batches after two
warm rounds. Times include Python dispatch and the batch-ending sync.
The returned scalar also synchronizes every call. Compare the same case
across builds. Neither metric isolates GPU execution time.

Use 524287 and 524288 for the size boundary. The 4096-element sum and the
32-bin scatter are controls. For shader inspection, install spirv-dis and
spirv-val on PATH before running the tests.

## Local comparison

RTX 5090, Windows, driver 610.88, Vulkan, Forge 0.7.3. The baseline was
044a8e50. The updated runtime contained 38760eb4. Both were built before
their corresponding source commits. Their embedded revisions refer to
the respective parents. Each run used new processes and 24 measured rounds.

| Case | Items | Old first, old / new median µs | New first, old / new median µs | Paired time change in each run |
| --- | ---: | ---: | ---: | ---: |
| Field sum | 1,048,579 | 33.63 / 21.18 | 33.76 / 21.59 | −35.6%, −35.7% |
| Field sum | 8,388,611 | 148.70 / 37.47 | 148.20 / 39.22 | −74.8%, −73.8% |
| Count | 8,388,611 | 141.33 / 32.20 | 142.79 / 29.46 | −77.4%, −79.2% |
| Returned sum | 8,388,611 | 328.92 / 211.46 | 332.40 / 202.00 | −34.7%, −39.4% |
| Scatter | 8,388,611 | 578.14 / 578.14 | 577.79 / 579.06 | −0.1%, +0.4% |
| Short sum | 4,096 | 24.57 / 25.04 | 24.52 / 24.55 | +2.3%, −0.3% |

The two largest sum runs and their controls used batches of 16. The
1,048,579-item runs used 40. Percentages are medians of paired relative
time changes with the baseline as denominator. Normalize worker order
before computing ratios. The controls showed no repeatable improvement.
These are microbenchmarks on one device. They do not predict application
speedups or performance of floating-point scatter kernels.
