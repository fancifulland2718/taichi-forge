# Vulkan grid-stride integer reductions

Forge carries a private accumulator for each independent integer destination
along an invocation's grid-stride loop.
Only the last iteration on that lane executes the original memory barrier
and device-scope atomic. A 32-bit sum wraps modulo 2^32. Subtraction adds
the operands locally and subtracts the combined operand once. Min and max
use signed or unsigned comparisons and the corresponding type limits.
Bitwise AND starts with all bits set. OR and XOR start at zero.

## Static launch selection

JIT compilation uses the device hints already included in the GPU cache key.
For a static range of N elements, start with the largest of 32,768 threads,
16 subgroups per compute unit, and N / 8 rounded up. Round up to a whole
workgroup and cap the result at 131,072. Require N to be at least four times
that advisory grid size. This leaves the larger ranges at the previous cap.
The actual dispatch size determines the shader stride, including the last
partial traversal. No subgroup instruction or new hardware feature is needed.

Unknown compute unit counts, invalid subgroup widths, incompatible block
sizes and portable AOT use the original 131,072-thread grid with a minimum
length of 524,288. Portable exports discard the producer's unit count. On a
device reporting 170 units and 32 lanes with 128-thread blocks the minimum
JIT length is 348,160 and the corresponding grid has 87,040 threads.

## Eligibility

Each loop may have multiple independent native i32 or u32 updates with
unused old values. The plan indexes each update and guard while preserving
source order. Any overlap rejects the entire plan. Destinations may be
distinct aligned temporaries, separate dense places at constant addresses,
or provably distinct in-range cells of a single flat dense place. Index
arithmetic for distinct cells must be statically resolvable without overflow.
All dimensions of a literal address are checked. Reading any part of a
target place, even at another index, disqualifies the loop. Other direct
dense loads, scalar arguments, arithmetic
and private scalar expressions are supported. The compiler checks both arms
of private conditions and preserves data-dependent decisions.

A one-sided condition may guard a single terminal update. The compiler
materializes only the safe destination on both paths. For guarded source
loads and arithmetic, a conditional block computes the contribution and
a phi carries it to the masked update. Nested control flow inside the
guarded arm and ambiguous destination calculations keep the original loop.
A false last predicate still publishes earlier contributions. A lane with
no contributions can publish the identity because no other access observes
the intermediate state.

Zero-based dynamic ranges reuse the existing launch grid. The final iteration
checks the remaining distance and terminates without using a wrapped index.
Small dynamic ranges may get no benefit. Static ranges with negative starts
or upper bounds above INT32_MAX / 2 retain the original path.

Blocks smaller than 32, scatter, uses of the old value, external arrays,
randomness, calls, further memory effects and special launch modes retain
the original path. Floating-point operations are never reassociated by
this optimization. No change to the Coherent rules is required.

## Reproduction

Use an installed Forge Python package and two ABI-compatible runtime
directories. Pin both to the same Vulkan device. Run each comparison twice
with the runtime arguments reversed and separate output files.

```sh
python -m pytest tests/python/vulkan/test_vulkan_integer_reductions.py
python benchmarks/vulkan_integer_reductions.py old/native new/native --n 8388611 --rounds 24 --batch 16 --out ab.json
python benchmarks/vulkan_integer_reductions.py new/native old/native --n 8388611 --rounds 24 --batch 16 --out ba.json
```

The benchmark checks the loaded library paths, records SHA-256 digests and
compares results with NumPy. Two workers alternate timed batches after two
warm rounds. Times include Python dispatch and the batch-ending sync.
The returned scalar also synchronizes every call. Compare the same case
across builds. Neither metric isolates GPU execution time.

For a 170-unit, 32-lane device with 128-thread blocks, use 348159 and 348160
to check the JIT threshold, and 400003 to compare the adaptive and fixed
grids. Use 524287 and 524288 for portable AOT. The 4096-element sum and the
32-bin scatter are controls. For shader inspection, install spirv-dis and
spirv-val on PATH before running the tests.

## Adaptive grid comparison on the RTX 5090

The comparison below isolates the launch policy. Both builds support
multiple independent destinations. The fixed-grid build is 970675a7 and
the adaptive build is 20b1173a. Each used 400,003 elements, batches of
24 and 18 measured rounds. Run the command above with those values.
The first build keeps one update per iteration at this size. The second
uses an 87,040-thread grid on the test device. Times are microseconds per
call including dispatch. Each cell shows fixed / adaptive medians in that
order, regardless of process launch order.

| Case | Fixed first | Adaptive first | Paired time changes |
| --- | ---: | ---: | ---: |
| Single sum | 27.03 / 24.35 | 28.26 / 24.70 | −12.9%, −14.3% |
| Two targets | 33.20 / 25.11 | 32.75 / 25.55 | −25.0%, −22.6% |
| Sixteen targets | 110.91 / 48.45 | 112.14 / 48.90 | −56.5%, −56.7% |

The median paired time change is the median of per-round ratios, which
can differ from the ratio of medians. The rare predicate took 3.1% and
2.6% longer by this measure in the two runs. The benchmark also
records false predicates, guarded array reads, fixed cells, and 3, 4, 8
and 16 independent targets. More targets require more live accumulators.
Measure register pressure and timing on the intended device before
extrapolating to larger counts. These data cover a single GPU model.

## Earlier extended coverage on the RTX 5090

The following runs compare 9361be57 with ea0591ae, both on the same
Windows machine with driver 610.88. Each run used new processes, 8,388,611
elements, 24 measured rounds and batches of 16. The second run reversed
the runtime arguments. Each percentage is the median of the paired relative
time changes, normalized to the old build. Negative values mean less time.

| Case | Old first, old / new median µs | New first, old / new median µs | Paired changes |
| --- | ---: | ---: | ---: |
| Scalar argument | 151.07 / 39.88 | 152.76 / 41.71 | −73.4%, −72.8% |
| Fixed dense index | 147.46 / 38.73 | 147.82 / 39.03 | −73.7%, −73.7% |
| Dynamic length | 153.22 / 42.08 | 152.84 / 42.48 | −72.5%, −72.3% |
| Predicated count | 151.63 / 42.21 | 151.36 / 41.88 | −72.1%, −72.6% |
| Rare predicate | 59.41 / 41.68 | 60.02 / 41.27 | −30.0%, −31.8% |
| Two independent sums | 261.28 / 41.32 | 260.54 / 41.26 | −84.2%, −84.2% |
| Existing scalar sum | 37.65 / 38.91 | 38.79 / 38.50 | +1.3%, +0.6% |

The 4096-item dynamic control took 8.3% and 1.6% longer. Further
4096-item runs with 40 rounds and batches of 160 showed 1.0% and 0.6%
longer times for that control. The rare predicate was 2.9% slower at the
524,288-item static threshold. The scatter control showed no material
change. Grid trials with 65,536 and 262,144 threads did not yield a
consistent improvement across sizes. The default remains 131,072.

## Initial scalar reduction comparison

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
