# Closed segment witnesses and linear sweeps

The [device example](../python/taichi_forge/examples/features/segment_contact.py)
works on two finite segments PQ and RS. Supply f32 endpoints. The working
arithmetic and the batch result require device f64. No mesh or tree is
needed. The caller owns pair generation and decides what to do with contact.

```sh
python -m taichi_forge.examples.features.segment_contact cpu
python -m benchmarks.geometry_segment_contact cpu segments.json
python -m benchmarks.geometry_segment_contact cpu strict.json --strict
python -m pytest -q tests/python/geometry/test_geometry_segment_contact.py
```

Replace `cpu` with `cuda` or `vulkan` in a fresh process. The benchmark
disables backend fallback. Vulkan archive export on the tested device
declares both float64 and int64 capabilities.

## Reading a result

- `closest(p, q, r, s)` returns affine parameters u and v, points
  `(1-u)p + u q` and `(1-v)r + v s`, and their distance. Check
  `resolved` for agreement between the witness and a support bound within
  the working margin. Ties can return different valid parameters after
  endpoint reversal. Check `normal_valid` before using the direction from
  RS to PQ.
- `sweep(p0, q0, r0, s0, p1, q1, r1, s1, thickness)` assumes linear
  interpolation over [0, 1]. The optional distance tolerance defaults to
  1e-8. Distance, parameters and witness normal refer to `lower`.
  Relative velocity holds the parameters fixed and subtracts the RS
  displacement from the PQ displacement per unit normalized time.
- `query(x, h, out)` accepts (N, 8, 3) and (N,) f32 arrays in the same
  order. Each f64 output row contains state, lower, upper, distance,
  sample count, u, v, normal validity, three normal and three relative
  velocity components. Keep the lower time with its witness. Rounding
  time down to f32 can move the point outside the distance band.

The states follow the [point–triangle example](geometry_linear_contact.md).
CLEAR (0) covers the full interval and samples time 1. CONTACT (1) brackets
first touch within 1e-6 and gives a near witness at the lower end. INITIAL
(2) indicates strict initial overlap. UNRESOLVED (3) covers stagnation and
exhaustion. BAND (4) supplies a near witness without confirmed contact,
including some exact endpoint and grazing cases. INVALID (5) covers
nonfinite or subnormal inputs and negative thickness or tolerance.
Never convert the last four states to clearance.

## Numerical checks

The four differences P−R, Q−R, P−S and Q−S span a parallelogram. The
static query compares its four closed edges using the existing segment
projection. An interior stationary point is computed from oriented
products with the normal scaled by its largest component. This avoids
subtracting almost equal squared dot products or testing a fourth power
of length against a fixed length tolerance. The boundary covers exact
rank loss. Extremely ill-conditioned parameters may remain ambiguous even
when the minimum distance is well constrained.

For any unit direction, the smallest corner projection bounds the distance
from below. Only positive guarded gaps at all four corners can exclude a
time prefix. For rotating interior pairs the example also tests an affine
direction interpolated between two area vectors. The length chord bounds
its norm. Subtracting thickness times this chord from each projection
leaves a quadratic whose initial tangent or secant bounds it from below.
The estimated closing speed only chooses the trial horizon.

A positive-thickness hit needs a strict inner witness at a later time.
For zero thickness the volume must change sign while the four projected
edge functions keep a common strict orientation. Their quadratic Bernstein
coefficients check that orientation throughout the bracket. A failed
probe never advances the lower time. The budget is 32 closest samples,
with extra projection and witness checks per sample. Margins scale with
relative operands (2^-42) with a time backoff of 2^-46. They do not give
a universal floating-point proof. Translate into a local frame before
f32 storage when world coordinates would erase the gap.

## Analytic controls

The [benchmark](geometry_segment_contact.py) checks 960 stored trajectories.
It varies scale, axis, ordering, endpoint reversal and common translation,
including collapsed segments, a feature switch, shallow angles, a short
late crossing and a rotating line with a closed-form first root.
All six runs reported 864 contacts and 96 clear sweeps. Every analytic
root lay inside its returned interval. The largest difference between
the root and the lower bound was below 4.87e-7. Distance reconstruction
error was below 5.80e-14. The maximum sample count was ten.

| Backend | fast_math | First call ms | Warm p50 / p99 ms |
| --- | --- | ---: | ---: |
| x64 | on | 579.6 | 0.611 / 1.328 |
| x64 | off | 606.4 | 0.534 / 0.795 |
| CUDA | on | 903.8 | 0.326 / 18.360 |
| CUDA | off | 824.0 | 0.327 / 17.861 |
| Vulkan | on | 663.5 | 0.665 / 4.615 |
| Vulkan | off | 646.9 | 1.209 / 17.877 |

One Windows laptop with an NVIDIA RTX 4060 Laptop GPU. Each process used
resident arrays and synchronized every submission. First call includes
compilation after upload. Warm times cover 200 batches after ten warmups,
excluding validation readback. GPU wall times varied substantially on
this shared machine. These observations do not establish a latency bound.
