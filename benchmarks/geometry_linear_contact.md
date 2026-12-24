# Linear point–triangle sweeps

This experimental [example](../python/taichi_forge/examples/features/linear_contact.py)
tests one moving point against three moving vertices. All four paths are
linear on the closed time interval [0, 1]. The caller provides the pairs.
There is no mesh mutation, candidate generation or response step.

From a configured Forge checkout, run each backend in a fresh process.
Replace `cpu` with `cuda` or `vulkan` on a device with f64 arithmetic.

```sh
python -m taichi_forge.examples.features.linear_contact cpu
python -m benchmarks.geometry_linear_contact cpu sweep.json
python -m benchmarks.geometry_linear_contact cpu strict.json --strict
python -m pytest -q tests/python/geometry/test_geometry_linear_contact.py
```

## Results and failure handling

Call `sweep(p0, a0, b0, c0, p1, a1, b1, c1, thickness)` inside a kernel.
The batch kernel `query` takes f32 arrays of shapes (N, 8, 3) in the same
order and (N,) for thickness. Its f64 output has columns
`state, lower, upper, distance, steps, wA, wB, wC`. Witnesses refer to
`lower`. The weights interpolate the three vertices at that time.

| State | Interpretation |
| --- | --- |
| 0 CLEAR | Separation covered the whole interval. Sample at time 1. |
| 1 CONTACT | The first touch is bracketed. The lower witness is within 1e-8 of the shell and the time width is at most 1e-6. |
| 2 INITIAL | A convex witness starts strictly inside. Handle overlap separately. |
| 3 UNRESOLVED | No further supported progress or the 32-sample budget ran out. |
| 4 BAND | A near witness without confirmed contact, including some tangencies and exact endpoint touches. |
| 5 INVALID | Nonfinite or subnormal input, or negative thickness. Ignore the remaining columns. |

Only CLEAR and CONTACT settle the sweep. Keep the other states visible to
the caller. A contact bracket establishes existence without claiming an
exact root. Rounding its lower time down to f32 can invalidate the distance
tolerance. For example, for height `1 - 1.5 t` and thickness 1/32 the
first time is 31/48. Even the largest f32 below that time has excess
distance 2.98e-8. Keep the f64 time with its witness. Subtracting a shared
origin before storage can also protect small gaps lost at large offsets.

## How the interval advances

Promote stored coordinates before taking relative endpoints
`r_i = p - a_i`. A convex combination of these three trajectories moves
at speed at most `L = max_i ||Δr_i||`. This removes common translation.
Use the existing double triangle projection, including its closed-segment
fallback, for a candidate direction and weights. For a fixed unit direction
n the three projections `n·r_i` are affine. While all exceed the guarded
thickness, every convex combination stays outside. Crossing a support
plane alone does not confirm a collision.

For an interior projection the estimated closing speed also proposes a
trial horizon. Interpolate the two oriented area vectors over this horizon
using a common scale. Call the result N(s). The chord of the endpoint
lengths bounds its norm from above. Each projection onto N(s) minus
thickness times this chord and a guard is quadratic. Its initial tangent
is a lower bound for nonnegative curvature and its secant for negative
curvature. Use the lower of those lines for each vertex and keep the longer
of the two verified prefixes. This also works when the interpolant differs
from the instantaneous normal.

Near the shell, test a short forward probe without consuming any unverified
time. For positive thickness, the same weights must put a point strictly
inside. For zero thickness, require a volume sign change and a common
strict orientation for the three projected edges throughout the probe
interval, checked via quadratic Bernstein coefficients. An earlier
separating prefix excludes any earlier crossing. No minimum step is forced.

The example uses f64 arithmetic, a support margin of 2^-42 times the
relative input scale and a time backoff of 2^-46. These are engineering
guards. There is no directed-rounding proof across compiler modes.
Strong scale disparities, near degeneracy and grazing motion can exhaust
the budget or leave an ambiguous result. The iteration count measures
closest-point samples. Projection bounds and witness checks add arithmetic
within a sample.

## Analytic check

The [benchmark](geometry_linear_contact.py) constructs 4,096 dyadic inputs
with a fixed seed. A plane bound and projected membership give the first
time for a translating plate, a feature switch, late crossings and a
collapsed line. One approaching point stops above the plate. For the turning
plane `z = r (t - 0.5) x` the point height is `(0.5 - t) / 2`. Its
interior foot gives the first root
`0.5 - h / sqrt(0.25 - (r h)^2)`. The test also exercises rate 32.

All six backend and math-mode combinations returned 3,413 contacts and
683 clear sweeps. Every analytic contact time lay inside its bracket.
Maximum lower-time error was below 6.10e-10 and maximum distance
reconstruction error below 3.62e-15. Turning samples took at most six
projections in this batch. Other groups took two or three.

| Backend | fast_math | First call ms | Warm p50 / p99 ms |
| --- | --- | ---: | ---: |
| x64 | on | 371.0 | 0.270 / 0.394 |
| x64 | off | 373.2 | 0.271 / 0.374 |
| CUDA | on | 413.1 | 0.248 / 0.871 |
| CUDA | off | 406.2 | 0.255 / 0.509 |
| Vulkan | on | 245.7 | 0.524 / 1.352 |
| Vulkan | off | 242.2 | 0.558 / 1.334 |

One Windows laptop, NVIDIA RTX 4060 Laptop GPU, CUDA sm_89 and Vulkan,
separate processes with backend fallback and offline cache disabled. Times
include submission and synchronization with resident arrays. The first
call includes compilation after initialization and upload. Warm figures
use 200 batches after ten warmups and exclude validation readback.
The regression suite also rebinds arrays in JIT and Graph, rewrites a
buffer in place, archives a plan and executes it after reload. Vulkan
archive export here declares both float64 and int64 capabilities.
