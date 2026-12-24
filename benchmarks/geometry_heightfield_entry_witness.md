# First-contact witnesses for a translating sphere

This private option is intended for offline evaluation on a frozen height
graph. The original [entry query](geometry_heightfield_entry.md) remains
available without any witness work.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_entry_witness import contacts

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
f = Heightfield(np.array([[.75, 0, .75]] * 2, "f"), (-1, 1), (-1, 1))
e = 2**-25
q = np.array([[-.125-e, 0, 1.03125, .125-e, 0, .53125, .625]], "f")
result = contacts(f, q, request=[True]).check()
w, = result.witnesses
assert w.row == 0 and w.cell == (0, 0)
print(result.decisions.hits[w.row].safe32, w.axis, w.support, w.normal_speed)
```

The boolean mask selects additional host work after the same entry and
stored-chord checks. Records are compact, in original row order. Only
CONTACT rows participate. Recheck the owning batch after replacing the
terrain. Each record has an independent budget, normally 512 cells and
children, with maximum subdivision depth 24. The original decision survives
failure to obtain a witness.

* A unique site is proved by exact planar competition, a sufficient
  tangency test, or a single surviving strictly convex subpatch. A cluster
  encloses every surviving possibility without asserting uniqueness.
  A proved separated planar tie returns multiple and withholds any single
  point or axis. Unresolved competition or insufficient work withholds
  the point. Effective radius zero gives a separate zero status.
* Empty tuples withhold individual quantities. Cell (row, column) and
  weights 00, 10, 01, 11 with x first describe a feasible representative.
  They need not identify the exact first cell. Position bounds apply to
  the returned coordinates. Reinterpolation in lower precision introduces
  additional rounding. Angle is in radians. The gap interval encloses
  distance minus physical radius at the witness time bracket midpoint.
* The axis points from terrain to center. Speed is its dot product with
  end minus start per unit normalized time. Divide by physical step duration
  for m/s. Strictly negative upper speed proves approach. Only a certified
  zero interval is marked grazing. A range spanning zero is unknown.
  Effective radius R = physical radius + signed offset sets entry.
  Physical support uses the original radius. No response or admission
  rule is implied.

## Bounding all possible first sites

On the valley in the example, simultaneous entry at e = 0 produces sites
0.75 m apart. For the positive shift the earlier left slope has speed
−0.25. At t = 1/2 + 5e the nearest slope is already the right one,
speed −0.55, even though only 2.21e−7 normalized time has elapsed since
entry. The axes differ by 73.74°. The regression injects this valid upper
bound and also swaps the coordinate axes. The first branch is recovered
by intersecting planar feature root brackets with the original enclosure.
Distinct exact positions at the same exact time prove multiplicity.

For a general patch, let P be the exact midpoint center and η bound its
drift over the time bracket using the L1 displacement. Every first point
is within R + η. Enumerate all intersecting cells. On each, let s be a
feasible vector from P, Δ the height twist, A the horizontal area, and
E the distance from this proposal to a true first minimizer on the patch.
Expanding squared distance as in the static witness gives a quadratic
coefficient α = 1 − |s_z Δ| / A since 2 A |du dv| ≤ E². Split if α < 1/8.

Let L bound the loss of the linear term before doubling over the closed
parameter rectangle. Also bound it by G E using the sum of absolute
parameter derivatives of half squared distance divided by their horizontal
spacings. Discard a derivative only if its contribution is nonnegative
throughout the rectangle. Comparing to the same feasible proposal at the
unknown first time gives

    α E² ≤ 2 min(L, G E) + 2 η E.

Use the smaller of the two positive root bounds. The direction of travel
gives a further exclusion. For half-displacement H the proposal distance
squared throughout the bracket is at least |s|² − 2 |s·H|. At entry it can
be at most R² + 2 (η + G) E. This test eliminated a competing neighbor
that a spherical drift bound alone kept in the smooth fixture.

Newton iterations and edge projections only suggest parameters. The
comparison uses dyadic parameters, integer coordinates, rational time
and upward square roots. Combine every surviving ball around one
representative, with distance bound B including final coordinate rounding.
For the reported floating axis n, vector error is bounded by

    δ = (B + η + |P − point − R n|) / R.

For δ < 1 the angle is at most asin(δ) ≤ δ / (1 − δ²). Support error
adds center drift, physical radius times δ and final rounding. Speed uses
the union of the candidate intervals. Horizontal tangency has an additional
sufficient test. At a vertical-radius candidate, project out motion along
the line, drop the squared height change and bound nonnegative boundary
terms by quadratic ones. Positive definiteness leaves only that point.
This handles the isolated knot, a true cell edge and the dyadic saddle.
The non-dyadic isolated saddle still has no certified entry.

## Validation and cost

```sh
python -m pytest -q tests/python/geometry/test_geometry_heightfield_entry_witness.py
python -m benchmarks.geometry_heightfield_entry_reference cpu
python -m benchmarks.geometry_heightfield_entry_witness cpu 15
```

Repeat with cuda and vulkan. The independent numeric reference enumerates
edges and polynomial stationary points, polishes the selected feature and
time with 55-digit decimal arithmetic, and separately runs the integer
prefix verifier. It targets transverse fixtures. It cannot prove general
root completeness. Analytic regressions cover grazing and tied events.

Both static tolerance tiers delivered all 110 entries per runtime,
102 unique and 8 clustered. Standard limits are 0.5 mm for both points,
0.05 mm gap width and 0.25° angle. Fine divides all three by ten.
The largest observed point, angle and support errors were 1.074e−7 m,
1.381e−6 rad and 1.076e−7 m. All speed intervals enclosed the reference.
The largest speed interval width was 3.018e−5 m per normalized time.
No bound violations or entry reviews occurred on the four regular batches.

| Batch, offset (m) | Entries | Unique / cluster | Host visits p50 / p99 / max | Static usable |
|---|---|---|---|---|
| twisted 0 | 28 | 26 / 2 | 2 / 4 / 4 | 18 |
| twisted .01 | 30 | 24 / 6 | 2 / 4 / 4 | 22 |
| smooth 0 | 27 | 27 / 0 | 4 / 9 / 9 | 16 |
| smooth .01 | 25 | 25 / 0 | 6 / 8.28 / 9 | 16 |

Complete warm times below are p50 / p99 in ms over 15 rotating repetitions
of 96 rows per case. The sample tail is descriptive only. Entry ran on
x64 or the RTX 4060 Laptop GPU with fallback and fast math disabled.
First-site verification ran on the host in every case. Times include
entry, validation of the stored chord, transfers, result assembly and
synchronization. The last column instead runs the static fine screen at
each upper endpoint rounded to f32 after entry. Only 72 of 110 rows
provided a static axis. These are static answers at a different position.
They cannot certify the first branch.

| Runtime | Input | Time only | Standard | Fine | Static at upper |
|---|---|---|---|---|---|
| cpu | twisted 0.0 | 7.66 / 10.09 | 32.80 / 35.64 | 34.07 / 51.27 | 9.13 / 10.31 |
| cpu | twisted 0.01 | 6.95 / 8.06 | 36.39 / 40.37 | 36.37 / 41.15 | 19.40 / 20.90 |
| cpu | smooth 0.0 | 8.34 / 12.23 | 38.79 / 42.76 | 40.75 / 43.28 | 9.78 / 11.25 |
| cpu | smooth 0.01 | 7.97 / 9.75 | 37.69 / 40.17 | 38.66 / 47.39 | 9.73 / 11.76 |
| cuda | twisted 0.0 | 103.98 / 266.53 | 125.97 / 428.51 | 123.50 / 281.46 | 103.99 / 315.39 |
| cuda | twisted 0.01 | 96.68 / 123.13 | 119.96 / 148.90 | 117.63 / 159.86 | 113.37 / 153.67 |
| cuda | smooth 0.0 | 242.42 / 334.30 | 314.25 / 433.23 | 303.39 / 416.82 | 250.85 / 378.71 |
| cuda | smooth 0.01 | 207.87 / 689.73 | 233.37 / 453.69 | 247.06 / 625.34 | 214.97 / 427.50 |
| vulkan | twisted 0.0 | 84.22 / 156.82 | 112.66 / 186.84 | 113.71 / 143.04 | 92.16 / 99.33 |
| vulkan | twisted 0.01 | 84.63 / 93.50 | 121.03 / 135.63 | 114.77 / 125.21 | 108.07 / 123.27 |
| vulkan | smooth 0.0 | 110.25 / 140.67 | 142.12 / 159.75 | 140.13 / 148.42 | 123.64 / 134.77 |
| vulkan | smooth 0.01 | 98.54 / 103.59 | 127.93 / 132.79 | 128.14 / 138.07 | 104.34 / 109.92 |

The host verifier adds tens of milliseconds in these small batches.
Retain the original time-only query for latency-sensitive use. No device
witness kernel or solver integration was added.
