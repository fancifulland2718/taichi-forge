# Normal impulse maps for directional regions

This offline diagnostic asks whether a prescribed normal impulse and
angular impulse can act through the closed polygons of an existing
[directional query](geometry_directional.md). It leaves the pose, solver
and contact law unchanged.

```python
import numpy as np
import taichi_forge as ti
from benchmarks.geometry_directional import pad, ramp
from benchmarks.geometry_normal_load import solve
from taichi_forge.geometry._collision.compound import Compound
from taichi_forge.geometry._collision.directional import directional
from taichi_forge.geometry._differential.normal_load import normal_map

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a = Compound([pad(-900, -128), pad(128, 900)], 1)
b = Compound([ramp()], 1)
r = directional(a, b, [0, 0, 1])
m = normal_map(r, [0, 0, 0])
assert m.status == "ok"
result = solve([m], [1], np.zeros(3), 1024, [abs(m.a.world[:, 0]) / 256])
assert result.status == "feasible"
print(result.bounds)  # approximately (0.5, 1.5)
load_a, load_b = m.apply(result.extremes[0][0])
```

## Corner contract

One column represents a unit point impulse at one polygon vertex. B
receives n and A receives −n. With reference point o, the last three rows
of `columns` are (p_B − o) × n. The gap vector is parallel to n, so both
anchors give the same arm for this purpose. A tangential impulse would
require a different analysis.

The original fragment, vertex, uncertainty flag, side, caller-supplied
instance label, block, triangle and corner weights remain available.
Keep each map attached to the same pose and query. Use a placed source
Solid for source IDs. A proxy carries only its own triangle identities.
A side's `gather` and `scatter` use tables keyed by (instance, block,
triangle), with three ordered corner values per key. Scatter adds only the
allocated amount, including at shared slots. It performs no normalization
by area or multiplicity. To retain separate layer totals keep the per-column
amounts before adding the corner contributions.

## Feasibility and work

The optional benchmark reference uses SciPy HiGHS. The geometry module
requires no optimizer. Pass a list of maps of one body pair at one instant,
one positive dynamic normal total J per active manifold, a common origin,
the **B-side angular impulse** target and a characteristic length. Exclude
inactive groups. Force is fixed by the directions and totals. Each group
has its own unit-sum constraint on nonnegative fractions. For per-manifold
moment tests run each map alone. For the pair test sum the target vectors
while retaining all group constraints.

Within a fragment, moment and corner-linear virtual work are affine.
Consequently the columns suffice for arbitrary nonnegative point loads
on these polygons. This reduction includes atomic measures at edges. A
bounded pressure density could exclude the extrema.

A feasible result checks primal residuals and the objective's dual bounds
after scaling angular impulse by length times total impulse. The LP also
returns the two endpoint allocations for a supplied scalar work coefficient
per column. For a separation direction d the certificate is

`gap = d·target − sum_g J_g max_i(d·moment_gi) > 0`.

The reference tests plane normals, in-plane edge normals and cross products
of edges of different groups. It also optimizes a separating functional
independently and checks both supports directly. Failed optimization or
inconclusive geometry returns unknown. These are floating-point checks
on the supplied columns. Choose a nearby origin and a representative length.
The normalized LP residual limit is 5e−10 and the separation guard is 1e−11.

Use confirmed fragments to establish feasibility. Use `outer=True` to
include all uncertain fragments for an optimistic obstruction test. Run
`classify(inner, outer)` with the two certificates. Work intervals on a
partial inner map describe only that subset. The outer bound covers only
the candidates returned by the directional query and its window. Isolated
points or lines outside positive-area closures require independent geometry.
An empty map, a budget failure or an unsupported direction cannot prove
separation.

## Reproduction

Run `python -m benchmarks.geometry_normal_load cpu` from the source root,
or use `cuda` or `vulkan`. Run
`python -m pytest -q tests/python/geometry/test_geometry_normal_load.py` for layer
identity, grouping, units, changed diagonals, direction reversal and the
corner transpose.

In the slot example, two equal loads at x = ±64 µm are over empty space.
The same rigid work is possible at ±192 or ±224, yet the work for |x|/256
changes from 0.25 to 0.75 or 0.875. The minimum is 0.5 by placing equal
weights at ±128. The maximum is 1.5 with weights 1/4 at −768 and 3/4 at
256. The line joining the two outermost field values majorizes |x|/256,
giving the same upper bound at mean x = 0. Center x = 257 is separated by
1 µm along the moment axis −y. A boundary target at 256 is feasible.

### Timing

Hot p50/p99 in ms, 32 calls after two warmups, synchronized before and
after. All clipping, column construction, optimization and scatter run on
the host. The full call includes uploading an unchanged pose to the selected
backend, constructing the region, gathering the field, solving both bounds
and scattering one witness. The GPU was an RTX 4060 Laptop.

| Backend | Clip | Map | LP checks | Scatter | Full |
| --- | --- | --- | --- | --- | --- |
| CPU | 2.39/2.90 | .063/.069 | 3.84/4.50 | .111/.119 | 6.58/7.35 |
| CUDA | 2.36/2.80 | .063/.070 | 3.89/6.40 | .100/.186 | 6.87/9.83 |
| Vulkan | 2.46/3.15 | .213/.587 | 3.95/4.95 | .164/.269 | 7.15/8.10 |

Traced host peaks were 11,751 bytes for map construction and 3,640 bytes
for reuse by scatter. These measurements exclude native optimizer and driver
allocations. The map can be reused for multiple targets and fields on the
same region. Rebuild it after pose, direction or geometry changes.
