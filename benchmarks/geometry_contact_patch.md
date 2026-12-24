# Static convex contact regions

This private, opt-in query audits the support available to a contact solver.
It uses the same stored vertices, forward maps and instance indices as
[compound clearance](geometry_convex_pairs.md). It does not change the solver,
register an API or add a runtime dependency.

```python
import taichi_forge as ti
from benchmarks.geometry_contact_patch import box
from benchmarks.geometry_convex_pairs import identity_maps
from taichi_forge.geometry._collision.compound import Compound
from taichi_forge.geometry._collision.contact_patch import contact_regions

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
p = identity_maps(1)
p[0, 0, 3] = 3
a = Compound([box(5, 5, 5)], 1)
b = Compound([box(1, 1, 1)], 1, p)
h, rows = contact_regions(a, b, [[0, 0]], patch_budget=1, distance_budget=1)
assert rows[0].status == "contact"
patch, = rows[0].patches
print(patch.translation, patch.gaps)  # [3, 0, 0] and four -3 gaps
```

The example uses the benchmark's box helper. The benchmark requires SciPy
for its independent reference. The query itself takes existing Compounds.

## How to interpret a row

1. The native f64 distance pass returns the usual Euclidean intervals, closest
   witnesses and closed margin decision in `h`. A strictly positive lower
   bound excludes physical contact even inside the requested margin. Use
   `h.converged` and `h.state` separately. A distance tie can have several
   valid witnesses. `distance_budget` controls the existing optional CPU retries.
2. For rows still capable of touching, `patch_budget` funds exact host work
   in input order. The query rebuilds integer world coordinates from the
   stored f32 operands and tests every overlapping block AABB. Each block
   pair gets its own exit. `contact` includes zero-depth touch.
   `separated` publishes no anchors. `budget`, `capacity` and `unresolved`
   publish no partial set. Retry a capacity failure with at least `required`
   point pairs. This limit controls output, not working memory.
3. Every patch moves **B** to first support. Its unit normal points along the
   chosen exit, opposite the separated clearance convention in typical
   face-to-face configurations. Each side retains a block index, local
   support vertex IDs, original world positions and local triangle IDs
   with interpolation weights. For a given point, B plus the translation
   equals A before rounding. The signed normal gap is minus the depth.
   Local anchors and gaps remain useful if a large common world offset
   rounds two different positions to the same double.
4. One or two anchors represent a point or segment. Polygons wind around
   the normal. This contact set can collapse to one vertex on a slightly
   tilted plate even with substantial projected overlap. It includes no
   tolerance band or pressure model. Neighboring pieces can expose opposing
   artificial cut faces. Check the original surface separately before using
   a block feature as a material or rendering attribute.

## Construction and checks

Both sets of facet normals and all nonzero edge cross products define the
axes. Coplanar diagonals are removed using exact incident planes. For an axis
`n`, compare `max(A·n) - min(B·n)` with `max(B·n) - min(A·n)` for the two
exit directions. The length of the intersected projection is 2 in the
containment example, while the shortest directed exit is 3. Squared distances
are rational. Distinct tied SAT directions are sorted lexicographically
after integer reduction. The first determines the patch. On touch the list
does not enumerate every normal in the continuous normal cone.

Clip the convex hull of A's supporting vertices against the translated
half-spaces of B in homogeneous coordinates. Undo the translation to locate
the original B anchors. Convexity, closed winding and positive volume are
checked at packing. A singular or reflected pose is rejected on update.
The exact work grows with the product of edge counts and a projection
scan per distinct axis. The query makes a synchronous host snapshot.

Run `python -m benchmarks.geometry_contact_patch cpu --reps 32` from the
source root, substituting `cuda` or `vulkan` for the other backends.
Run `python -m pytest -q tests/python/geometry/test_geometry_contact_patch.py`
for the contract tests.

On x64 CPU and RTX 4060 Laptop CUDA and Vulkan, the same 96 spatial pairs
included 89 edge-edge exits. The largest absolute depth error against a
double precision convex hull of all pairwise differences was 4.45e-16 or less.
Every positive exit was checked at factors 0.999999, 1 and 1.000001.
On 64 planar intersections the largest area error was below 5e-16.
Centroid, corner and bidirectional support errors were below 3e-16.
These are observations in fixture units, not general error bounds.

For a 1.5 mm square turned 30 degrees on a larger flat plate, replacing the
support polygon with its axis-aligned bounding rectangle's four side
midpoints extends some moment arms by 137.26 µm and shortens others by
194.11 µm. With fixed total compressive normal force, feasible centers of
pressure form the convex hull of the contacts. The midpoint approximation
accepts (940, 0) µm and rejects (247, 922) µm. The clipped region and the
actual square agree on the opposite decisions and both accept the center.

### Synchronized batch timings

Each entry is p50/p99 in ms over 32 hot calls after two warmups, with a
synchronization before and after each call. Returns include host data.
The pad uses one pair. The slot uses 32 pin poses and four wall blocks,
with 102 visits in the distance pass and 54 exact candidate pairs, all
yielding patches. Both batches had zero pending margin decisions. The
GPU backends run the distance pass, while all three use CPU clipping.

| Backend | Pad regions | Slot distance | Slot regions | Slot update + regions |
| --- | --- | --- | --- | --- |
| CPU | 2.00/2.46 | 0.98/1.17 | 29.93/40.22 | 30.01/36.73 |
| CUDA | 1.54/2.35 | 1.81/2.42 | 30.33/39.22 | 28.71/36.97 |
| Vulkan | 1.69/2.18 | 1.13/1.65 | 28.57/36.37 | 31.63/42.90 |

The two Compounds use 1,176 and 10,560 bytes of device array payload
for the pad and slot respectively. Peak traced host allocations during a
query were about 21 and 161 kB, excluding runtime and driver allocations.
The short samples characterize an offline audit. They do not establish a
real-time speedup or a whole-compound penetration vector.
