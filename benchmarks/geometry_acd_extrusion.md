# An exact prism partition for collision proxies

A through hole can survive a four-piece decomposition without introducing a
single rounded intersection vertex. Use this opt-in host path only for a
constant section between two planes perpendicular to a coordinate axis.
The footprint may be rotated or sheared in its plane and may contain holes.
Keep the original triangles for rendering and mass.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._processing.acd import partition
from benchmarks.geometry_acd_extrusion import rotated

x, faces = rotated(35)
topology = ti.geometry.SurfaceTopology(len(x), faces)
result = partition(topology, x, strategy="prism", max_pieces=4,
                   max_error=0, output_dtype=np.float32)
if not result.pieces:
    raise RuntimeError(result.reason)
print(result.status, len(result.pieces))
```

No device initialization is needed. Keep the immutable result across rigid
poses. If the local mesh is transformed and rounded again, revalidate that
new storage. Retry the [general partitioner](geometry_convex_partition.md)
explicitly for unsupported shapes. The default and its float32 packing check
are unchanged.

## Conditions and proof

1. Reuse solid admission including consistent orientation, manifold topology,
   positive signed volume and exact self-intersection checks. Require lossless
   storage. Each side rectangle must have two complementary triangles. Remove
   internal cap edges and match both directed loop systems with the wall edges.
   An extra axial level, a taper or a mismatch gives no prism result.
2. Clear the binary denominators for exact planar predicates. Start from each
   distinct cap triangulation. Two adjacent disjoint convex sections merge if
   the area of their joint convex hull equals their total area. The first
   pass favors large areas. If it misses the piece budget, retry prioritizing
   runs along each transverse coordinate. This bounded greedy search can
   return inconclusive even when another triangulation works.
3. Split collinear edges at all endpoints along the same line. Require one
   opposite partner per oriented span after reversing the input perimeter.
   This handles long walls facing several short ones. The winding number
   of the output boundaries is the sum of CCW cell indicators away from
   edges. Matching the source chain therefore establishes multiplicity one
   in material and zero in holes and outside. Volume alone would miss equal
   amounts of missing and excess material.
4. Lift corners using the original lower and upper point IDs. Emit with zero
   displacement budget. Check convexity, closure, packed vertices, facet
   planes, signed volume and oriented area coverage of each clipped source
   face. The prism path never extends an infinite cut through a rounded
   T junction. All corners of an internal rectangle share one supporting
   line in the section and the same two axial levels.

Each piece records source face IDs, the axis, paired lower and upper rings,
and exact clipped source patches. A patch vertex (X,Y,Z,W) represents
(X/W,Y/W,Z/W). Internal interfaces are directed lower-edge spans naming the
neighbor. A span endpoint may be interior to a longer edge and absent from
that piece's simplified hull. The BSP cut path is empty. Use
`strategy="prism-triangles"` as an unmerged control. Neither mode uses the
device search workspace. Neither changes a collision policy.

## Reproduce

```sh
python -m benchmarks.geometry_acd_extrusion
python -m pytest -q tests/python/geometry/test_geometry_acd_extrusion.py tests/python/geometry/test_geometry_convex_partition.py
```

The 19 independently stored f32 meshes rotate the original double precision
sheared plate by 0 through 85 degrees in 5-degree increments and by the
rotation with cosine 0.8 and sine 0.6. The default cost strategy accepts one
of them. The prism strategy accepts all 19 with four pieces and the same
stored vertex set. The unmerged control uses eight. Center clearance to
material is approximately 0.936329 mm. A square aperture still fails the
three-piece budget. Tests independently sum integer volumes and subdivided
edge chains, check separating edges, and cover changed cap diagonals, axis
permutations, an irregular notch, several holes, warping and taper.

## A seam is still a contact feature for each piece

The `candidates` example moves a sphere of radius 750 µm across an internal
interface on the flat upper cap in 5 µm steps. At a center height of 730 µm
above the cap, the plane gap is −20 µm. Directly above the seam, both
pieces give the same contact. At a lateral distance of 100 µm the other
piece still gives a gap of about −13.18 µm, with the normal tilted by
atan(100/730), about 7.8 degrees. Across 161 samples, the number with two
active candidates increases from 69 to 131 when the margin rises from zero
to 50 µm. Taking the minimum gap recovers the plane in this control.
Counting all active candidates can double-count the surface. The choice of
manifold and any impulse calculation belong to the consumer.
