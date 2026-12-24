# Display tessellation of a finite bilinear height graph

This internal host builder uses the existing stored f32 knots and the
heights after the base has been applied. It leaves the mesh, tree and
queries of the source snapshot alone.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_display import display

ti.init(arch=ti.cpu, enable_fallback=False)
h = np.zeros((4, 5), "f")
h[0, 0] = .03
field = Heightfield(h, (0, 1), (0, 1), base=.125)
d = display(field, tolerance=.001, local=True)
print(len(d.triangles), d.transitions, d.error, d.nbytes)
sample = d.source(0, (.25, .25, .5))
print(sample.cell, sample.uv, sample.weights, sample.height)
mesh = ti.Mesh(d.vertices, d.triangles)
```

* Without a tolerance the default is the original two triangles per cell.
  Pass integer divisions for a uniform grid or an integer array of cell
  shape to compare other allocations. With a tolerance, the ideal count
  ceil(sqrt(|Δ| / (4 tolerance))) is clamped to at least one. Uniform
  uses the largest count everywhere. Local keeps each cell's count.
* Faces keep their source (row, column). Reconstruct local (u, v) from
  stored XY before evaluating the four source weights, in 00, 10, 01, 11
  order with x first. The returned interpolated weights instead blend the
  three sets of corner weights linearly. On the unit saddle z = xy at
  the center of the coarse anti-diagonal these give heights .25 and 0.
  The mesh also includes f32 height rounding. Normals are area-weighted
  vertex normals for shading. A geometric normal comes from a face cross
  product. Neither is a contact axis.
* Call check() when consuming the display. source() also checks the owner.
  Successful table replacement retires the old display. Raw arrays and
  downstream uploads cannot check the owner on their own.

## Conformity and bound

Across an edge with m and n divisions take the union of the two rational
partitions before rounding XY. Each added point splits the incident face,
adding m + n − 2 gcd(m,n) faces across the pair. The original outer
rectangle stays open with no skirts. The builder preflights face count
and retained array bytes using V = (faces + boundary edges)/2 + 1 for
a triangulated disk. The memory limit excludes temporary Python objects,
downstream meshes, upload copies and BVHs. Collapsed XY, nonpositive
projected areas, incomplete counts and missed targets raise an error.
A caller can keep its old display in that case.

In a source cell, triangle height minus graph height is affine or has
an indefinite Hessian. Its extrema occur on the boundary. Let r and s
be the signed residuals at the ends of an edge and k the mixed height
difference times the local coordinate increments du dv. The edge residual is

    r + (s − r + k)t − k t²,   0 ≤ t ≤ 1.

Check endpoints and the interior stationary point in integer units, then
round the maximum absolute error outward. This includes nonuniform
transitions, changed XY spacing and stored height error. The independent
audit derives the edge polynomial from exact rational values at 0, 1/2
and 1. It checks cell area, shared directed edges, winding and the outer
boundary. Sampling alone does not establish the bound.

## Reproduction and limits

```sh
python -m pytest -q tests/python/geometry/test_geometry_heightfield_display.py
python -m benchmarks.geometry_heightfield_display_reference
python -m benchmarks.geometry_heightfield_display
```

The latter compares sphere entries to the original bilinear entries with
fine witnesses. It uses a padded meter-scale broad phase and integer
triangle features for the retained candidates. This comparison describes
the given inputs only. Each group has 96 rows for each signed-radius offset.
The following table uses zero offset. Point and axis differences are
median / maximum over rows with entry on both surfaces.

| Surface | Grid | Faces (transition additions) | Certified mm | Both entries | Point mm | Axis degrees |
|---|---|---|---|---|---|---|
| Twisted | coarse | 48 (0) | 85.813795 | 26 | 63.086 / 612.741 | 8.049 / 37.662 |
| Twisted | uniform 16 | 12288 (0) | .335214 | 28 | 1.139 / 2.886 | .415 / 1.214 |
| Twisted | uniform 1 mm | 4800 (0) | .858141 | 28 | 1.717 / 13.508 | .764 / 2.405 |
| Twisted | local 1 mm | 2265 (285) | .976743 | 27 | 3.285 / 25.645 | 1.150 / 2.255 |
| Twisted | uniform .25 mm | 17328 (0) | .237716 | 28 | .823 / 4.003 | .354 / 1.050 |
| Twisted | local .25 mm | 7884 (748) | .244189 | 28 | 1.826 / 4.744 | .457 / 1.350 |
| Smooth | coarse | 576 (0) | 2.041286 | 27 | 2.493 / 20.320 | 1.043 / 2.461 |
| Smooth | uniform 1 mm | 2304 (0) | .510322 | 27 | .810 / 5.652 | .577 / .984 |
| Smooth | local 1 mm | 1338 (114) | .990341 | 27 | 1.146 / 20.320 | .751 / 1.167 |
| Smooth | uniform .25 mm | 5184 (0) | .226810 | 27 | .433 / 2.975 | .240 / .696 |
| Smooth | local .25 mm | 3586 (466) | .247586 | 27 | .645 / 2.975 | .354 / .811 |

In the twisted coarse case the display missed one event and added six.
Two entries became initial contacts. With the 1 mm local target one entry
still became initial. At +.01 m the coarse surface missed one and added
three. Both .25 mm options preserved the classifications on these fixtures,
but point discrepancies remained. The smooth set preserved classifications
even at the coarsest resolution.

For h = (3x−1)(3y−2), the ray (t,1−t,0) touches at 1/3. With n a power
of two the ray lies on grid anti-diagonals, whose highest stored ordinate
in the tested dyadic grids is −1/n². In exact geometry no finite such
level recovers the touch. At n = 8 the reverse diagonal gives first t
near .291667 and even hits the positive 2⁻²⁰ perturbation, which misses
the source. Keep strict picking on Heightfield.first and keep the original
collision policy. A height tolerance does not bound first depth, contact
branch, point or direction. Preserve unresolved outcomes.
