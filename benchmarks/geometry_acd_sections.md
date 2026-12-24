# Local sections for varying cross sections

A collision proxy can pass its occupied-set budget and change a fit. On the
synthetic chamfered sleeve, a 4.95 mm pin with 40 µm eccentricity clears the
original by 10.05 µm. A certified 32-piece proxy interferes by 8.08 µm.
The 64-piece build restores 10.05 µm clearance. Check the intended range
of poses before using a proxy. Use source triangles for rendering and mass.

```python
import numpy as np
import taichi_forge as ti
from benchmarks.geometry_acd_sections import sleeve
from taichi_forge.geometry._processing.acd import partition

x, t = sleeve()
top = ti.geometry.SurfaceTopology(len(x), t)
result = partition(top, x, strategy="sections", max_error=35e-6,
                   max_pieces=32, max_nodes=127, output_dtype=np.float32)
if not result.pieces:
    raise RuntimeError(result.reason)
print(result.planned, result.nodes, max(p.error_bound for p in result.pieces))
```

The optional host strategy consumes an embedded, consistently oriented
closed triangular shell. Supply coordinates exactly representable in the
target dtype. The default remains `cost`. Retry it explicitly on an
unsupported mesh. The [prism strategy](geometry_acd_extrusion.md) can
handle constant extrusions more directly.

## Construction and limits

Seed a plane with two incident edges. Follow the connected mesh edges on
that plane, requiring the two incident triangles to straddle each link.
Select vertex-disjoint short cycles. These tolerances only propose cuts.
The face dual after cutting must reduce to a path, cycle or single region.
Group consecutive regions evenly up to the piece budget. No probe, axis,
loop numbering or input tessellation pattern is supplied to the builder.

For each interface use a common source fan with opposite orientations.
If necessary, approximate a projected line on a common dyadic grid, moving
both sides together. A fully oblique cut currently requires exact
coplanarity. Rotating the sleeve about x by 0.19 radians and storing it
again as float32 gives an inconclusive case. Only seed at valence up to
64, follow at most 24 vertices per section and allow up to 256 source
vertices per local hull. On ambiguous support, enumerate triples only up
to 20 points. Require an exact supporting ring in the same cyclic order on
each side of every packed interface. Test all overlapping bounding boxes
for a separating facet. Edge-only separation can remain unresolved.

On success, `planned` counts initial regions, `merged` counts joins,
`nodes` counts local hulls subject to `max_nodes`, and `fallback` counts
small hull recoveries. Each piece retains its source face IDs, neighboring
piece indices and ordered interface cycles in **source vertex IDs**.
Read geometry from the delivered arrays since corners can move. BSP cuts
are empty. Failure returns no partial compound. Equal grouping is a
bounded heuristic and can miss feasible partitions.

## Occupied-set certificate

1. The original patches with their caps form closed oriented triangle
   chains. All internal caps cancel exactly. Require a witness strictly
   behind every triangle of each chain and inside its packed hull. The
   cones from that witness have positive orientation. Their summed
   multiplicity equals the winding of the original shell, one inside
   and zero outside. Thus each cone belongs to source material, and
   together they cover it. An exact volume sum cross-checks the chains.
2. Moving each cone corner to its packed position moves every barycentric
   combination by at most the largest displacement. All packed corners
   lie in the local convex hull. This bounds missing material.
3. For the reverse direction choose a supporting plane of the packed hull
   per source triangle. Find one displaced copy of each shared corner
   that lies on or beyond every selected incident plane. The entire moved
   chain misses the open hull. Require the largest displacement to be
   strictly smaller than the witness distance to every source triangle
   plane. Winding at the witness stays positive throughout linear motion.
   Consequently winding of the moved chain is positive everywhere in the
   open hull. A point there originally outside the source must have been
   swept by a triangle, bounding its distance to the original material.
   Closure extends the result to the hull boundary.
4. Floating point selects supports and proposes displacement vectors.
   Recheck the actual lifted points with integer signs and rational
   squared distances. Reject an unsupported proposal even if its sampled
   distances look good. The two directed bounds concern occupied sets.
   Outer surface errors, contacts, fits and inertial changes need separate
   checks. Never infer exact containment from a nonzero bound.

## Reproduction

```sh
python -m pytest -q tests/python/geometry/test_geometry_acd_sections.py
python -m benchmarks.geometry_acd_sections --repeat 20
python -m benchmarks.geometry_acd_sections_audit
python -m benchmarks.geometry_acd_sections --arch cuda --repeat 30
```

Repeat the last command in independent processes for cpu and vulkan.
It uses the existing Forge occupied-distance kernel to check stored
material witnesses, triangle centers and a 2,049-point gauge sweep.
The audit independently samples the two surfaces using float64 closest
points and solid angles, and integrates their moments. Optional
`geometry_acd_sections_audit --coacd loose` requires the existing 1.0.14
installation. Profiles `count`, `physical` and `limited` can take minutes.
Each normalizes by 20 mm and caps output at 32. The latter two request
35 µm in normalized real-metric units. Verify the returned geometry
independently of the search threshold.

The 640-triangle sleeve gives a 25.955 µm bound. Sampled missing material
reaches 0.119 µm and sampled excess reaches 25.850 µm. All 16 midplane
material witnesses survive. The volume increases by 0.176%. At 16 pieces
or 20 µm with 32 pieces this plan abstains. An independently constructed
1,284-triangle jaw has a side notch and a transverse top recess. It uses
160 initial regions and ten hulls, with a bound below 0.001 µm in its
original local frame. The general plane search exceeds 127 nodes on both.
