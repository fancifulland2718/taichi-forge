# Cross-face sections with a source map

Use this opt-in host path when a valid planar face has been triangulated
across the desired cut. It works on a construction copy. Keep the imported
vertices and indices for mass, rendering and attributes.

```python
from benchmarks.geometry_acd_cross import shifted, prepare
from benchmarks.geometry_acd_fit import choose, fit_case

x, t = shifted(3, 2)
b = prepare(x, t)
decision = choose(b, fit_case(40), 32, policy="move")
if not decision.result:
    raise RuntimeError(decision.reason)
pieces = decision.result.pieces
f = pieces[0].fragments[0]
w = f.weights[0]
point = sum(k * x[i].astype(float) for k, i in zip(w, t[f.source])) / sum(w)
print(f.source, f.face, point)
b.verify(f for piece in pieces for f in piece.fragments)
```

The source map lives on the exact surface **before** approximation.
`f.source` indexes `b.source_indices`. `f.face` indexes the virtual
`b.triangles`. Each ordered triple in `f.weights` sums to a positive
denominator. Divide by that sum to interpolate source coordinates or a
corner attribute. A fragment is a convex polygon. Its vertices may be
rational points that are absent from both vertex arrays. Multiple pieces
can refer to the same source face. The packed collision boundary can move
or fill a recess. This mapping does not assign a unique source point to
every contact on the approximate hull.

## Construction and checks

1. Validate the original embedded, oriented, closed shell. Join adjacent
   triangles only on the same primitive oriented integer plane computed
   from stored float32 values. Cancel opposite edges and keep all directed
   boundary cycles. Leave single triangles and two-triangle regions alone.
2. Drop the dominant normal coordinate and sort the boundary coordinates.
   SciPy Delaunay proposes local edges. Require every boundary constraint
   and flood only from its material side. Check orientation and identical
   directed perimeter, including holes. There is no axis, loop-number or
   equal-cardinality assumption. No perturbation or tolerance welding is
   performed. A missing constraint causes abstention.
3. Intersect overlapping source and virtual triangle boxes within that
   planar region. Clip by exact half-planes in homogeneous source
   barycentrics. Independently convert the result to each destination
   triangle by oriented subareas. On both sides verify positive orientation,
   containment, matched interior edges and a complete directed partition
   of each of the three boundary segments. Together these chains have the
   winding of a single triangle. Their positive local multiplicities
   therefore cover it exactly once away from edges. Check both directions
   so a lost source patch or an invented bridge over a hole cannot pass.
4. Feed the verified construction to the [section builder](geometry_acd_sections.md).
   Its original cones and packed hull checks remain applicable because the
   virtual shell represents the same material. Only real surface patches
   enter the map. Artificial caps are recorded under `interfaces`. Run the
   [fit checks](geometry_acd_fit.md) on the final stored hulls.

The builder limits each region to 2048 boundary vertices, the whole overlay
to 32768 positive box candidates and 32768 fragments including identities.
These limits bound the proposed work, not the number of possible partitions.
The box filter uses linear temporary space per virtual triangle and can
take quadratic time. The examples use fixed grouping and one balanced
movement retry, with at most the requested number of local hulls per plan.
Use `Limits` to set smaller caps. Keep the ordered source indices in the
cache key even if two outputs have identical vertex sets.

Try the original edge strategy first when usable. The virtual strategy can
produce a branching graph on the notched jaw, where the old strategy
already works. A one-ULP raised patch in the cap and a general 0.19 radian
oblique rotation remain inconclusive. The implementation cannot synthesize
arbitrary cuts through curved patches or force arbitrary Delaunay constraints.
On failure retry an independently validated strategy or reject the asset.
Exhausting a search budget provides no infeasibility proof.

## Reproduction

```sh
python -m pytest -q tests/python/geometry/test_geometry_acd_cross.py
python -m benchmarks.geometry_acd_cross
python -m benchmarks.geometry_acd_cross --profile shifted --repeat 10
python -m benchmarks.geometry_acd_cross_projection cpu
```

The five cap shifts preserve all source coordinates and the directed
perimeters. All five recover 64 regions and the same 32- and 64-piece
solutions. In the largest shift a single source triangle contributes to
six different hulls. Additional cases vary the exterior sampling of an
asymmetric tapered guide independently of its 72-sided aperture. The
profiles native, shifted, fine and seat compare complete edge and virtual
builds, including failed attempts. Measure them in separate processes.

The final command also accepts cuda and vulkan. It isolates four generated
guide vertices whose two competing f32 plane equations give equal heights
on the test machine. One perpendicular projection lies outside its facet,
the other strictly inside. Checking just the edges gives a positive gap of
about 1.076 µm. The exact face certificate gives −1.071 µm. The example
checks all four triangles with Forge and makes no change to contact policy.
