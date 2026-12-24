# Directed gaps on the current pose

This opt-in host query audits a local patch of two closed surfaces. It retains
the original pose throughout. Use [clearance](geometry_convex_pairs.md) for
Euclidean distance and [contact regions](geometry_contact_patch.md) for
first support after a minimum translation.

```python
import taichi_forge as ti
from benchmarks.geometry_directional import pad, ramp
from taichi_forge.geometry._collision.compound import Compound
from taichi_forge.geometry._collision.directional import directional

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
a = Compound([pad(-900, -128), pad(128, 900)], 1)
b = Compound([ramp()], 1)
r = directional(a, b, [0, 0, 1], margin=0)
assert r.status == "ok"
print(sum(f.area for f in r.fragments))  # 1179648 square micrometres
```

## Geometry contract

Inputs are existing `Compound` instances or `Solid.place()` snapshots. Select
one placement on each side with `instances=(i,j)` (zero for a source placement).
`pairs` can restrict output to specified block pairs while retaining other
blocks for visibility. A source placement has a single block. The supplied
unit direction points from A towards B. The query normalizes its stored
ratios. It inherits the input classes' admission and native f64 requirements.

For each line parallel to the direction, form the ordered intervals of the
union on each side. Count entries and exits at a common height together.
This removes internal cuts. Duplicate exterior sheets have a single owner
in stored order. Consider an exposed exit of A and entry of B. The applicable
A interval starts and ends before the B interval does. Reject reversed
intervals and intervening material. Nested or tied interval ends without
a unique ordering are kept separately. On each eligible pair,

`g = height(B entry) - height(A exit)`.

Keep the closed set `g <= margin`, optionally restricted by
`g >= -max_depth`. Integrals use projected area with multiplicity over
distinct layer pairs. The window can isolate near surfaces without treating
the entire solid as a single interval. Only positive-area fragments are
reported. Tangent walls, isolated points and line-only contacts add no area.

* `frame` has two orthonormal projection rows followed by the unit direction.
  `xy` is a convex polygon in that frame. Its vertices carry world anchors,
  block-local triangle IDs and triangle weights in original corner order.
  Within one fragment evaluate `xy @ gap_plane[:2] + gap_plane[2]`, or
  interpolate the vertex gaps. Never interpolate between fragments.
* `ok` can include a proved empty area. `partial` keeps ordered fragments and
  separate `uncertain` candidates. Do not add the latter to a confirmed area.
  Other statuses return no polygons. `capacity` bounds published fragments,
  including uncertain ones. `budget` counts projected box survivors,
  footprint tests and pairwise height splits. Input preparation, box scans
  and temporary storage are separate costs.
* Projection uses integer orthogonal axes, homogeneous clipping and exact
  comparison of stored inputs. Projected triangle boxes filter candidates.
  Each local polygon is split at footprint edges and height crossings before
  testing the order at an interior point. Existing embedded-shell validation
  excludes interior face crossings in a single block. Output arrays are f64.
  Normals within a cosine of 2^-36 of tangency on a selected face return
  `grazing`. A nonzero threshold requiring an irrational cut inside a candidate
  returns `irrational_cut`. Whole-cell inequalities can still be decided by
  squaring. This conservative rejection may precede occlusion filtering.
  Collapsed output vertices or unrepresentable areas return `precision`.
  Use local coordinates when translating tiny parts far from the origin.

## Independent checks

Run `python -m benchmarks.geometry_directional cpu` or substitute `cuda` or
`vulkan`. Run `python -m pytest -q tests/python/geometry/test_geometry_directional.py`
for layering, seam cancellation, duplicate surfaces, crossing roofs, small
slopes, rigid transforms, budget and degeneracy controls.

The ramp uses micrometres. Its lower surface is x/128 − 2 over the square
[−768,768]². The 8-unit exit leaves one edge. At the stored pose a full base
gives area 1,572,864 and centroid x = −256 at zero margin. At margin 2 the
area is 1,966,080 and centroid x = −128. The actual ramp surface area scales
by sqrt(1 + 1/128²). The external weight max(0,−g) gives center x = −426⅔.
Removing |x| < 128 gives zero-margin area 1,179,648. Two equal loads on
opposite banks can have their resultant over empty space.

An independent rational section integral checks the force and first moment
of constant and linear test weights. The benchmark distributes them through
both sets of face corners using the consistent triangle mass matrix, then
checks torque about an offset and rigid virtual work. No pressure or friction
law is installed.

### Hot timings

Each cell is p50/p99 in ms for 32 calls after two warmups, synchronized at
both ends. The batch uses a two-piece base and eight ramp placements.
It produced 64 projected box candidates, 42 fragments and no unresolved
queries. Payload was 3,424 bytes of resident compound arrays. Peak Python
allocation during the batch was 116,303 bytes, excluding driver reserves.

| Backend | Build | Update | Host batch | Update and batch |
| --- | --- | --- | --- | --- |
| x64 | 15.50/23.29 | 0.124/0.151 | 17.25/22.55 | 17.87/22.16 |
| CUDA | 15.26/17.04 | 0.149/0.191 | 17.93/22.03 | 18.18/22.61 |
| Vulkan | 19.50/23.74 | 0.723/1.616 | 18.87/24.02 | 19.34/23.46 |

CUDA and Vulkan ran on an RTX 4060 Laptop. Build and update include the
selected backend's uploads. Directional clipping reads host snapshots on
all three backends and requires no device readback. The local arrangement
can grow rapidly with overlap. Keep it for offline review.
