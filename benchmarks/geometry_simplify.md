# Collision shells with redundant planar triangles

The private host builder accepts one closed, consistently outward,
embedded component in stored float32 coordinates. Open surfaces, shells
with cavities represented by separate components, coincident vertices,
nonmanifold fans, duplicate, flipped or degenerate faces and detected
self-intersections are refused. Split distinct objects upstream. No
coordinate-based welding is performed.

```python
from benchmarks.geometry_simplify import plate
from taichi_forge.geometry._processing.simplify import Simplifier

x, t = plate()
builder = Simplifier(x, t, protected=[0, 1])
result = builder.build(32)
mesh = result.mesh
print(result.status, len(t), len(mesh.t))
print(result.resolve(0, [0.2, 0.3, 0.5]))
```

The builder snapshots its input. Share one result and one local BVH
among rigid placements. Reconstruct for new coordinates, connectivity,
material IDs, feature policy or baked scale. A single cached recipe is
keyed by target, ranking and attempt budget. If scaling and rounding
after simplification, audit the final stored surfaces again. Geometry
equivalence in the original coordinates need not survive requantization.

## What is admitted

Only endpoint collapses are considered. Planar mode tests the exact
incident planes and ranks by edge length. Quadric mode accumulates
unit-plane quadrics at surviving vertices, with an additional crease lock.
Both use stable vertex IDs to break ties, check the link and face orientation
and preserve material seams. Pass both endpoints to protect a specific edge.
Straight hard edges may lose collinear subdivisions in planar mode.
The target is a stopping goal. The attempt budget limits tested collapses,
excluding ranking and certification. Use separate instances of the builder
for concurrent construction.

After the topology and embedding checks, group triangles by exact oriented
plane, material and original connected smooth region. On each line sum
jumps of the directed edge multiplicity at its endpoints. Opposite interior
edges cancel, as do inserted points along a straight boundary. Equality of
these sums gives equality of the directed boundary on every plane. The
difference of two finite planar chains with zero boundary has constant
multiplicity, zero outside their compact support. Thus each oriented patch
has identical coverage. This certifies zero deviation in both directions,
zero missing and added material, and unchanged bounds, volume and central
inertia. It also preserves continuous clearance for the same geometry and
motion. Floating-point collision witnesses, contact triangulation and solver
trajectories can still change.

Only `exact` selects a replacement. All other outcomes return the original
through `mesh`, `regions` and `vertex_ids`. The trial fields are for
diagnosis. A failed external `audit` must likewise keep the source. That
standalone check compares oriented coverage by material without a builder's
region or protected-ID policy. A curved trial that changes the shell is
rejected even if the sampled error is small.

`resolve` tests the point represented by delivered face and normalized
binary weights. It returns all covering original faces and their barycentric
coordinates. Multiple rows mean ambiguous ownership, including a seam.
Use the original query when the weights themselves are uncertain or when
lookup returns None. The lookup screens original boxes and uses exact
integer triangle tests on survivors. Its budget limits those tests.
Preserve the original rendering and mass data independently.

## Reproduce

Run `python -m benchmarks.geometry_simplify cuda` with the checkout on
PYTHONPATH, or replace cuda with cpu or vulkan. Use
`python -m pytest tests/python/geometry/test_geometry_simplify.py` for regressions.

The 100 mm plate has a 16-sided bore. The independently injected octagon
fills part of it. For the 0.95 mm coaxial pin the signed radial gap changes
from +0.030785 to −0.026120 mm. The flat leading end first overlaps the
plate at time 0.3 if blocked. A separate sphere sweep checks rounded-nose
contact against an analytic rim calculation. A time of 1 with clear state
means no collision. The fixture assumes an axial path inside the bore.

Directed samples use vertices, edge midpoints and face centroids, with an
allowance for rounding to the query precision. Outside counts indicate
local missing material in the forward direction and excess in reverse.
These diagnostics cannot certify a global error bound. The smooth flange
with a 0.06 mm lip exercises refusal of a lower-face-count proposal.

The profile reports one build including admission, a separate traced Python
allocation peak, 1,000 cache hits, asset/placement construction and estimated
BVH asset payload. Query timings rotate 24 synchronized batches of 32 probes.
The two equal-count variants request 192 faces. A further run targets 32.
Compare closest-point queries with zero and full source lookup separately.
When the per-batch saving is positive, divide the incremental build cost by
that saving to estimate required reuse. For an already-built source include
the new BVH cost. Face reduction alone predicts neither visits nor speed.
