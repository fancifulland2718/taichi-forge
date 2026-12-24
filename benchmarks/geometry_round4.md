# Finite segments and shared deforming surfaces

Run scripts from the checkout with its Python package and matching native runtime.
All backend sweeps disable fallback. The test host is an RTX 4060 Laptop (8 GB), Windows.

## 1. Independent predicate

Run `python benchmarks/geometry_ray_boundary.py --output boundary.json` at the
first commit of this series for the baseline. Each row tests 4,096 rays.
The integer oracle treats the *stored* f32 values as rationals. It never
compares a rounded depth to an interval. The two faces have opposite winding,
with the higher ID visited first in the tree. The scan visits the lower ID first.
The ordinary f64 linear solve is in `tests/python/geometry/test_geometry_rays.py`.

|Backend, fast math|misses [0,2] / [0,1] / [1,2] / [1,1]|+1 ULP false accepts [0,1]|coplanar false hits (seed 21)|
|---|---|---|---|
|CPU on / off|0 / 112 / 782 / 894|479|299 / 308|
|CUDA on|0 / 216 / 694 / 910|504|241|
|CUDA off|0 / 219 / 785 / 1004|622|246|
|Vulkan on / off|0 / 219 / 785 / 1004|622|246|

These are ABC, unit scale. All six permutations, three signed scales and
three origin steps gave zero root slab misses. The scan and tree still chose
the wrong source on true ties, even when both triangles were accepted.
The next check separates membership, reported depth and source competition.


## 2. Filtered ray acceptance

Rerun the same script plus `python -m pytest tests/python/geometry/test_geometry_ray_boundary.py tests/python/geometry/test_geometry_rays.py tests/python/geometry/test_geometry_sliver.py`.
On CPU, CUDA and Vulkan, with fast math both on and off, each 884,736-row
grid had zero false accepts, misses, box losses or wrong IDs in either order.
Both independent integer seeds passed for coplanar, offset, line and edge
samples. On the additional 2,048 translated planes per step the first filter
missed grazing hits. Testing the residual before division and allowing two
more bits for the origin fixed those (seed 9451 remains a regression).

The filter selects 663,552/884,736 endpoint-stress rows, 0/4,096 ordinary
random rays (seed 418). Refined candidates require lossless power-of-two
scaling to the documented integer ranges and integer-64 device support
(Vulkan shaderInt64). Signed determinants determine inclusion. Integer
division tracks which side of the rounded t contains the exact intersection.
Off-lattice and unsupported devices retain a floating-point test with no
exactness claim. No f64, host query or production counters. The traversal
uses the original limits for acceptance and compares reported f32 depths,
breaking equal-depth ties by source ID. This cannot order distinct real
depths that collapse to the same f32. On accepted wide intervals the fast
depth differs from correctly rounded f32 in 18 CPU and 57,636 GPU rows across
the grid. No interval is widened to compensate. Next measure early termination.


## 3. Opaque segments

`surface.occluded(o,d,x,lo,hi)` and `tree.occluded(...)` use the same
candidate and closed interval as ray_cast. Both stop on a valid leaf.
Run `python benchmarks/geometry_occlusion.py --output opaque.json`.
4096 identical segments, 128 layers, median of 51 synchronized batches in ms,
nearest / any. Counts come from separate static specializations.

|case|visited nodes / leaves (nearest → any)|CPU|CUDA|Vulkan|
|---|---|---|---|---|
|clear|255 / 128 both|3.412 / 4.893|.196 / .194|.283 / .289|
|front|8 / 1 both|.373 / .394|.087 / .085|.160 / .159|
|deep|255 / 128 both|5.063 / 4.801|.196 / .200|.278 / .292|
|short|1 / 0 both|.130 / .122|.085 / .089|.154 / .155|
|coincident|255 / 128 → 8 / 1|5.654 / .290|.221 / .081|.283 / .159|

The gain is specific to overlapping bounds. Nearest already prunes
well-separated layers. Keep materials, transmission and multi-hit logic
outside. The discarded boolean-only primitive loop is independently runnable
in `benchmarks/geometry_boolean_probe.py`. Here Vulkan reports
`Type [Tensor (3) f32] not supported` at spirv_ir_builder.cpp:671.
Reusing the candidate struct passes without compiler changes. Next compare
the consumer-visible attributes and reactions.


## 4. Consumer boundary

`python benchmarks/geometry_consumers.py --output consumers.json` runs
portable self-generated frames (including nonuniform velocities) on all
three backends. The measurements below use a separate local adapter on CUDA.
No application assets or captures are distributed.

* A generated four-layer instance went through the application's SAH builder,
  instance-local traversal and UV interpolation. 96 × 64 rays, rigid rotation
  and translation, non-unit directions, opaque double-sided materials.
  The adapter used the same biased origin and moved the strict f32 bounds
  inward by one representable step. 4,428 nearest hits (1,287 back faces),
  2,304 blocked segments. Extending the point-light segments admitted 3,840
  extra blockers. Zero ID, orientation or shadow disagreements. Maximum
  depth and UV errors were 5.97e-8 and 2.39e-7. Orientation was derived from
  the selected winding. This tests the instance entry, excluding scene
  selection, pixel shading and TLAS. Keep determinant epsilon, strict-edge
  policy, single-sided filtering, material rejection and transmission upstream.
  Inward rounding only aligns these samples, not all real-valued open limits.
* At half a step of the solver's two-surface, four-particle case, the original
  minimum-distance function and Forge agreed on f32 face, nonzero-gap normal,
  distance and velocity. Fixed-load force, independent-origin moment and
  virtual work residuals were 5.96e-8, 2.89e-8 and 1.20e-10. Eight queries
  per configuration with one versus eight refits took .748 vs 3.095 ms,
  and .328 vs 1.270 ms for the ray frame (71 alternating batches, median).
  These measure avoided refits, not a speedup over either application.
* The mixed local-coordinate solve differed by 1.49e-8 in distance. It
  preserved a 2^-28 offset at world x=.25 which f32 lost. At zero gap the
  solver returns a face normal. It also reports degeneracy on a *nonwinning*
  face. A nearest-only BVH cannot supply that flag. Keep these policies,
  trajectory checks, energy, quadrature and solve with the caller.

Next check long-lived bindings and the cost of a complete frame.


## 5. Complete frames

Run `python python/taichi_forge/examples/features/folded_segments.py --arch cuda`.
A/B/A followed by an in-place write gives faces 0/4/0/4 and shadow 0/1/0/1.
Skipping refit incorrectly returns 0 on B. Device Morton reorder reuses
the graph. On 1,000 further asynchronous frames after warmup each backend
had zero per-phase drift, normalized force error 2.51e-6 or less, no added
compiled functions or net live resource growth. Vulkan device-requested
bytes were unavailable. CUDA replayed 1,000 times. Vulkan had 980 replays,
6 captures and 14 ordinary submissions on replay-slot saturation (same
device). A second run with combined drift/force diagnostics had 992/6/2.
CPU uses ordinary dispatch.

Export the round-three module with `git show 69e70658d:python/taichi_forge/geometry.py > old.py`
and run `python benchmarks/geometry_segments.py --baseline old.py --arch cuda --output frames-cuda.json`.
Use a new output per device and configuration. Completed rounds are resumable.
The same sheet, deformation, single refit, contact, primary interpolation
and finite shadow run on both revisions. v3 tests nearest-hit validity for
shadows. Each path gets three rounds of 300 synchronized hot frames per
result mode, with shuffled JIT / Graph / version order and alternating
readback phase. Timings include host submission and completion. The table
shows medians of round p50/p99 in ms for 65,536 triangles and 4,096 points.
Overruns are totals out of 900 resident-result Graph frames.

|device and shape|v3 Graph p50|v4 Graph p50 / p99|over 4 ms|v4 read p50 / p99|
|---|---:|---:|---:|---:|
|CPU light|5.361|5.198 / 12.668|672|5.516 / 12.911|
|CPU fold|12.126|11.795 / 33.899|900|11.819 / 33.548|
|CUDA light|.794|.797 / 2.017|0|.875 / 2.460|
|CUDA fold|3.171|3.152 / 9.118|268|3.268 / 8.859|
|Vulkan light|.431|.433 / 1.349|4|.577 / 1.871|
|Vulkan fold|1.068|1.070 / 3.407|8|1.241 / 3.866|

Across both sizes (1,024 and 65,536), counts (8 and 4,096), JIT, Graph
and read modes, largest v4 median p50 increase was 4.14% on light deformation
and 7.93% overall. Individual rounds fluctuated more. The 4 ms target is
unreliable under heavy folding. The original flat leaf order remained fixed.

|65,536 faces|first build ms|first JIT frame ms|Graph build ms|first Graph frame ms|sort workspace peak B|
|---|---:|---:|---:|---:|---:|
|CPU|337|870|955|239|524288|
|CUDA|453|1125|687|711|1314816|
|Vulkan|234|843|670|478|1082496|

First calls include compilation or capture and execution, with the common
deformation kernel warmed by v3. Graph build is timed separately. Sorting
is outside the loop. Workspace is the sort provider's logical peak. Each
tree also holds 52 bytes per face for order and boxes. No claim about total
driver allocation. Next isolate individual failing rows in portable snapshots.


## 6. Portable failure capture

```sh
python benchmarks/geometry_replay.py demo snapshots
python benchmarks/geometry_replay.py pack snapshots/rays.npz selected.npz --ids 63 10 77 3
python benchmarks/geometry_replay.py check cuda selected.npz
```

The versioned NPZ reads with pickle disabled. It holds physical f32 positions
and attributes, logical triangles, vertex map, external source IDs, original
query IDs, inputs and expected values. Ray records store both finite intervals
and both directions from the same origin. Columns are source, t, front, u, v,
blocked. The consumer encodes a miss with source -1 and zero payload. Contact
records store the applied load and expect source, distance, normal and velocity.
Query subsets retain the full candidate mesh, winding, order and clip limits.
Application IDs translate the chosen Forge face after tie breaking.

The demo writes both fixtures and starts separate CPU, CUDA and Vulkan
processes. All passed full and reordered subsets plus the closed-edge frame.
A changed permutation fails the mapping checksum. A bad map hashed at export
still fails at original query 63, column 2 (orientation). The digest checks
accidental mismatch only. The two local consumer captures were also replayed
on all three backends, including a four-row shadow subset. They remain local.

The combined Geometry, MeshTaichi, public API and legacy AOT Mesh suite
passed 154 tests. Four more snapshot tests passed separately. New AOT export
and AD coverage are outside these checks.
