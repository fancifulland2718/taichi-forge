# Finite segments and shared deforming surfaces

Run scripts from the checkout with its Python package and matching native runtime.
All backend sweeps disable fallback. The test host is an RTX 4060 Laptop (8 GB), Windows.

## 1. Independent predicate

Run `python benchmarks/geometry_ray_boundary.py --output boundary.json` at the
first commit of this series for the baseline. Each row tests 4,096 rays.
The integer oracle treats the *stored* f32 values as rationals. It never
compares a rounded depth to an interval. The two faces have opposite winding,
with the higher ID visited first in the tree. The scan visits the lower ID first.
The ordinary f64 linear solve is in `tests/python/test_geometry_rays.py`.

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

Rerun the same script plus `python -m pytest tests/python/test_geometry_ray_boundary.py tests/python/test_geometry_rays.py tests/python/test_geometry_sliver.py`.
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
