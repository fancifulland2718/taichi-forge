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
