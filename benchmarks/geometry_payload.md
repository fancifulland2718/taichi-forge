# Finite hits and filtered closest points

Windows, global Python 3.10.11, native runtime 2329fd93, RTX 4060 Laptop
(driver 621.47). All device runs disable fallback. The default stays
unchanged. The two internal switches are independent and share connectivity.

```python
s = mesh.faces._with_ray_precision("mixed")._with_contact_precision()
tree = s.build_bvh(x)
```

Select before specializing kernels and capturing graphs. Positions, refit,
Graph bindings, hit structures and gather/scatter remain f32. No additional
field or per-frame transfer. Disabling f64 keeps the old closest-point path.

## A zero that became negative

The stored-bit oracle uses integer determinants. A shared edge at t=0
was accepted correctly and then a plain plane quotient replaced both
resolved depths during competition. The original CUDA fast scan returned
source 1 and t near -2.54e-17 in [0,1]. The single-face control did not
leave the interval. The repaired traversal tracks whether the current depth
has been resolved, only refines provisional finalists and keeps the tie
window reachable for a provisional best. That window applies to box visits
only. The leaf always receives the original interval. The wide numerator
uses the same determinant routine as the denominator. No depth clamping.

Each setting has 672 observations per group (six orderings, both face
orders, seven stored origins, four intervals, scan and reverse-order BVH).
On the two-face set the previous mixed path gave 16 illegal depths and 16
wrong sources on CPU fast, 48 of each on CPU strict and both GPU settings.
Afterwards all six settings had zero illegal depths, endpoint errors,
wrong sources, wrong facing or membership errors. The largest component
difference between the ray point and barycentric reconstruction was
1.14e-8 or less. In 32/672 observations depth differed from the nearest
f32 reference by at most 8.89e-16. Exact rounding is not promised.

The grazing diagnostic has an absolute cosine near 2^-60. Moving the
stored origin one ULP along y or z changes the [0,1] hit to a miss.
Check legality and reconstruction separately from membership in this case.

## Contact decisions

The filter tests aspect ratio, near-edge barycentrics before the segment
fallback, and competition with a radius or another gap. The latter uses a
first-order componentwise sensitivity estimate for rounding the projected
point. It is a work selector, not an acceptance tolerance. A matching
closed feature with equal rounded points and the same vertex support uses
the existing canonical edge calculation. Otherwise uncertain comparisons
include a provisional incumbent. Wide projections retain the unrounded
squared gap through winner selection. Traversal still uses the existing
conservative f32 bounds. The wide residual is internal. Public normals
derived from rounded points still lose small gaps and the application
retains its own zero-gap rule.

The rational projection and closed-segment check uses 294 configurations
per setting, with a nonidentity map, two candidates, scan and reverse-order
BVH. It also checks interpolation and the transpose with an independent
moment origin. Nonunique degenerate weights use linear observables.
For frame preflight, every contact that changes source is checked against
rational projections on the device-produced mesh after a conservative f64
box filter. The color attribute stays in the original unfolded coordinates.
This preflight is outside all hot-frame timing.

## Reproduce

Use the checkout and matching runtime on PYTHONPATH. Use fresh JSON paths
for new measurements. To reproduce the failure, run the payload script
with the Python geometry module from 4ea58f2bb.

```sh
python benchmarks/geometry_ray_payload.py --n 6 --output payload.json
python benchmarks/geometry_ray_boundary.py --mode mixed --output boundary.json
python benchmarks/geometry_ray_filter.py --output filter.json
python benchmarks/geometry_ray_paths.py --output paths.json
python benchmarks/geometry_precision_ir.py --output masks.json
python benchmarks/geometry_contact_paths.py --n 128 --output contacts.json
python benchmarks/geometry_mixed_replay.py snapshots
python benchmarks/geometry_replay.py check cuda snapshots/rays.npz snapshots/contact.npz --precision candidate
git show 4ea58f2bb:python/taichi_forge/geometry.py > r5.py
python benchmarks/geometry_segments.py --baseline r5.py --candidate --sizes 256 --arch cuda --output frame-cuda-fast.json
python benchmarks/geometry_traversal.py --candidate --output visits-fast.json
```

Repeat the replay and segments commands with cpu and vulkan. Add
`--strict` and separate output names to replay, segments and traversal for
fast_math off. The first four sweeps run both settings automatically.
Use the same machine and an idle GPU. Neither acquisition of application
inputs nor any private assets are needed to run the synthetic checks.

## Results

Of 3,528 scan/BVH contact observations across the six settings, no wrong
winner, radius membership or near-edge region was observed. Max absolute
errors were 4.16e-9 in distance, 4.90e-8 in the attribute, 5.96e-8 in
per-vertex force, 3.20e-8 in moment and 4.00e-8 in virtual work. Replaying
the previously captured 6,144-ray frame preserved source, facing and finite
shadow bits, with maximum UV error 2.39e-7 or less. The original four-load
frame had force, moment and work residuals below 6e-8, 3e-8 and 1.2e-10.
This checks snapshots, not a new solver trajectory.

Same-device interleaving, 65,536 faces and 4,096 queries. The previous
default and previous mixed both load 4ea58f2bb. The candidate includes
both fixes. Each frame deforms, refits once, scatters contact forces and
runs primary and opaque shadow rays. Each cell is median round p50 / median
round p99 in ms / total frames over 4 ms, three rounds of 300 per cell.
Timing includes completion. The tables show device-resident output.
Readback is measured separately under `rounds.*.*.read` in the same JSON.
The CPU Graph uses ordinary submission. Each GPU round recorded 1,800
native replays across the three policies and two output modes.

### Graph

| Device | fast_math | Shape | Default | Previous mixed | Candidate | Candidate p50 vs default |
|---|---|---|---:|---:|---:|---:|
| CPU | on | light | 2.129 / 2.704 / 74 | 2.148 / 2.690 / 76 | 2.164 / 2.668 / 74 | +1.65% |
| CPU | on | fold | 8.871 / 31.595 / 900 | 9.203 / 36.875 / 900 | 8.869 / 32.992 / 900 | -0.02% |
| CPU | off | light | 4.808 / 13.345 / 650 | 4.847 / 13.193 / 655 | 4.997 / 13.486 / 674 | +3.92% |
| CPU | off | fold | 11.600 / 35.402 / 900 | 12.105 / 33.884 / 900 | 12.169 / 35.966 / 900 | +4.91% |
| CUDA | on | light | 0.236 / 0.560 / 0 | 0.238 / 0.478 / 0 | 0.261 / 0.489 / 0 | +10.57% |
| CUDA | on | fold | 0.791 / 1.834 / 0 | 0.790 / 2.053 / 1 | 0.873 / 1.927 / 0 | +10.29% |
| CUDA | off | light | 0.228 / 0.462 / 0 | 0.229 / 0.574 / 0 | 0.252 / 0.756 / 0 | +10.21% |
| CUDA | off | fold | 0.779 / 1.574 / 0 | 0.782 / 1.330 / 0 | 0.868 / 1.768 / 0 | +11.38% |
| Vulkan | on | light | 0.384 / 1.005 / 0 | 0.393 / 1.145 / 1 | 0.434 / 1.078 / 0 | +12.91% |
| Vulkan | on | fold | 1.069 / 1.892 / 0 | 1.063 / 1.893 / 0 | 1.167 / 2.000 / 0 | +9.12% |
| Vulkan | off | light | 0.424 / 2.271 / 4 | 0.429 / 1.954 / 2 | 0.485 / 2.282 / 3 | +14.28% |
| Vulkan | off | fold | 1.085 / 3.690 / 10 | 1.071 / 2.972 / 7 | 1.195 / 3.575 / 5 | +10.16% |

### JIT

| Device | fast_math | Shape | Default | Previous mixed | Candidate | Candidate p50 vs default |
|---|---|---|---:|---:|---:|---:|
| CPU | on | light | 2.394 / 3.090 / 83 | 2.411 / 3.104 / 81 | 2.432 / 3.277 / 80 | +1.59% |
| CPU | on | fold | 9.470 / 31.925 / 900 | 9.632 / 31.791 / 900 | 9.373 / 27.565 / 900 | -1.02% |
| CPU | off | light | 5.567 / 13.722 / 767 | 5.559 / 14.105 / 780 | 5.411 / 13.988 / 783 | -2.79% |
| CPU | off | fold | 12.336 / 34.788 / 900 | 12.734 / 36.730 / 900 | 12.398 / 36.882 / 900 | +0.51% |
| CUDA | on | light | 0.702 / 2.087 / 0 | 0.686 / 1.927 / 1 | 0.706 / 1.934 / 0 | +0.59% |
| CUDA | on | fold | 1.181 / 2.844 / 0 | 1.192 / 2.399 / 0 | 1.248 / 2.384 / 0 | +5.68% |
| CUDA | off | light | 0.639 / 1.395 / 0 | 0.636 / 1.957 / 0 | 0.632 / 1.537 / 0 | -1.09% |
| CUDA | off | fold | 1.144 / 2.285 / 0 | 1.139 / 1.984 / 0 | 1.215 / 2.218 / 1 | +6.28% |
| Vulkan | on | light | 0.675 / 1.527 / 0 | 0.690 / 1.851 / 0 | 0.730 / 1.705 / 0 | +8.12% |
| Vulkan | on | fold | 1.377 / 2.382 / 0 | 1.384 / 2.422 / 0 | 1.503 / 2.649 / 0 | +9.12% |
| Vulkan | off | light | 0.720 / 2.724 / 3 | 0.734 / 2.847 / 5 | 0.777 / 2.787 / 7 | +8.01% |
| Vulkan | off | fold | 1.446 / 2.987 / 11 | 1.449 / 3.761 / 23 | 1.558 / 3.803 / 15 | +7.71% |

In the phase-one preflight, 110 of 49,152 source selections changed
across both shapes and all six settings (counting JIT and Graph once).
All 110 matched the independent winner. The gap gains ranged from
4.22e-13 to 2.36e-9. This resolves close competitions without implying
large changes in physical response.

### Work outside timing

In CUDA fast light phase zero the initial filter made 3,947 wide
projections. Componentwise sensitivity reduced that to 2,145. Reusing
a common closed feature reduced it to 479. A projection count includes
rechecking an incumbent and can exceed the number of triggering leaves.
Aggregating both phases and all six settings gives 6,045 wide projections
per 358,464 contact leaves in light deformation, 20,113 per 2,505,629 in
folds. Only 12 of 165,390 folded ray tests used wide determinants. No
precision counters are in timed kernels.

In phase zero, folding raised contact nodes/leaves from 150,675/29,422
to 707,067/205,813. One explicit device reorder reduced them to
247,964/47,142, while total ray nodes increased from 144,434 to 224,122.
Warm rebuild p50 over 11 runs (ms, fast on/off) was 2.715/4.529 CPU,
0.755/1.445 CUDA and 0.834/0.954 Vulkan. These rebuilds are separate
from refit and never automatic.

Keep the candidate opt-in. Both GPU resident Graph modes exceeded the 5%
light median target. Counters alone cannot distinguish register pressure,
filter cost and divergence. Before considering a default, a paired
ray-only vs contact-only measurement needs to isolate that cost and show
light p50 within budget without repeatable tail regression.
