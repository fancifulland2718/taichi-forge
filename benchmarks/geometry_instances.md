# Rigid copies of a triangle surface

Run in the source environment. Substitute `cuda` or `vulkan` for `cpu`. The benchmark checks the selected device and accepts an optional final `--strict` to disable fast math.

```sh
python -m taichi_forge.examples.features.mesh_instances cpu
python -m benchmarks.geometry_instances cpu instances.json
python -m pytest -q tests/python/geometry/test_geometry_instances.py
```

## What to share

The example builds one local washer, corner chart and mesh BVH. It permutes physical vertices and reverses compact face order. Each world copy takes a 3×4 f32 pose (48 bytes) and two world corners (24 bytes). Two resident pose sets and one serially refreshed box set take 120 bytes per copy. Refresh every changed row before traversal, including when a buffer is reused in place. Independent concurrent pose sets need independent boxes. Rigid motion leaves the local tree untouched. The example scans the world boxes linearly and makes no assumption about a scene tree.

A primary ray and a shorter collinear light segment share a box test. The ray row holds origin, direction, lower bound, primary upper bound and light upper bound in that order. Supply finite nonzero directions and ordered limits. Both intervals are closed. The slab test distinguishes a zero component from a small nonzero one. Its outward rounding affects candidates only. The tree sees the caller's limits. Tangencies and shared edges follow the mesh predicate. Equal reported depths use the smallest global face, computed as copy number times face count plus source face. A miss returns IDs of −1 and infinite depth. Independent normal and UV slots survive position sharing. When matching another renderer, preserve its supplied corner normals and seam splits.

For a proper rotation, map a point by `R.T @ (x - b)` and a direction by `R.T @ d`. Keep the local direction unnormalized to preserve the parameter. Under an invertible affine map use the inverse for vectors and the normalized inverse transpose for normals. Winding also changes sign under reflection. Normalizing a local direction of length L multiplies both limits by L and divides the returned parameter by L. The f64 controls reject nonfinite matrices and condition numbers above 100,000. The example's device path admits proper rigid poses only.

Rigid distance, witness points and forces can use the same frame. For general affine maps the squared distance in local coordinates uses the metric AᵀA. Stretching the x axis by two changes the nearest parameter on the edge from (0,0,0) to (1,1,0) for world point (2,0,0) from 0.5 to 0.8. A static box also has no swept guarantee. The rotating rod in the benchmark reaches x = 2 between poses whose boxes end at x ≈ 1.087.

## Numerical boundaries

For each output axis, accumulate the smaller and larger products for each input interval. The allowance uses `1e-6 * (abs(b) + abs(R) @ max(abs(low), abs(high))) + 1e-35`. With normal f32 operations, each evaluated corner component has at most three multiplies and three additions. A first-order bound for one six-operation chain is about 3.6e−7 times that absolute scale. The guard allows for two rounded evaluations, including the stored interval. This is a working bound for finite, normally scaled inputs. Fast-math reassociation, underflow, overflowing ray parameters and badly resolved inverse coordinates have no general guarantee. Reject nonfinite inputs and rescale extreme scenes before upload. If a large local offset c consumes the inverse ray's low bits, form `x - c` and `b + R @ c` in high precision before storing f32. The regression separates two rays near x = 0 that collapse onto the same coordinate after adding 1024.

The seeded cancellation stress counts a box once if any corner escapes. Of 4,096 boxes, the unguarded center formula missed 3,953 against f64 corners and unguarded endpoint sums missed 3,023. Both guarded formulas had zero escapes against both f64 and actual device corners on x64, CUDA and Vulkan with fast math on and off. The maximum excess width was 0.07941 in these deliberately off-center frames. Prefer local recentering. The guard depends on the operands before cancellation.

## Synthetic measurements

One 144-face asset, 192 primary rays and 192 light segments per frame, including hole, inner wall and seam probes. A and B differ in the first pose. Per backend and math mode, all 768 primary IDs and shadow decisions matched expanded f64 triangle solves across one and six copies and both poses. The maximum errors in depth times direction length, weights, UV, normal and reconstructed point were respectively 2.31e−7, 6.49e−7, 1.54e−7, 1.46e−7 and 3.38e−7. The guarded and f64 world boxes admitted equal candidate counts (176/177 for one copy, 199/201 for six). Query results also agree under Graph A/B/A and in-place pose replacement. The archive test exports and loads the box operation only.

Fast math enabled, RTX 4060 Laptop for both GPU runs. Milliseconds p50/p99 over four rounds of 80 synchronized frames per method, alternating order after warm-up. Both modes update all boxes each frame. Motion switches resident arrays. Readback of the two result arrays (12,288 bytes) is measured separately after sync. Timings exclude image rendering.

| Backend | Copies | Static JIT | Static Graph | Moving JIT | Moving Graph | Readback |
|---|---:|---:|---:|---:|---:|---:|
| x64 | 1 | .265/.448 | .235/.382 | .296/.451 | .268/.386 | .017/.052 |
| x64 | 6 | .351/.501 | .275/.450 | .376/.528 | .329/.512 | .016/.041 |
| CUDA | 1 | .181/.279 | .086/.222 | .188/.304 | .093/.219 | .048/.093 |
| CUDA | 6 | .207/.369 | .111/.243 | .211/.337 | .117/.263 | .047/.145 |
| Vulkan | 1 | .313/.684 | .225/.948 | .317/.710 | .250/.498 | .236/.518 |
| Vulkan | 6 | .350/.985 | .260/1.040 | .345/1.026 | .285/.957 | .217/.827 |

Single-run asset setup, first JIT frame and first graph compilation took 291/593/446 ms on x64, 367/656/348 ms on CUDA and 246/531/299 ms on Vulkan. These include lazy work, exclude runtime initialization, and depend on compilation order. The Graph column measures `graph.run` through synchronization without assuming native replay. No default query, runtime or scene policy changes.
