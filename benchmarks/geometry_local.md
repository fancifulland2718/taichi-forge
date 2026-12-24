# Local analytic queries (experimental)

Run `python python/taichi_forge/examples/features/analytic_contact.py cuda` with a matching Forge installation. The example animates a batch of capsules, tests the swept axis against a fixture, and evaluates a probe distance and first visible depth from the same resident parameters. Replace `cuda` with `cpu` or `vulkan`. A caller can dispatch the same kernels directly or through a graph.

## Interface and ownership

`ti.geometry.Mesh is ti.Mesh`. The package keeps the existing mesh builders, metadata hooks, borrowed position buffers, source IDs, precision options, interpolation and scattering. Storage validation lives in `_storage`, lazy connectivity and traversal in `_mesh`, tree construction and refit in `_bvh`, and the existing triangle predicates in `_queries`. Analytic functions take ordinary values inside a kernel. They create no runtime owners, fields, acceleration structures or per-shape kernels. Buffer updates occur at the caller's discretion. Passing different values of the same type needs no new specialization. A different template, dtype or rank can specialize the surrounding kernel.

Use finite local vec3f coordinates, positive radii and half-extents, finite bounds and representable intermediate products. For a rigid pose (R, c), query with `R.transpose() @ (p-c)`, transform directions with just the transpose, and return positions with `R @ q + c` and normals with `R @ n`. Subtract a common large origin before conversion to f32 if necessary. Nonuniform scaling changes the distance metric.

| Task | Device call and result |
| --- | --- |
| Point to a closed segment | `closest_point_segment(p,a,b)` returns `point,t,distance_squared`. A point segment uses t=0. |
| Two closed segments | `closest_segments(a,b,c,d)` returns `first,second,s,t,distance_squared`. Parameters run from 0 to 1. For a center, unit axis and half-length h, use endpoints center ± h axis and recover the centered coordinate as (2s−1)h. |
| Segment to a solid box | `closest_segment_box(a,b,half_extents)` returns `first,second,t,distance_squared`. The box is centered at zero. Intersecting the solid gives zero. For a swept sphere this suffices to generate a candidate. Resolve penetration separately when the spine is inside. |
| Triangle to a point | `closest_point_triangle(p,a,b,c)` keeps the existing hit layout. |
| Triangle to a primitive at zero | `triangle_sphere(a,b,c,radius)`, `triangle_box(a,b,c,half_extents)` return `valid,gap,first,second,normal,weights`. The triangle point is first. Translating it by −gap times normal takes it to the primitive witness. Positive gap means separation, zero contact and negative overlap. Ignore every other field if invalid. |
| Signed Euclidean distance | `sdf_sphere(p,r)`, `sdf_box(p,e)`, `sdf_capsule(p,r,h)`, `sdf_cylinder(p,r,h)`. Replace `sdf_` with `surface_` for `valid,distance,point,normal`. Outside a box, this measures the length of the excess vector. Retain any max-component projection at call sites using that convention. |
| First surface root | Replace `sdf_` with `ray_`, pass o,d in place of p and append t_min,t_max. Also `ray_ellipsoid(o,d,radii,t_min,t_max)`. Use `hit.valid` for opaque shadow tests, `hit.t` for depth, `hit.normal` for the outward normal. |
| Broad phase | `ray_aabb_interval(o,d,lower,upper,t_min,t_max)` returns `valid,t_min,t_max` for conservative solid overlap, including a segment wholly inside. Each nonparallel slab endpoint is padded outward by 8e−7 times its magnitude for normal f32 arithmetic. The surface queries do not use this padding. |

Both axial shapes use local Z. For a capsule h is the axis half-length, with total half-height h+r. A zero-length axis gives a sphere. For a capped cylinder h is positive and includes the flat ends. Invalid shape dimensions yield +inf for scalar SDFs or a false valid flag for surface, triangle and ray results. Segment–box assumes positive dimensions. NaNs, infinities, overflow and subnormal-scale products are outside the contract.

The SDF is negative inside and satisfies p ≈ point + distance × normal. At a medial axis or a crease, a representative is returned. A zero radial vector uses +X, box ties prefer X then Y then Z, cylinder ties prefer the side. A triangle through a sphere center uses its oriented normal at exact zero, falling back to +X if degenerate. The caller owns contact conventions at zero clearance, thickness, history and response.

Parallel segment overlap uses the midpoint of the common projection. Contracted multiplies can leave a nonzero cross for identical oblique directions. Treat sin²(angle) ≤ 2⁻⁴⁶ as numerically parallel. This resolves the f32 ambiguity locally. Nearly parallel unique minimizers can still have ill-conditioned parameters. Segment–box minimizes a piecewise quadratic over at most seven intervals with a serial recurrence even at kernel root. Flat minima prefer an interval midpoint. Changing an equally valid point can change torque. Apply a fixed force with endpoint weights 1−s,s, or triangle weights in input order.

For triangle–box overlap, a minimum translation follows from the box face, triangle face and edge-cross-edge axes. Reconstruct witnesses after translation from the segment–solid and corner–triangle minima. Reject a failed overlap reconstruction above 8e−6 times the largest absolute local vertex component or half-extent. This check never extends the sign test. Near contact, small witness differences can change the normal appreciably.

Ray bounds are closed in the parameter of o + t d. The direction may be non-unit. Check both roots, including exits and negative t. A line in a flat boundary or along a side generator may start on the surface at t_min. Tangencies count. Misses, reversed bounds and zero directions return false with t=+inf. The ellipsoid uses inverse-transpose normals and provides no Euclidean SDF. The quadratic uses a cross-product discriminant and the root product to limit cancellation. Rounded f32 endpoints, grazing and seams remain conditioning limits. Exact real-arithmetic classification is outside this contract. Origin bias, clipping, visibility policy and material rejection belong to the caller.

## Reproduction

From a built checkout with the repository and its Python package importable, use separate processes per architecture. Export the original single file before running the mesh comparison. Use fresh output paths for new measurements.

```powershell
git show dc9a0fc31:python/taichi_forge/geometry.py | Set-Content -Encoding utf8 "$env:TEMP/geometry_base.py"
foreach ($arch in 'cpu','cuda','vulkan') {
    $env:TI_WANTED_ARCHS = $arch
    $geo = (Get-ChildItem tests/python/geometry/test_geometry*.py).FullName
    python -m pytest -q @geo tests/python/language/test_api.py tests/python/geometry/test_mesh.py tests/python/aot/storage/test_aot_mesh_resources.py tests/python/aot/graphics/test_aot_graphics_mesh.py
    python -m benchmarks.geometry_features $arch "$env:TEMP/features-$arch.json"
    python -m benchmarks.geometry_analytic_check $arch "$env:TEMP/shapes-$arch.json"
    python -m benchmarks.geometry_local $arch "$env:TEMP/local-$arch.json"
    python -m benchmarks.geometry_segments --same-api --baseline "$env:TEMP/geometry_base.py" --arch $arch --sizes 32 --output "$env:TEMP/mesh-$arch.json"
}
```

The numerical scripts retain the worst input and output per metric. Two seeds each, fast math on and off, x64 and both GPU APIs on an RTX 4060 Laptop, no architecture fallback. For each device and setting, 288 feature cases included 135 penetrations and 153 separations. No invalid box results or wrong signs. Maximum scaled triangle–box gap error was 1.21e−7, translation residual 1.70e−7 and unit-length error 1.32e−7. A regression with 512 identical oblique directions checks physical witnesses and moments after reversal. Before the angular guard both GPU backends selected endpoints for all 512 despite correct distances.

Each shape run evaluated 2,048 points × four SDFs and 2,048 rays × five primitives. Independent double-precision references use sections, central differences, plane intersections and polynomial roots on quantized inputs. Of 10,240 ray tests, 5,192 missed, 5,043 were ordinary hits and five had |n·d| < 0.05 ‖d‖. No mask errors, out-of-range hits or clipped box hits. Max ordinary depth error times direction length divided by local scale was 6.08e−7, versus 1.44e−6 for the five grazing cases. Maximum SDF gradient component error was 2.18e−6. The grazing group is too small to bound general tangent behavior.

## Cost

Median of three independently summarized 300-frame rounds, randomized submission order, one explicit completion wait per measured call. Entries are p50/p99 in microseconds. No host readback in this table. The four SDFs share one kernel. The capsule ray returns depth and normal. The triangle query returns gap and weights. The last two columns time the two-kernel example.

| Backend | Rows | Four SDFs | Box + normal | Capsule ray | Triangle–box | JIT frame | Graph frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 8 | 46/119 | 49/127 | 48/126 | 65/125 | 99/211 | 121/242 |
| CPU | 4096 | 91/158 | 93/159 | 113/189 | 833/1059 | 223/314 | 238/368 |
| CUDA | 8 | 25/168 | 25/145 | 25/199 | 32/174 | 48/258 | 48/156 |
| CUDA | 4096 | 25/151 | 25/146 | 26/153 | 36/157 | 41/173 | 42/186 |
| Vulkan | 8 | 130/429 | 129/499 | 129/396 | 140/546 | 154/518 | 165/509 |
| Vulkan | 4096 | 137/483 | 139/610 | 137/531 | 150/487 | 164/523 | 170/689 |

At 4096 rows the capsule ray processed about 36/161/30 million rows/s in CPU/CUDA/Vulkan order. No measured local call exceeded 4 ms. Initial example construction including allocation and graph compilation took 251/233/166 ms. The first JIT frame took 176/167/118 ms and the first replay of the separate graph took 29/72/1.7 ms. The measurements are sequential, so later calls can reuse earlier initialization. Ten hot calls added zero compiled specializations or tracked transfers and left runtime allocation counters unchanged. This observation does not measure driver scratch space. The GPU graphs replayed natively. CPU used ordinary submission. The AOT test exports a separate capsule-ray and box-distance kernel, loads the archive in a borrowed runtime and changes its inputs twice.

For the mesh regression, both revisions use `occluded` and the same default precision. The 1,024-face deformation, refit, closest-point reaction, primary ray and shadow workload uses 8 and 4,096 queries, flat and folded. Across JIT/Graph and resident/readback modes the highest p50 increase was 1.71% in the original order and 3.91% in reverse GPU order (`--package-first`, separate output). For 4,096 folded resident Graph queries the p50/p99 pairs were CPU 1705/2027 → 1716/1971, CUDA 159/468 → 160/543 and Vulkan 358/894 → 364/1072. Reversing creation order gave CUDA 154/376 → 153/412 and Vulkan 336/971 → 337/1033. Median cost held up, but the folded GPU p99 increased in both comparisons. No tail-latency equivalence claim. No mesh scheduling or precision policy changed.
