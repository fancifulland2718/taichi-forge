# Parametric shells and independent corner charts

Use `ti.geometry.SurfaceData` to sample a closed shell and `data.mesh()` to query it. The mesh can serve contact on its own. Call `data.corners(mesh)` for shading, adding `expanded=True` only when a consumer requires a single index. See [corner_contact.py](../python/taichi_forge/examples/features/corner_contact.py) for a changing washer, a ray through the hole, contact loads and a finite shadow in one graph.

## Contract

All linear dimensions use the same caller-defined unit. Shapes are centered at zero, right handed, with outward triangle winding and Z as the revolution axis. Longitude has at least three segments. The box takes XYZ half extents. Sphere and ellipsoid take a radius or XYZ semi-axes and at least two pole-to-pole intervals. The capsule takes a radius and half the axis segment length, with at least one interval per hemisphere. A zero segment uses one equator. The cylinder takes radius and half height. Torus centerline radius exceeds tube radius, with at least three cross-section sides. Washer inner radius is smaller than outer radius and the total thickness is twice the last linear argument. Dimensions must be positive and finite except for the capsule limit.

Builders share poles, cap rims and cyclic IDs by construction. They reject collapsed positions and zero-area triangles after f32 storage. Extremely small or large scales can still underflow or overflow device cross products. Use local coordinates and check the frame scale. The explicit constructor copies finite tables, checks index ranges and accepts triangle soups for inspection. It leaves coincident sheets separate. There is no general repair or self-intersection check.

* The host owns read-only f32 positions and UVs and i32 triangle, UV and shading slot tables. Each normal slot represents one logical vertex within a smoothing group. The revolution charts use longitude and normalized band number, with one UV per pole sector. A meridian duplicates UVs only. Cap rims split normals. These charts are local coordinates, without atlas packing or a claim of uniform texel density.
* `data.incidence`, `data.fans` and `data.render` are cached on demand. Corner `3*f+k` identifies source triangle and local corner. Edge k is opposite corner k. Adjacent rows use -1 on the boundary and -2 on nonmanifold edges. Fan components list incident corners. Boundary, nonmanifold and winding arrays name unique edges. Each render row holds three IDs in position, UV, normal order. Use `render.indices[f,k]` or the CSR pair `render.vertex_rows` for the inverse lookup.
* `mesh(positions, vertex_map=..., face_order=...)` borrows a rank-one vec3f Field or Ndarray in physical order. Host input uploads a copy. Without input it places the rest positions at `physical[vertex_map[g]]`. Compact row i names source face `face_order[i]` with unchanged corner order. Use `hit.index` for mesh rows, `hit.face` for the corner tables and `surface.scatter_add` once per fixed physical witness. Never scatter through render duplicates. Attribute evaluation requires a valid hit.
* Host `normals(logical_positions)` recomputes unit face normals, angle-weighted vertex and smoothing-group normals and unit sums of incident unit face normals at edges. Zero sums and invalid zero-area contributions give zero. Normal interpolation renormalizes the result. On device `features=True` adds logical vertex and edge pseudonormals. Expanded fields gather positions, UVs and normals for single-index rendering. A refresh reads the current UV table. Near cancellation and atomic order affect f32 results.
* The caller owns the binding, corner buffers and tree. Keep them alive through graph use. After every position write or rebind, submit `attrs.refresh(x)` and `tree.refit(x)` before reading attributes and bounds. Graph equivalents are `append_refresh` and `append_refit` with the same vec3f argument or fixed Field. Ndarray bindings can change without recompilation at the same signature. A different captured Field needs a new graph. For independent concurrent frames use independent buffers and trees. Changed topology or corner layout requires new data, mesh, attribute tables, tree and graph. Plain Mesh users allocate none of these optional attribute buffers.

## Reproduction

Use a configured Forge checkout with its matching native runtime, repository root and python directory on PYTHONPATH. Run each backend in a separate process. Substitute cpu, cuda or vulkan for ARCH and choose fresh result paths per configuration. For the old module extract the geometry package from the reference commit into a temporary folder first.

```sh
python python/taichi_forge/examples/features/corner_contact.py ARCH
python -m pytest tests/python/geometry/test_geometry_surfaces.py tests/python/geometry/test_geometry_corner_witnesses.py tests/python/geometry/test_geometry_corners.py
python benchmarks/geometry_shells.py shells.json
python -X faulthandler -u benchmarks/geometry_corners.py ARCH check.json
python -X faulthandler -u benchmarks/geometry_corners.py ARCH strict.json --strict
git archive -o reference.zip 0f675e684636528029f850b1bd3284f9cbd9d919 python/taichi_forge/geometry
python -m zipfile -e reference.zip reference
python benchmarks/geometry_segments.py --baseline reference/python/taichi_forge/geometry/__init__.py --arch ARCH --sizes 32 --same-api --output old.json
python benchmarks/geometry_segments.py --baseline reference/python/taichi_forge/geometry/__init__.py --arch ARCH --sizes 32 --same-api --package-first --output reverse.json
python benchmarks/geometry_segments.py --baseline reference/python/taichi_forge/geometry/__init__.py --arch ARCH --sizes 32 --corners --output attributes.json
```

## Sampling error

Absolute area and volume differences use f64 cross products, a local volume origin and closed forms, with 96 × 96 Gauss quadrature on the scaled unit sphere for ellipsoid area. Paired cells report p95/max. One interior point per triangle is compared to the analytic surface. In the other direction 64 fixed exterior probes are projected to the shape and both sets are tested against all triangles. Ellipsoid projection solves the regular Lagrange multiplier branch. Torus projection uses its circular section and camera intersections use quartic roots. Fixed and holdout cameras have 256 normalized rays each. Depth excludes paired hits with absolute normal cosine below 0.2. FP/FN includes the full silhouettes.

| Surface | Segments | Faces | ΔA | ΔV | Mesh → exact | Exact → mesh | Outside gap | Face ° | Shading ° | Fixed t | Holdout t | FP/FN | Grazing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sphere | 8 | 48 | 1.55 | 0.97 | 0.125/0.125 | 0.131/0.137 | 0.119/0.137 | 15.9/15.9 | 2.7/2.7 | 0.425/0.542 | 0.337/0.485 | 0/30 | 0 |
| sphere | 16 | 224 | 0.4 | 0.262 | 0.0327/0.0327 | 0.0338/0.0356 | 0.0274/0.0321 | 6.94/6.94 | 1.18/1.18 | 0.0796/0.101 | 0.079/0.121 | 0/9 | 1 |
| sphere | 32 | 960 | 0.101 | 0.0668 | 0.00821/0.00826 | 0.00855/0.00904 | 0.00765/0.00844 | 3.16/3.18 | 0.335/0.337 | 0.0185/0.0314 | 0.0225/0.0381 | 0/2 | 7 |
| ellipsoid | 8 | 48 | 2.39 | 1.82 | 0.153/0.156 | 0.151/0.168 | 0.135/0.167 | 15/15.7 | 5.63/5.88 | 0.488/0.945 | 0.518/0.722 | 0/37 | 1 |
| ellipsoid | 16 | 224 | 0.61 | 0.492 | 0.039/0.0409 | 0.0384/0.0442 | 0.0332/0.0419 | 7.05/7.47 | 1.55/1.66 | 0.156/0.202 | 0.0863/0.19 | 0/8 | 5 |
| ellipsoid | 32 | 960 | 0.153 | 0.125 | 0.00988/0.0103 | 0.00953/0.0112 | 0.00904/0.0101 | 3.47/3.78 | 0.402/0.436 | 0.0279/0.039 | 0.0225/0.0428 | 0/3 | 10 |
| capsule | 8 | 64 | 1.71 | 1.28 | 0.125/0.125 | 0.133/0.136 | 0.125/0.134 | 15.9/15.9 | 7.68/7.68 | 0.455/0.681 | 0.32/0.521 | 0/32 | 0 |
| capsule | 16 | 256 | 0.44 | 0.342 | 0.0327/0.0327 | 0.0331/0.0369 | 0.0276/0.0361 | 6.94/6.94 | 4.02/4.02 | 0.0955/0.113 | 0.0759/0.134 | 0/7 | 2 |
| capsule | 32 | 1024 | 0.111 | 0.087 | 0.00821/0.00826 | 0.00867/0.0092 | 0.00766/0.00919 | 3.16/3.18 | 1.75/2.04 | 0.0169/0.0404 | 0.0186/0.0323 | 0/2 | 7 |
| cylinder | 8 | 32 | 0.787 | 0.313 | 0.0699/0.0699 | 0.0758/0.0761 | 0.072/0.076 | 10.8/10.8 | 1.85e-7/1.85e-7 | 0/0 | 0.145/0.409 | 0/19 | 0 |
| cylinder | 16 | 64 | 0.201 | 0.0801 | 0.0177/0.0177 | 0.0191/0.0192 | 0.0177/0.0189 | 5.23/5.23 | 9.17e-7/9.28e-7 | 0/0 | 0.0356/0.0754 | 0/7 | 0 |
| cylinder | 32 | 128 | 0.0504 | 0.0201 | 0.00444/0.00444 | 0.00479/0.00481 | 0.00432/0.00481 | 2.59/2.59 | 0.00000272/0.000003 | 0/0 | 0.00877/0.0179 | 0/1 | 1 |
| box | 8 | 12 | 0 | 0 | 0/0 | 0/0 | 0/2.22e-16 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| box | 16 | 12 | 0 | 0 | 0/0 | 0/0 | 0/2.22e-16 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| box | 32 | 12 | 0 | 0 | 0/0 | 0/0 | 0/2.22e-16 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0 |
| torus | 8 | 64 | 2.3 | 1.18 | 0.167/0.167 | 0.173/0.175 | 0.165/0.174 | 41.5/41.5 | 22.1/22.1 | 0.294/0.342 | 0.308/0.418 | 3/55 | 0 |
| torus | 16 | 256 | 0.607 | 0.34 | 0.0462/0.0462 | 0.0498/0.0519 | 0.0453/0.0515 | 14.2/14.2 | 5.61/5.61 | 0.0479/0.199 | 0.0836/0.253 | 1/15 | 0 |
| torus | 32 | 1024 | 0.154 | 0.0881 | 0.0117/0.0119 | 0.0121/0.0131 | 0.00986/0.0125 | 6.06/6.12 | 1.42/1.44 | 0.0157/0.0452 | 0.0207/0.0358 | 0/4 | 3 |
| washer | 8 | 64 | 0.59 | 0.117 | 0.0699/0.0699 | 0.0758/0.0761 | 0.0687/0.076 | 10.8/10.8 | 1.85e-7/1.85e-7 | 0/0 | 0.117/0.257 | 3/16 | 6 |
| washer | 16 | 128 | 0.15 | 0.03 | 0.0177/0.0177 | 0.0191/0.0192 | 0.0173/0.0183 | 5.23/5.23 | 9.28e-7/9.28e-7 | 0/0 | 0.0294/0.0385 | 0/3 | 6 |
| washer | 32 | 256 | 0.0378 | 0.00756 | 0.00444/0.00444 | 0.00479/0.00481 | 0.00421/0.00481 | 2.59/2.59 | 0.00000272/0.000003 | 0/0 | 0.00617/0.0102 | 0/1 | 7 |

For smooth pieces the sampled chord deviation falls roughly fourfold on doubling. The box is already planar. Cylinder and washer wall shading is near the quantization floor as the triangles narrow. A sector of a sphere can have a distinct texture value at the very same pole. The seam test fixes the winning source face before comparing UVs. At a box center, exchanging the two Z witnesses keeps the gap and changes torque by √20 for the test load. Grazing depths, exact tangencies, corners and nonunique contact choices carry no smooth-surface convergence claim.

## Device error

On x64 and RTX 4060 Laptop CUDA and Vulkan, fallback disabled, each fast-math setting used 1,692 probes over 19 configurations. Each witness compares scan and BVH against all f32 triangles promoted to f64, with three segment projections and an independent linear solve for rays. All regular IDs, visibility and clipping checks matched. Box, capsule and washer also ran through rigid motion, invertible stretch, bending and reset with shuffled faces and vertices. Skipping refresh before stretch left maximum face errors of 0.120–0.168. Full recomputation and inverse-transpose checks passed.

| Arch | Gap | t | Weights | UV | Shading | Vertex force | Total force | Moment | Work |
|---|---|---|---|---|---|---|---|---|---|
| cpu | 5.69e-8 | 7.25e-7 | 1.72e-7 | 1.34e-7 | 1.20e-7 | 1.72e-8 | 1.39e-8 | 3.21e-8 | 1.26e-8 |
| cuda | 6.39e-8 | 5.55e-7 | 1.60e-7 | 1.39e-7 | 1.16e-7 | 1.55e-8 | 1.21e-8 | 2.94e-8 | 1.50e-8 |
| vulkan | 6.39e-8 | 5.54e-7 | 1.52e-7 | 1.39e-7 | 1.16e-7 | 1.45e-8 | 1.03e-8 | 2.94e-8 | 9.64e-9 |

The last four columns are relative to summed force norms, with unit characteristic length for moment and maximum virtual displacement norm for work. Largest absolute errors respectively were 4.80e-7, 1.38e-6, 2.17e-6 and 4.52e-6. An exact box endpoint and its two outside neighbors have separate assertions. For the north pole fixture default f32 returned t one or two representable steps below 1 while keeping the correct face and sector. Mixed precision recovered 1 on these devices. A GPU sector UV was one f32 step below 0.0625. Source IDs are checked exactly and UVs against the 1e-5 attribute target. The existing precision defaults stay unchanged.

Two early CPU multi-shape processes stopped without a Python traceback. The unbuffered diagnostic run and both complete per-backend sweeps with faulthandler enabled passed. The cause of the early stops is unknown.

## Costs

Cold host samples are individual measurements. Incidence and fan construction are optional.

| Shape at 32 | Generation ms | Incidence + fans ms | Row keys ms | Edges | Rows |
|---|---|---|---|---|---|
| sphere | 1.621 | 5.652 | 1.119 | 1440 | 559 |
| ellipsoid | 1.151 | 3.688 | 0.896 | 1440 | 559 |
| capsule | 1.546 | 4.612 | 1.010 | 1536 | 592 |
| cylinder | 0.479 | 0.736 | 0.213 | 192 | 196 |
| box | 0.295 | 0.223 | 0.082 | 18 | 24 |
| torus | 1.250 | 4.834 | 1.194 | 1536 | 561 |
| washer | 0.787 | 1.878 | 0.349 | 384 | 264 |

For the sheet, 561 logical positions and 1,024 triangles give 578 UVs, 594 normal slots and 612 render rows. Shared shading requires 48,616 bytes of logical fields beyond Mesh. Expansion adds 39,216 bytes. These counts exclude allocator padding, graph workspaces and the common 128 KiB diagnostic output. Runtime live-byte counters do not fully account for Fields.

Sheet cold costs in ms. Generation includes chart assignment. Each triple is plain/shared/expanded. First JIT includes execution. Graph build precedes first replay. Initialization and shared kernel caches affect these samples.

| Arch | Route | Generate / rows | Upload | Build | JIT cold | Graph build |
|---|---|---|---|---|---|---|
| cpu | ordinary | 1.56/0.76 | 13.3/38.8/59.4 | 188.4/147.3/152.6 | 693.7/662.7/671.4 | 631.8/632.7/643.0 |
| cuda | cuda_exact_replay | 1.68/0.73 | 14.4/37.1/59.7 | 235.3/162.2/163.6 | 736.9/751.6/763.8 | 445.1/445.5/440.6 |
| vulkan | vulkan_replay | 1.59/0.78 | 14.5/38.1/60.3 | 71.8/100.9/104.3 | 586.0/575.6/592.0 | 375.8/361.4/377.0 |

Three interleaved 300-frame rounds per cell. Timing triples give the median of round p50s and p99s in ms and total frames over 4 ms. Every frame updates positions, refits, scatters contact force, traces primary and finite shadow rays and waits. Shared and expanded also refresh normals and write the same eight extra device floats per hit. Plain omits that extra work. Read mode copies the common four floats per query. The extra eight stay resident in both layouts and are compared outside timing. A warm shared frame used six JIT submissions or one GPU graph replay with no observed extra specialization, tracked allocation, copy or explicit wait before the measurement barrier. CPU Graph used ordinary submission.

| Arch | Fold | N | Submit | Output | plain | shared | expanded |
|---|---|---|---|---|---|---|---|
| cpu | 0 | 8 | jit | device | 0.397/0.603/0 | 0.531/0.762/0 | 0.543/0.783/0 |
| cpu | 0 | 8 | jit | read | 0.413/0.601/0 | 0.548/0.792/0 | 0.556/0.781/0 |
| cpu | 0 | 8 | graph | device | 0.247/0.365/0 | 0.338/0.463/0 | 0.340/0.470/0 |
| cpu | 0 | 8 | graph | read | 0.267/0.406/0 | 0.360/0.501/0 | 0.367/0.521/0 |
| cpu | 0 | 4096 | jit | device | 1.071/1.352/0 | 1.239/1.607/0 | 1.235/1.549/0 |
| cpu | 0 | 4096 | jit | read | 1.090/1.391/0 | 1.264/1.576/0 | 1.271/1.682/0 |
| cpu | 0 | 4096 | graph | device | 0.855/1.034/0 | 0.979/1.203/0 | 0.986/1.210/0 |
| cpu | 0 | 4096 | graph | read | 0.898/1.122/0 | 1.004/1.230/0 | 1.014/1.237/0 |
| cpu | 1 | 8 | jit | device | 0.450/0.813/0 | 0.589/1.028/0 | 0.599/0.983/0 |
| cpu | 1 | 8 | jit | read | 0.468/0.888/0 | 0.611/0.985/0 | 0.620/1.085/0 |
| cpu | 1 | 8 | graph | device | 0.288/0.533/0 | 0.389/0.700/0 | 0.384/0.623/0 |
| cpu | 1 | 8 | graph | read | 0.321/0.515/0 | 0.425/0.648/0 | 0.420/0.656/0 |
| cpu | 1 | 4096 | jit | device | 2.076/2.597/0 | 2.239/2.812/0 | 2.232/2.748/0 |
| cpu | 1 | 4096 | jit | read | 2.084/2.700/0 | 2.269/2.662/0 | 2.239/2.787/0 |
| cpu | 1 | 4096 | graph | device | 1.847/2.236/0 | 1.980/2.361/0 | 1.985/2.450/0 |
| cpu | 1 | 4096 | graph | read | 1.865/2.314/0 | 1.993/2.494/0 | 1.989/2.395/0 |
| cuda | 0 | 8 | jit | device | 0.301/0.698/0 | 0.349/0.804/0 | 0.354/0.760/0 |
| cuda | 0 | 8 | jit | read | 0.328/0.783/0 | 0.375/0.785/0 | 0.385/0.760/0 |
| cuda | 0 | 8 | graph | device | 0.078/0.267/0 | 0.083/0.258/0 | 0.085/0.246/0 |
| cuda | 0 | 8 | graph | read | 0.092/0.305/0 | 0.097/0.304/0 | 0.099/0.321/0 |
| cuda | 0 | 4096 | jit | device | 0.312/0.681/0 | 0.371/0.745/0 | 0.367/0.794/0 |
| cuda | 0 | 4096 | jit | read | 0.348/0.867/0 | 0.404/0.809/0 | 0.405/0.808/0 |
| cuda | 0 | 4096 | graph | device | 0.093/0.246/0 | 0.099/0.267/0 | 0.101/0.245/0 |
| cuda | 0 | 4096 | graph | read | 0.118/0.332/0 | 0.124/0.285/0 | 0.124/0.309/0 |
| cuda | 1 | 8 | jit | device | 0.307/0.683/0 | 0.358/0.765/0 | 0.365/0.800/0 |
| cuda | 1 | 8 | jit | read | 0.333/0.684/0 | 0.384/0.854/0 | 0.389/0.871/0 |
| cuda | 1 | 8 | graph | device | 0.108/0.272/0 | 0.113/0.285/0 | 0.114/0.283/0 |
| cuda | 1 | 8 | graph | read | 0.121/0.318/0 | 0.128/0.289/0 | 0.128/0.347/0 |
| cuda | 1 | 4096 | jit | device | 0.311/0.779/0 | 0.366/0.855/0 | 0.370/0.879/0 |
| cuda | 1 | 4096 | jit | read | 0.343/0.763/0 | 0.396/0.854/0 | 0.401/0.819/0 |
| cuda | 1 | 4096 | graph | device | 0.153/0.310/0 | 0.158/0.268/0 | 0.159/0.308/0 |
| cuda | 1 | 4096 | graph | read | 0.175/0.377/0 | 0.180/0.410/0 | 0.183/0.355/0 |
| vulkan | 0 | 8 | jit | device | 0.462/1.335/0 | 0.517/1.253/0 | 0.524/1.182/0 |
| vulkan | 0 | 8 | jit | read | 0.592/1.349/0 | 0.647/1.644/0 | 0.649/1.699/0 |
| vulkan | 0 | 8 | graph | device | 0.202/0.719/0 | 0.209/0.568/0 | 0.210/0.641/0 |
| vulkan | 0 | 8 | graph | read | 0.314/0.872/0 | 0.321/1.026/0 | 0.321/1.062/0 |
| vulkan | 0 | 4096 | jit | device | 0.541/1.166/2 | 0.605/1.548/0 | 0.607/1.300/0 |
| vulkan | 0 | 4096 | jit | read | 0.692/1.598/0 | 0.752/1.855/0 | 0.756/1.573/0 |
| vulkan | 0 | 4096 | graph | device | 0.248/0.665/1 | 0.255/0.801/0 | 0.258/0.723/1 |
| vulkan | 0 | 4096 | graph | read | 0.375/1.352/0 | 0.388/1.123/0 | 0.395/1.006/0 |
| vulkan | 1 | 8 | jit | device | 0.526/1.203/0 | 0.583/1.439/0 | 0.590/1.381/0 |
| vulkan | 1 | 8 | jit | read | 0.655/1.629/0 | 0.711/1.707/0 | 0.716/1.739/0 |
| vulkan | 1 | 8 | graph | device | 0.258/0.957/0 | 0.264/0.955/0 | 0.266/0.749/0 |
| vulkan | 1 | 8 | graph | read | 0.369/1.179/0 | 0.378/1.189/0 | 0.376/1.268/0 |
| vulkan | 1 | 4096 | jit | device | 0.585/1.352/0 | 0.644/1.519/0 | 0.654/1.434/0 |
| vulkan | 1 | 4096 | jit | read | 0.724/1.558/0 | 0.782/1.778/0 | 0.786/1.962/0 |
| vulkan | 1 | 4096 | graph | device | 0.327/0.762/0 | 0.339/0.895/0 | 0.339/0.977/0 |
| vulkan | 1 | 4096 | graph | read | 0.443/1.266/0 | 0.461/1.282/0 | 0.459/1.200/0 |

Old-path comparison with the reference package in both creation orders, spanning both counts, both scenes, JIT/Graph and both read policies. The two fold columns isolate eight resident Graph queries. The final count sums both implementations over all cells.

| Arch | Order | p50 range % | p99 range % | Fold 8 baseline | Fold 8 package | >4 ms sum |
|---|---|---|---|---|---|---|
| cpu | forward | -1.71 … 2.28 | -9.95 … 8.44 | 0.223/0.472/0 | 0.224/0.494/0 | 7 |
| cpu | reverse | -2.29 … 1.29 | -2.64 … 8.28 | 0.216/0.335/0 | 0.216/0.356/0 | 0 |
| cuda | forward | -1.15 … 1.74 | -20.30 … 12.33 | 0.105/0.265/0 | 0.107/0.211/0 | 1 |
| cuda | reverse | -1.77 … 1.08 | -11.00 … 13.74 | 0.107/0.272/0 | 0.108/0.266/0 | 0 |
| vulkan | forward | -1.26 … 1.79 | -34.82 … 59.59 | 0.246/0.740/0 | 0.247/0.800/0 | 0 |
| vulkan | reverse | -1.14 … 1.05 | -21.53 … 20.80 | 0.268/0.665/0 | 0.265/0.804/0 | 1 |

The old p50 gate passed. The tail gate remains open. In particular folded Vulkan Graph p99 increased in both order summaries. Individual paired rounds changed sign and these data cannot isolate a cause. No default traversal, precision, compiler or scheduling changes follow from them.
