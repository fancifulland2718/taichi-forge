# Finite rays through repeated meshes

Private experiment. Use the matching runtime with the Forge checkout on the Python path.

```sh
python -m pytest -q tests/python/geometry/test_geometry_layers.py tests/python/geometry/test_geometry_scene.py
python benchmarks/geometry_layers.py cpu --controls
python benchmarks/geometry_layers.py cpu
python benchmarks/geometry_layers.py cuda
python benchmarks/geometry_layers.py vulkan
```

## Using a page

`_layers.Rays(world, rows, modes=..., closed=(True, True))` binds one
`_scene.Instances` generation and snapshots f32 rows of origin, direction,
lower and upper parameter. The two booleans independently include endpoints.
Directions can be non-unit, bounds can be negative, zero direction misses.
Use the same finite input range, forward transforms, native f64 and disabled
fast math as the [shared sweep](geometry_scene.md). The optional i32 vector in
placement storage order excludes an instance (0), inherits source face flags
(1), or additionally requires front faces (2). It never changes the asset or
collision policy.

* `nearest()` returns a one-column page after geometric filtering.
* `occluded()` proves existence and can stop at the first accepted witness.
  Use its state only. An earlier unresolved triangle does not invalidate an
  existence proof. An uncertain row without a witness stays unresolved.
* `page(k)` returns up to k original triangles per ray, with k from 1 to 64.
  Each page stores original ray rows, count, stable instance and source face,
  front flag, f64 depth, barycentrics, tie flags and first-pass work counters.
  `page.interpolate(corners)` uses one original face × corner table per asset.
  Texture sampling, acceptance, layer limits and transmission belong to the caller.

For example, after inspecting a page, continue only the rays the consumer still needs.

```python
from taichi_forge.geometry._collision.layers import Rays, UNKNOWN

query = Rays(world, rows, closed=(False, False))
page = query.page(4, exact_budget=16)
while page is not None:
    if (page.state == UNKNOWN).any():
        raise RuntimeError("Retry unresolved rows before deciding visibility")
    keep = consume(page.rows, page.count, page.instance, page.face,
                   page.interpolate(uv_corners), page.same_depth)
    page = query.page(4, previous=page, active=keep, exact_budget=16)
```

Here `consume` returns a boolean mask over the current compact rows.
`state` is 1 for a valid hit, 0 for an exhausted suffix and −1 for unknown.
`more` means a valid prefix with at least one further candidate. A caller
stopping there has truncated its result. A retry of a pending row starts at
the last valid cursor. Use the same Rays object. A new pose or slot invalidates it.
Reordering the top level preserves it. A page of existential witnesses cannot
be used as an ordered cursor.

## Ordering and bounded work

The device walks shared top-level and local boxes. Sorted insertion keeps
at most K entries per ray. The guard for depth comparisons scales with the
coordinate magnitude cubed divided by the absolute plane denominator.
The stored error estimate and previous source identity are part of the cursor.
Near edges, endpoints and overlapping depth estimates invalidate an ordered row.
The default retry budget is zero. A positive budget allows that many whole rows
per call to be replayed on the CPU. Retry recomputes signed integer determinants
on the original stored data, clips before division and compares exact fractions.
It selects at most K+1 entries and can revisit every triangle in a candidate
placement. The ordinary f64 guard is an engineering filter, without a universal
floating point proof. Large unused far bounds increase the fallback rate.

True ties sort by stable instance then original face. `same_depth` refers to
the preceding hit even across a page boundary. Adjacent triangles on an edge
are delivered separately. A sheet consumer can keep one event per instance
and exact depth group after checking adjacency. Retain distinct coincident
objects. A common displayed depth alone cannot identify a group.
The older `Instances.pick` continues to order by reported f32 depth.

The controls use two front-facing caps at 1 and 1 + 2⁻¹⁵. A parameter
increment of 1e−4 skips the second cap at unit speed and preserves it at
quarter speed. The pages preserve both, giving 0.375 transmission for
opacities 0.25 and 0.5. At 4096 and 4096 + 2⁻¹³ both displayed f32
depths are 4096. The old representative is 5, the new order is 17 then 5.
Budgeted retry was used on both one-hit pages of this distant case.

## Measured boundary

512 rays on 12 placements of a 12-triangle asset. Thirty warm samples
per configuration after three warmups, in rotating order. Milliseconds
p50/p99 include output, transfers, synchronization and host reductions.
The input binding is reused. The single layout intersects one placement.
Partial adds a front sheet on 97 rays. The stack intersects all 12.
Nearest and any filter out that extra front sheet or the first eight
stack placements. The last two columns enumerate all layers. Repeated
first hit uses a closed nextafter lower bound and is valid only for
the separable timing data.

| Layout | Backend | Nearest | Any | Page 12 | Repeated first |
|---|---|---|---|---|---|
| Single | CPU | 0.70/0.98 | 0.60/0.83 | 1.04/1.34 | 1.46/1.84 |
| Single | CUDA | 0.90/4.28 | 0.87/1.64 | 1.30/4.35 | 1.68/6.48 |
| Single | Vulkan | 0.81/4.99 | 0.80/3.15 | 1.29/3.20 | 1.64/5.83 |
| Partial | CPU | 1.01/1.53 | 0.88/1.87 | 1.56/2.60 | 2.83/4.30 |
| Partial | CUDA | 1.49/5.49 | 1.48/5.40 | 2.23/6.61 | 3.69/7.31 |
| Partial | Vulkan | 0.96/4.73 | 0.86/4.17 | 1.40/5.53 | 2.57/7.58 |
| Stack | CPU | 2.08/3.31 | 0.95/1.36 | 5.25/8.25 | 38.21/49.87 |
| Stack | CUDA | 1.58/4.03 | 1.34/4.86 | 2.85/6.43 | 24.47/33.01 |
| Stack | Vulkan | 1.11/4.30 | 0.92/3.44 | 2.24/6.31 | 20.48/28.13 |

The x64 CPU and both RTX 4060 Laptop backends ran with architecture
fallback disabled. Preparation took 273/297/290 ms in CPU/CUDA/Vulkan order.
The first nearest call took 230/266/367 ms including compilation.
Asset, packing and placement payloads were 1152, 912 and 1632 bytes.
The external device record buffer uses 64 bytes per ray per slot plus
28 bytes of counters per ray. Python-traced peaks for the dense enumeration
were about 893 kB for K=12, 554 kB for K=4 and 249 kB for K=1.
Driver and allocator reserves are excluded.

A single stack page tested 24,576 triangles. Pages of four needed
1024 row continuations and 72,704 tests. Pages of one needed 5632
continuations and 289,280 tests, exceeding the 172,032 tests for repeated
first hit. The stack's filtered any query tested 1044 triangles versus
8192 for nearest. All timed batches resolved without CPU retry.
A held-out set of three staggered perforated parts gave 378 hits on 79 of
128 oblique rays. K=1, 3 and 8 all agreed with exhaustive f64 systems on
order, instances, original faces and orientation. Maximum depth and
barycentric differences were below 3e−16 and 4e−15 respectively.

Keep the ordered pages for close layers and reference checks. The timing
advantage over repeated host calls depends on page size and does not predict
an advantage over a fused device-side consumer.
