# Direct first entry on a finite height graph

Use the internal `entries(field, rows, offset).check()` for batches. Its
`hits` tuple follows [the host sweep contract](geometry_heightfield_sweep.md)
for the bilinear graph. No default changes. On these small batches the x64
kernel was the fastest option. Single isolated grazes can cost more than
calling the integer host query directly.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_entry import entries

ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
f = Heightfield(np.array([[0, 0], [0, 1]], "f"), (0, 1), (0, 1))
q = np.array([[.5, .5, 1, .5, .5, -1, 1/16]], "f")
out = entries(f, q).check()
hit, = out.hits
print(hit.state, hit.lower, hit.upper, hit.safe32, hit.position32)
```

## What the bounds establish

For corner displacements x and y relative to the starting center and
velocity v, the ten distinct products (x-tv)·(y-tv) bound the squared
distance by convex combination at each **common** time. Each product is
convex in time. Evaluate its tangent at any clamped projection estimate
and take the smaller tangent endpoint on the prefix. Strict separation
requires all ten lower bounds above squared effective radius. The
off-diagonal products never supply evidence of contact.

Only a distance check at a real dyadic corner or center can set an upper
time on device. A `Point` reports its cell, local coordinates and time.
The time may improve as traversal proceeds. Test through 1 until a feasible
time b exists, then through max(b/2, b − 2.5e−7 / max(1, ‖v‖₁)).
This prefix only shrinks. Discarded patches therefore remain separated.
Finish only after proving separation through the final prefix, proving
initial overlap, or routing unresolved rows to review. Iterative deepening
from level 2 in steps of 2 avoids spending the entire budget in the first
subtree. The center-only variant still left 5 unresolved searches across
the two twisted batches. Testing corners fixed these boundary cases.

With fast math off, the f64 guard uses the largest squared scale M² among
the four original relative corners, v and radius. For binary64 roundoff
u = 2⁻⁵³, dyadic interpolation through depth 20 has exact parameters.
The weighted component error is below 16uM including input subtraction.
At a fixed clamped time the residual components have error below 32uM
and magnitude at most 2M before rounding. A three-term dot product then
has absolute error below 512uM². Allowing for both slope terms, the
endpoint multiplication, final sum, radius and scale rounding still fits
4096uM². The comparison guard is 2⁻³⁸ M² (32768uM²). Projection division
and square root only propose times. The XY slab uses the existing widened
binary search and the initial side test has a separate guard. These
estimates assume normal binary64 operations or contraction. Subnormal f32
inputs, magnitudes above 2⁵⁰, tiny nonzero offsets, fast math or missing
f64 take the review path. No global precision settings change.

An f32 time strictly before the prefix accounts for estimated position
roundoff. A second dispatch must prove the full chord to the actual stored
endpoint strictly clear. A failed check can retry with four times that
roundoff allowance. Only use the supplied position if safe32 is positive.
The defaults allow 4096 patches per pass, depth 18, and 4096 host patches
per reviewed row. `review_budget` caps reviewed rows in input order.
`work` counts device visits in the search and stored checks separately.
`reviewed_ids` identifies the rows whose result instead comes from the
integer path. Deferred or unresolved rows authorize no advance.

Review adds uncontracted roots only for genuine patch edges and nodes.
In an edge certificate, `zero_weight` names a vanishing non-anchor
barycentric coordinate. A zero anchor alone would describe the display
diagonal and is insufficient. An isolated node preceding a later ridge
and a dyadic saddle now resolve. The isolated saddle at 1/3 remains
unresolved. A later hit must not displace an unresolved earlier possibility.

## Reproduce

```sh
python -m pytest -q tests/python/geometry/test_geometry_heightfield_entry.py
python -m benchmarks.geometry_heightfield_entry cpu verify
python -m benchmarks.geometry_heightfield_entry cpu old
python -m benchmarks.geometry_heightfield_entry cpu new
```

Repeat with cuda and vulkan. The independent integer prefix verifier
checks class, bracket and actual stored chord. The benchmark also lifts
the returned witness exactly and permutes rows. Across two 96-row batches
at offsets 0 and .01 m there were 111 initial, 110 entering and 163 clear
rows per runtime. No reviews or unresolved rows. All 110 entering rows
returned positive advances. The stored positions agreed across runtimes.
The last bits of the f64 bounds can differ.

| Batch | Offset | Stored L1 loss p50 / max (µm) | Ideal step loss p50 / max (µm) |
|---|---|---|---|
| twisted | 0 | .343 / .496 | .333 / .477 |
| twisted | .01 | .340 / .493 | .337 / .475 |
| smooth | 0 | .280 / .370 | .280 / .367 |
| smooth | .01 | .272 / .387 | .273 / .397 |

Rounded estimates of upper bounds from CPU integer prefix bisection.
One optional ninth midpoint was unresolved on twisted .01. The last
certified bracket was retained after eight splits. The reported bracket
and stored chord checks passed independently before this refinement.

## Complete query timings

RTX 4060 Laptop GPU for CUDA and Vulkan, fallback and offline cache off.
The host baseline uses the original integer solver after initialization.
Direct includes packing, dispatch, host transfers, compaction, checks,
review, scatter and synchronization. Time in ms, p50 / p99. Single uses
the first entering row. Host used 9 singles and 3 batches per size, direct
50 of each. The small host p99 is descriptive. First 96 includes first
use of that size and offset, with specialization reused on the second
offset. Some validation work overlapped timing. These times describe the measured workloads. Concurrent load limits
the interpretation of device throughput.

| Runtime | Query | Init | Twisted build | Smooth build |
|---|---|---|---|---|
| cpu | host | 212.2 | 201.1 | 356 |
| cpu | direct | 284 | 244.3 | 383.4 |
| cuda | host | 419.5 | 230.4 | 356.3 |
| cuda | direct | 423.4 | 310.8 | 332.1 |
| vulkan | host | 1001 | 106.8 | 275.6 |
| vulkan | direct | 1314 | 200 | 338.5 |

| Runtime | Query | Batch | Offset | First 96 | Single | All 96 | Entries |
|---|---|---|---|---|---|---|---|
| cpu | host | twisted | 0.0 | 3324 | 119.5 / 123.4 | 3755 / 3772 | 3683 / 3733 |
| cpu | host | twisted | 0.01 | 4178 | 109.8 / 113.2 | 4138 / 4210 | 3711 / 3902 |
| cpu | host | smooth | 0.0 | 2200 | 88.29 / 89.89 | 2226 / 2244 | 2040 / 2110 |
| cpu | host | smooth | 0.01 | 2427 | 76.54 / 79.42 | 2611 / 2614 | 2075 / 2113 |
| cpu | direct | twisted | 0.0 | 414 | 1.049 / 1.602 | 8.03 / 8.744 | 7.226 / 7.898 |
| cpu | direct | twisted | 0.01 | 8.731 | 1.807 / 2.525 | 7.986 / 8.855 | 7.267 / 8.062 |
| cpu | direct | smooth | 0.0 | 540.1 | 1.567 / 1.923 | 9.088 / 10.21 | 7.988 / 8.414 |
| cpu | direct | smooth | 0.01 | 9.01 | 1.581 / 1.963 | 9.386 / 10.7 | 7.401 / 7.988 |
| cuda | host | twisted | 0.0 | 3554 | 129.7 / 132.2 | 4151 / 4287 | 3824 / 3938 |
| cuda | host | twisted | 0.01 | 4166 | 103.6 / 106.2 | 4293 / 4325 | 4057 / 4166 |
| cuda | host | smooth | 0.0 | 2489 | 100.8 / 101.8 | 2265 / 2398 | 2074 / 2117 |
| cuda | host | smooth | 0.01 | 2276 | 72.85 / 80.26 | 2354 / 2389 | 2167 / 2231 |
| cuda | direct | twisted | 0.0 | 610.3 | 16.55 / 26.22 | 161.2 / 199 | 124.4 / 142.6 |
| cuda | direct | twisted | 0.01 | 131.3 | 20.3 / 29.41 | 141.2 / 188.3 | 120.1 / 141.3 |
| cuda | direct | smooth | 0.0 | 671.5 | 30.43 / 40.9 | 191.6 / 382.4 | 348.7 / 445.8 |
| cuda | direct | smooth | 0.01 | 239.6 | 35.44 / 44.53 | 223.4 / 314.1 | 293.4 / 361.5 |
| vulkan | host | twisted | 0.0 | 3492 | 114.7 / 117.8 | 3831 / 4059 | 3621 / 3736 |
| vulkan | host | twisted | 0.01 | 4199 | 93.99 / 99.3 | 3957 / 4177 | 4105 / 4155 |
| vulkan | host | smooth | 0.0 | 2248 | 98.54 / 105.4 | 2473 / 2486 | 2278 / 2343 |
| vulkan | host | smooth | 0.01 | 2783 | 92.99 / 101.4 | 2568 / 2684 | 2160 / 2201 |
| vulkan | direct | twisted | 0.0 | 853.8 | 11.89 / 18.63 | 84.51 / 98.84 | 73.83 / 82.83 |
| vulkan | direct | twisted | 0.01 | 71.56 | 19.67 / 29.35 | 78.86 / 386.4 | 86.29 / 114.5 |
| vulkan | direct | smooth | 0.0 | 709.8 | 32.2 / 41.54 | 112.6 / 131 | 130.9 / 139.6 |
| vulkan | direct | smooth | 0.01 | 98.03 | 25.31 / 32.08 | 97.22 / 104.2 | 113.8 / 120.8 |

Entry-only work below shows p50 / p99 / maximum visits per row. Bytes are logical packed input plus output for all calls including checks (28 + 72 per dispatched row). This excludes table storage, driver copies and allocator overhead. Separate traced Python peaks for a direct batch of 96 were 58–61 kB. The device walk uses scalar state per lane and no explicit traversal stack.

| Table, offset | N | Depth | Search visits | Check visits | Bytes all / entries |
|---|---|---|---|---|---|
| twisted 0.0 | 28 | 15 | 597 / 1109 / 1143 | 130 / 209.6 / 222 | 12400 / 5600 |
| twisted 0.01 | 30 | 14 | 584 / 946.7 / 978 | 124 / 183.8 / 187 | 12600 / 6000 |
| smooth 0.0 | 27 | 12 | 796 / 1150 / 1152 | 146 / 228.2 / 230 | 12300 / 5400 |
| smooth 0.01 | 25 | 12 | 776 / 1186 / 1210 | 144 / 224.6 / 228 | 12100 / 5000 |

After the regressions ended, seven alternating full and entry-only calls
on twisted zero gave median pairs of 8.02 / 6.55 ms (CPU), 131 / 112 ms
(CUDA), 82.4 / 77.5 ms (Vulkan). On smooth zero the CUDA entry-only
median changed from 349 to 209 ms. The ranking persisted but the absolute
times varied substantially. Fewer rows did not consistently reduce GPU
latency. No device occupancy or divergence attribution was measured.
