# First sphere contact on a finite height graph

Use this private host query for offline review. For a Boolean decision on
an axis entirely above the graph, the existing segment screens are much cheaper.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_sweep import sweep

ti.init(arch=ti.cpu, enable_fallback=False)
h = np.zeros((3, 17), "f")
h[:, 6], h[:, 10] = 7 / 64, 8 / 64
f = Heightfield(h, (-1, 1), (-1, 1))
q = np.array([[-.5, 0, 3/16, .5, 0, 3/16, 5/64]], "f")
hit, = sweep(f, q).check()
assert hit.lower == hit.upper == .25
print(hit.safe32, hit.position32)
```

Both center projections must be inside the closed XY rectangle. The start
must be on or above the selected graph. Crossing later is legal. The open
surface has no skirts or volume. The threshold is stored radius plus an
explicit signed scalar offset, with a nonnegative sum. Generation skin is
a separate caller decision. Replacing the table invalidates the batch.

* INITIAL (2) proves overlap or touch at zero. CLEAR (0) certifies all of
  [0,1]. CONTACT (1) encloses the first event. UNKNOWN (-1) permits no step.
  Check the reason for outside, below or unresolved. No normal is inferred
  from an ambiguous feature. Only the flat case with a defined upward
  direction supplies a normal.
* The default bracket width is at most 1e-6 in normalized time and its
  center travel at most 1e-6 m (L1 bound). These bounds apply to the first
  event. A safe step may be shorter. Use the returned position32 directly.
  The ideal prefix to safe32 and the chord to that stored point are both
  clear for a positive step. Other integration orders need a fresh check.
  In the example one f32 predecessor of .25 still rounds x to -.25.
* On either triangle the vertical lift is bounded by the absolute corner
  twist divided by four. Expanded radii give necessary entry bounds,
  contracted radii give sufficient events. Each uses exact affine feature
  domains and quadratic root isolation on integer inputs. A strict
  separating plane can reject a patch using its four corners. The heap
  refines the earliest remaining lower bound, including all competing cells.
  No interpolated time endpoint enters this search as a stored f32 point.
* The proof records one contracted event by the upper bound. The isolated
  root can precede the rounded upper bound. Neither the cell nor its feature
  need be the first one. See the saddle regression for exact replay.
  A nonplanar isolated touch can defeat contraction forever. Making the low
  ridge above a single knot by setting h[0,6] and h[2,6] to zero leaves the
  .25 touch but returns UNKNOWN at budget 96, even with a later planar hit.
  Depth 32 and 4096 patches per row (including position checks) are stops.
  Positive progress is optional. Retry unresolved cases with more work
  where appropriate or keep the original state.

## Reproduction

```sh
python -m pytest -q tests/python/geometry/test_geometry_heightfield_sweep.py
python -m benchmarks.geometry_heightfield_prefix
python -m benchmarks.geometry_heightfield_sweep cpu 5
python -m benchmarks.geometry_heightfield_sweep cpu 50 --threshold-only
```

Repeat the last two commands with cuda and vulkan. The prefix checker
evaluates dyadic graph points directly. It certifies hits with feasible
points and separation with strict support bounds over every subpatch.
It uses no triangle features or quadratic roots. It raises on inconclusive
cases and is intended for the fixed, nongrazing batches. The tests cover
analytic tangencies separately.

| Batch, offset (m) | endpoints / add midpoint / full | initial / entry | graph only / display only | common hits with disjoint brackets | total patches p50 / p99 / max |
|---|---|---|---|---|---|
| twisted 0 | 40 / 44 / 51 | 23 / 28 | 1 / 6 | 27 | 12 / 327 / 339 |
| twisted .01 | 47 / 51 / 57 | 27 / 30 | 1 / 3 | 27 | 12 / 257 / 283 |
| smooth 0 | 46 / 50 / 52 | 25 / 27 | 0 / 0 | 27 | 32 / 224 / 265 |
| smooth .01 | 58 / 61 / 61 | 36 / 25 | 0 / 0 | 25 | 31.5 / 213 / 235 |

All 384 graph classifications matched both the integer check and the
threshold screen. No ineligible or unresolved rows. All 110 entries
passed strict separation through the lower endpoint, feasibility by the
upper endpoint and separation through the actual stored advance.
Display uses the same sweep against the two triangles per cell. Matching
Boolean counts on the smooth case still gave different entry times.

## Measurements

RTX 4060 Laptop, x64 CPU, fallback disabled, fast math and offline cache
off. Graph here means the bilinear height graph. Both first-time queries
run entirely on the host after snapshot construction. Only the Boolean
screen runs kernels. Each measurement starts with host rows and ends
with checked host results and synchronization. The warm single is one
crossing (zero-based row 2 twisted, 12 smooth). The batch includes all 96.
Host measurements use 25 singles and 5 batches, with some concurrent
validation load. Boolean measurements use a separate pass with 250
singles and 50 batches. Small-sample p99 is descriptive only. The first
call uses 96 rows. Later offsets reuse compiled kernels. Peak KiB is a
separate tracemalloc pass for one batch, excluding device allocations,
the table, compilation and native memory. Storage scales with output rows
and the bounded active patch queue. No device sweep buffers.

| runtime | sweep pass init / twisted / smooth build (ms) | Boolean pass init / twisted / smooth build (ms) |
|---|---|---|
| cpu | 221 / 198 / 379 | 223 / 205 / 286 |
| cuda | 309 / 240 / 335 | 326 / 239 / 310 |
| vulkan | 1070 / 105 / 308 | 1112 / 96 / 135 |

| runtime | table | offset | query | first ms | single p50 / p99 ms | batch p50 / p99 ms | KiB |
|---|---|---|---|---|---|---|---|
| cpu | twisted | 0.0 | 049 | 574.1 | 0.2904 / 0.687 | 1.095 / 1.718 | 10 |
| cpu | twisted | 0.0 | graph | 3574 | 116.5 / 128.8 | 3682 / 3770 | 105 |
| cpu | twisted | 0.0 | display | 197 | 1.44 / 2.958 | 201 / 203.6 | 64 |
| cpu | twisted | 0.01 | 049 | 1.001 | 0.2753 / 0.5971 | 1.145 / 1.47 | 10 |
| cpu | twisted | 0.01 | graph | 3852 | 121 / 129.4 | 3866 / 4028 | 107 |
| cpu | twisted | 0.01 | display | 235.7 | 1.768 / 2.352 | 236.3 / 241.5 | 64 |
| cpu | smooth | 0.0 | 049 | 894 | 0.5239 / 0.9914 | 2.799 / 3.806 | 10 |
| cpu | smooth | 0.0 | graph | 2354 | 72.52 / 79.4 | 2487 / 2557 | 97 |
| cpu | smooth | 0.0 | display | 367.5 | 5.077 / 5.599 | 363.5 / 391.2 | 67 |
| cpu | smooth | 0.01 | 049 | 2.846 | 0.5234 / 0.9279 | 3.036 / 3.968 | 10 |
| cpu | smooth | 0.01 | graph | 2308 | 73.19 / 76.23 | 2564 / 2638 | 109 |
| cpu | smooth | 0.01 | display | 444.8 | 8.735 / 9.764 | 438.5 / 469.8 | 72 |
| cuda | twisted | 0.0 | 049 | 546 | 0.5296 / 6.187 | 7.2 / 14.38 | 11 |
| cuda | twisted | 0.0 | graph | 4077 | 123.1 / 133.7 | 3755 / 3822 | 105 |
| cuda | twisted | 0.0 | display | 222.1 | 1.869 / 2.623 | 215.8 / 228.6 | 64 |
| cuda | twisted | 0.01 | 049 | 13.34 | 0.7758 / 5.396 | 4.632 / 12.84 | 10 |
| cuda | twisted | 0.01 | graph | 3888 | 118.6 / 132 | 4407 / 4559 | 107 |
| cuda | twisted | 0.01 | display | 237.4 | 1.683 / 2.104 | 238.9 / 242 | 64 |
| cuda | smooth | 0.0 | 049 | 804.8 | 1.371 / 8.649 | 8.702 / 16.16 | 10 |
| cuda | smooth | 0.0 | graph | 2398 | 75.64 / 79.05 | 2360 / 2579 | 97 |
| cuda | smooth | 0.0 | display | 354.1 | 4.899 / 6.363 | 357.4 / 386.2 | 67 |
| cuda | smooth | 0.01 | 049 | 9.72 | 1.299 / 7.335 | 7.468 / 15.49 | 10 |
| cuda | smooth | 0.01 | graph | 2359 | 76.24 / 79.57 | 2375 / 2427 | 109 |
| cuda | smooth | 0.01 | display | 471.6 | 9.278 / 10.21 | 474.2 / 478.1 | 72 |
| vulkan | twisted | 0.0 | 049 | 601.8 | 0.9027 / 9.168 | 8.425 / 17.65 | 11 |
| vulkan | twisted | 0.0 | graph | 3660 | 116.6 / 120.7 | 3737 / 3910 | 105 |
| vulkan | twisted | 0.0 | display | 204.1 | 2.174 / 5.633 | 201.9 / 204.9 | 64 |
| vulkan | twisted | 0.01 | 049 | 4.674 | 0.9022 / 9.792 | 6.752 / 18.36 | 11 |
| vulkan | twisted | 0.01 | graph | 4208 | 122.6 / 134.1 | 3967 / 4045 | 107 |
| vulkan | twisted | 0.01 | display | 236.6 | 2.166 / 3.751 | 242.9 / 250.9 | 64 |
| vulkan | smooth | 0.0 | 049 | 479.7 | 1.402 / 9.022 | 12.36 / 19.29 | 10 |
| vulkan | smooth | 0.0 | graph | 2395 | 68.88 / 73.02 | 2335 / 2399 | 97 |
| vulkan | smooth | 0.0 | display | 401.6 | 6.853 / 11.77 | 381.9 / 402.9 | 67 |
| vulkan | smooth | 0.01 | 049 | 10.94 | 1.443 / 11.75 | 9.865 / 14.61 | 10 |
| vulkan | smooth | 0.01 | graph | 2423 | 76.73 / 80.36 | 2476 / 2594 | 109 |
| vulkan | smooth | 0.01 | display | 436.9 | 9.929 / 13.77 | 435.6 / 491.8 | 72 |

No Boolean host reviews occurred on these batches. Both time queries
always use host feature isolation. On the bilinear batches the maximum
patch counts spent separately on advancement checks were 170, 138, 125
and 111 in table order. The extra work can be comparable to finding the
event. A faster Boolean rejection alone cannot remove that cost for the
entering rows. No default or solver change is proposed.
