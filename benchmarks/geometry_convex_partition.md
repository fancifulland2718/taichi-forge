# Convex collision proxies with a clearance check

This is an internal construction-time experiment. Keep the input surface for
rendering and source mass integration. Use the output only for collision, after
the application's own clearance tests. No solver policy is selected here.

## Small example

Use a matching Forge runtime and an environment with SciPy for the optional
hull proposal. From the checkout, run the example below or the benchmark.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._processing.acd import partition
from taichi_forge.geometry._processing.acd_search import CutSearch
from benchmarks.geometry_convex_partition import fixture, pin_sweep

ti.init(arch=ti.cpu, enable_fallback=False)
x, faces = fixture("hole")  # metres
top = ti.geometry.SurfaceTopology(len(x), faces)
workspace = CutSearch(len(faces), 8, depth=5)
result = partition(top, x, max_pieces=4, max_error=1e-8,
                   output_dtype=np.float32, search=workspace)
if result.status != "accepted":
    raise RuntimeError(result.reason)
print(len(result.pieces), result.planned, result.fallback)
print(pin_sweep("hole", result.pieces))
```

`pin_sweep` uses the nominal cap height of the binary64 test fixture. For
other inputs, evaluate the actual stored height and footprint. A workspace
belongs to one initialized runtime and one serial caller. Omit `search` for
host-only construction. Reuse the workspace across meshes within its face
and candidate capacities. Recompute the decomposition if the scaled geometry,
topology or error policy changes.

```sh
python -m pytest -q tests/python/geometry/test_geometry_convex_partition.py
python -m benchmarks.geometry_convex_partition --arch cpu
python -m benchmarks.geometry_convex_partition --arch cuda
python -m benchmarks.geometry_convex_partition --arch vulkan
```

## What runs where

* A single oriented closed connected shell with unique positions is required.
  The CPU checks vertex links, incidence, oriented volume and triangle
  intersections. An integer homogeneous point represents each stored input
  or constructed intersection. Qhull proposes the initial support planes.
  The builder checks support against every vertex, reconstructs oriented
  planar polygons and checks closure. A convex shell needs one node.
* Candidate planes come from the source facets. The score prefers reflex
  faces, many coplanar fragments, sparse normals, few split fragments and
  balanced loads. `strategy="first"` takes the first canonical plane instead.
  `CutSearch` runs the cost heuristic as Forge kernels. At each level it scores
  all active node/plane pairs, chooses one plane per node and clips each source
  fragment into two independent scratch rows. The next level consumes these
  polygons in place on the same device. Input arrays are uploaded once per
  plan. Only the array of plane IDs is read back. Six levels use 63 slots
  and eight vertices per fragment. The storage grows exponentially with
  depth. The constructor rejects array payloads above 256 MiB.
* The float32 dead band affects ranking alone. The host independently replays
  every eligible choice against the exact fragments. If the predicted plane
  has disappeared or depth runs out, the host scores that subtree. See
  `planned` and `fallback`. There is no CUDA library, device allocator or
  backend-specific subgroup code in the implementation. The search is
  greedy. Hull construction, admission and final cutting remain on the host.
* Each split clips a **convex cell** and constructs its cap from the convex
  section. Source triangles are clipped separately. No cap is fitted across
  the loops of a nonconvex material section. A terminal open cell contains no
  input boundary. The orientation of a wall patch determines membership.
  Missing or inconsistent witnesses fail closed. The sum of child volumes
  is checked at each cut, and the exact volume of material leaves must match
  the source. `Piece.cuts` records source triangle IDs and retained halfspace
  signs relative to their winding. `source_faces` lists contributing source
  patches, including ones hidden by a merge. It is not an attribute mapping
  for the hull triangles.
* A subtree may fill its empty cells when all vertices of each empty cell
  have witnesses in **one** convex material leaf within half the length
  budget. Convex combinations extend the bound to the whole cell. The other
  half pays for displacement of generating vertices when packing the output.
  Convex combinations bound both directions of that displacement as well.
  This sufficient test can miss feasible merges. The budget applies to
  occupied sets in input units. It gives no bound on exterior surface distance,
  usable clearance, or the mass of a proxy. The default zero budget forbids
  even nonzero packing displacement. No input repair is attempted.
* Ask for the final dtype before checking clearance. Independent f32 casts
  can bend a shared plane at a T junction. The float32 screen rejects
  nonplanar or collapsed shared sections. It is not a general certificate
  against cracks. Test the final packed union. The distance kernel reports
  zero inside any piece. For surface comparisons, exclude internal interfaces
  and use the exterior of the union. After rounding, use the union for any
  volume check as well.
* Rejected inputs and inconclusive searches return no pieces. Piece or node
  exhaustion, ambiguous hulls and packing failures do not establish a lower
  bound on the minimum piece count. Keep an independently admitted fallback.

## Reproducible controls

The 100 × 100 × 6 mm plate has a 2 mm square aperture. Its single hull
adds 24 mm³ with only 1 mm of maximum distance from added material to
the source. It blocks a coaxial 0.75 mm radius pin. At mid-height any two
of the four axial material witnesses at 1.02 mm have a midpoint at most
1.02 / √2 mm from the axis. A convex piece covering both would intrude
into the pin. Three pieces cannot preserve both requirements. Four do.

For a 4 mm long flat pin, sample the center from −9 to 9 mm every 25 µm.
With zero margin the through pin has +0.25 mm radial clearance, the 1.10 mm
stop gauge has −0.10 mm clearance and first touches at −5 mm. The single
hull falsely blocks 401 of 721 poses of the through pin. The sheared aperture
has +0.186329 mm clearance. Regressions also use an offset axis and a
50 µm margin. An oblique rotation of the sheared fixture can produce an
unresolved float32 cut even though the occupied volume changes very little.

## Measurement on a 4060 Laptop

One run per backend with fallback disabled. Times in ms. Full construction
uses 11 warm repetitions, including topology, search, exact replay, output
and checks. Each row compares the CPU cost heuristic to the same policy
with portable planning. The 316-face plate has eight holes across the
transposed layout. First-plane order gives 25 pieces, cost order gives 11.
The depth-six predictor selects 17 of 18 cuts in that case.

| Backend | Four-piece plate, host / planned p50 | Eight holes, host / planned p50 | Eight holes, planned p99 | Plan only, upload / kernels / read p50 |
| --- | ---: | ---: | ---: | ---: |
| CPU | 14.15 / 15.97 | 91.88 / 76.33 | 81.01 | 0.031 / 1.837 / 0.013 |
| CUDA | 13.40 / 13.82 | 84.83 / 70.37 | 74.49 | 0.048 / 0.613 / 0.024 |
| Vulkan | 12.88 / 14.30 | 84.27 / 70.58 | 73.26 | 0.353 / 0.919 / 0.210 |

The p99 of 11 builds is close to the sample maximum. Treat it as descriptive.
The first planned plate build including workspace and JIT after a host build
took 243 / 182 / 78 ms in CPU / CUDA / Vulkan order. Workspace array payloads
were 206,092 and 2,016,324 bytes. These exclude runtime and allocator overhead.
The resident distance query over 802 probes on the plate took 1.829 / 0.054 /
0.171 ms p50 for 101 synchronized repetitions. A warm planner helps when
many interacting planes need ranking. For a single small plate use the
simpler host path. Cache accepted assets across rigid instances.
