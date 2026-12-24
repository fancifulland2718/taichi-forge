# One surface table, many deforming worlds

This experimental view borrows three zero-based vec3f Fields. It uses one
`Mesh.boundary` (or `Mesh.faces`) and retains its logical vertex map,
compact rows, original face IDs and source cells. No world-by-world
position transpose or host readback is required.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry.experimental import WorldSurface

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "f")
mesh = ti.Mesh(x, np.array([[0, 1, 2]]))
p, v, impulse = [ti.Vector.field(3, ti.f32, shape=(3, 2)) for _ in range(3)]
p.from_numpy(np.stack([x, x + .125], axis=1))
v.from_numpy(np.stack([x, -x], axis=1))
view = WorldSurface(mesh.faces, 2, p, v, impulse, layout="columns")
summary = ti.Vector.field(3, ti.f32, shape=2)

@ti.kernel
def sample():
    for w in range(2):
        center = ti.Vector([.25, .25, .5])
        h = view.sphere(w, center, .4)
        if view.current(h):
            u = view.velocity(h)
            rest = view.material_point(h, mesh.positions)
            summary[w] = ti.Vector([h.gap, u.x, rest.x])
            if h.normal_valid and h.gap <= 0:
                view.scatter_add(h, .1 * h.normal)

impulse.fill(0)
view.update_all()
sample()
print(summary.to_numpy())  # gap, speed component and reference x for two worlds
```

## Ownership and query contract

* Use layout="flat" for w*N+i or "columns" for [i,w]. The vertex permutation
  applies once before the world offset. An optional unique list of compact
  `rows` selects the same finite patch in each world. A new topology or
  different storage needs a new view and a new graph.
* After **every** committed pose, reset or change of query generation,
  call `update_all()` or launch `view.update(w, 1)` for affected worlds
  only. Use `update(w, 0)` to retire a world. One writer per world, ordered
  launches, no concurrent mutation. Update computes conservative bounds of
  all vertices, including any outside a selected patch. Inspect `active(w)`
  before using bounds. Disabled, invalid and exhausted worlds have no hits.
  Recreate the view before exceeding the positive i32 generation range.
* The caller owns pose publication and clearing the output. Hits carry
  the view identity and world generation. A stale velocity or material
  lookup returns zero. Check `current(h)` to distinguish that case.
  `scatter_add` rejects expired hits and returns the validity flag.
  Independent queries accumulate separately even on the same triangle.
* `sphere` returns the closest finite triangle even for positive gaps.
  Distance is measured from center to surface. Gap subtracts the radius.
  `point` is current, `weights` follow the compact triangle winding,
  and `material_point` reads one caller-supplied rank-one reference pose
  in physical order. The direction points from the center to the surface.
  Equal squared distances use the smaller original face ID. Exact equal
  witnesses on the same weighted support set `shared`. Distinct tied
  witnesses set `ambiguous`. Zero distance and ambiguous winners have no
  usable normal. Misses use index and face −1. `pick` uses the ordinary
  finite-interval ray policy on the same published pose.
* Default f32 sphere-space subtraction can round nearby different depths
  together. For example layers at 0 and 2⁻²⁷ queried from z=1 compare
  equal. `precise=True` scans in f64 from original stored inputs, with
  f32 outputs. This diagnostic requires device f64. Neither path certifies
  exact predicates for arbitrary scale or degenerate data.
* For longer f32 scans, `SphereBlocks(view, centers, radius, block=32,
  capacity=...)` uses [world, query] vec3f centers. Call `prepare()` after
  publication. In a subsequent kernel use `blocks.sphere(w, q)`. Reserve
  W*Q*ceil(faces/block) partials. A changed center or stale world gives
  an invalid result until prepared again. Each block reduces only one query.

## Reproduce

Run `python -m pytest -q tests/python/geometry/test_geometry_world_surface.py`
and `python -m benchmarks.geometry_world_surface cuda --reps 32` (also
cpu or vulkan). The benchmark rotates method order and synchronizes at
both ends. Full frames deform, clear the destination, publish, query
four spheres per world, interpolate velocity, scatter and gather one
vec4. The read variants also return that 16-byte summary. Ray and reference
checks are outside timing. Query-only controls share the same f32 primitive.

With 16 worlds and 512 faces, median query-through-scatter times in ms
were 1.188/0.722 on x64, 0.389/0.091 on RTX 4060 Laptop CUDA, and
0.600/0.268 on Vulkan (serial scan per query / two-pass reduction).
The reduction adds 1,024 partials, 64 center snapshots and 16 versions.
For eight faces simple scans were close to the hand-written loop.
The view adds 32 bytes per world and optionally four bytes per selected
row. A shared triangle table costs 20 bytes per face before any vertex
map. Figures are logical payload sizes, excluding allocator padding,
driver memory and compilation. No automatic routing or solver change.
