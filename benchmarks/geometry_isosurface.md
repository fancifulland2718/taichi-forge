# A regular grid as a triangle surface

Run this example from the repository root with Forge on the Python path.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._processing.isosurface import extract
from benchmarks.geometry_isosurface import integrals, pick

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
q = np.moveaxis(np.indices((17, 17, 17)), 0, -1) / 16
g = .301 - np.linalg.norm(q - .5, axis=-1)
contour = extract(g, first=0., spacing=1/16, block_size=8)
volume, centroid = integrals(contour)
mesh = contour.mesh()
tree = mesh.faces.build_bvh(mesh.positions)
rays = np.array([[.5, .5, -1, 0, 0, 1]], "f")
out = np.empty((1, 5), "f")
pick(tree, mesh.positions, rays, out)
t, row = out[0, :2]
assert row >= 0
np.testing.assert_allclose(t, 1.199, atol=2e-6)
print(volume, centroid, contour.cells[int(row)], out[0, 2:])
```

## Snapshot contract

* Supply scalar XYZ samples. The first node is at `first`. Each axis uses
  the f32 product of its integer index and positive spacing followed by
  f32 addition to the first coordinate, as in `geometry.grid_stencil`.
  The domain ends at the last sample. Outside extension is a separate
  field policy. There are no ghost cells or end caps.
* Values and level are quantized to f32. By default greater values are
  inside, with geometric normals pointing toward decreasing values.
  Set `inside_high=False` for a negative-inside distance field. This is
  a geometric contour. A density difference has no distance units.
* Every usable cell needs eight finite, valid samples. An integer or
  boolean node mask uses nonzero for valid. Missing cells count toward
  `invalid_count`. Holes at the mask or domain edge stay open.
* Six tetrahedra per cell follow the same order of coordinate increments
  around the 000 to 111 diagonal. Each block owns cells by lower corner
  and reads the shared upper sample halo. Vertex keys are sorted pairs
  of C-order global node indices. The f64 fraction goes from the first
  node to the second. A single level knot uses its own ID twice. Repeated
  indices from zero-area contacts are removed. No proximity welding.
* Two or more threshold knots in one cell are conservatively unresolved,
  including exact edges and plateaus. Inspect `unresolved` before using
  partial arrays. Mesh creation rejects those snapshots. Distinct
  crossings that round to the same f32 point, or triangles that collapse
  on storage, raise. An isolated level contact of dimension below two
  produces no triangles. Use topology diagnostics to check vertex links,
  winding and open edges before integration. Self-intersections are
  unchecked. Signed volume and centroid require a complete oriented shell.
* Face rows index `cells` and `tetrahedra`. Use hit.index for the emitted
  triangle row. Vertex arrays `nodes` and `fraction` also support interpolating
  a separate grid via `contour.interpolate(values)`. Geometric face normals,
  trilinear gradients and filtered shading normals generally differ.
* `capacity=(vertex_limit, triangle_limit)` checks both counts before
  allocating final positions and faces. Counting uses host scratch.
  Each call returns a new snapshot. An empty result has no Mesh. Retire
  the previous draw and BVH on every update, including empty and failed
  updates. A capacity exception does not change an existing object.

## Interpolation boundary

The triangles represent the piecewise affine tetrahedral interpolant.
No claim is made about trilinear topology. On a cyclic grid face
`face_segments` independently pairs crossing edges using the exact sign
of the bilinear determinant after f32 input rounding. An exact saddle
or threshold corner returns None. This diagnostic does not change the
tessellation or decide an interior saddle.

For corner values (7, 29, 3, 25)/32 indexed by x+y+z, the trilinear
restriction along (t,t,t) crosses 1/2 at 1/4, 1/2 and 3/4. The chosen
body edge crosses only at 1/2. Preserve field queries when this change
of visibility, connectivity or interpolation is unacceptable.

## Measuring costs

Run `python -m benchmarks.geometry_isosurface cuda`, or use cpu or vulkan.
The host path classifies directly or rejects whole blocks by their sample
range. The optional CellScan uploads the grid and validity mask, applies
a device prefix sum, and reads compacted cell IDs back. Key sorting,
interpolation and topology assembly are on the host in all three cases.
The scan object has fixed shape and can be reused.

The benchmark updates from the same host snapshot, reuses equal-sized
storage, replaces every face and position, rebuilds the BVH, runs 400
finite rays per view and reads back depths, row IDs and weights. It
repeats the view to hold the query load constant. It excludes field
generation. The first calls include lazy compilation. Heat each route
twice before 12 alternating measurements. The Python peak excludes
native and driver allocations.
