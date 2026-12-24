# Oriented moments of a host triangle surface

Run from a checkout with the matching native extension on the Python path.

```sh
python -m taichi_forge.examples.features.surface_moments
python -m pytest -q tests/python/geometry/test_geometry_surface_moments.py
python -m benchmarks.geometry_surface_moments
```

The example takes a logical `SurfaceTopology` and an array of current positions in
logical order. Retain the topology for repeated snapshots. For expanded render
buffers, `data.render.rows[data.render.indices, 0].reshape(-1, 3)` recovers the
logical triangles. Position equality cannot distinguish a seam from two
coincident layers. No vertex welding or orientation repair occurs.

A closed, consistently wound manifold is a prerequisite. The topology checks
leave self-intersections and nesting unchecked. An application must establish
embedding and orient all walls outward from material before using these
integrals for a body. Area counts every triangle once. The volume integrals
retain signs, including negative cavities. Taking an absolute value per shell
would fill cavities. Even a positive total does not certify a physical solid.

## Calculation

Each connected shell uses its own bounding-box midpoint as a tetrahedron apex.
Take edge differences in double precision, compute signed determinants relative
to that apex and express all four vertices relative to one common origin.
For signed tetrahedron volume V, vertices x_i and s = sum(x_i), the linear and
quadratic contributions are V s / 4 and V (s s^T + sum(x_i x_i^T)) / 20.
Only the complete sum is normalized. Opposite contributions can cancel to zero
partway through. A zero total still has raw moments but no centroid.

For a nonsingular instance map x' = A x + b, signed volume scales by det(A).
A reflection flips its sign. Physical volume scales by |det(A)|. The centroid
maps as a point. Transform central covariance to A C A^T, then convert to
unit-mass inertia tr(C) I - C using the transformed covariance. Surface area
generally needs transformed face normals or reintegration. Density, an
authored mass and any principal-axis convention belong to the caller.

## Synthetic checks and limits

The benchmark integrates independent Cartesian products using rational
endpoints before and after storage. It checks stored f32 geometry in three
face orders. The tolerance is 2e-8 for relative volume, relative Frobenius
inertia, least principal moment, fixed-spin energy and maximum centroid
error divided by the longest box edge. This is an empirical check for these
shells, with no general bound near singular geometry.

* With a unit outer half-width and gap 2^-24, the small intended eccentricity
  rounds away. Absolute tetrahedron volumes sum to 1.12e7 times the net
  volume. Zero net first moments give infinite cancellation ratios.
  With f32 products, changing the reduction to `fsum` decreased the volume
  error from 11.1% to 6e-8 but left about 4% error in the raw xx moment.
  Computing the products in f64 also brought the relative inertia error below
  1e-13 on this input.
* For gap 0.0014 at offset 1536, storage alone changed volume by -2.63%.
  At offset 16384 with gap 2^-12, clearance disappeared. Preserve local
  coordinates before quantization when possible.
* The tilted bar uses orthogonal integer directions. At aspect parameter
  2^-17 the smallest moment was 2.18e-10. Rounding the full tensor to f32
  before diagonalization produced -7.95e-8. Keep the tensor in f64 through
  any sensitive downstream operation or mark the axial result unresolved.

Example run on an i9-13900H, Python 3.10 and NumPy 1.26.4. The first call is
separate. Medians use three fresh and nine retained-topology calls. Peaks are
incremental Python and NumPy allocations tracked by tracemalloc in another
call, excluding previously retained diagnostics. Times include no solid
qualification beyond topology, transfer, device work or simulation steps.

| Sphere faces | Fresh median ms | Retained median ms | Fresh / retained peak KiB |
| ---: | ---: | ---: | ---: |
| 224 | 1.96 | 0.49 | 136 / 61 |
| 960 | 6.76 | 1.05 | 629 / 251 |
| 3,968 | 29.69 | 3.34 | 2,656 / 888 |
| 16,128 | 135.52 | 21.52 | 11,636 / 3,468 |
