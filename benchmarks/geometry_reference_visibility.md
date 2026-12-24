# Visibility of interior samples from a boundary vertex

A reference-space neighborhood can include samples across the bore of a
single connected solid. Distance, a component ID, and successful reproduction
of an affine field are all compatible with that mistake. Test the finite
segment to each candidate when an uninterrupted path through material is
required.

```sh
python -m taichi_forge.examples.features.reference_visibility
python -m pytest -q tests/python/geometry/test_geometry_reference_visibility.py
python -m benchmarks.geometry_reference_visibility cpu
python -m benchmarks.geometry_reference_visibility cuda
python -m benchmarks.geometry_reference_visibility vulkan
```

## What the host example checks

Supply one previously qualified embedded, closed, nondegenerate boundary and
known interior samples for the same material in the same reference frame.
The function checks the half-open segment from a boundary vertex up to and
including the sample. It excludes only the starting point. It cannot establish
whether an unknown target belongs to the material. An outward extension from
a convex vertex could also have no further intersections.

* `CLEAR` means the segment has no remaining boundary contacts.
* `BLOCKED` means a proper crossing through a triangle interior was found.
* `TOUCH` leaves an edge, vertex, endpoint or coplanar contact unresolved
  in the absence of a proper crossing. A diagonal shared by two triangles
  can yield this result even when the segment crosses a planar wall.
  A zero-length query also yields this result.

The small host reference converts finite f32 inputs to common binary units
before taking differences. Integer determinants establish the plane and edge
signs. Coplanar segments use rational interval clipping. The example tests
all overlapping triangle boxes and prioritizes a proper crossing. Use it as
a check on fixed reference geometry. Recompute if reference positions or
connectivity change.

## Interpreting the comparison

The benchmark orders candidate points by squared distance and stable source
row. Keep the identity attached when packing points for a device. Filter
within the allowed radius **before** truncating. If too few clear samples
remain or their local basis is rank deficient, report the unresolved row.
Straight-line visibility can exclude points reachable along a curved path.
It does not certify interpolation accuracy.

On the synthetic washer, 3 of the closest 16 samples had contact along the
segment. Of 76 candidates in radius, 34 were clear. The existing BVH checks
a closed interval. Starting at zero excluded all 34 clear paths. Starting at
2^-20 matched the host decisions for this washer. In the separate two-box
case the first positive crossing occurs at 2^-26, so the same lower bound
skips a real wall. These outcomes reproduced on CPU, CUDA and Vulkan.
The benchmark deliberately retains the failed interval choice. No universal
positive offset follows from the endpoint convention.
