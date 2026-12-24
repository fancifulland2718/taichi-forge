# Material membership after volume quadrature

Run these commands with the checkout and matching native extension on the
Python path. The example uses NumPy on the host and needs no device setup.

```sh
python -m taichi_forge.examples.features.volume_representatives
python -m benchmarks.geometry_volume_representatives
python -m pytest -q tests/python/geometry/test_geometry_volume_representatives.py tests/python/geometry/test_geometry_surface_moments.py
```

## How much can one point represent?

Consider one group of positive volume weights w_i at sample locations x_i in
one material. Preserving total W and first moment fixes the representative at
c = sum(w_i x_i) / W. For a nonconvex region that point can be outside even
when every sample is inside. The lost second moment about any fixed origin is

```text
D = sum_i w_i (x_i - c)(x_i - c)^T
```

D is positive semidefinite. At unit density the inertia loss is tr(D) I - D.
For angular velocity u, half its quadratic form on u is the missing rotational
energy. Uniformly scaling weights scales this loss too. Compare the two
representations before normalization and before position rounding.

For a known solid rectangular block, two Gauss nodes per axis integrate every
quadratic exactly up to rounding. The test compares this rule with six nodes
per axis collapsed to eight octant means. Both use the same final point count.
The higher order rule loses second moments during compression. A group with
no rejected samples does not establish that the block is solid.

## A small fallback for a failed group

Pass a strict vectorized membership predicate for the intended material to
`represent(points, weights, inside)`. It must reject uncertain boundaries.
The example tests the input, the mean and its stored f32 coordinates. When
the mean fails, five active columns (1, x, y, z) have an affine dependence.
Move weights along this direction until one vanishes. Repetition leaves at
most four original nodes with positive weights. The example checks the
remaining moments in local coordinates and tests stored points again.
Unresolved cases raise. No group is dropped or globally reweighted.

The returned `rows` identify input nodes within that group. A new centroid
has no source row. A consumer allowing just one point per group must refine
or decline the group. Do not invent duplicate provenance keys. Support
selection can depend on input order and the linear algebra implementation.
The fallback makes no guarantee on second moments, separation, or material
missed by the original samples. Recheck after any subsequent transform and
storage conversion.

## Reproducible comparison

The benchmark subtracts an analytic elliptic cylinder from the surface
moments of a block. All variants start with the same 3,888 midpoint queries.
The table gives one run on Python 3.10 and NumPy 1.26.4 for the first bore.
Relative central inertia error uses the full Frobenius norm at unit density.

| Rule | Points | Outside | Outside volume fraction | Relative inertia error |
| --- | ---: | ---: | ---: | ---: |
| Unmerged | 3,744 | 0 | 0 | 1.18% |
| Group means | 18 | 2 | 7.69% | 12.34% |
| Checked means and retained nodes | 24 | 0 | 0 | 10.55% |
| Smaller groups | 144 | 0 | 0 | 3.62% |

All four underestimate volume by 0.74%. The shifted bore also produces two
invalid means. In the narrowest bore all 3,888 midpoint tests pass yet two
means land in the hole. Prefer ordinary refinement when the point budget
allows it and verify the resulting positions independently. The sparse
fallback can help under a tight point budget when multi-point groups are
allowed. Its small dense SVDs are intended for exceptional groups.
