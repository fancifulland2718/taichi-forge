# Testing a segment from a surface vertex

The host example takes stored binary32 endpoints and checks **(O, Q]**.
It does not change the interval convention of any ray query. The source
is a logical vertex index in the supplied triangle snapshot. A result of
`CLEAR` can establish material visibility only with a qualified boundary
and a known interior target. Use `status != CLEAR` to exclude both proper
crossings and ambiguous boundary contact. The three statuses have the same
meaning as in [the exact reference](geometry_reference_visibility.md).

```python
from taichi_forge.examples.features.segment_contacts import CLEAR, segment_contacts

status = segment_contacts(vertices, faces, source_rows, target_points)
eligible = status == CLEAR
```

The input consists of nonempty arrays of finite normal f32 triples or zeros,
integer triangles, and one vertex index per target. Recompute if the reference
coordinates or topology change. Reject degenerate input and f32 subnormals
explicitly because a device may flush the latter to zero.

## Why pass both endpoints?

At x = -2 the stored targets x = ±2^-27 can yield the same rounded x
direction, 2. The reconstructed endpoints both land at x = 0. With a wall
at zero and another at 2^-28 this loses the distinction between a clear
segment and a crossing. A positive lower bound can also skip the second
wall for segments starting at zero.

Both implementations use closed box overlap from the original endpoints.
The host blocks the segment/face table. The device benchmark streams box
candidates, including a hit returned with a zero continuation cursor. It
uses the source ID to read the triangle even when leaf order and box rows
differ. Neither implementation prunes by rounded ray depth.

Opposite plane sides or a target on the plane require the three oriented
edge tests. A source on a plane and a target off it have only the excluded
contact with that plane. A coplanar path can be dismissed if one coordinate
leaves the face box immediately. Otherwise the integer and rational
reference checks the row. A zero-length path is conservatively a touch.

## Arithmetic and limits

* The host evaluates determinants in binary64 after promoting the original
  inputs. Let u = 2^-53. Each of the six triple products has three input
  subtractions and two multiplications, followed by at most five additions.
  Under ordinary round-to-nearest arithmetic the absolute determinant error
  is bounded by 10u/(1-10u) times the exact sum of product magnitudes.
  The same bound applies to the computed magnitude sum. A threshold of 32u
  times that computed sum covers both roundings. The f32 exponent range
  keeps nonzero triple products within the normal f64 range. Only an
  identically zero magnitude sum establishes zero without an exact recheck.
  Near cancellation triggers a recheck, never an expanded interval.
* The optional benchmark converts vertices to integer units independently
  along each axis. Targets use an additional common power-of-two factor L.
  Each determinant contains at most one row of differences in these finer
  units. If B_i bounds absolute coordinates in vertex units along axis i,
  the guard requires `6 L product_i max(1, 2 B_i) < 2^63`. This bounds
  differences, pair products, cross products and the full scalar triple
  product, including partial sums. All axis scales are positive.
* The device variant is for batches satisfying that conservative guard on
  an i64-capable backend. Otherwise the benchmark reports host-only
  execution. A single outlier can invalidate the entire batch. The device
  computes signs without floating-point determinants. Unresolved rows are
  read back and resolved on the host, so this is an offline experiment.
  The NumPy path avoids device initialization and index construction.

## Reproduction

```sh
python -m pytest -q tests/python/geometry/test_geometry_segment_contacts.py tests/python/geometry/test_geometry_reference_visibility.py
python -m benchmarks.geometry_segment_contacts cpu
python -m benchmarks.geometry_segment_contacts cuda --strict
python -m benchmarks.geometry_segment_contacts vulkan
```

Run once with and once without `--strict` to compare math modes. The
two-box example checks both endpoint failures and a coplanar row. The
washer demonstrates a batch outside the integer guard. The exact reference
remains available for independent comparisons.
