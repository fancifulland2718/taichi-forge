# Regular grids and signed-distance filtering

From the repository root, with a matching native runtime, use separate
processes for `cpu`, `cuda` and `vulkan`.

```sh
python python/taichi_forge/examples/features/grid_filter.py cpu
python -m pytest -q tests/python/geometry/test_geometry_grid.py tests/python/geometry/test_geometry_grid_filter.py
python -m benchmarks.geometry_grid_check cuda check.json
python -m benchmarks.geometry_grid_check cuda strict.json --strict
python -m benchmarks.geometry_grid cuda filters.json
```

## Sampling contract

The two optional functions run inside kernels. No grid allocation, copy or
implicit synchronization is needed. Supply a zero-based XYZ scalar f32 Field
or Ndarray and, optionally, an integer mask of the same shape.

```python
s = ti.geometry.grid_stencil(p, first, h, ti.math.ivec3(v.shape))
r = ti.geometry.sample_grid(v, s, mask, gradient=True)
if r.valid:
    values[i] = r.value
if r.gradient_valid.min() == 1:
    slopes[i] = r.gradient
```

* Use f32 vectors. `first` is the position at index zero. For node data it
  is the first node. For cell averages treated as point samples use
  `lower + 0.5 * h`. Positive spacing may vary by axis. Use 2 to 2²⁴ samples
  per axis and distinct representable nodes in a well-scaled local frame.
  Form coordinates with the index times spacing rounded to f32 before addition.
  The code rejects invalid steps, singleton axes and endpoint collapse.
  Callers must still ensure the interior is resolved.
* `s.valid` checks the layout and query. `s.covered` also requires the point
  to lie inside the closed sample hull. `s.outside` flags individual axes.
  On a valid stencil, `s.base + offset` addresses the eight corners.
  The per-axis weights are `1 - s.fraction` and `s.fraction`.
  The final sample uses base n−2 and fraction 1.
* By default uncovered points return `valid=False` and the chosen `fill`
  (default zero). `extend=True` continues the nearest boundary value in each
  exterior axis. Apply any physical domain test separately, for example
  returning zero beyond a volume's box even if its last node lies inside.
* `gradient=True` differentiates the interpolant in physical coordinates.
  It uses the right cell at interior knots, the left cell at the upper
  endpoint and zero along an extended exterior axis. Each component and
  the value require only the nodes with nonzero coefficients for that
  quantity. Missing or nonfinite nodes are neutralized before arithmetic.
  Invalid components carry zero. A finite fill alone establishes no validity.
* Replace the values **and** validity mask together, including during Graph
  replay. No address or revision tracking is performed. The archive test
  loads and runs an exported execution plan with a borrowed runtime.

## Which answers can skip a sign test?

The example assumes a single signed Euclidean distance function and a known
absolute error bound E for every trusted vertex, including registration
error. A trusted vertex gives an interval centered at its value with radius
E plus its distance from the query. Intersect the intervals. Defer on
missing evidence, an empty intersection, or an interval containing zero.
A single trustworthy vertex can suffice. A stale mask can also make a
plausible but wrong answer pass.

The variance alternative needs all nonzero interpolation weights to be
trustworthy. Choose a random corner with the trilinear weights. Its mean
is the reconstructed position and the trace of its covariance is
Σ h² f (1−f). Lipschitz continuity and Cauchy–Schwarz bound the interpolation
error by E plus the square root of this trace, plus the reconstruction
residual. Both implementations include an empirical f32 margin. They are
examples for sign classification only. Retain exact fallback when the
distance error is unknown. Density and arbitrary scalar data have no such
distance guarantee.

## Independent synthetic measurements

On x64 and an RTX 4060 Laptop (CUDA and Vulkan), fast math on and off,
the maximum value and derivative errors were below 1.7e−7 after scaling
by field magnitude and axis step. All 2,400 nonbinary node probes selected
the expected one-sided cell. The transpose inner-product residual was
below 8e−9. Subtracting the coordinate frame before f32 storage preserved
an offset of 2⁻⁸ at 2²² that was lost in world coordinates.

The filter benchmark uses a ball and a thin spherical wall on an anisotropic
33 × 25 × 17 lattice. The following are counts per 32,768 queries on each
backend. The three filters made zero wrong definite decisions on these inputs.

| Shape | Direct sign errors | Fixed-band fallback | Variance fallback | Intersection fallback |
|---|---:|---:|---:|---:|
| Ball | 70 | 10,260 | 3,579 | 718 |
| Wall | 871 | 11,303 | 4,498 | 1,648 |

Wall timings in ms, five warm calls with synchronization per call. Each
full batch starts with resident inputs and includes reading decisions,
compacting unresolved points and applying the analytic host fallback.

| Backend | 64 queries, band / intersection | 32,768 queries, band / variance / intersection |
|---|---:|---:|
| x64 | 0.172 / 0.228 | 0.995 / 0.780 / 0.812 |
| CUDA | 0.251 / 0.237 | 0.880 / 0.511 / 0.389 |
| Vulkan | 0.482 / 0.482 | 1.035 / 0.976 / 0.638 |

The JSON separates setup, first call, resident sampling, readback and fallback.
The larger batch uses 636,488 logical device bytes for values, mask, queries
and decisions. The cheapest choice depends on the cost of processing an
unresolved point. These measurements cover synthetic inputs and short runs.
No existing query path changes.
