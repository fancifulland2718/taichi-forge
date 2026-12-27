# Radius queries on moving point sets

`ti.geometry.RadiusIndex` indexes **rows of one snapshot**. It supports coincident
environments with separate signed i32 group IDs. A source ID must be unique
within its group. Reordering rows does not change these identities. There is
no physical wrapping, minimum image, material classification or visibility test.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry import RadiusIndex

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
m = RadiusIndex(4, 2, 0.5, capacity=12)
x = np.array([[0, 0], [0, 0], [.5, 0], [0, 0]], "f")
m.rebuild(x, np.array([1, 1, 1, 2], "i"), np.array([7, 8, 9, 7], "i"))
counts = ti.field(ti.i32, shape=4)

@ti.kernel
def query():
    for i in range(m.n):
        n = 0
        for k in range(m.stencil):
            b = m.bucket(i, k)
            for z in range(b.begin, b.end):
                j = m.order[z]
                if m.accepts(i, j, b.cell):
                    n += 1  # consume m.x[j] or m.source[j] here
        counts[i] = n

query()
m.check()
print(counts.to_numpy())  # [2 2 2 0]
print(m.cache())          # 6 directed neighbors
```

## Semantics and ownership

* Use positive fixed N, dimension 2 or 3 and f32 radius in [2⁻³⁰, 2³⁰].
  Default queries include the radius endpoint and exclude the center row.
  Set closed=False for strict exclusion at equality, include_self=True to
  include the center. Distinct coincident rows remain separate.
* With `unordered=True`, only the row with the smaller signed source ID
  owns each pair. This excludes self and keeps orientation independent of
  sorting and input order. Identify an endpoint by its group and source,
  never by a sorted slot. Use `order[z]` to recover the input row from a
  bucket slot. Cached IDs are already input rows.
* For spheres choose a cutoff at least twice the largest particle radius.
  `cache()` gives fixed-cutoff candidates. `cache(radii=r)` instead tests
  the sum of the two current radii during count and fill. Pass a same-order
  scalar f32 Field with finite normal values or zero in [0, cutoff/2].
  Keep it unchanged during the call. Recompute after changing radii.
  The same endpoint policy applies. Direct `accepts` and `within` retain
  the fixed cutoff. Each successful cache replaces the previous ranges.
* Rebuild copies host f32 positions and i32 IDs. After moving points on
  device call `m.move(position_field)` with a same-order vector Field.
  It copies positions and reads one status. A valid directory survives
  moves within the same cells. Crossing a cell or recovering from an
  error rebuilds the ranges. Every move invalidates cached neighbors,
  since a pair can cross the radius without either point changing cells.
  Rebuild explicitly to change IDs or grouping. External changes cannot
  update a snapshot implicitly. Do not mutate index fields during use.
* Keys are masked u32 hashes, sorted by the existing native sort.
  Storage scales with N and bucket count, independent of spatial span.
  The default directory is a power of two at least 2N. Every bucket
  visit checks the full integer cell and group. Cell width is the smallest
  power of two at least the radius. A 3×3 or 3×3×3 stencil covers all hits.
  Normal finite coordinates and zero are supported with |cell| < 2²⁹.
  Truncating negative coordinates towards zero would break this contract.
* Require f64 and i64 arithmetic. Compare squared distances in f64.
  Within a relative 1e−13 band about r², compare integer squares on
  the cell-width / 2²⁹ lattice. The f32 radius lies on this lattice.
  In this band each scaled difference is at most 2²⁹ plus one, so the sum
  fits signed i64. Differing coordinates or a pair cutoff off the lattice mark
  the batch unresolved, as does an inexact sum of radii in this band.
  The band never expands the accepted radius.
* Call `check()` before using a batch. Discard its output on failure.
  For optional CSR set a positive edge capacity and call `cache()` after
  updating. N, bucket count and capacity must each be below 2³⁰.
  Allocate N+1 i32 offsets and exactly capacity i32 row IDs, plus workspaces.
  When N² exceeds signed i32, first check actual row counts against capacity
  on device. Only a bounded total can enter the inclusive scan. Check the
  final offset before filling. In kernels use `lo, hi = m.neighbors(i)` then
  `j = m.ids[z]` for z in [lo, hi). Call `check(cached=True)` afterwards.
  Rebuilding or moving invalidates these ranges, including for captured
  consumers. A stale read returns empty ranges and records an error.
  Refresh the snapshot after an error. Graphs replay consumers only.
* For 3D CUDA and Vulkan caches, one workgroup handles a center when the
  padded stencil fits the block limit. A lane counts one cell. A prefix
  sum in stencil order gives each lane a disjoint output interval. During
  fill, buckets that fit a u32 hit mask replay matches in sorted order.
  Longer buckets are traversed again without truncation. CPU, 2D and
  smaller block limits retain the serial traversal per center.

## Rebuild and consume on device

For a fixed number of moving points, use [device_radius](../python/taichi_forge/examples/graph/device_radius.py)
to rebuild from compact device arrays on every call or replay. Keep the
same bindings while changing point order, positions, groups, IDs or radii.
Reordering also requires reordering the feature rows. A unit weight per
edge slot makes the following CSR block product a neighbor sum. In the
example, moving one point from 0.75 to 0.8125 leaves every cell unchanged
but removes one closed sphere pair. The sum at source 4 changes from
(6, 8) to (6, 7). No host count separates search from consumption.

The single writer checks group-local ID uniqueness in a chained hash table,
then reuses its 2N heads and N links to index the current cells. The other
D×N integers store exact cell coordinates. Each row counts matches over
9 or 27 cells. A serial device prefix checks each addition against remaining
capacity before the parallel fill repeats the same predicate. The final pass
clears unused slots. Storage is O(N + C) for edge capacity C, independent of
coordinate span. Dense cells or long collision chains can still cost O(N²)
work. The directed maximum is N(N−1), halved for unique pairs. Use small
bounded problems until build and prefix costs have been measured at scale.

When testing subnormal rejection, check the actual input bits. In one
process with fast math enabled, assigning `2.0**-140` to a NumPy f32 element
already produced zero before upload. Setting `x.view(np.uint32)[0, 0] = 512`
instead preserved those bits through upload and produced status 1 on CPU,
CUDA and Vulkan. The origin of the host rounding mode is unconfirmed.
Recheck at the conversion boundary if floating-point environment handling
changes. A zero received by the kernel is a legal coordinate.

### Two active point sets

For [rectangular transfers](../python/taichi_forge/examples/graph/device_radius_transfer.py),
give sources and queries separate capacities N and M. Validate the two
prefixes independently and reuse a single directory for both identity
checks. Only active sources enter the spatial hash. Store exact cells
for each active row and visit the same 9 or 27 cells per active query.
This avoids building within-set edges or allocating a Cartesian table.
For active counts n and m the result has at most n×m entries. Dense cells
can require that many comparisons. Long chains can also make either
identity check quadratic. Clearing heads, offsets and the unused edge
tail still costs work proportional to physical capacities.

A 3×4 table with edge capacity 4 illustrates the distinction. With three
sources and two queries active, the example has three edges. Activating
the third query adds one edge. Activating the fourth source would require
five. The failed call publishes zero edges with an error flag, and the
next valid prefix can reuse the same bindings. No performance crossover
has been measured for these small serial directory builds.

## Consume and confirm the count together

If the consumer can use preallocated output, pass a zero-argument callable
to `cache`. It can launch one or more kernels. Only use the output after
`cache` returns successfully. For the four rows above, each row can sum
the source IDs of its neighbors.

```python
scratch = ti.field(ti.i32, shape=m.n)

@ti.kernel
def sum_sources():
    for i in range(m.n):
        lo, hi = m.neighbors(i)
        value = 0
        for z in range(lo, hi):
            value += m.source[m.ids[z]]
        scratch[i] = value

total = m.cache(consume=sum_sources)
assert total == 6
assert scratch.to_numpy().tolist() == [17, 16, 15, 0]
```

The device checks the scanned total against capacity before writing any
IDs. A failed build can still call the consumer with empty ranges. Always
use `neighbors` to read ranges. Never treat raw offsets as permission to
read IDs. Keep writes in disposable scratch storage. An error raised by
the callback or recorded on the index during consumption invalidates the
result. Discard scratch on failure and refresh the snapshot. Serialize
access and keep the snapshot and radii fixed throughout the call.

The final report checks index status and returns the edge count together.
It covers only the work launched inside the callback. Keep the separate
`cache()` and post-consumption `check(cached=True)` calls if the host needs
the count to allocate output first. The motion check and the pre-scan
overflow check for large inputs remain separate in both paths.

Run `python -m benchmarks.geometry_radius_motion cuda --compare-count --reps 24`
with cuda, cpu or vulkan. Each paired sample times a full 16-frame cycle
starting from the last frame's bound directory. It includes upload, move,
any directory rebuild, CSR construction, consumption, confirmation and
per-frame output readback. The test alternates execution order after warm-up
and checks every directed pair against integer coordinates outside timing.
One cycle keeps cells fixed and the other crosses cells on every frame.

## Direct f32 pair filters with bounded output

The importable example in `benchmarks.geometry_radius_direct` uses the
directory of an existing index. Use its current finite normal or zero f32
coordinates and signed IDs. Let h be the power-of-two cell width, at least
the fixed cutoff R, with 2⁻³⁰ ≤ R ≤ 2³⁰ and |floor(x/h)| < 2²⁹ per axis.
For spheres pass same-order normal f32 radii or zero in [0, R/2].
Serialize updates, radius writes and queries. Use `fast_math=False`.

* The directed filter excludes self and tests f32 squared distance < R².
* The sphere filter keeps only the smaller signed source ID first. It
  tests the f32 square root of the squared distance < the f32 radius sum.
  Both filters keep distinct coincident points whenever the test passes.

The example calls `bucket` and `member` before either filter. The index's
CSR endpoint and orientation options do not affect these caller policies.
Prefiltering by f64 distance can lose a pair. For example, take points
(9·2⁻²⁸, 0) and (1, 18·2⁻¹⁶). Their f64 distance exceeds 1, but the f32
subtraction, squares, sum and square root give a distance below 1.

**Why the stencil suffices.** If cell indices differ by at least two on
one axis, the exact separation on that axis exceeds h. With monotone
round-to-nearest f32 operations its rounded magnitude is at least h.
Both h and h² are exactly representable normal values. Adding nonnegative
squares cannot lower the sum below h². A monotone square root exact at
h² gives at least h. Both strict thresholds therefore exclude the pair.
This argument depends on the stated operations and bounds. Recheck it
for approximate math, different coordinates, larger thresholds or a
closed test. For example, −2⁻²⁶ and 1 lie two cells apart for h = 1,
yet their f32 difference rounds to 1.

Using the four rows from the first example, the pair at distance 0.5 is
on the open boundary. The coincident rows contribute both directions.

```python
from benchmarks.geometry_radius_direct import DirectPairs, PairCapacityError, ordered

output = DirectPairs(1)
try:
    directed = output.query(m)
except PairCapacityError as exc:
    output = DirectPairs(exc.required)
    directed = output.query(m)
assert ordered(directed).tolist() == [[1, 7, 8], [1, 8, 7]]

radii = ti.field(ti.f32, shape=4)
radii.from_numpy(np.array([.25, .125, .25, .25], "f"))
assert output.query(m, radii=radii).tolist() == [[1, 7, 8]]
```

On success, each detached host row contains the group and two source IDs.
Atomic reservation order is unspecified. Only accepted pairs take slots.
Capacity may be zero and the three-column i32 scratch must fit below
2³¹ bytes. Each center stops reserving after its first rejected write and
counts the remaining hits locally. At most capacity + N reservations are
made. Rejected totals use two u32 words with carry, so retry counts cover
all N(N−1) possible directed hits. No partial result is returned. A short
buffer leaves the index usable. Fix invalid radii before retrying and
refresh an invalid index before querying again.

Run `python -m benchmarks.geometry_radius_direct cuda --reps 12` with
cuda, cpu or vulkan. The warmed cycles include same-cell movement,
uploads, one traversal, final count and status, scratch readback and
copying the valid prefix. The benchmark sizes scratch from an exhaustive
reference before timing. It checks complete sorted lists after timing.

## Ordered device rows

Use `OrderedRows` from `benchmarks.geometry_radius_rows` when multiple
kernels need the same neighbors in **current input row order**. Supply
a directory without CSR storage, a pure `@ti.func` predicate and one
flat i32 device array. The predicate sees only distinct rows in the same
group and stencil, after full cell matching. It decides which pairs count.
It must reject all pairs outside that stencil. The f32 open-ball predicate
below uses the bounds and rounding assumptions above.

```python
from benchmarks.geometry_radius_direct import open_ball
from benchmarks.geometry_radius_rows import OrderedRows, sum_values, sum_differences

directory = RadiusIndex(4, 2, 0.5)
directory.rebuild(x, np.array([1, 1, 1, 2], "i"), np.array([7, 8, 9, 7], "i"))
ordered_rows = OrderedRows(directory, open_ball)
indices = ti.ndarray(ti.i32, shape=2)
weights, sums, differences = [ti.ndarray(ti.f32, shape=4) for _ in range(3)]
weights.from_numpy(np.array([3, 5, 7, 11], "f"))

def consume_rows():
    sum_values(ordered_rows, indices, weights, sums)
    sum_differences(ordered_rows, indices, sums, differences)

assert ordered_rows.run(indices, consume_rows) == 2
assert sums.to_numpy().tolist() == [5, 3, 0, 0]
assert differences.to_numpy().tolist() == [-2, 2, 0, 0]
```

In each kernel use `lo, hi = ordered_rows.span(i)`. For k in [lo, hi),
`j = indices[k]` increases strictly. Identify j across reorders by the
pair `directory.group[j]`, `directory.source[j]`. Row segments are disjoint,
but allocation order across centers is unspecified. Only the order within
a segment is defined. The two kernels above run in sequence because the
second reads first-pass sums from other rows.

Serialize updates and consumption. Do not change any inputs between
count and fill, or update the directory in the callback. The callback
may run with empty spans on failure. Use separate disposable outputs,
keep indices read-only during consumption and discard outputs on error.
The final check includes errors recorded during consumption. Spans close
on return or exception. Never interpret the raw buffer outside the callback.
After `PairCapacityError`, retry with room for `exc.required` entries.
An optional `capacity` argument to `run` limits the usable prefix to
between zero and the array length, strictly below 2³⁰.

Each row reserves its exact count. Two u32 words record the total, including
carries. The fill starts only if the entire result fits. In-place insertion
uses no second edge array and can take quadratic work in the row degree.
For N points and capacity C the payload is 4C bytes of caller storage,
8N bytes for spans and 12 bytes for counters and validity. This excludes
the directory, consumer inputs and outputs, runtime and allocator overhead.

Run `python -m benchmarks.geometry_radius_rows cuda --reps 12` with cuda,
cpu or vulkan. Both paths update the same directory. The control builds
rows by scanning all input rows in order. The other path traverses buckets
and inserts hits into their final segments. The timed sequence includes
position upload, movement, construction, both accumulations, confirmation
and synchronization. Per-row inspection and numeric checks run outside
timing. These measurements cover same-cell motion after warm-up.

## Estimating directory rebuild cost

Run `python -m benchmarks.geometry_radius_rebuild cuda --reps 24` with
cuda, cpu or vulkan. The 1,024-point cycle starts at the last frame and
uses 16 frames. Eight independent groups each have a center that crosses
x = 0 every frame and two fixed endpoints at x = −1 and x = 1. The
center alternates between ±1/64, so its open unit ball switches endpoints.
The remaining 1,000 points move within their cells. Group labels, signed
source IDs, input order and weights are identical across both runs.

Both runs upload each frame and call `move` normally. The control then
repeats the directory installation on the current snapshot. This repeats
encoding, sorting and range construction without another position copy.
Each run builds ordered rows once, executes the same two accumulations and
checks the final status. The benchmark counts actual installations. It
checks every row against all pairs during warm-up and checks every frame's
total and both outputs after each timed cycle. The retained output arrays
are for verification only and require 2 × 16 × 1,024 × 4 bytes.

After warm-up the benchmark alternates execution order between pairs.
It reports the extra time divided by normal time **within each pair**.
The second installation can benefit from warm data or change the cost of
later work. This difference estimates the marginal cost of a redundant
installation. It cannot establish what a reuse policy would save.

Revisit bounded reuse only if rebuilding consistently dominates a
representative full cycle in both execution orders. Include checks for
motion of both endpoints, radius growth, reordering and group changes,
extra candidate storage, and filtering at the current positions in the
caller's arithmetic. Any proposed policy needs its own end-to-end
comparison and the same rejection and recovery checks.

## Occupied voxels

`v = m.voxel_groups()` reads the current directory into independent,
read-only i32 host arrays. It works without a neighbor cache and leaves a
valid cache intact. No extra fields or grouping passes run on ordinary
updates. Request a fresh result after movement or reordering. A failed
update or cache build blocks new exports until recovery.

Each key is the signed group ID followed by all cell coordinates. The
origin is zero. Cells use floor of the stored f32 position divided in f64
by `m.width`, including for negative coordinates. The width is a power of
two and can exceed the query radius. Hash slots do not enter the keys.
Voxel numbers follow first occurrence in the current input. Members
within each voxel follow input order. After a reorder, associate rows
using group and source ID, since voxel numbers can change.

```python
v = m.voxel_groups()
rows = v.members[v.offsets[0]:v.offsets[1]]
source_ids = v.sources[rows]
counts = np.diff(v.offsets)
population_per_input = counts[v.inverse]
assert np.array_equal(v.keys[v.inverse, 0], m.group.to_numpy())
```

## Exact k nearest neighbors

`ti.geometry.knn(x, groups, sources, k)` accepts the same host point and
identity arrays as `rebuild`. It is independent of the index, voxel width
and radius. It queries each input row, excluding only that row. For a
subset or a different order, pass `query_rows` with input row numbers.
The search visits **every** member of the same group. A distant neighbor
or an equal-distance candidate beyond the first k cannot be missed by a
stencil cutoff. Distances use f64 subtraction, squares and accumulation on
the stored f32 inputs. Equal computed distances choose the smaller signed
source ID. Use `fast_math=False` for comparisons across backends.

The result contains read-only host arrays. For query q the first
`counts[q]` columns in `rows[q]` and `squared_distances[q]` hold input
row indices and squared distances. Missing columns contain -1 and +inf.
Mask them before indexing. In particular, -1 can also be a valid *source*
ID. For the four rows above, an attribute can be gathered in voxel order
and scattered back as follows.

```python
groups = np.array([1, 1, 1, 2], "i")
attribute = np.array([10, 20, 30, 40])
q = ti.geometry.knn(x, groups, v.sources, 2, query_rows=v.members)
totals = np.zeros(len(x), dtype=np.int64)
for slot, row in enumerate(v.members):
    totals[row] = attribute[q.rows[slot, :q.counts[slot]]].sum()
assert totals.tolist() == [50, 40, 30, 0]
```

The default `method="auto"` selects the native kernel for an initialized
CPU, CUDA or Vulkan backend with f64 support. Otherwise it uses NumPy on
the host. Inspect `q.method` or require `method="device"` to reject an
unavailable kernel. `method="host"` always selects NumPy. Kernel errors
propagate. Both routes allocate O(N + Qk) storage for N points and Q
queries. The device maintains a sorted prefix of at most k rows per query.
The host sorts one group's candidates at a time. For a single large group,
all-row search still examines a quadratic number of pairs. Use small k and
query subsets to bound the work. Complete radius queries still use
`RadiusIndex`.

### Physical derivative rows on sparse grids

The [gradient example](../python/taichi_forge/examples/graph/sparse_grid_gradient.py)
shares nodes and emits one CSR row per value or partial derivative.
At the origin, linear interpolation uses one node. The two forward
derivatives in 2D add two distinct neighbors and four entries. A
value-only query at INT_MAX remains valid while a forward derivative
there cannot be represented. With D fixed, storage remains O(N+V+C).
Row traversal now makes D+1 stencil visits per active point.

The [scale test](../tests/python/geometry/test_device_grid_gradient.py)
uses quadratic fractions (2⁻¹²⁰, 0.5−2⁻¹⁰). The local center derivative
times the lower y weight is −2⁻¹⁴⁰. The physical coefficient is −2⁻²⁰
when the x step is 2⁻¹²⁰. Splitting the powers of two avoids an intermediate
flush. With unit spacing the coefficient itself is subnormal and the
table is rejected.

In a binding check on the example archive, replacing the grid with the
same-shaped residual passed preparation. They belong to different
multiplications. The individual retained operations only require
disjointness within their own port sets. This observation covers
preparation only. Keep independent allocations when both results are
needed. Revisit cross-operation constraints if shared storage becomes
part of the public contract.

### Interpolation on moving sparse grids

[Grid interpolation](../python/taichi_forge/geometry/_index/device_grid_interpolation.py)
visits at most 4 or 8 candidates per linear row and 9 or 27 per quadratic
row. The node directory has 2V heads and V links for V slots. One device
writer assigns first-use IDs and bounds each append, then a parallel
pass clears the unused tails. For n active points, support size S, point
capacity N and entry capacity C, storage is O(N+V+C). Expected work
with short chains is O(N+V+C+nS). A single long chain can cost O(nSV)
for the probes. Revisit insertion or parallelization if profiling identifies
a bottleneck. Small correctness cases give no throughput estimate.

Two different boundary effects can be reproduced with the
[standalone reference](../tests/python/aot/algorithms/aot_device_grid_interpolation_probe.py).
A linear fraction pair (2⁻⁸⁰, 2⁻⁸⁰) needs a positive corner of weight
2⁻¹⁶⁰, outside f32. The operator rejects this row even on devices that
flush the product to zero. In contrast, a quadratic fraction of exactly
0.5 has only two positive nodes on that axis. A cell at INT_MAX−1
can use that tie without needing INT_MAX+1. The next f32 above the tie
needs the extra node. Compute local moments from integer differences
to keep this check meaningful at large cell indices.

### Integer offset lookup

[Grid lookup](../python/taichi_forge/geometry/_index/device_grid_lookup.py)
rebuilds a directory with 2N heads and N links. Every hit compares the
group and all spatial columns. Unsigned addition detects signed overflow
when the sign of a sum differs from both operands. Such a shift misses
even if the wrapped coordinate is occupied.

Each active query probes K shifts to count hits. The device prefix pass
checks the remaining edge capacity before each addition. Nonempty rows
probe again to fill their own ranges, so no M×K allocation or count
product is required. Storage including inputs and output is O(N+M+K+C)
for fixed dimension. Clearing, row traversal and tail work scale with
capacities. With n active sources and m queries, short chains give
expected O(n+mK) directory operations. A single long chain can take
O(n²+nmK). Directory construction and prefix accumulation are serial on
device. Consider parallel alternatives if profiling shows those passes
or collisions dominate.

The [transfer example](../python/taichi_forge/examples/graph/grid_lookup.py)
fits nine hits. Moving the empty query to an occupied cell adds three
hits and invalidates the entire output. Dropping the final query brings
the total back to nine on the same binding. Repeated shifts emit multiple
entries, so each shift weight contributes to both matrix products.

### Stable integer rows

[Device grouping](../python/taichi_forge/algorithms/_operations/_device_group_rows.py)
stores the hash heads in group offsets and one link per distinct row in
member storage. The active count must fit the member capacity before
building the chains. Compare every column on a hash hit. The inverse
then suffices to replace the heads with row ends and fill members
backwards, leaving row starts and preserving input order. Tail clearing
runs in parallel, including after a failed submission.

For active count n, key width W and capacities N, G and C, storage is
O((N+G)W+C) independent of coordinate span. Grouping uses no extra
array. The serial device pass visits G heads and n rows with expected
linear work for short chains. Full collisions can cost O(n²W). Tail
cleanup also visits capacity-sized ranges. Voxel encoding has its own
3N i32 scratch for per-group source identity checks, also quadratic
in the worst case. Consider parallel alternatives if these passes
dominate measured workloads.

The [collision test](../tests/python/algorithms/test_device_group_rows.py)
routes four distinct keys through one bucket and repeats the first key.
The [moving example](../python/taichi_forge/examples/graph/voxel_pool.py)
uses a capacity of four groups. With width one, moving −1 to −1.25
creates a fifth key. The two counts are invalidated together and both
matrix products clear their outputs. Returning to the original positions
reuses the same buffers.

### Moving point prefixes

Use [device_knn](../python/taichi_forge/examples/graph/device_knn.py)
when coordinates or group membership change between submissions. The
directory checks identities separately for each active prefix, then
hashes only sources by group. Every bucket visit checks the full label.
A row can stop counting at k, but selection still visits all matching
sources. The bounded prefix sum rejects short storage before selection.
Each row inserts directly into its allocated CSR range, reading only
entries already written by that row during this submission.

With source and query capacities N and M, active counts n and m and
edge capacity C, directory scratch uses 3×max(N,M) i32 elements. The
result needs M+1 offsets, C row indices and C f64 distances. Only the
sum of actual row lengths must fit C. In a single dense group the
distance pass can visit n×m candidates and insertion can cost
O(n×m×min(n,k)) work. Long hash chains can make identity checks
quadratic. Directory construction and prefix accumulation are serial
on device. This path targets bounded workloads. Reassess spatial
acceleration when group size or k becomes a measured bottleneck.

Distance order uses f64 arithmetic on stored f32 values. For a query
at the origin, (1, 2⁻¹³) has squared distance 1 + 2⁻²⁶, distinct from
1 in f64 even when f32 addition would tie. With (1, 2⁻³⁰) the sum
rounds to 1 even in f64 and the smaller signed ID wins. The exact
search visits all eligible rows, subject to this computed ordering.

### Repeated batches on one device

Use `ti.geometry.prepare_knn` for a fixed snapshot when the next operation
consumes the results on the active f64 CPU, CUDA or Vulkan backend. It
validates and copies the layout once. Each `run` takes exactly `batch_size`
host row indices and returns borrowed device arrays. It uses the same
exhaustive search, tie order and padding as `knn`. Unsupported devices
raise an error. Use the regular host API for variable or empty batches.

```python
@ti.kernel
def sum_neighbors(rows: ti.types.ndarray(ti.i32, 2),
                  counts: ti.types.ndarray(ti.i32, 1),
                  queries: ti.types.ndarray(ti.i32, 1),
                  values: ti.types.ndarray(ti.i32, 1),
                  out: ti.types.ndarray(ti.i32, 1)):
    for q in range(queries.shape[0]):
        total = 0
        for j in range(counts[q]):
            total += values[rows[q, j]]
        out[queries[q]] = total

plan = ti.geometry.prepare_knn(x, groups, v.sources, 2, batch_size=2)
values = ti.ndarray(ti.i32, shape=4)
values.from_numpy(attribute.astype("i"))
out = ti.ndarray(ti.i32, shape=4)
for batch in v.members.reshape(2, 2):
    result = plan.run(batch)
    sum_neighbors(result.rows, result.counts, result.queries, values, out)
assert out.to_numpy().tolist() == [50, 40, 30, 0]
```

The example scatters to distinct rows. Repeated query indices are legal,
but consumers must avoid conflicting writes. Serialize use of one plan.
Finish consuming or copy all needed arrays before the next call, even
when that call might fail. A rejected set of indices clears the valid
counts and neighbor slots. Prepare a new plan after any change to the
coordinates, groups, source IDs, row order, k, batch size or runtime.

Run `python -m benchmarks.geometry_knn cuda --reps 12` (also cpu or vulkan)
to compare eight batches on 16,384 synthetic points. Each sequence includes
one rebuild and voxel export, input staging, all queries, two-channel
attribute sums and final host results. The prepared route also pays for
plan creation and buffer allocation in every sequence. Each sequence uses
a fixed layout. Changes of snapshot between batches are outside this
comparison. Separate kernel controls use external arrays or already
resident inputs and outputs. Their times are diagnostic and exclude setup.

## Checks and decision boundary

Run `python -m benchmarks.geometry_radius_motion cuda --reps 12` to
compare rebuilding and walking the directory, moving and walking it,
moving and caching exact rows, and reusing wider candidate rows. Each
sequence starts with the first build and includes upload, validation,
counting, filtering and independent per-frame readbacks. Timings are
percentiles of whole-sequence means after warm-up. Verification compares
every row with an integer lattice reference outside the timed interval.
These are single-consumer, host-fed synthetic inputs.

The candidate experiment freezes a radius-1.25 snapshot. While each row
stays within 0.125 of its build position, the triangle inequality covers
every current radius-1 hit. Always filter at the current coordinates.
Exceeding the bound rebuilds the candidate list. This experiment assumes
fixed groups and row order. It does not change the lifetime of `cache()`.

Run `python -m pytest -q tests/python/geometry/test_geometry_radius.py` and
`python -m benchmarks.geometry_radius cuda` (or cpu, vulkan).
The benchmark compares all pairs, direct bucket traversal and cached
neighbors. It computes the weighted mean and covariance of offsets divided
by radius, with weight 1/(1+‖offset/r‖²). Empty rows return zero count
and zero moments. These statistics describe local geometry only.

### Historical baseline

These measurements predate directory reuse and cooperative CSR construction.
Benchmark the complete update and consumption sequence on the target device
before selecting a strategy. The benefit depends on cell crossings, occupancy
and the number of consumers sharing each snapshot.

On 2,048 points in two overlapping groups, 113,274 bucket visits yielded
86,296 full cell matches and 14,788 directed neighbors. The table gives
median synchronized ms including movement, optional cache build and K
consumptions, 24 paired samples alternating execution order. Each entry
lists direct traversal / CSR on x64 or RTX 4060 Laptop.

| K | CPU | CUDA | Vulkan |
| --- | --- | --- | --- |
| 1 | 2.51 / 4.55 | 0.90 / 1.35 | 1.90 / 3.65 |
| 8 | 14.00 / 5.81 | 1.55 / 1.62 | 3.08 / 3.99 |
| 32 | 16.48 / 5.23 | 3.85 / 2.51 | 6.54 / 4.68 |

Use all pairs for tiny isolated batches. With a reusable index, prefer
direct traversal for a few consumers. At 32 uses CSR won 24, 24 and 23
of 24 pairs respectively. CPU timings varied considerably between blocks.
Remeasure with the intended occupancy and per-neighbor work. For this
3D run, index fields use 114,696 bytes, plus 270,340 bytes for optional
CSR at 65,536 edges, excluding sort, scan, caller and driver buffers.
