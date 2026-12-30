# Cooperative device algorithms

* `ti.simt.block.reduce_add(value, block_dim, active=True)`, `reduce_min` and
  `reduce_max` broadcast a componentwise reduction to every lane. Use finite
  f32, f64 (where available) or i32 scalars and vectors. Cast before the call
  to widen accumulation. Keep integer intermediates in range. The reduction
  tree can round differently from a sequential sum.
  Use exactly the same power of two in `ti.loop_config(block_dim=...)`.
  Forge rejects a mismatched explicit constant loop width when it is known
  at compilation. The caller must still ensure the actual launch width matches.
  CUDA can finish the i32 and f32 tree with a full warp of 32 lanes.
  For f32 blocks of at least two lanes on Vulkan, each lane combines the
  final pair directly. A barrier still protects shared storage before reuse.
  On CPU, a phase that only updates a fixed prefix of lanes can loop over
  that prefix alone. Cross-barrier values for other lanes are preserved.
  Portable capture uses shared memory. All paths keep the same pair order.
  Pad the range to full blocks and call uniformly. Pass a scalar mask for
  inactive lanes, including the padding. An empty block yields zero for sum,
  positive infinity for minimum and negative infinity for maximum (the
  corresponding i32 extrema for integers). Finish consuming vector results
  before another CPU workgroup barrier. No inter-block synchronization occurs.
* `ti.algorithms.warp_sum(x, dtype=ti.f32, broadcast=True)` uses a fixed
  16, 8, 4, 2, 1 shuffle tree on a full CUDA warp. Choose f32 or i32 and
  pad tails with zeros. Every lane must participate. Set broadcast to
  false for a result used only in lane zero. Avoid i32 overflow.
* `ti.algorithms.workgroup_exclusive_sum(x, width)` uses a warp shuffle scan and
  four shared totals for 128-lane CUDA blocks. Other widths, portable
  capture and Vulkan use the shared-memory scan with uniform barriers. Use one i32 per lane, a matching power-of-two
  block dimension and a padded range. Contribute zero in inactive lanes.
  The result is a lane prefix and the complete block sum. The call can
  repeat without a caller barrier. CUDA and Vulkan tested at 128 lanes.
  Subgroup operations and a whole-device prefix plan have different scopes.
* `device_worklist_reserve(values, state, attempted, overflow, capacity, n)`
  takes an i32 extent pair and two scalar i32 fields, initially zero.
  Request positive counts with a total below 2^31. A negative return sends
  the **whole** job to direct evaluation. Once a request crosses capacity,
  the attempted cursor prevents subsequent jobs from jumping the queue.
  After the dispatch use only the accepted prefix state[0], even on overflow.
  Do not mix producers or run a finalize step based on attempted. No i64 CAS.
  For DeviceWorklist use telemetry=False and transition_mode="direct".
  Between prepare_next and commit_next, unpack append_arguments into
  values, state, overflow, capacity and pass a separate zeroed scalar
  i32 cursor for attempted. See tests/python/algorithms/test_worklist_runs.py.
* `device_worklist_reserve_prefix(generated, capacity, amount)` returns
  `(start, count)` for separate caller-owned payload arrays. Pass a zeroed
  scalar i32 or i64 field and i32 capacity and amount. Total demand must fit
  the counter type. Fill **every** granted row, even for a partial run.
  After dispatch consume `min(generated, capacity)` rows. A smaller grant
  signals overflow. For example, with 2 slots left a request for 5 grants
  2 and advances demand by 5. The producer handles the remainder and owns
  overflow reporting. Whole-job fallback is safe only for idempotent writes.
* The legacy PrefixSumExecutor performs an inclusive device scan. Its
  layout and backend handling are distinct from the workgroup helper.
  See [compatibility and known Vulkan failures](legacy_geometry_api.md).
* `prepare_sort(keys, ids, count=count, rank_width=16)` ranks independent
  runs of 16 by key then original position before merging. It preserves
  inactive bytes and the existing float and invalid-count policies. Use
  1 (default) for pure merge, or 8, 16 or 32 for local ranking. Each
  wider tile trades O(width) comparisons per active key for fewer dispatches.
* `DeterministicScatterReducePlan` exposes borrowed permutation and
  group_offsets for fused single-writer reductions in the same input order.
  Leave both arrays untouched. MaterialRows.apply adds to the destination
  via atomic (unordered), stable (expanded terms) or shared (one grouping
  across worlds). Refresh weights independently of the physical ID plan.

Run `python benchmarks/geometry_prefix_graph.py cuda` or substitute vulkan.
One 100-pair laptop run including device reset, stable key/payload sort and
synchronization measured the following p50 in microseconds (merge → rank 16).

| active | CUDA | Vulkan |
|---:|---:|---:|
|128|116 → 101|314 → 279|
|4096|153 → 138|393 → 337|
|65536|267 → 247|508 → 477|

The CUDA 4096 p99 rose from 652 to 737 µs in this short sample.
Keep ranking opt-in. No end-to-end solver or frame speedup is implied.

## Packed active indices

Use `ti.algorithms.workgroup_mask_indices(words, indices, size, capacity, width,
word_offset=0, index_offset=0)` in Taichi scope to enumerate a packed set
without expanding it into one flag and one source index per position.
Supply disjoint one-dimensional i32 or u32 words and i32 output elements.
Offsets count elements of the respective arrays. Position `i` uses bit
`31 - i % 32` of word `word_offset + i // 32`. Padding past `size` is ignored.

The function writes the first `capacity` active positions in increasing
order starting at `index_offset`, leaving the rest untouched. Each lane
gets the **full** population. An invalid span returns -1 without writing.
All sizes, offsets and counts must fit i32. One lane can publish the
bounded prefix and overflow flag directly to a DeviceExtent.

```python
@ti.kernel
def build(words: ti.types.ndarray(ti.i32, 1), indices: ti.types.ndarray(ti.i32, 1),
          state: ti.types.ndarray(ti.i32, 1), size: ti.i32):
    ti.loop_config(block_dim=128)
    for lane in range(128):
        n = ti.algorithms.workgroup_mask_indices(words, indices, size, indices.shape[0], 128)
        if lane == 0:
            ti.device_extent_publish(state, indices.shape[0], n)
```

Launch exactly one full CUDA or Vulkan workgroup with matching power-of-two
width and uniform arguments. All lanes must participate, even for empty
input. Consume the prefix in a subsequent task and check overflow before
using it as a complete set. On CPU, or for short sparse inputs, call once
with `width=1` in serial scope and publish the returned count directly.
Use `DeviceWorklist.select` for flags over an existing sequence of values.

### Mapping a packed set directly

For a single independent consumer, replace the index output and the second
pass with `workgroup_mask_map`. Each selected source row contributes one
result. Supply a pure lane-local Taichi function. Rank is zero-based in the
active set. The invocation order across lanes is unspecified.

```python
@ti.func
def transform(value, index, rank):
    return 3 * value + index - rank

@ti.kernel
def gather(words: ti.types.ndarray(ti.i32, 1), source: ti.types.ndarray(ti.i32, 1),
           output: ti.types.ndarray(ti.i32, 1), state: ti.types.ndarray(ti.i32, 1)):
    ti.loop_config(block_dim=128)
    for lane in range(128):
        n = ti.algorithms.workgroup_mask_map(
            words, source, output, source.shape[0], output.shape[0], 128, transform
        )
        if lane == 0:
            ti.device_extent_publish(state, output.shape[0], n)
```

Use the same launch, overflow and bit-order rules as `workgroup_mask_indices`.
The optional `word_offset` and `output_offset` are element offsets and do
not shift the source index or rank. Supply disjoint arrays and at least
`size` source rows. Only the prefix that fits is transformed. Empty input
leaves the destination untouched. Invalid spans return -1. For repeated
consumption, dependent updates or costly transforms, retain the index list
and compare a subsequent `range(ti.device_extent_count(state))` against
a capacity loop with an in-loop guard on the target backend.

### Mapping a large packed set across blocks

A dense mask can leave one block walking long lists of set bits. To spread
the transform across blocks, call `device_mask_map` **once at kernel scope**.
Its first loop stores one exclusive prefix per word. The second loop visits
the source positions in parallel, using the population through each selected
bit to recover its stable rank. It does not need an index array or a host
count. Supply the same lane-local transform as above.

```python
vec = ti.types.ndarray(ti.i32, 1)

@ti.kernel
def map_rows(words: vec, source: vec, output: vec, offsets: vec, state: vec):
    ti.algorithms.device_mask_map(
        words, source, output, offsets, state, source.shape[0], output.shape[0], 128, transform
    )
```

Use a supported power-of-two width on GPU and 1 on CPU. Keep all five
arrays disjoint. Reuse an i32 scratch array of at least `ceil(size / 32)`
elements for `offsets`, and pass `DeviceExtent.state` for `state`. Match the
capacity to that extent. The two optional trailing arguments `word_offset`
and `output_offset` retain the semantics above. Scratch starts at zero.
The extent records the bounded population and overflow. Invalid spans,
including short scratch, publish `[0, 1]` and leave the output unchanged.
Read the result only after the map completes.

The second loop costs an extra dispatch and visits all source positions for
a nonempty result. Compare both maps and the index paths for your density
and size. The benchmark below reports allocation and source upload separately.
Each batch includes resetting the output, one flags upload, packing and mapping
on every step, one final wait and a full result check. The first sample is
a single warm-up step. The remaining samples give cumulative microseconds
per step through submission, synchronization and verification.

```sh
python benchmarks/mask_map_bench.py --arch vulkan --sizes 4096 32769 131072
```

## Retaining the first failure

For checks that run every step, keep a zero-initialized signed integer
array of length five and a scalar sample in device storage. One ordered
writer calls `ti.algorithms.device_record_failure(state, sample, step,
index, reason, value, count)` after the parallel loop. Reduce the number
of failures and the minimum failing index in that loop. Read the reason
and sample for that index before overwriting the source. Count defaults
to one. A zero count leaves the record alone.

| Slot | Meaning |
| --- | --- |
| 0 | Pending failure count |
| 1–3 | First pending step, source index and reason |
| 4 | Lifetime failure count, also the acknowledgement token |

Read state and sample at the same completed step. Pass the **observed**
slot 4 to `ti.algorithms.device_acknowledge_failure(state, sample, observed)`
in a later ordered device task. It returns one and clears the pending record
and sample only when no further failure has arrived. A stale or duplicate
acknowledgement returns zero. Obtain a fresh snapshot and handle the new
count before acknowledging again. Keep slot 4 intact, including across
step retries. All values must fit the selected signed type. Use i64 for
long runs on supported devices. Never reuse a reset buffer with outstanding
acknowledgements.

The first sample and total count survive missed display frames. Applications
that need every failure still need a lossless log. Make rejection, stopping
and rollback decisions on the required step independently of display delivery.

## Indexed vector packing

Call `ti.algorithms.pack_vector_rows(values, batch, rows, output, offset, stride)` at
kernel scope. It gathers a batched vector field into caller-owned flat storage.
Row `i` starts at `offset + i * stride`. For example, xyz and uv can share a
five-element stride with offsets 0 and 3. Duplicate source indices are valid.
Supply in-bounds rows, a stride at least as wide as the vector, enough space
and disjoint output ranges. There is no implicit host readback. The caller
retains the source and output until the last device consumer completes.
