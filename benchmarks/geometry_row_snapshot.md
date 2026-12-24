# Reading one completed table of geometry rows

Run `python -m benchmarks.geometry_row_snapshot cuda` (also `cpu` or
`vulkan`) and `python -m pytest -q tests/python/geometry/test_geometry_row_snapshot.py`.
This is a benchmark with synthetic fields. It adds no runtime or geometry API.

## Controls

- **columns** reads the mask and each field separately, then selects active
  rows on the host.
- **full** writes one packed table for the entire slice. One word per row
  holds a local slot ID or −1. It needs no index list to decide membership.
- **bounded** gathers from a supplied list into a fixed packet and returns
  the whole packet, even for a single active row. Overflow costs an extra
  full read. It never publishes a partial result.
- **prefix** first reads a scalar count and then sizes a packet for exactly
  that many rows. This costs a second host dependency. A change in count
  may replace the cached allocation.

The caller binds one completed publication. Use dense zero-based scalar
or vector fields with i32 or f32 components, a mask slice, a scalar i32
count and a local i32 list with storage for the entire slice. Each column
supplies its own base row. Local slot s maps to base + s. Keep that slot
separate from the dense ordinal of a selected row. Float words are bit-cast,
never converted through integer arithmetic. Output arrays are host-owned.

A producer can enumerate active slots in any order. Both list routes
count the final mask on device, check the count, guard accesses, reject
inactive IDs, sort before downstream arithmetic and reject duplicates.
Equal cardinality and distinct valid members imply the same set. An old
list with exactly the same members is harmless because values are gathered
again. A stale or inconsistent set triggers the full mask route.

Do not advance the producer, reset storage, swap worlds or reuse the same
reader concurrently during a read or retry. The count is not a generation
number. If publication ownership cannot be guaranteed, skip the read.
Rebuild after a runtime reset. The test includes a transition to empty,
a same-count change of membership, two slices, invalid lists, capacity
overflow and an order-sensitive sum.

## Reading the measurements

The sample uses 4,096 slots and a 64-row bound. Every packed row contains
17 four-byte words including its ID. A header takes one additional row.
Full and bounded packets occupy 278,596 and 4,420 bytes. An exact prefix
costs 4 + 68 × (1 + active count) bytes. One full fallback adds 278,596.
The example reports returned payload bytes, excluding launch parameters,
scratch space, driver traffic and host-side copies. No bus transfer is
implied on CPU. Each run prints the first call separately and interleaves
41 synchronized warm reads per method. First calls share compilation
between the two list routes.

On an RTX 4060 Laptop, 32 active rows gave CUDA p50 values of 0.603,
0.229, 0.175 and 0.231 ms respectively. At full occupancy the bounded
retry cost 0.402 ms against 0.294 ms for a single full packet. Prefer
the full control as a starting point. Measure the whole consumer before
adding a count dependency or reserving a bounded packet.