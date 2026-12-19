# Multiple witnesses on open chains

Use private `ChainPairs` to retain all raw pairs, including two arms
touching a single ball. This example uses mm. With the ball shifted 3 mm
right, the nearest query alone would lose the left contact.

```python
import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._paths.chain import Chains
from taichi_forge.geometry._paths.chain_pairs import ChainPairs

ti.init(arch=ti.cpu, fast_math=False, enable_fallback=False)
p = np.array([[-80, -150, 0], [-80, 150, 0], [80, 150, 0], [80, -150, 0]], "f")
x, v, f = [ti.Vector.field(3, ti.f32, shape=4) for _ in range(3)]
c, u, g = [ti.Vector.field(3, ti.f32, shape=1) for _ in range(3)]
x.from_numpy(p)
c[0] = [3, 0, 0]
path = Chains(p, [[0, 1], [1, 2], [2, 3]], [0, 3], [18], 1, x, v, f)
path.update_all()
q = ChainPairs(path, balls=(c, u, g, [70]), capacity=2, indexed=True)
q.run()
n = q.pairs.require()
rows = q.pairs.rows.to_numpy()[:n]
gaps = q.gap.to_numpy()[:n]
assert dict(zip(rows[:, 1], gaps)) == {0: -5., 2: -11.}
q.apply(1.)
np.testing.assert_array_equal(f.to_numpy()[:, 0], [-.5, -.5, .5, .5])
```

## Contract

* `BoxRows` borrows alternating low and high vec3f Fields and one i32
  publication counter per world. Labels are unique (object, primitive)
  pairs within a table, repeated in world-major order. Cross-table roles
  are ordered. A self join compares the labels lexicographically and
  emits each closed overlap once. Nonfinite or reversed boxes are disabled.
* `OverlapPairs` counts per left row, scans to CSR offsets and emits
  storage row pairs. Use `pairs.key(k)` in a kernel to recover world,
  left object and primitive, right object and primitive. Order can change.
  `ChainPairs` uses chain and original segment IDs, with the additional
  sphere object numbered after the chains. A world includes every chain
  and the same set of sphere IDs.
* For indexed joins with multiple worlds, the initial tree groups right
  rows by world while preserving their relative order in the supplied
  permutation. Each left row visits only the subtrees covering its world.
  A power-of-two right table occupies one subtree per world. Other counts
  use a disjoint cover, including worlds spanning two leaf depths. An
  explicit spatial reorder of the tree can mix worlds, so subsequent
  joins resume full traversal with the same world check. This optimization
  helps most when many worlds share coordinates. It adds no per-world
  copies of the tree or per-frame host sorting.
* Publish all inputs together, including sphere changes, using the chain
  pose counter. Serialize operations and retire the view before wrapping
  counters. Call `run()` or `count()` followed by `emit()`. The latter
  permits testing invalidation. `pairs.report()` returns the last status
  and total demand, even on overflow. Status −1 means unpublished, 0 valid,
  1 overflow and 2 stale or inconsistent. `pairs.require()` revalidates
  the entire batch and raises on failure. Retry with a larger table and a
  fresh count. Never read offsets or witnesses from a failed batch. In a
  checked batch left row i owns [offset[i], offset[i+1]). Do not mutate
  inputs between validation and use. No per-world host reads are needed.
* Without balls the query is a self join. Shared-endpoint and one-ring
  suppression are opt-in within each simple chain. The latter includes
  shared endpoints. With both enabled the shared reason takes precedence.
  Raw slots retain KEEP, SHARED, ONE_RING or TOO_FAR. Only rows reaching
  geometric testing have meaningful distance and parameters. A nonnegative
  limit selects physical gaps inclusively. Positive gaps can pass.
* In a checked range `q.witness(k)` exposes keys, endpoints, weights,
  velocities, gap and direction from left to right. Use its segment and
  parameter with `path.sample` for arclength. Ball weights are (1,0).
  An endpoint with zero opposite weight identifies the same support on
  both incident edges. These remain separate rows. No clustering is done.
  The f32 tests use local coordinates. Parallel or nearly parallel segments,
  crossings and unresolved separations suppress direction. An invalid
  normal never authorizes an impulse.
* `apply(magnitude)` adds one test impulse per eligible raw row, including
  duplicates, after checking all stamps. The owner clears the two outputs.
  This diagnostic deliberately has no friction, constraint or manifold
  policy. Swept endpoint boxes can be supplied to the generic join for
  linear motion. A swept candidate alone provides no time of impact.

## Reproduction

Run `python -m benchmarks.geometry_chain_pairs cuda` or substitute
`cpu` or `vulkan`. The U benchmark uses a wider gap limit to show the
crossbar. The two self cases exercise concentrated folds and a sparse
long chain. The direct route checks closed boxes independently and uses
f64 line and boundary minima for small cases, with samples on larger
inputs. All indexed keys are compared to direct output. Timings include
publication, clearing, count, scan, emission, rejection reasons, finite
witnesses, opposite test impulses and a synchronized two-integer return.
The two paths alternate, with two warmups and 24 samples per path by
default. Full diagnostic downloads are outside the timed loop.
