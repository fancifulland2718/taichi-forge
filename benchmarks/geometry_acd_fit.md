# Selecting a convex proxy for a range of fits

A 35 µm bound on occupied-set distance admits proxies that block a good
pin and proxies that lose every small stop. This example accepts a compound
only after testing the actual packed solids against each requirement.
The [underlying section builder](geometry_acd_sections.md) still accepts
ordinary triangle meshes without knowledge of gauges. The policy below
lives in the benchmark, with no change to the default partition strategy.

```python
from benchmarks.geometry_acd_fit import build_proxy, fit_case
from benchmarks.geometry_acd_sections import sleeve

x, t = sleeve()
for runout, limit in [(40, 32), (48, 32), (48, 64)]:
    choice = build_proxy(x, t, fit_case(runout), limit)
    print(choice.status, choice.reason, choice.bound)
    if choice.result:
        print(len(choice.result.pieces))
```

The outcomes are **accepted at 32**, **infeasible under 32**, and
**accepted at 64**. Lengths inside the planner are in metres. The sleeve
fixture takes runout in micrometres. Constraints describe full strokes at
fixed orientation. A free rigid body can move sideways after first contact.
Use a separate simulation to assess that motion.

## Independent acceptance

* A clear sweep excludes the closed cylinder about its axis. At radius
  4950 µm and arbitrary transverse offset up to 40 µm the union of all
  sweeps is exactly the cylinder of radius 4990 µm. The inclined line is a
  second requirement. A stop sweep must intersect the compound. Witness
  points must still belong to at least one packed hull. An optional guard
  makes both cylinder tests stricter.
* The selection model uses floating-point support estimates. The final
  checker clears binary denominators and tests integer signs. Map each
  offset from the axis origin to its cross product with the direction.
  This projects to a plane and scales distances by the direction norm.
  Check projected triangle interiors and minimize on closed segments
  with cross multiplication. A degenerate projection still has its edges.
  Boundary equality blocks passage and counts as a stop. Exact checks
  cover the represented inputs. Later rounding, changes of scale or a
  different stroke require revalidation.
* Two stops with parallel axes cannot share a hull if the midpoint disk
  of any two contact witnesses lies strictly inside a required passage.
  Its radius is half the sum of the stop radii. Find a clique of such
  pairwise conflicts. Every member needs a distinct piece. For the 64
  small stops, alternate indices give 32 pairwise conflicts at 40 µm
  runout. At 48 µm all 64 conflict. The largest projected midpoint
  bounds are 4980.322 and 4996.578 µm for the two cliques, rounded
  upwards. The argument holds at unequal witness heights. It does not
  transfer to a limited stroke without another proof.

## How the proposals are made

1. Recognize transverse sections once. For each short contiguous span
   project its source points into each clear sweep's normal plane. Use
   the most separating edge of the projected hull. Compute the positive
   displacement needed at each offending corner along its radial direction
   from the primary axis. Only vertices on the two interfaces may move.
2. Keep a prefix table by covered regions and piece count, coalescing
   counts above the lower bound. Prefer fewer pieces and then lower
   summed squared displacement requests. At a shared vertex take the
   larger request. The builder rounds each interface once, checks both
   hulls with the same stored corners and certifies the original source
   shell. Unchanged hulls can be reused within that immutable workspace.
   Repeat global separation, volume, passage, stop and material checks.
3. Balance passage and stop slack with one extra proposal based on half
   their measured difference. A linear response is only an estimate.
   Record the verdict on each trial. If needed, try shorter spans or
   unmerged regions within budget. The fixed start, directions, reduced
   prefix states and span limit can all miss feasible solutions.
   Only a proved lower bound above budget returns `infeasible`.
   Unsuccessful search returns `inconclusive`, invalid inputs return
   `rejected`, and none of these return a partial compound.
4. `policy="split"` disables movement. `policy="move"` fixes an even
   grouping. The default example compares proposals. The original
   equal-section build and the two uniform radial shifts are independent
   controls. No radial shift constant is part of the search.

## Checks on generated fixtures

| Proxy | Worst disk clearance | Inclined clearance | Weakest small stop interference |
| --- | ---: | ---: | ---: |
| Original shell | 10.000 | 4.498 | 2.000 |
| 32 unmodified | −8.077 | −13.631 | 14.557 |
| 32 moved uniformly by 18.16 | 9.993 | 4.464 | −3.445 |
| 32 moved uniformly by 14.2 | 6.059 | 0.502 | 0.395 |
| 32 selected | 3.228 | 3.332 | 3.257 |
| 64 unmodified | 10.001 | 4.499 | 1.948 |

All entries are in µm for the 40 µm runout range. Increasing runout to
48 µm reduces the first column by 8 µm. The selected 32-piece compound
has a 25.983 µm occupied-set certificate and retains all 16 material
witnesses. On two noncircular guides a tight side and a loose side require
different refinement. Splitting without movement takes 33 and 34 pieces.
With local movement 32 suffice in both tests. There is no optimality
claim for the guides.

```sh
python -m pytest -q tests/python/geometry/test_geometry_acd_fit.py
python -m benchmarks.geometry_acd_fit
python -m benchmarks.geometry_acd_fit_profile A
python -m benchmarks.geometry_acd_fit_device cuda --repeat 30
```

Run profiles A, B, base and fine in separate processes. Use the additional
`compare` profile to rotate three builders on identical A constraints.
It compares a fresh interval search, a fixed grouping at the proven lower
bound with shared motion, and 64 unmerged pieces with the same independent
acceptance check. The two 32-piece plans must agree on packed coordinates
in this fixture. The last command
also accepts cpu and vulkan. It scores all 67 sweeps on device and uses
those results to choose the second proposal. It still requires the host
certificate and compares the emitted vertices against a host-only build.
Inspect the complete build times alongside kernel timings. The cache key
must include source coordinates and indices, effective scale, constraints,
budget and policy. Keep the original mass properties and render surface.
