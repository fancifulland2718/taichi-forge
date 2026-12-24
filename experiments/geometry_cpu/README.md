# Geometry and point-cloud experiments on Forge CPU

Nine standalone examples for reviewing candidate algorithms. The installed package, compiler and runtime are unchanged. Run these examples against the released 0.7.2 wheels in a separate environment. They do not import a source checkout or establish compatibility with its current HEAD. No GPU has been qualified.

## Run

From this directory on Linux x86-64, use CPython 3.12 and g++ with C++17 and OpenMP support. The reference solvers and test dependencies are local to the experiment.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python replay.py G2 G1
.venv/bin/python replay.py --tests
```

Each ID runs in an isolated temporary copy using a fresh interpreter, one CPU thread and no silent backend fallback. The default command runs the small examples with assertions. The test flag also runs the focused unittest suites where provided. The examples for G2 and C8 include their checks directly. A failing check exits nonzero. Use a temporary filesystem that allows loading compiled shared libraries.

## Source map

The letters identify original experiment directories, each with its own import namespace. Follow the module imports from the examples to inspect the array contracts.

| ID | Example | Scope and adoption limits |
|---|---|---|
| G2 | [Small convex hulls](A/examples/fused.py) | Batches of 4–32 binary64 points. Read status before faces. Rank refers to stored coordinates. |
| C8 | [Oriented boxes](A/examples/plate.py) | Checks an especially thin plate against volume bounds. Support intervals do not guarantee coverage after rounding world corners. Some narrow rods remain loose. |
| C1 | [Shared-edge islands](B/examples/c1_min.py) | Stable labels for triangle faces. Compare hash, counting and full-width ID paths in [checks](B/checks/). Preserve geometric IDs across attribute seams. |
| G1 | [Exact kNN](C/examples/knn.py) | k=16, ordered by binary64 squared distance and original ID. True real-distance ties can differ. |
| G7 | [Rigid ICP](C/examples/icp.py) | Reuses G1. NumPy handles the small rigid solve. Use [checked input](C/checked_icp.py) before degenerate early exits. |
| G10 | [Depth fusion](C/examples/tsdf.py) | Integrates depth columns and compares weights, unknown cells and the truncated signed distance field. |
| C2 | [Heat geodesics](F/c2/example.py) | Preserve disconnected components. Inspect geometric error as well as algebraic residuals. The C++ query uses precomputed factors. |
| C5 | [Surface sampling](F/c5/example.py) | Checks area distribution and radius rejection against independent references. Use local coordinates for large offsets. |
| G8 | [Voxel grouping](F/g8/example.py) | Preserves stable members and inverse mapping. The [anchored example](F/anchored_example.py) shows the C5 to G8 handoff. |

## Evidence and limits

[Historical quality summary](quality.csv) reports 30 development and 12 held-out configurations per tool from the original synthetic study. The metrics column uses the original Chinese labels. Each tool had three sizes, regular and hard families, five development seeds (17, 43, 89, 149, 233) and two held-out seeds (379, 613). All 378 main configurations passed their stated checks. Extra stress cases have separate limits above.

Revision IDs refer to the original study. This branch extracts the relevant solvers, selected native comparison sources, inputs and compact checks. The replay driver replaces the original scheduler and omits historical logs, environment paths and benchmark infrastructure. It exercises a subset and does not regenerate the full study. The reference files are optional for downstream use. Some standalone C++ sources require GMP or AVX-512. The runner does not build the full set. No timings here qualify a production workload.
