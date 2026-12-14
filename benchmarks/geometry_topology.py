"""Host-only diagnostic latency, retained memory and high-valence stress cases."""

import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
from taichi_forge.geometry import SurfaceData, SurfaceTopology


def retained(*roots):
    """Approximate reachable Python + NumPy bytes, counting shared bases once."""
    seen = set()

    def visit(obj):
        if obj is None or id(obj) in seen:
            return 0
        seen.add(id(obj))
        size = sys.getsizeof(obj)
        if isinstance(obj, np.ndarray):
            size += visit(obj.base)
        elif isinstance(obj, (tuple, list)):
            size += sum(map(visit, obj))
        elif isinstance(obj, dict):
            size += sum(visit(k) + visit(v) for k, v in obj.items())
        elif hasattr(obj, "__dict__"):
            size += visit(vars(obj))
        return size

    return sum(map(visit, roots))


def sample(name):
    start = perf_counter_ns()
    if name.startswith("copies"):
        count = int(name.split("-")[1])
        t = np.tile([0, 1, 2], (count, 1))
        data = SurfaceData(np.eye(3), t, [[0.0, 0.0]], np.zeros_like(t), t)
    else:
        segments = int(name.split("-")[1])
        data = SurfaceData.sphere(1.0, segments, segments // 2 + 1)
    generated = perf_counter_ns()
    base = retained(data)
    begin = perf_counter_ns()
    topo = data.topology
    _ = topo.incidence, topo.fans
    associated = perf_counter_ns()
    facts = topo.diagnostics
    ready = perf_counter_ns()
    for _ in range(10000):
        cached = topo.diagnostics
    warm = perf_counter_ns()
    assert cached is facts
    first = topo.measure(data.positions)
    measured = perf_counter_ns()
    changed = data.positions.copy()
    changed[:, 2] *= 0.75
    v0 = perf_counter_ns()
    second = topo.measure(changed)
    v1 = perf_counter_ns()
    if name.startswith("copies"):
        assert len(topo.incidence.nonmanifold) == 3
        assert len(facts.duplicate_same) == len(data.triangles)
        assert facts.components[0].orientable is None
    else:
        assert facts.components[0].euler == 2
        np.testing.assert_allclose(second.signed_volumes, 0.75 * np.array(first.signed_volumes), rtol=1e-6)
    static_size = retained(data) - base

    # Exercise a real cut for the optional candidate, separate from the diagnostics.
    rows = data.render.rows
    positions = data.positions[rows[:, 0]]
    source = SurfaceTopology(len(rows), data.render.indices)
    c0 = perf_counter_ns()
    proposal = source.exact_f32(positions)
    c1 = perf_counter_ns()
    assert len(proposal.positions) == len(data.positions)
    size = retained(source, proposal) - retained(source)
    c2 = perf_counter_ns()
    changes = proposal.changes
    c3 = perf_counter_ns()
    assert not changes.new_zero.size
    return dict(
        faces=len(data.triangles),
        max_incidence=int(np.diff(topo.incidence.edge_corners[0]).max()),
        generate_ms=(generated - start) * 1e-6,
        associations_ms=(associated - begin) * 1e-6,
        first_ms=(ready - begin) * 1e-6,
        added_ms=(ready - associated) * 1e-6,
        cache_ns=(warm - ready) / 10000,
        measure_ms=(measured - warm) * 1e-6,
        remeasure_ms=(v1 - v0) * 1e-6,
        candidate_ms=(c1 - c0) * 1e-6,
        effects_ms=(c3 - c2) * 1e-6,
        input_bytes=base,
        static_bytes=static_size,
        candidate_bytes=size,
        with_effects_bytes=retained(proposal, source) - retained(source),
        render_rows=len(rows),
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    results = {}
    for name in ("sphere-32", "sphere-256", "copies-8192", "copies-65536"):
        print(name, flush=True)
        results[name] = sample(name)
        path.write_text(json.dumps(results, indent=2))
        print(results[name], flush=True)
