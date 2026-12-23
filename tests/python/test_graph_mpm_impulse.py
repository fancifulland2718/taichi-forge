"""Isolate the last grid reads from variation between independent P2G scatters."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def impulse_bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import graph_mpm_impulse_bench

    return graph_mpm_impulse_bench


def test_affine_outlier_fails_even_when_the_public_rerun_has_one(monkeypatch):
    bench = impulse_bench(monkeypatch)
    ref = np.ones((4096, 2, 2), np.float32)
    ref[0, 0, 0] = 0
    result = ref + np.float32(2e-4)
    result[0, 0, 0] = 0.000425
    assert np.linalg.norm(result - ref) / np.linalg.norm(ref) < 1e-3
    assert np.max(np.abs(result - ref)) < 0.005
    count = bench.affine_mismatches(result, ref)
    assert count == 1
    with pytest.raises(AssertionError, match="single.*repeat"):
        bench.check_affine_rows({"single": {"C_mismatches": count}, "repeat": {"C_mismatches": count}})
    result[0, 0, 0] = 0.00009
    bench.check_affine_rows({"single": {"C_mismatches": bench.affine_mismatches(result, ref)}})


@pytest.mark.parametrize("reader,skipped", [(None, 3), ("before", 2), ("after", 2), ("delta", 0)])
@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_mpm_readers_from_the_same_grid(monkeypatch, reader, skipped):
    bench = impulse_bench(monkeypatch)
    options = SimpleNamespace(particles=4096, reader=reader)
    steps = 25
    kernels = bench._make_kernels(ti, options.particles, 128)
    init, clear, p2g, update, g2p, _, _ = kernels
    x, v, C, J, velocity, mass = bench._make_arrays(ti, options.particles, 128)[:6]
    init(x, v, C, J)
    clear(velocity, mass)
    graph, bound, data = bench.build(options, kernels, "single", steps, grid_ready=True)
    try:
        for i in range(steps):
            # Share only the two grid inputs. Particle states evolve separately.
            p2g(x, v, C, J, velocity, mass)
            weights = mass.to_numpy()
            momentum = velocity.to_numpy()
            data["mass"].from_numpy(weights)
            data["velocity"].from_numpy(momentum)
            total = weights.sum(dtype=np.float64)
            before = momentum[weights > 0, 1].sum(dtype=np.float64)
            update(velocity, mass)
            g2p(x, v, C, J, velocity)
            after = (velocity.to_numpy()[..., 1] * weights).sum(dtype=np.float64)
            delta = (after - before) / total
            clear(velocity, mass)

            sample = i in (0, 7, 16, 24)
            if sample:
                assert graph.request_observation()
            graph.submit(bound, observations="requested").wait()
            omitted = sum(s.get("snapshot_producer_skips", 0) for s in graph._graph_stats if isinstance(s, dict))
            assert omitted == (0 if sample else skipped)
            assert data["step"][None] == i + 1
            for key, ref in (("x", x), ("v", v), ("C", C), ("J", J)):
                actual = data[key].to_numpy()
                assert np.isfinite(actual).all()
                np.testing.assert_allclose(actual, ref.to_numpy(), rtol=2e-4 if key == "C" else 0, atol=1e-4)
            assert not data["mass"].to_numpy().any()
            assert not data["velocity"].to_numpy().any()
            if reader:
                value = data["trace"].to_numpy()[i]
                expected = {"before": before, "after": after, "delta": delta}[reader]
                np.testing.assert_allclose(value, expected, rtol=2e-4, atol=2e-5)
            packet = graph.poll_observations()
            if not sample:
                assert packet is None
                continue
            old, new = packet.values["entry"], packet.values["exit"]
            assert old["step"] == new["step"] == i + 1
            np.testing.assert_allclose([old["total"], new["total"]], total, rtol=2e-4)
            np.testing.assert_allclose([old["before"], new["after"], new["delta"]],
                                       [before, after, delta], rtol=2e-4, atol=2e-5)
            if reader:
                assert value == (old if reader == "before" else new)[reader]
    finally:
        graph.close()
