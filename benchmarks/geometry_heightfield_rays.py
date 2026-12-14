"""Run with python -m benchmarks.geometry_heightfield_rays cpu (or cuda, vulkan)."""

import argparse
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_rays import first

from benchmarks.geometry_heightfield_ray_reference import reference
from benchmarks.geometry_ray_precision import identity


def examples():
    # Checkerboard curvature and a tilted ripple. Mix ordinary crossings
    # with long horizontal chords, reverse intervals and grid-line ownership.
    y, x = np.mgrid[-1:1:18j, -1:1:23j]
    h = (
        0.24 * np.sin(11 * x) * np.cos(9 * y)
        + 0.11 * x
        + 0.07 * (-1) ** np.indices(x.shape).sum(axis=0)
    )
    field = Heightfield(h.astype("f"), (-2, 1), (-1, 2))
    rng = np.random.default_rng(54091)
    xy = rng.uniform([-2.7, -1.7], [1.7, 2.7], (1024, 2))
    d = np.column_stack((xy - [-3, -2], np.full(len(xy), -1.2)))
    q = np.column_stack(
        (
            np.tile([-3, -2, 1.2], (len(xy), 1)),
            d,
            np.zeros(len(xy)),
            np.full(len(xy), 2),
        )
    ).astype("f")
    q[::4, 2] = 0
    q[::4, 5] = 0
    q[1::4, 3:6] *= -1
    q[1::4, 6:] = [-2, 0]
    yield "oblique", field, q
    knots = field.vertices[::5]
    vertical = np.tile([0, 0, 2, 0, 0, -2, 0, 2], (len(knots), 1)).astype("f")
    vertical[:, :2] = knots[:, :2]
    yield "knots", field, vertical
    saddle = Heightfield(np.array([[2, -4], [-1, 2]], "f"), (0, 1), (0, 1))
    q = np.array(
        [[0, 1, z, 1, -1, 0, 0, 1] for z in (2**-54, 0, -(2**-54), -0.25)], "f"
    )
    yield "saddle", saddle, q


def check(field, q, out):
    expected = reference(field, q)
    for key in ("kind", "start_side", "cell"):
        np.testing.assert_array_equal(out[key], expected[key])
    for key in ("t", "weights", "point"):
        np.testing.assert_allclose(out[key], expected[key], atol=1e-10, rtol=0)
    normals = out["normal"].copy()
    for k, patches in out["incident"].items():
        normals[k] = patches[tuple(out["cell"][k])]
    np.testing.assert_allclose(normals, expected["normal"], atol=1e-10, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, fast_math=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    for name, field, q in examples():
        out = first(field, q).check()
        check(field, q, out)
        unresolved = first(field, q, review=0).check()["kind"] == "unknown"
        np.testing.assert_array_equal(np.flatnonzero(unresolved), out["reviewed"])
        samples = []
        for _ in range(31):
            start = perf_counter()
            first(field, q).check()
            ti.sync()
            samples.append((perf_counter() - start) * 1000)
        print(
            name,
            len(q),
            "rays",
            np.unique(out["kind"], return_counts=True),
            "device cells",
            out["visits"].sum(),
            "reviews",
            len(out["reviewed"]),
            "host cells",
            out["host_visits"].sum(),
            "warm ms p50/p99",
            np.percentile(samples, [50, 99]),
        )


if __name__ == "__main__":
    main()
