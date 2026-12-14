"""Offline pressure-support checks. SciPy is used only by this reference."""

import argparse
import tracemalloc
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter

import numpy as np
import taichi_forge as ti
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from taichi_forge.geometry._collision.compound import Compound
from taichi_forge.geometry._collision.directional import directional
from taichi_forge.geometry._differential.normal_load import normal_map

from benchmarks.geometry_directional import pad, ramp
from benchmarks.geometry_ray_precision import identity


@dataclass
class Certificate:
    status: str
    axis: object = None
    gap: float = 0.0
    amounts: object = None
    bounds: object = None
    extremes: object = None


def support(maps, totals, axis):
    return sum(j * max(axis @ m.columns[3:]) for m, j in zip(maps, totals))


def _axes(maps):
    # Facets of a Minkowski sum of planar polygons come from a face
    # or two nonparallel edges. Also test the in-plane edge normals for
    # the lower-dimensional (parallel manifold) case.
    edges = []
    for m in maps:
        n = m.direction
        yield n
        u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        xy = m.columns[3:].T @ np.array([u, v]).T
        hull = ConvexHull(xy)
        p = m.columns[3:, hull.vertices].T
        e = np.roll(p, 1, axis=0) - p
        e /= np.linalg.norm(e, axis=1)[:, None]
        yield from np.cross(e, n)
        edges.append(e)
    for a, b in combinations(edges, 2):
        yield from np.cross(a[:, None], b).reshape(-1, 3)


def _separate(maps, j, t):
    axes = np.array(list(_axes(maps)))
    norm = np.linalg.norm(axes, axis=1)
    axes = axes[norm > 1.0e-12] / norm[norm > 1.0e-12, None]
    axes = np.vstack([axes, -axes])
    excess = axes @ t
    for m, w in zip(maps, j):
        excess -= w * np.max(axes @ m.columns[3:], axis=1)
    axis = axes[np.argmax(excess)]
    return axis, axis @ t - support(maps, j, axis)


def _program(maps, j, t, length, values):
    # Variables are fractions *per manifold*. Never let a small group's
    # mass constraint disappear behind the largest impulse scale.
    scale = sum(j) * length
    sizes = [m.columns.shape[1] for m in maps]
    matrix = np.vstack(
        [np.repeat(np.eye(len(j)), sizes, axis=1), np.hstack([w * m.columns[3:] / scale for m, w in zip(maps, j)])]
    )
    rhs = np.r_[np.ones(len(j)), t / scale]
    costs = np.concatenate([v * w / sum(j) for v, w in zip(values, j)])
    answers = []
    for sign in (1.0, -1.0):
        c = sign * costs
        opt = linprog(
            c,
            A_eq=matrix,
            b_eq=rhs,
            bounds=(0, None),
            method="highs",
            options={"dual_feasibility_tolerance": 1.0e-10, "primal_feasibility_tolerance": 1.0e-10},
        )
        if not opt.success:
            return Certificate("unknown")
        x = opt.x
        dual = opt.eqlin.marginals
        # Verify nonnegativity, every equality, reduced costs and dual gap.
        checks = np.r_[np.abs(matrix @ x - rhs), matrix.T @ dual - c, abs(c @ x - dual @ rhs)]
        if x.min() < 0 or not np.isfinite(checks).all() or max(checks) > 5.0e-10:
            return Certificate("unknown")
        loads = tuple(w * f for w, f in zip(j, np.split(x, np.cumsum(sizes)[:-1])))
        answers.append((float(costs @ x * sum(j)), loads))
    return Certificate(
        "feasible", amounts=answers[0][1], bounds=tuple(k[0] for k in answers), extremes=tuple(k[1] for k in answers)
    )


def solve(maps, totals, target, length, values=None):
    """Fixed group masses imply the force. target is B's angular impulse.
    Only use maps of one body pair at one time, about a common origin.
    Bounds always refer to the supplied columns, including any optimistic ones.
    """
    from scipy.spatial import QhullError

    j = np.asarray(totals, float)
    t = np.asarray(target, float)
    if (
        not maps
        or j.shape != (len(maps),)
        or t.shape != (3,)
        or not np.isfinite(np.r_[j, t, length]).all()
        or length <= 0
        or (j <= 0).any()
    ):
        raise ValueError("expected positive active group totals, length and a finite moment")
    if not all(np.array_equal(m.origin, maps[0].origin) for m in maps):
        raise ValueError("common moment origin required")
    if any(m.status not in ("ok", "partial") or not len(m.vertex) for m in maps):
        return Certificate("unknown")
    if values is None:
        values = [np.zeros(len(m.vertex)) for m in maps]
    if len(values) != len(maps) or any(np.shape(v) != (len(m.vertex),) for v, m in zip(values, maps)):
        raise ValueError("one virtual work coefficient per column")
    scale = sum(j) * length
    try:
        axis, gap = _separate(maps, j, t)
    except QhullError:
        return Certificate("unknown")
    if gap > scale * 1.0e-11:
        # Second independent optimization for a separating linear functional.
        # Recompute its support on the original points before accepting.
        obj = np.r_[-t / scale, np.ones(len(j))]
        rows = np.vstack(
            [
                np.column_stack([m.columns[3:].T * w / scale, -np.tile(np.eye(len(j))[i], (len(m.vertex), 1))])
                for i, (m, w) in enumerate(zip(maps, j))
            ]
        )
        proof = linprog(
            obj,
            A_ub=rows,
            b_ub=np.zeros(len(rows)),
            bounds=[(-1, 1)] * 3 + [(None, None)] * len(j),
            options={"dual_feasibility_tolerance": 1.0e-10, "primal_feasibility_tolerance": 1.0e-10},
        )
        if proof.success:
            d = proof.x[:3]
            if d @ t - support(maps, j, d) > scale * 1.0e-11:
                return Certificate("separated", axis, gap)
        return Certificate("unknown")
    if gap > scale * 1.0e-14:
        return Certificate("unknown")
    return _program(maps, j, t, length, values)


def classify(inner, outer):
    """Only for closed positive-area pieces. Empty maps remain unknown."""
    if inner.status == "feasible":
        return "feasible"
    if outer.status == "separated":
        return "separated"
    return "unknown"


def backcheck(maps, amounts, j, target, length):
    force = sum(m.direction * w for m, w in zip(maps, j))
    errs = []
    for side, sign in (("a", -1), ("b", 1)):
        f = np.zeros(3)
        tau = np.zeros(3)
        for m, w, total in zip(maps, amounts, j):
            assert w.min() >= 0
            errs.append(abs(w.sum() / total - 1))
            v = sign * w[:, None] * m.direction
            f += v.sum(0)
            tau += np.cross(getattr(m, side).world - m.origin, v).sum(0)
        errs.extend(
            [np.linalg.norm(f - sign * force) / sum(j), np.linalg.norm(tau - sign * target) / (sum(j) * length)]
        )
    assert max(errs) < 2.0e-9
    return max(errs)


def locate(m, point):
    """Represent one interior point using vertices of one fragment only."""
    for fragment in np.unique(m.fragment):
        ids = np.flatnonzero(m.fragment == fragment)
        for k in range(1, len(ids) - 1):
            tri = ids[[0, k, k + 1]]
            p = m.a.world[tri, :2]
            w = np.linalg.solve(np.vstack([p.T, np.ones(3)]), [*point, 1.0])
            if min(w) >= 0:
                x = np.zeros(len(m.vertex))
                x[tri] = w
                return x
    return None


def slot():
    pieces = [pad(-900, -128), pad(128, 900)]
    a = Compound(pieces, 1)
    b = Compound([ramp()], 1)
    origin = np.array([13.0, -71.0, 19.0])

    def build():
        return directional(a, b, [0, 0, 1])

    r = build()

    def create():
        return normal_map(r, origin)

    m = create()

    # All triangles of one bank lie on one side of the kink, so the
    # sampled scalar field is exactly piecewise linear on the input mesh.
    def vertices(k):
        _, block, face = k
        part = pieces[block]
        return part.vertices[part.triangles[face]].astype(float)

    keys = {m.a.key(i) for i in range(len(m.vertex))}
    field = {k: abs(vertices(k)[:, 0]) / 256 for k in keys}
    v = m.a.gather(field)

    def check(x):
        return solve([m], [1], np.cross([x, 0, 0] - origin, m.direction), 1024, [v])

    for half in (64.0, 192.0, 224.0):
        pair = [locate(m, (x, 0.0)) for x in (-half, half)]
        if half == 64:
            assert pair == [None, None]
            print("void targets, original work", half, half / 256)
        else:
            amounts = (pair[0] + pair[1]) / 2
            backcheck([m], [amounts], [1], np.cross(-origin, m.direction), 1024)
            assert abs(amounts @ v - half / 256) < 1.0e-12
            print("bank targets, work", half, amounts @ v)
    hit = check(0)
    assert hit.status == "feasible"
    np.testing.assert_allclose(hit.bounds, [0.5, 1.5], atol=1.0e-12, rtol=0)
    print("work", hit.bounds)
    for w, loads in zip(hit.bounds, hit.extremes):
        impulses = loads[0]
        table, _ = m.apply(impulses)
        work = -sum(field[k] @ f[:, 2] for k, f in table.items())
        assert abs(work - w) < 1.0e-12
        backcheck([m], loads, [1], np.cross(-origin, m.direction), 1024)
        print(
            "x, mass",
            [
                (x, impulses[m.a.world[:, 0] == x].sum())
                for x in np.unique(m.a.world[:, 0])
                if impulses[m.a.world[:, 0] == x].sum() > 0
            ],
        )
    for x in [
        256.0,
        float(np.nextafter(np.float32(256), np.float32(0))),
        float(np.nextafter(np.float32(256), np.float32(300))),
        257.0,
    ]:
        h = check(x)
        assert h.status == ("separated" if x > 256 else "feasible")
        print(x, h.status, h.axis, h.gap)

    def update_and_check():
        b.update(np.eye(3, 4, dtype="f")[None])
        mapped = normal_map(build(), origin)
        answer = solve([mapped], [1], np.cross(-origin, m.direction), 1024, [mapped.a.gather(field)])
        return mapped.apply(answer.amounts[0])

    return build, create, lambda: check(0), lambda: m.apply(hit.amounts[0]), update_and_check


def measure(arch, reps):
    ti.init(arch=arch, fast_math=False, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    for label, fn in zip(("clip", "map", "solve", "scatter", "update+clip+map+solve+scatter"), slot()):
        tracemalloc.start()
        v = fn()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        del v
        samples = []
        for i in range(reps + 2):
            ti.sync()
            start = perf_counter()
            fn()
            ti.sync()
            samples.append((perf_counter() - start) * 1.0e3)
        print(label, peak, reps, np.percentile(samples[2:], [50, 99]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    p.add_argument("--reps", type=int, default=32)
    args = p.parse_args()
    measure(getattr(ti, args.arch), args.reps)
