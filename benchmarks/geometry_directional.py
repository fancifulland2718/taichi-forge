"""Current-pose audit. Run python -m benchmarks.geometry_directional cpu."""

import argparse
import tracemalloc
from fractions import Fraction as F
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._collision.compound import Compound
from taichi_forge.geometry._collision.directional import directional

from benchmarks.geometry_convex_pairs import identity_maps, prism
from benchmarks.geometry_ray_precision import identity


def pad(l, r):
    p = prism([(l, -900), (r, -900), (r, 900), (l, 900)], 800)
    p.vertices[:, 2] -= 800
    return p


def ramp():
    p = prism([(-768, -768), (768, -768), (768, 768), (-768, 768)], 767)
    p.vertices[:4, 2] = p.vertices[:4, 0] / 128 - 2
    p.vertices[4:, 2] = 1534
    return p


def sections(spans, margin, linear):
    # Independent vertical sections, integrating the stored dyadic ramp.
    # The pressure test uses only the nonpositive gap part.
    total = first = F(0)
    for l, r in spans:
        l = max(l, -768)
        r = min(r, 768, 128 * (2 + (0 if linear else margin)))
        if l >= r:
            continue
        w, b = (F(-1, 128), 2) if linear else (F(0), 1)
        total += 1536 * (b * (r - l) + w * (r * r - l * l) / 2)
        first += 1536 * (F(b * (r * r - l * l), 2) + w * (r**3 - l**3) / 3)
    return float(total), float(first)


def audit(result, parts, spans, m, linear):
    assert result.status == "ok"
    force, moment = sections(spans, m, linear)
    anchor = np.array([19.0, -21.0, 83.0])
    velocity = np.array([3.0, -17.0, 11.0])
    omega = np.array([0.125, 0.25, -0.5])
    gains = []
    for side, sign in (("a", -1), ("b", 1)):
        blocks = parts if side == "a" else [ramp()]
        # A face-corner array per block. Duplicate slots are intentional.
        loads = [np.zeros(p.triangles.shape) for p in blocks]
        surface = 0.0
        for cell in result.fragments:
            v = getattr(cell, side)
            xyz = blocks[v.block].vertices[blocks[v.block].triangles[v.triangle]].astype(float)
            np.testing.assert_allclose(v.weights @ xyz, v.world, atol=1.0e-11, rtol=0)
            np.testing.assert_allclose(cell.gap, cell.a.world[:, 0] / 128 - 2, atol=1.0e-12)
            for j in range(1, len(cell.xy) - 1):
                ids = [0, j, j + 1]
                p, q, r = cell.xy[ids]
                area = np.linalg.det(np.stack([q - p, r - p])) / 2
                a, b, c = v.world[ids]
                surface += np.linalg.norm(np.cross(b - a, c - a)) / 2
                # Linear pressure times a linear basis integrates exactly
                # with the consistent triangle mass matrix.
                weight = -cell.gap[ids] if linear else np.ones(3)
                impulse = area * (weight.sum() + weight) / 12
                loads[v.block][v.triangle] += sign * impulse @ v.weights[ids]
        expected = sections(spans, m, False)[0] * (np.hypot(1, 1 / 128) if side == "b" else 1)
        np.testing.assert_allclose(surface, expected, rtol=1.0e-13)
        x = np.vstack([v.vertices[v.triangles].reshape(-1, 3) for v in blocks]).astype(float)
        f = np.concatenate([v.ravel() for v in loads])[:, None] * np.array([0.0, 0.0, 1.0])
        ref = sign * force * np.array([0.0, 0.0, 1.0])
        tau = np.cross([moment / force, 0.0, 0.0] - anchor, ref)
        power = (f * (velocity + np.cross(omega, x - anchor))).sum()
        want = np.r_[ref, tau, velocity @ ref + omega @ tau]
        got = np.r_[f.sum(0), np.cross(x - anchor, f).sum(0), power]
        residual = np.max(abs(got - want) / np.array([force] * 3 + [force * 1024] * 4))
        assert residual < 1.0e-13
        gains.append(residual)
    print("margin, linear, total, first moment, center, residual", m, linear, force, moment, moment / force, max(gains))


def run(n):
    b = Compound([ramp()], 1)
    for spans in [[(-900, 900)], [(-900, -128), (128, 900)], [(-900, 0), (0, 900)]]:
        parts = [pad(*s) for s in spans]
        a = Compound(parts, 1)
        print("base", spans)
        for m in (0, 2):
            r = directional(a, b, [0, 0, 1], margin=m)
            audit(r, parts, spans, m, False)
            if m == 0:
                audit(r, parts, spans, m, True)
                if len(spans) == 2 and spans[0][1] < 0:
                    corners = np.vstack([v.a.world for v in r.fragments])
                    assert np.min(abs(corners[:, 0])) == 128
                    assert any(np.all(-p == corners, axis=1).any() for p in corners)
    # One compound pair, eight independently translated poses of the ramp.
    p = identity_maps(8)
    p[:, 2, 3] = np.arange(-4, 4)

    def build():
        return Compound(parts, 1), Compound([ramp()], 1, p)

    a, b = build()

    def batch():
        return [directional(a, b, [0, 0, 1], instances=(0, i)) for i in range(len(p))]

    rows = batch()
    assert all(v.status == "ok" for v in rows)
    print(
        "poses, device payload, candidates, work, fragments",
        len(p),
        a.payload_bytes + b.payload_bytes,
        sum(v.candidates for v in rows),
        sum(v.work for v in rows),
        sum(len(v.fragments) for v in rows),
    )
    for label, fn in [
        ("build", build),
        ("update", lambda: b.update(p)),
        ("batch", batch),
        ("update+batch", lambda: (b.update(p), batch())),
    ]:
        tracemalloc.start()
        held = fn()
        ti.sync()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        del held
        times = []
        for _ in range(n + 2):
            ti.sync()
            start = perf_counter()
            fn()
            ti.sync()
            times.append(1.0e3 * (perf_counter() - start))
        print(label, "peak B, n, ms p50/p99", peak, n, np.percentile(times[2:], [50, 99]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=["cpu", "cuda", "vulkan"])
    parser.add_argument("--reps", type=int, default=32)
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    run(args.reps)
