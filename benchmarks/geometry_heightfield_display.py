"""Host comparison with first sphere entries on the source height graph."""

from collections import Counter
from fractions import Fraction as F

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._core.integer import _ints, _sub, _units
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_display import display
from taichi_forge.geometry._terrain.heightfield_entry_witness import contacts
from taichi_forge.geometry._terrain.heightfield_witness import FINE
from taichi_forge.geometry._collision.sweep_exact import _features

from benchmarks.geometry_heightfield_threshold import examples


def compare(field, mesh, rows, offset, truth):
    unit = max(field.unit, _units(rows), _units(mesh.vertices), F(offset).denominator)
    nodes = _ints(mesh.vertices, unit)
    xyz = mesh.vertices[mesh.triangles].astype(float)
    low, high = xyz.min(axis=1), xyz.max(axis=1)
    faces = mesh.triangles.tolist()
    table = Counter()
    errors = []
    refs = {w.row: w for w in truth.witnesses}
    for k, row in enumerate(rows.astype(float)):
        a, b = row[:3], row[3:6]
        p, q = _ints(row[:6].reshape(2, 3), unit)
        v = _sub(q, p)
        radius = F(row[6]) + F(offset)
        ticks = int(radius * unit)
        # Broad phase only for these meter-scale fixtures. Keep ambiguous
        # support tests. Integer feature domains decide all retained faces.
        r = float(radius) + 1e-12
        ids = np.flatnonzero(
            ((low <= np.maximum(a, b) + r) & (high >= np.minimum(a, b) - r)).all(axis=1)
        )
        d = b - a
        mid = xyz[ids].mean(axis=1)
        axis = mid - a - np.clip((mid - a) @ d / (d @ d), 0, 1)[:, None] * d
        gap = np.einsum("fij,fj->fi", xyz[ids] - a, axis).min(axis=1) - np.maximum(
            axis @ d, 0
        )
        best = None
        for f in ids[gap <= r * np.linalg.norm(axis, axis=1) + 1.0e-12]:
            tri = tuple(nodes[i] for i in faces[f])
            for span, w in _features(p, v, ticks, tri):
                if best is None or span[1] < best[0][1]:
                    best = span, f, w
            if best is not None and best[0][1] == 0:
                break
        state = 0 if best is None else (2 if best[0][1] == 0 else 1)
        orig = truth.decisions.hits[k].state
        table[orig, state] += 1
        if orig == state == 1:
            span, f, w = best
            t = float(sum(span) / 2)
            point = np.array(w, float) @ xyz[f]
            direction = a + t * d - point
            direction /= np.linalg.norm(direction)
            ref = refs[k]
            angle = np.degrees(
                np.arctan2(
                    np.linalg.norm(np.cross(direction, ref.axis)), direction @ ref.axis
                )
            )
            errors.append([1000 * np.linalg.norm(point - ref.point), angle])
    return (
        dict(sorted(table.items())),
        np.percentile(errors, [50, 100], axis=0).round(6).tolist(),
    )


def variants(name):
    yield "base", {}
    if name == "twisted":
        yield "n16", dict(divisions=16)
    for tol in (0.001, 0.00025):
        for local in (False, True):
            yield ("local" if local else "uniform") + str(tol), dict(
                tolerance=tol, local=local
            )


if __name__ == "__main__":
    ti.init(arch=ti.cpu, enable_fallback=False, fast_math=False)
    for name, h, x, y, q in examples():
        field = Heightfield(h, x, y)
        refs = {m: contacts(field, q, m, limits=FINE).check() for m in (0.0, 0.01)}
        for label, options in variants(name):
            mesh = display(field, **options)
            print(
                name,
                label,
                len(mesh.triangles),
                mesh.transitions,
                mesh.error,
                flush=True,
            )
            for m, truth in refs.items():
                print("offset", m, *compare(field, mesh, q, m, truth), flush=True)
