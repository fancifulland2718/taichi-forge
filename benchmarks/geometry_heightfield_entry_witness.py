"""python -m benchmarks.geometry_heightfield_entry_witness cpu|cuda|vulkan [repetitions]"""

import sys
from collections import Counter
from time import perf_counter

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._terrain.heightfield import Heightfield
from taichi_forge.geometry._terrain.heightfield_entry import entries
from taichi_forge.geometry._terrain.heightfield_entry_witness import contacts
from taichi_forge.geometry._terrain.heightfield_screen import Screen
from taichi_forge.geometry._terrain.heightfield_witness import FINE, STANDARD
from taichi_forge.geometry._terrain.heightfield_witness import contacts as static

from benchmarks.geometry_heightfield_threshold import examples
from benchmarks.geometry_ray_precision import identity


def measure(field, q, offset, n):
    screen = Screen(field)

    def query(kind):
        start = perf_counter()
        if kind in ("standard", "fine"):
            out = contacts(
                field, q, offset, limits=STANDARD if kind == "standard" else FINE
            ).check()
        else:
            out = entries(field, q, offset).check()
            if kind == "upper":
                ids = [k for k, z in enumerate(out.hits) if z.state == 1]
                t = np.array([out.hits[k].upper for k in ids])
                a = q[ids, :3].astype(float)
                p = a + t[:, None] * (q[ids, 3:6] - a)
                rows = np.column_stack((p, q[ids, 6])).astype("f")
                out = static(screen, rows, offset, limits=FINE).check()
        ti.sync()
        return (perf_counter() - start) * 1000, out

    modes = ("time", "standard", "fine", "upper")
    cold = {key: query(key)[0] for key in modes}
    times = {key: [] for key in modes}
    last = {}
    for k in range(n):
        for mode in modes[k % 4 :] + modes[: k % 4]:
            ms, out = query(mode)
            times[mode].append(ms)
            last[mode] = out
    for name in modes:
        print(
            name,
            round(cold[name], 3),
            np.percentile(times[name], [50, 99]).round(3).tolist(),
        )
    for name in ("standard", "fine"):
        items = last[name].witnesses
        assert last[name].decisions.hits == last["time"].hits
        print(
            name,
            Counter(w.status for w in items),
            Counter(w.motion for w in items),
            sum(bool(w.support) for w in items),
            np.percentile([w.visits for w in items], [50, 99, 100]),
            "reviews",
            len(last[name].decisions.reviewed_ids),
        )
    upper = last["upper"]
    print(
        "upper eligible / usable / reviewed",
        len(upper.ids),
        sum(upper.usable),
        sum(upper.reviewed),
        flush=True,
    )


if __name__ == "__main__":
    arch = getattr(ti, sys.argv[1])
    ti.init(arch=arch, fast_math=False, offline_cache=False, enable_fallback=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    for name, h, x, y, q in examples():
        f = Heightfield(h, x, y)
        ti.sync()
        for offset in (0.0, 0.01):
            print(name, offset, flush=True)
            measure(f, q, offset, int(sys.argv[2]) if len(sys.argv) > 2 else 15)
