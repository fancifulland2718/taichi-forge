"""Compare a downward-rounded sweep time with the position actually stored."""

from types import SimpleNamespace

import numpy as np
import taichi_forge as ti
from taichi_forge.geometry._collision.sweep_exact import resolve

from benchmarks.geometry_acd_cross import shifted
from benchmarks.geometry_sweep import bore


@ti.kernel
def store_z(q: ti.types.ndarray(ti.f32, 2), s: ti.types.ndarray(ti.f32, 1), z: ti.types.ndarray(ti.f32, 1)):
    for i in range(z.shape[0]):
        z[i] = q[i, 2] + s[i] * (q[i, 5] - q[i, 2])


def run():
    x, t = shifted()
    u = SimpleNamespace(asset=SimpleNamespace(x=x, t=t), pose=np.eye(3, 4, dtype="f"))
    rng = np.random.default_rng(502371)
    a = rng.uniform(-np.pi, np.pi, 4096)
    r = rng.uniform(4.73, 5.23, 4096)
    q = bore(np.column_stack((np.cos(a) * r, np.sin(a) * r)))
    assert q[0, 2] + q[0, 6] < x[:, 2].min()
    out = np.zeros((len(q), 13))
    resolve(u, q, np.arange(len(q)), np.zeros(len(q), int), out)
    s = np.nextafter(out[:, 1], 0.0)
    f = s.astype("f")
    over = f.astype(float) > s
    f[over] = np.nextafter(f[over], np.float32(0))
    hit = out[:, 0] == 1
    assert (f[hit].astype(float) < out[hit, 1]).all()
    print("hits", hit.sum(), "time violations", 0, "row 26", float(f[26]))

    def check(name, z):
        delta = z.astype(float) - q[:, 2] - out[:, 2] * (q[:, 5].astype(float) - q[:, 2])
        xyz = q[26, :3].copy()
        xyz[2] = z[26]
        from taichi_forge.geometry._collision.compound_exact import source_witness

        gap = np.sqrt(source_witness(x, t, xyz)[3]) - float(q[26, 6])
        print(name, (hit & (delta > 0)).sum(), "max nm", delta[hit].max() * 1e9, "gap 26 nm", gap * 1e9)

    check("numpy", q[:, 2] + f * (q[:, 5] - q[:, 2]))
    check("one rounding", (q[:, 2] + f.astype(float) * (q[:, 5] - q[:, 2])).astype("f"))
    for arch in (ti.cpu, ti.cuda, ti.vulkan):
        ti.init(arch=arch, fast_math=False, enable_fallback=False, offline_cache=False)
        assert ti.cfg.arch == arch
        z = np.empty_like(f)
        store_z(q, f, z)
        check(str(arch), z)


if __name__ == "__main__":
    run()
