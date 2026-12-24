from pathlib import Path
from runpy import run_path
import numpy as np
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_corner_graph():
    build = run_path(str(Path(ti.__file__).parent / "examples/features/corner_contact.py"))["build"]
    data, attrs, force, out, jit, replay = build()
    a, b = [ti.Vector.ndarray(3, ti.f32, len(data.positions)) for _ in range(2)]
    a.from_numpy(data.positions)
    original = None
    for x, slope in [(a, 0.0), (b, 0.25), (b, -0.4), (a, 0.0)]:
        p = data.positions.copy()
        p[:, 2] += slope * p[:, 0]
        x.from_numpy(p)
        replay(x)
        got = out.to_numpy()
        np.testing.assert_allclose(force.to_numpy().sum(0), [0, 0, -2], atol=1e-6)
        assert got[0, 0] == -1 and got[1, 0] >= 0 and got[1, 6] == int(slope >= 0)
        np.testing.assert_allclose(got[1, 3:6], np.array([-slope, 0, 1]) / np.hypot(1, slope), atol=1e-6)
        if original is None:
            original = got.copy()
            attrs.uv.from_numpy(data.uv + 0.125)
        else:
            np.testing.assert_allclose(got[1, 1:3], original[1, 1:3] + 0.125, atol=1e-6)
        jit(x)
        if slope:
            np.testing.assert_allclose(out.to_numpy(), got, atol=1e-6)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_corner_aot(tmp_path):
    from tests.python.aot.graphics.aot_optix_probe import read, write

    @ti.kernel
    def gather(u: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        for i in y:
            slots = ti.math.ivec3(2, 0, 1)
            y[i] = ti.geometry.interpolate_corners(slots, ti.math.vec3(0.25, 0.625, 0.125), u)

    graph = ti.graph.GraphBuilder()
    graph.dispatch(gather, *[ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.f32, ndim=1) for k in ("u", "y")])
    module = ti.aot.Module(artifact_format={ti.cuda: "ptx", ti.cpu: "bc"}.get(ti.cfg.arch))
    module.add_execution_plan("step", graph.compile())
    path = str(tmp_path / "gather.tcm")
    module.archive(path)
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as loaded:
        u, y = runtime.ndarray("f32", 3), runtime.ndarray("f32", 1)
        with loaded.prepare_execution("step", dict(u=u, y=y)) as step:
            for x in (1.0, 2.0):
                write(u, [x, 0.0, 1.0])
                step()
                np.testing.assert_allclose(read(y), [0.625 * x + 0.25], atol=1e-6)
