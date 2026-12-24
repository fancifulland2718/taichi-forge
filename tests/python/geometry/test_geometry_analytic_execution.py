import numpy as np
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_dynamic_graph():
    from pathlib import Path
    from runpy import run_path

    # Load as a script so this test does not attach examples to the public namespace.
    build = run_path(str(Path(ti.__file__).parent / "examples/features/analytic_contact.py"))["build"]

    jit, replay, clock, y = build(64)
    for _ in range(22):
        jit()
    expected = y.to_numpy()
    clock.fill(0)
    for _ in range(22):
        replay()
    assert clock.to_numpy()[0] == 22
    np.testing.assert_allclose(y.to_numpy(), expected, atol=1e-6)
    np.testing.assert_allclose(expected[:, 0], expected[:, 1], atol=1e-6)
    assert set(expected[:, 2]) == {0, 1}
    assert np.isfinite(expected[:, 3]).any()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_local_queries_aot(tmp_path):
    from tests.python.aot.graphics.aot_optix_probe import read, write

    @ti.kernel
    def surface(x: ti.types.ndarray(ti.f32, 1), y: ti.types.ndarray(ti.f32, 1)):
        for i in x:
            p = ti.math.vec3(x[i], 0.0, 0.0)
            h = ti.geometry.ray_capsule(p, ti.math.vec3(-2, 0, 0), 0.5, 1.0, 0.0, 5.0)
            y[i] = ti.geometry.sdf_box(p, ti.math.vec3(0.25)) + h.t

    b = ti.graph.GraphBuilder()
    b.dispatch(surface, *[ti.graph.Arg(ti.graph.ArgKind.NDARRAY, k, ti.f32, ndim=1) for k in ("x", "y")])
    module = ti.aot.Module(artifact_format={ti.cuda: "ptx", ti.cpu: "bc"}.get(ti.cfg.arch))
    module.add_execution_plan("step", b.compile())
    path = str(tmp_path / "local.tcm")
    module.archive(path)
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as loaded:
        x, y = [runtime.ndarray("f32", 2) for _ in range(2)]
        with loaded.prepare_execution("step", dict(x=x, y=y)) as step:
            for s in (1.0, 2.0):
                write(x, [s, 0.0])
                step()
                np.testing.assert_allclose(read(y), [1.5 * s - 0.5, 0.0], atol=1e-6)
