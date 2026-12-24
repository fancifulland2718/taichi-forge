import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize(
    "failure",
    ["unknown", "dtype", "environment", "native_option", "special_option", "logging", "debugger", "backend"],
)
@test_utils.test(arch=ti.cpu, default_fp=ti.f64, default_ip=ti.i64, offline_cache=False)
def test_rejected_init_preserves_working_session(monkeypatch, failure):
    values = ti.field(ti.i64, shape=2)
    values.from_numpy(np.array([2**40, 7], dtype=np.int64))
    array = ti.ndarray(ti.f64, shape=2)
    array.from_numpy(np.array([1.25, 2.5]))

    @ti.kernel
    def advance(a: ti.types.ndarray(float, ndim=1)):
        values[0] += 1
        a[0] += 0.5

    advance(array)
    runtime = ti.lang.impl.get_runtime()
    generation = ti.lang.impl.runtime_generation()
    sources = ti._lib.core._get_compile_option_sources(ti.lang.impl.default_cfg())
    options = {"arch": ti.cpu, "default_fp": ti.f32, "default_ip": ti.i32, "compile_tier": "full"}
    if failure == "unknown":
        options["unknown_public_option"] = True
    elif failure == "dtype":
        options["default_fp"] = ti.i32
    elif failure == "environment":
        monkeypatch.setenv("TI_CPU_MAX_NUM_THREADS", "not_an_integer")
    elif failure == "native_option":
        options["cpu_max_num_threads"] = "not_an_integer"
    elif failure == "special_option":
        options["kernel_specialization_limit"] = 0
    elif failure == "logging":
        options["log_level"] = "not_a_level"
    elif failure == "debugger":
        options["gdb_trigger"] = "not_a_boolean"
    else:
        # Empty backend list tests strict selection without probing a GPU.
        options.update(arch=[], enable_fallback=False)

    with pytest.raises((KeyError, TypeError, ValueError, RuntimeError)):
        ti.init(**options)

    assert ti.lang.impl.get_runtime() is runtime
    assert ti.lang.impl.runtime_generation() == generation
    assert ti.lang.impl.default_cfg().default_fp == ti.f64
    assert ti.lang.impl.default_cfg().default_ip == ti.i64
    assert ti._lib.core._get_compile_option_sources(ti.lang.impl.default_cfg()) == sources
    assert values[0] == 2**40 + 1
    np.testing.assert_array_equal(array.to_numpy(), [1.75, 2.5])
    advance(array)
    assert values[0] == 2**40 + 2
    np.testing.assert_array_equal(array.to_numpy(), [2.25, 2.5])
    # Creating new resources in the retained session must also work.
    extra = ti.field(float, shape=())
    extra[None] = 1 + 2**-40
    assert extra.dtype == ti.f64 and extra[None] == 1 + 2**-40


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_rejected_init_preserves_tape_and_graph():
    x = ti.field(ti.f32, shape=(), needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    x[None] = 3

    @ti.kernel
    def energy():
        loss[None] = x[None] * x[None]

    @ti.kernel
    def increment():
        x[None] += 1

    builder = ti.graph.GraphBuilder()
    builder.dispatch(increment)
    graph = builder.compile()
    with ti.ad.Tape(loss):
        with pytest.raises(KeyError, match="unknown_public_option"):
            ti.init(arch=ti.cpu, unknown_public_option=True)
        energy()
    assert loss[None] == 9
    assert x.grad[None] == 6
    graph.run({})
    assert x[None] == 4


@test_utils.test(arch=ti.cpu, default_fp=ti.f64, default_ip=ti.i64, offline_cache=False)
def test_successful_reinit_keeps_explicit_reset_semantics():
    old_runtime = ti.lang.impl.get_runtime()
    old_field = ti.field(float, shape=())
    old_field[None] = 1 + 2**-40
    ti.init(arch=ti.cpu, default_fp=ti.cfg.default_fp, default_ip=ti.cfg.default_ip, offline_cache=False)
    assert ti.lang.impl.get_runtime() is not old_runtime
    with pytest.raises(ti.TaichiRuntimeError, match="runtime has been reset"):
        old_field[None]
    fresh = ti.field(float, shape=())
    fresh[None] = 1 + 2**-40
    assert fresh.dtype == ti.f64 and fresh[None] == 1 + 2**-40
