import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge.lang import impl
from tests import test_utils


def _effects(kernel, *args):
    primal = kernel._primal
    key = primal.ensure_compiled(*args)
    return impl.get_runtime().prog._kernel_resource_effects(primal.compiled_kernels[key])


@pytest.mark.parametrize("order", ["C", "F"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_reference_read_preserves_alias_and_value_arguments(order, monkeypatch):
    options = ti.types.struct(scale=ti.i32, bias=ti.types.vector(2, ti.i32))

    @ti.real_func
    def read(config: options, value: ti.ref(ti.i32)) -> ti.i32:
        return config.scale * value + config.bias[1]

    @ti.real_func
    def nested(value: ti.ref(ti.i32), config: options) -> ti.i32:
        return read(config, value)

    @ti.kernel
    def run(
        source: ti.types.ndarray(ti.i32, ndim=2),
        output: ti.types.ndarray(ti.i32, ndim=2),
        row: ti.i32,
        col: ti.i32,
    ) -> ti.i32:
        output[1, 3] += 5
        return nested(source[row, col], options(scale=2, bias=[1, 3]))

    output = np.zeros((2, 6), dtype=np.int32, order=order)
    source = output.reshape((3, 4), order=order)
    index = (2, 1) if order == "C" else (1, 2)
    source.setflags(write=False)
    meta = _effects(run, source, output, *index)
    assert not meta["opaque"]
    assert meta["synchronization"]
    assert not meta["elementwise"]

    def no_staging(*args, **kwargs):
        raise AssertionError("contiguous CPU reference arguments must not be copied")

    monkeypatch.setattr(np, "ascontiguousarray", no_staging)
    for step in (1, 2):
        assert run(source, output, *index) == 10 * step + 3
        assert output[1, 3] == 5 * step
        assert not source.flags.writeable


@pytest.mark.parametrize("order", ["C", "F"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_reference_writer_preserves_state_on_readonly_input(order):
    calls = ti.field(ti.i32, shape=())
    calls[None] = 19

    @ti.real_func
    def assign(source: ti.ref(ti.i32), destination: ti.ref(ti.i32)):
        destination = source + 5

    @ti.real_func
    def nested(destination: ti.ref(ti.i32), source: ti.ref(ti.i32)):
        assign(source, destination)

    @ti.kernel
    def run(values: ti.types.ndarray(ti.types.vector(2, ti.i32), ndim=1)):
        calls[None] += 1
        nested(values[1][1], values[1][0])

    backing = np.full((3, 2), 3, dtype=np.int32, order=order)
    values = backing.view()
    values.setflags(write=False)
    with pytest.raises(ti.TaichiRuntimeTypeError, match="read-only"):
        run(values)
    assert calls[None] == 19
    np.testing.assert_array_equal(backing, 3)
    run(backing)
    assert calls[None] == 20
    assert backing[1, 1] == 8


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_references_to_local_and_dense_field_do_not_hide_array_reads():
    state = ti.field(ti.i32, shape=())
    state[None] = 4

    @ti.real_func
    def add(destination: ti.ref(ti.i32), source: ti.ref(ti.i32)):
        destination += source

    @ti.kernel
    def run(source: ti.types.ndarray(ti.i32, ndim=2)) -> ti.i32:
        temporary = 2
        add(temporary, source[1, 1])
        add(state[None], temporary)
        return temporary

    values = np.full((3, 2), 3, dtype=np.int32, order="F")
    values.setflags(write=False)
    meta = _effects(run, values)
    assert not meta["opaque"]
    assert any(effect["resource_kind"] == "snode" and effect["access"] == "atomic" for effect in meta["effects"])
    assert run(values) == 5
    assert state[None] == 9


@pytest.mark.parametrize("order", ["C", "F"])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_reverse_ad_reads_readonly_input_with_local_stack(order, monkeypatch):
    x = ti.field(ti.f32, shape=(), needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def compute(values: ti.types.ndarray(ti.f32, ndim=2)):
        for i, j in values:
            power = x[None]
            for k in range(i + 1):
                power *= x[None]
            loss[None] += power * values[i, j]

    values = np.array(np.arange(1, 7).reshape(3, 2), dtype=np.float32, order=order)
    expected = sum((i + 2) * 2 ** (i + 1) * values[i, j] for i in range(3) for j in range(2))
    values.setflags(write=False)
    x[None] = 2
    compute(values)
    loss.grad[None] = 1
    x.grad[None] = 0

    def no_staging(*args, **kwargs):
        raise AssertionError("contiguous readonly AD inputs must not be copied")

    monkeypatch.setattr(np, "ascontiguousarray", no_staging)
    compute.grad(values)
    assert x.grad[None] == expected
    compute.grad(values)
    assert x.grad[None] == 2 * expected
    assert not values.flags.writeable


