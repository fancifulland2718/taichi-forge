"""Mixed Field/ndarray access checks in the validation pass of Tape."""

import pytest

import taichi_forge as ti
from taichi_forge.lang.util import has_pytorch
from tests import test_utils

_AD = dict(arch=[ti.cpu, ti.cuda, ti.vulkan], debug=True, fast_math=False, offline_cache=False)


def _validation_tape(loss, **options):
    arch = ti.lang.impl.current_cfg().arch
    if not ti._lib.core.is_extension_supported(arch, ti.extension.assertion):
        with pytest.warns(RuntimeWarning, match="without access checks"):
            return ti.ad.Tape(loss=loss, validation=True, **options)
    return ti.ad.Tape(loss=loss, validation=True, **options)


@test_utils.test(arch=[ti.cpu, ti.cuda], debug=True, fast_math=False, offline_cache=False)
def test_validation_ends_before_grad_check_replays():
    loss = ti.field(ti.f64, shape=(), needs_grad=True)
    x = ti.field(ti.f64, shape=(), needs_grad=True)
    y = ti.ndarray(ti.f64, shape=1, needs_grad=True)
    scale = ti.ndarray(ti.f64, shape=1, needs_grad=True)

    @ti.kernel
    def square(a: ti.types.ndarray(), factor: ti.types.ndarray(needs_grad=False)):
        loss[None] = a[0] * factor[0] * x[None] * x[None]

    x[None] = 3.0
    y.fill(1.0)
    scale.fill(1.0)
    scale.grad.fill(5.0)
    with ti.ad.Tape(loss, validation=True, grad_check=[x]) as tape:
        square(y, scale)
        assert len(tape._array_markers) == 1
    assert not tape._array_markers
    assert loss[None] == 9.0 and x.grad[None] == 6.0
    assert y.grad[0] == 9.0 and scale.grad[0] == 5.0


@pytest.mark.parametrize("case", ["ff", "af", "fa", "aa", "sum", "sumf"])
@test_utils.test(**_AD)
def test_validation_square(case):
    a = ti.field(ti.f32, shape=(), needs_grad=True)
    b = ti.field(ti.f32, shape=(), needs_grad=True)
    x = ti.ndarray(ti.f32, shape=1, needs_grad=True)
    y = ti.ndarray(ti.f32, shape=1, needs_grad=True)
    array = ti.types.ndarray(ti.f32, ndim=1)

    @ti.kernel
    def ff():
        b[None] = a[None] * a[None]

    @ti.kernel
    def af(v: array):
        b[None] = v[0] * v[0]

    @ti.kernel
    def fa(out: array):
        out[0] = a[None] * a[None]

    @ti.kernel
    def aa(v: array, out: array):
        out[0] = v[0] * v[0]

    @ti.kernel
    def reduced(v: array, out: array):
        for i in v:
            out[0] += v[i] * v[i]

    @ti.kernel
    def reduced_field(v: array):
        for i in v:
            b[None] += v[i] * v[i]

    src, dst, fn, args = {
        "ff": (a, b, ff, ()),
        "af": (x, b, af, (x,)),
        "fa": (a, y, fa, (y,)),
        "aa": (x, y, aa, (x, y)),
        "sum": (x, y, reduced, (x, y)),
        "sumf": (x, b, reduced_field, (x,)),
    }[case]
    src.fill(3.0)
    with _validation_tape(dst):
        fn(*args)

    assert dst.to_numpy().item() == 9.0
    assert src.grad.to_numpy().item() == 6.0


@test_utils.test(**_AD)
def test_validation_preserves_accumulated_gradients():
    x = ti.ndarray(ti.f32, shape=1, needs_grad=True)
    y = ti.ndarray(ti.f32, shape=1, needs_grad=True)

    @ti.kernel
    def square(v: ti.types.ndarray(), out: ti.types.ndarray()):
        out[0] = v[0] * v[0]

    x.grad.fill(5.0)
    y.grad.fill(7.0)
    stats = ti.lang.impl.get_runtime().prog._runtime_statistics_snapshot
    for i, (value, expected) in enumerate(((3.0, 11.0), (-2.0, 7.0))):
        x.fill(value)
        before = stats()
        with _validation_tape(y, clear_gradients=False):
            square(x, y)
        after = stats()
        if i:
            assert after["synchronization"]["program_syncs"] == before["synchronization"]["program_syncs"]
            for key in ("device_to_host_bytes", "host_to_device_bytes"):
                assert after["transfer"][key] == before["transfer"][key]
        assert y[0] == value * value
        assert x.grad[0] == expected


@test_utils.test(require=ti.extension.assertion, **_AD)
def test_validation_still_checks_fields_in_mixed_kernel():
    x = ti.field(ti.f32, shape=(), needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    y = ti.ndarray(ti.f32, shape=1, needs_grad=True)

    @ti.kernel
    def overwrite(v: ti.types.ndarray()):
        loss[None] = x[None] * v[0]
        x[None] += 1

    with pytest.raises(ti.TaichiAssertionError, match="global data access rule"):
        with ti.ad.Tape(loss=loss, validation=True):
            overwrite(y)


@pytest.mark.parametrize("atomic", [False, True])
@test_utils.test(require=ti.extension.assertion, **_AD)
def test_validation_rejects_ndarray_overwrite_across_kernels(atomic):
    x = ti.ndarray(ti.f32, shape=2, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def read(v: ti.types.ndarray(), i: ti.i32):
        loss[None] = v[i] * v[i]

    @ti.kernel
    def write(i: ti.i32, v: ti.types.ndarray()):
        if ti.static(atomic):
            v[i] += 1.0
        else:
            v[i] = 1.0

    with pytest.raises(ti.TaichiAssertionError, match="global data access rule"):
        with ti.ad.Tape(loss=loss, validation=True):
            read(x, 1)
            write(1, x)


@test_utils.test(**_AD)
def test_validation_vector_components_are_independent():
    x = ti.ndarray(ti.types.vector(2, ti.f32), shape=1, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def use_components(v: ti.types.ndarray()):
        loss[None] = v[0][0] * v[0][0]
        v[0][1] = 1.0

    x.fill(3.0)
    with _validation_tape(loss):
        use_components(x)

    assert loss[None] == 9.0
    assert x.grad.to_numpy().tolist() == [[6.0, 0.0]]


@pytest.mark.parametrize("whole", [False, True])
@test_utils.test(require=ti.extension.assertion, **_AD)
def test_validation_rejects_aliased_vector_component_overwrite(whole):
    x = ti.ndarray(ti.types.vector(2, ti.f32), shape=1, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def overwrite(src: ti.types.ndarray(), dst: ti.types.ndarray()):
        if ti.static(whole):
            loss[None] = src[0].sum()
        else:
            loss[None] = src[0][1] * src[0][1]
        dst[0][1] = 1.0

    with pytest.raises(ti.TaichiAssertionError, match="global data access rule"):
        with ti.ad.Tape(loss=loss, validation=True):
            overwrite(x, x)


@pytest.mark.skipif(not has_pytorch(), reason="PyTorch unavailable")
@test_utils.test(arch=[ti.cpu, ti.cuda], debug=True, fast_math=False, offline_cache=False)
def test_validation_preserves_torch_gradient_storage():
    import torch

    device = "cuda" if ti.cfg.arch == ti.cuda else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("PyTorch CUDA unavailable")
    x = torch.tensor([3.0], device=device, requires_grad=True)
    x.grad = torch.tensor([5.0], device=device)
    loss = torch.zeros(1, device=device, requires_grad=True)

    @ti.kernel
    def square(a: ti.types.ndarray(), b: ti.types.ndarray()):
        b[0] = a[0] * a[0]

    with ti.ad.Tape(loss, clear_gradients=False, validation=True):
        square(x, loss)
    assert loss.item() == 9.0
    assert x.grad.item() == 11.0
