"""Graph replay and Torch saved-state lifetime use different clocks."""

import pytest

import taichi_forge as ti
from tests import test_utils


def _torch():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA")
    return torch


def _view(array):
    try:
        return ti.interop.torch_cuda_view(array)
    except ValueError as exc:
        if "stream-ordered runtime storage" in str(exc):
            pytest.skip("requires CUDA stream-ordered allocations")
        raise


def _arg(name):
    return ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.f32, ndim=1)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_dlpack_write_uses_imported_alias_range_and_live_saves():
    torch = _torch()

    @ti.kernel
    def copy(src: ti.types.ndarray(ti.f32, 1), dst: ti.types.ndarray(ti.f32, 1)):
        for i in src:
            dst[i] = src[i] + 1

    data = torch.full((24,), 2.0, device="cuda")
    x = torch.ones_like(data[:8], requires_grad=True)
    with (
        ti.interop.from_dlpack(data[:8]) as src,
        ti.interop.from_dlpack(data[8:16]) as dst,
        ti.interop.from_dlpack(data[7:15]) as overlap,
        ti.interop.from_dlpack(data[16:]) as independent,
    ):
        with ti.interop.torch_cuda_saved_values():
            loss = (x * data[:8]).sum()
        copy(src, dst)
        with pytest.raises(RuntimeError, match="saved for backward"):
            copy(independent, overlap)
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.full_like(x, 2))
        copy(independent, overlap)
        torch.testing.assert_close(data[7:15], torch.full_like(x, 3))
