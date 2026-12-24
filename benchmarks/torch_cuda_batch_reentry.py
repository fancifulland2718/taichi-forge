"""Compare saved bytes and retries when a Torch observer runs inside a CUDA batch."""

from contextlib import nullcontext

import torch

import taichi_forge as ti


@ti.kernel
def overwrite(out: ti.types.ndarray(ti.f32, 1)):
    for i in out:
        out[i] = 7


class ObserveClear(torch.overrides.TorchFunctionMode):
    """Save a workspace value after a marker clear and before its next write."""

    def __init__(self, marker, weight, value, policy):
        super().__init__()
        self.marker_ptr = marker.data_ptr()
        self.weight = weight
        self.value = value
        self.policy = policy
        self.loss = None
        self.group = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.Tensor.zero_ and args[0].data_ptr() == self.marker_ptr and self.loss is None:
            selection = (self.value,) if self.policy == "snapshot" else ()
            if self.policy == "clone":
                self.loss = (self.weight * self.value.clone()).sum()
            else:
                with ti.interop.torch_cuda_saved_group(protect=True, snapshot=selection) as self.group:
                    self.loss = (self.weight * self.value).sum()
        return result


def run(policy, device):
    workspace = ti.ndarray(ti.f32, 2048)
    value = ti.interop.torch_cuda_view(workspace)
    value.fill_(3)
    marker = torch.ones(1, device=device)
    weight = torch.ones_like(value, requires_grad=True)
    observer = ObserveClear(marker, weight, value, policy)
    tail = (overwrite, (workspace,))
    commands = [(ti.interop.torch_cuda_zero, (marker,)), tail]
    retry = False
    try:
        with observer:
            ti.interop.launch_torch_batch(commands)
    except ti.interop.TorchCudaReservedWriteError:
        # The only guarded write here is the final kernel. Its inputs
        # remain valid and the completed clear must not trigger a second save.
        if policy != "borrow" or observer.loss is None:
            raise
        retry = True

    assert observer.loss is not None
    group = observer.group
    with group.consume() if group is not None else nullcontext():
        (grad,) = torch.autograd.grad(observer.loss, weight)
    if retry:
        ti.interop.launch_torch_batch([tail])
    copied = group.snapshot_bytes if group is not None else value.nbytes
    assert retry == (policy == "borrow")
    assert copied == (0 if retry else value.nbytes)
    assert not marker.count_nonzero() and value.eq(7).all()
    torch.testing.assert_close(grad, torch.full_like(grad, 3), atol=0, rtol=0)
    print(f"{policy}  saved_copy_bytes={copied}  retries={int(retry)}  gradient=3")


if __name__ == "__main__":
    ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
    device = ti.interop.torch_cuda_device()
    # Collect and consume the saves on the same stream as the clear.
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.default_stream(device)):
        for policy in ("clone", "snapshot", "borrow"):
            run(policy, device)
