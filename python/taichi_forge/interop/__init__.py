"""Zero-copy storage interoperability.

The public adapters in this module are strict: unsupported storage raises
instead of silently materializing a copy. Existing NumPy, PyTorch, and Paddle
kernel-argument APIs retain their historical copy fallbacks.
"""

from ._readback import ReadbackTicket, capabilities as _readback_capabilities, readback_batch
from ._readback_stream import ReadbackSnapshot, prepare_readback
from ._torch_vulkan import (
    TorchVulkanBuffer, TorchVulkanView, capabilities as _torch_vulkan_capabilities,
    torch_access, torch_access_session, torch_vulkan_view, vulkan_access,
)
from ._dlpack import (
    ExternalDenseView,
    capabilities as _dlpack_capabilities,
    from_dlpack,
    from_external,
)
from ._vulkan_cuda import (
    VulkanCudaExternalAllocation,
    capabilities as _vulkan_cuda_capabilities,
    current_cuda_device_uuid,
    import_vulkan_cuda_allocation as _import_vulkan_cuda_allocation,
)
from ._torch_cuda import (
    capabilities as _torch_cuda_capabilities,
    current_torch_cuda_warp_stream,
    defer_torch_cuda_read,
    launch_torch_batch,
    torch_cuda_access,
    torch_cuda_call,
    torch_cuda_device,
    torch_cuda_pipeline,
    torch_cuda_readback,
    torch_cuda_retirements,
    torch_cuda_save_workspace,
    torch_cuda_saved_group,
    torch_cuda_saved_values,
    torch_cuda_submission,
    torch_cuda_view,
    torch_cuda_warp_stream,
    torch_cuda_workers,
    torch_cuda_zero,
)
from ._exchange import TorchCudaExchange, TorchCudaExchangeSpec
from ._vulkan import (
    VulkanExternalAllocation,
    capabilities as _vulkan_capabilities,
    import_vulkan_external_buffer,
)
from taichi_forge.lang._torch_saved import ReservedWriteError as TorchCudaReservedWriteError
from taichi_forge_runtime.aot import (
    VulkanExternalBufferDescriptor,
    VulkanExternalReadyGate,
)


def import_external_allocation(provider, *args, **kwargs):
    """Import a raw external allocation through a qualified provider.

    ``"vulkan_cuda"`` consumes a Vulkan producer from CUDA; ``"vulkan"`` uses
    the current Vulkan Program's fixed independent execution domains.
    Provider-specific entry points remain available for source compatibility.
    """

    if provider == "vulkan_cuda":
        return _import_vulkan_cuda_allocation(*args, **kwargs)
    if provider == "vulkan":
        return import_vulkan_external_buffer(*args, **kwargs)
    raise ValueError(
        "unsupported external allocation provider; expected 'vulkan_cuda' or 'vulkan'"
    )


def import_vulkan_cuda_allocation(*args, **kwargs):
    """Compatibility spelling for the Vulkan-CUDA allocation provider."""

    return import_external_allocation("vulkan_cuda", *args, **kwargs)


def capabilities():
    """Return backward-compatible and provider-scoped interop capabilities."""

    result = dict(_dlpack_capabilities())
    result["interop_schema_version"] = 2
    result["providers"] = {
        "dlpack": dict(_dlpack_capabilities()),
        "vulkan_cuda": _vulkan_cuda_capabilities(),
        "vulkan": _vulkan_capabilities(),
        "vulkan_readback": _readback_capabilities(),
        "torch_cuda": _torch_cuda_capabilities(),
        "torch_vulkan": _torch_vulkan_capabilities(),
    }
    return result


__all__ = [
    "ReadbackTicket",
    "TorchCudaExchange",
    "TorchCudaExchangeSpec",
    "TorchCudaReservedWriteError",
    "TorchVulkanBuffer",
    "TorchVulkanView",
    "vulkan_access",
    "torch_vulkan_view",
    "current_torch_cuda_warp_stream",
    "defer_torch_cuda_read",
    "launch_torch_batch",
    "torch_cuda_access",
    "torch_cuda_call",
    "torch_cuda_device",
    "torch_cuda_pipeline",
    "torch_cuda_readback",
    "torch_cuda_retirements",
    "torch_cuda_save_workspace",
    "torch_cuda_saved_group",
    "torch_cuda_saved_values",
    "torch_cuda_submission",
    "torch_cuda_view",
    "torch_cuda_warp_stream",
    "torch_cuda_workers",
    "torch_cuda_zero",
    "torch_access",
    "torch_access_session",
    "readback_batch",
    "prepare_readback",
    "ReadbackSnapshot",
    "ExternalDenseView",
    "VulkanCudaExternalAllocation",
    "VulkanExternalAllocation",
    "VulkanExternalBufferDescriptor",
    "VulkanExternalReadyGate",
    "capabilities",
    "current_cuda_device_uuid",
    "from_dlpack",
    "from_external",
    "import_external_allocation",
    "import_vulkan_cuda_allocation",
    "import_vulkan_external_buffer",
]
