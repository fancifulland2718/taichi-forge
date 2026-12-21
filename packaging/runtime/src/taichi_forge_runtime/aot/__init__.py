"""Load Forge AOT kernels and ordinary CGraphs without the Python DSL.

Importing this module does not load a native library or initialize a device.
Use an explicit Runtime context manager to retire modules and arrays safely.
"""

from ._runtime import AotError, BoundCall, Graph, Kernel, Module, NativeResource, NdArray, PreparedCall, Runtime, Scalar
from ._plan import ExecutionPlan
from ._cuda_context import CudaVulkanContextBinding, configure_cuda_context, cuda_context_info
from ._external_ready import CudaExternalReadyGate, VulkanExternalReadyGate
from ._external_vulkan import VulkanExternalBufferDescriptor
from ._completion import SubmissionTicket
from ._wait_set import CompletionSet, CompletionWaitResult
from ._workspace import WorkspaceBusyError, WorkspaceLease, WorkspacePool
from ._domain import Completion, ExecutionDomain, CudaExecutionDomain, VulkanExecutionDomain
from ._struct import StructLayout, StructMember
from ._snode_instance import SNodeInstance
from .._static_values import StaticDType

__all__ = ["AotError", "Runtime", "Module", "NativeResource", "NdArray", "Kernel", "Graph", "BoundCall", "PreparedCall", "Scalar", "ExecutionPlan", "SubmissionTicket", "WorkspaceBusyError", "WorkspaceLease", "WorkspacePool", "Completion", "ExecutionDomain", "CudaExecutionDomain", "VulkanExecutionDomain"]
__all__ += ["CudaVulkanContextBinding", "configure_cuda_context", "cuda_context_info"]
__all__ += ["CudaExternalReadyGate", "VulkanExternalReadyGate", "VulkanExternalBufferDescriptor"]
__all__ += ["StructLayout", "StructMember"]
__all__ += ["SNodeInstance"]
__all__ += ["CompletionSet", "CompletionWaitResult"]
__all__ += ["StaticDType"]

from ._component_info import ComponentInfo, inspect_component

__all__ += ["ComponentInfo", "inspect_component"]

from ._component_variants import ComponentVariantsInfo, inspect_component_variants

__all__ += ["ComponentVariantsInfo", "inspect_component_variants"]


def load_package(runtime, directory):
    """Load an experimental definition package without the numerical frontend."""
    from ._package import load_package as load

    return load(runtime, directory)


def open_indexed_library(directory):
    """Inspect experimental definition links without loading Host or initializing a device."""
    from ._indexed_library import IndexedLibrary

    return IndexedLibrary(directory)


__all__ += ["load_package", "open_indexed_library"]
