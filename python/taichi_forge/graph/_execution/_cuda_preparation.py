"""Register materialized CUDA JIT entry points without binding or launching."""

from taichi_forge._lib import core
from taichi_forge.graph._construction._arguments import Arg, ArgKind
from taichi_forge.graph._construction._dispatch_ir import gen_cpp_kernel
from taichi_forge.graph._control_flow._capabilities import (
    _CUDA_NESTED_MASKED_ROUTE,
    _cuda_nested_structured_control_routes,
)
from taichi_forge.graph._control_flow._control import (
    _BranchArms,
    _CompiledIfGraphNode,
    _CompiledSequentialRegionNode,
    _CompiledSwitchGraphNode,
    _CompiledWhileGraphNode,
    _save_cuda_branch_decision,
)
from taichi_forge.graph._execution._runtime_nodes import _CompiledCGraphNode, _CompiledNativeGraphNode
from taichi_forge.lang import impl
from taichi_forge.types.primitive_types import i32


def prepare_cuda_kernels(nodes, executable):
    plan = _CudaKernelPreparation(executable)
    for node in nodes:
        plan.visit(node)


class _CudaKernelPreparation:
    """Cold traversal only. Registration belongs to each kernel handle, never
    to a binding, workspace lane, or capture slot.
    """

    def __init__(self, executable):
        self.program = impl.get_runtime().prog
        self.prepared_reports = {}
        trial = getattr(executable, "_trial_decision", None)
        self.trial = trial.branch if isinstance(trial, _BranchArms) else trial
        self.adaptive = tuple(
            region.control for region in getattr(executable, "_cuda_submission_regions", ())
            if getattr(region, "policy", None) is not None
        )

    def prepare_report(self, node):
        # run() saves the selector before an arm can overwrite it. Specialize
        # this helper from the declared rank, without touching live data.
        name = node.predicate if isinstance(node, _CompiledIfGraphNode) else node.selector
        for dispatch in getattr(node._condition, "recording_dispatches", ()):
            for arg in dispatch.args:
                if arg.name != name or arg.tag != ArgKind.NDARRAY:
                    continue
                rank = arg.field_dim
                if rank not in self.prepared_reports:
                    args = (
                        Arg(ArgKind.NDARRAY, "selector", i32, ndim=rank),
                        Arg(ArgKind.NDARRAY, "decision", i32, ndim=1),
                    )
                    builder = core.GraphBuilder()
                    builder.dispatch(gen_cpp_kernel(_save_cuda_branch_decision, args), args)
                    report = builder.compile()
                    report._prepare_cuda_kernels(self.program)
                    self.prepared_reports[rank] = report
                node._cuda_report_kernel = self.prepared_reports[rank]
                return

    def register(self, node, *, gated_from=None):
        if gated_from is None:
            node.compiled_graph._prepare_cuda_kernels(self.program)
            if node.publication_variant is not None:
                node.publication_variant.compiled_graph._prepare_cuda_kernels(self.program)
        else:
            node.compiled_graph._prepare_cuda_kernels(self.program, gated_from, node.physical_dispatch_count)

    def visit(self, node):
        if isinstance(node, _CompiledCGraphNode):
            self.register(node)
        elif isinstance(node, _CompiledNativeGraphNode):
            # Only the selected provider's retained graph. Calling prewarm()
            # here could launch user code or create address-bound resources.
            retained = getattr(node.executable, "_retained_jit_graph", None)
            if retained is not None:
                retained._prepare_cuda_kernels()
        elif isinstance(node, _CompiledSequentialRegionNode):
            for child in node.nodes:
                self.visit(child)
        elif isinstance(node, _CompiledWhileGraphNode):
            self.visit(node._condition)
            if not node.max_iterations:
                return
            # Larger portable chunks only repeat these same handles.
            body = node._chunks[1]
            if node._has_nested_control:
                nested = node._cuda_nested
                route = node._cuda_nested_submission_options.get("execution_route", "auto")
                if (
                    nested is not None and node._cuda_nested_control_lowering is not None
                    and nested.nested_expanded_eligible
                    and all(inner.max_iterations for inner in node._cuda_nested_inner)
                    and (route == "masked" or (
                        route == "auto" and _CUDA_NESTED_MASKED_ROUTE in _cuda_nested_structured_control_routes()
                    ))
                ):
                    self.register(nested, gated_from=node._cuda_nested_boundaries[0])
                self.visit(body)
                return
            masked = (
                node._native_upgrade_eligible and node._cuda_control_lowering == "cuda_masked_bounded_graph"
            )
            if masked or node in self.adaptive:
                # A masked iteration includes the next predicate evaluation.
                self.register(body, gated_from=0)
            if not masked or node.lowering_mode != "native_required":
                self.visit(body)
        elif isinstance(node, (_CompiledIfGraphNode, _CompiledSwitchGraphNode)):
            self.visit(node._condition)
            if node._native_upgrade_eligible:
                self.prepare_report(node)
            # Never sample a live selector here. All cases, including default,
            # may be taken with the same Graph and different input data.
            masked = (
                node._cuda_control_lowering == "cuda_masked_bounded_graph"
                and (node._native_upgrade_eligible or node.supports_native_submission)
            )
            if masked or node is self.trial:
                self.register(node._native_branches, gated_from=0)
            if masked and node.lowering_mode == "native_required":
                return
            if isinstance(node, _CompiledIfGraphNode):
                self.visit(node._then)
                self.visit(node._else)
            else:
                for arm in node._branches:
                    self.visit(arm)
                self.visit(node._default)
