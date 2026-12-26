"""Retained kernel dispatches with fixed, pairwise disjoint scalar arrays."""

from itertools import combinations

import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess, ResourceEffect
from taichi_forge.graph._native import BackendCommandPlan, NativeGraphExecutable


class RetainedDispatchExecutable(NativeGraphExecutable):
    exclusive_graph_submission = True

    def __init__(self, source, arrays, dispatches, *, read_only, resource_prefix, reason):
        from taichi_forge.graph._graph import Arg, ArgKind, GraphBuilder

        self._source = source
        self._arrays = arrays
        self._backend = "cpu" if ti.cfg.arch in (ti.x64, ti.arm64) else ti.cfg.arch.name
        self._effects = tuple(
            ResourceEffect(resource_prefix + name, GraphAccess.READ if name in read_only else GraphAccess.WRITE)
            for name in arrays
        )
        self._reason = reason
        builder = GraphBuilder(_capture_recipe_sources=False, _explicit_map_source_groups=())
        ports = {
            name: Arg(ArgKind.NDARRAY, name, array.dtype, ndim=len(array.shape))
            for name, array in arrays.items()
        }
        self._command_count = len(dispatches)
        for kernel, arguments in dispatches:
            builder.dispatch(kernel, *(ports[name] for name in arguments))
        self._graph = builder.compile()
        self._bindings = self._graph.bind(arrays)

    def run(self):
        self._graph.run(self._bindings)

    def _freeze_graph_recipe_source(self):
        return self._source

    @property
    def resource_effects(self):
        return self._effects

    @property
    def backend_command_plan(self):
        return BackendCommandPlan(
            backend=self._backend,
            command_count=self._command_count,
            command_count_exact=True,
            provider_replay=False,
            fragmentation_reason=self._reason,
        )

    def _export_retained_kernel(self, context):
        names = [context.retained_arrays.require(array) for array in self._arrays.values()]
        for left, right in combinations(names, 2):
            context.binding_constraints.append(dict(kind="disjoint", left=left, right=right))
        context.bound_graph(self._graph, self._bindings)


class RetainedKernelExecutable(RetainedDispatchExecutable):
    """A single kernel consuming the arrays in binding order."""

    def __init__(self, source, arrays, kernel, *, read_only, resource_prefix, reason):
        super().__init__(
            source, arrays, ((kernel, tuple(arrays)),),
            read_only=read_only, resource_prefix=resource_prefix, reason=reason,
        )
