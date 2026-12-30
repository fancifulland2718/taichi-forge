"""Retained kernel dispatches with fixed arrays and explicit access modes."""

from itertools import combinations

import taichi_forge as ti
from taichi_forge.graph._ir import GraphAccess, ResourceEffect
from taichi_forge.graph._native import BackendCommandPlan, NativeGraphExecutable


class RetainedDispatchExecutable(NativeGraphExecutable):
    exclusive_graph_submission = True

    def __init__(self, source, arrays, dispatches, *, read_only, resource_prefix, reason, read_write=()):
        from taichi_forge.graph._graph import Arg, ArgKind, GraphBuilder

        self._source = source
        self._arrays = arrays
        self._backend = "cpu" if ti.cfg.arch in (ti.x64, ti.arm64) else ti.cfg.arch.name

        def access(name):
            if name in read_write:
                return GraphAccess.READ_WRITE
            return GraphAccess.READ if name in read_only else GraphAccess.WRITE

        self._effects = tuple(ResourceEffect(resource_prefix + name, access(name)) for name in arrays)
        self._reason = reason
        builder = GraphBuilder(_capture_recipe_sources=False, _explicit_map_source_groups=())
        ports = {
            name: Arg(ArgKind.NDARRAY, name, array.element_type, ndim=len(array.shape))
            for name, array in arrays.items()
        }
        self._command_count = len(dispatches)
        for kernel, arguments in dispatches:
            builder.dispatch(kernel, *(ports[name] for name in arguments))
        self._graph = builder.freeze()._compile_baseline(retained=True)
        self._bindings = self._graph.bind(arrays)

    @property
    def _retained_jit_graph(self):
        return self._graph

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

    def _export_retained_kernel(self, context, *, allow_shared_reads=False):
        names = [context.retained_arrays.require(array) for array in self._arrays.values()]
        for (left, a), (right, b) in combinations(zip(names, self._effects), 2):
            if allow_shared_reads and a.access == b.access == GraphAccess.READ:
                continue
            context.binding_constraints.append(dict(kind="disjoint", left=left, right=right))
        context.bound_graph(self._graph, self._bindings)


class RetainedKernelExecutable(RetainedDispatchExecutable):
    """A single kernel consuming the arrays in binding order."""

    def __init__(self, source, arrays, kernel, *, read_only, resource_prefix, reason, read_write=()):
        super().__init__(
            source, arrays, ((kernel, tuple(arrays)),),
            read_only=read_only, read_write=read_write, resource_prefix=resource_prefix, reason=reason,
        )
