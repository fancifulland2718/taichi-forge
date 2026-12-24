"""Lower Graph observations to two ordinary plans sharing kernel entries."""

from taichi_forge._lib import core
from taichi_forge.graph import _graph as graph
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge_runtime.aot import ExecutionPlan


class ObservedExport:
    def __init__(self, *, compare=False, tails=None):
        self._tails = tails
        self.joined = False
        self.direct = False
        self.block_budget = None
        self.compare = compare
        self.masked_body = None
        self.alternative = None
        self.outputs = {}
        self.optional = set()
        self.views = []

    def preflight(self, spec):
        # The Vulkan loop packet has a private ABI binding even when
        # the algorithm consumes only the predicate. Keep generated names
        # reserved, but apply scratch freshness to the application frame.
        fixed = spec.fixed_runtime_args
        private = graph._control_probe_bindings(spec)
        if (
            private is None
            or not spec.observation_count or spec.native_count or spec.temporary_actions or spec.lifetime_leases
            or getattr(spec, "_complete_recipe_id", None) is not None
            or getattr(spec, "_binding_executor_factory", None) is not None
            or len({id(value) for value in fixed.values()}) != len(fixed)
            or any(type(value) is not graph.GraphOwnedNdarray or value.shape for value in private.values())
        ):
            raise TaichiRuntimeError("Observed export requires a Graph with independent private scalars")

        # Every prepared slot owns its scratch. A first read of yesterday's
        # scratch would depend on the selected slot, even for retained work.
        pending = set(private)
        trial_kernels = set()
        self.arrays = set()
        reserved = set(fixed).union(spec.runtime_arg_names)
        for node in graph._ordered_submission_nodes(spec.nodes):
            if isinstance(node, graph._CompiledObservationGraphNode):
                if pending.intersection(node.runtime_arg_names):
                    raise TaichiRuntimeError("Observation precedes the first private write")
                for key, dtype, names in node._groups:
                    ports = [f"{node.name}.{name}" for name in names]
                    parent = ports[0] if len(ports) == 1 else f"{node.name}.{key}"
                    if len(ports) > 1:
                        if parent in ports:
                            raise TaichiRuntimeError(f"Ambiguous observation output {parent!r}")
                        self.views.extend(
                            dict(kind="ndarray_view", name=port, array=parent, offset=i, shape=[1])
                            for i, port in enumerate(ports)
                        )
                    for name in set(ports).union((parent,)):
                        if name in reserved:
                            raise TaichiRuntimeError(f"Ambiguous observation output {name!r}")
                        reserved.add(name)
                    self.outputs[parent] = (dtype, len(ports))
                continue
            if isinstance(node, graph._CompiledWhileGraphNode):
                # Preserve the entire selected region as a mandatory reader.
                # A private input must be fresh before loop entry regardless
                # of trip count. Even a zero-trip region retains its inputs.
                if (not node.supports_native_submission or node._has_nested_control
                        or node.snode_tree_dependency_info
                        or pending.intersection(node.recording_runtime_arg_names)):
                    raise TaichiRuntimeError("Observed loops require fresh inputs and native single-level control")
                if node._vulkan_structured is not None:
                    parts = (node._vulkan_structured,)
                else:
                    parts = (node._condition, node._chunks[1]) if node.max_iterations else (node._condition,)
                for part in parts:
                    if not graph._plain_snapshot_segment(part):
                        raise TaichiRuntimeError("Observed loops require flat scalar/ndarray dispatches")
                    if self.compare:
                        trial_kernels.update(d.kernel for d in part.recording_dispatches)
                    self.arrays.update(arg.name for d in part.recording_dispatches
                                       for arg in d.args if arg.tag == graph.ArgKind.NDARRAY and arg.name not in private)
                continue
            if (not graph._plain_snapshot_segment(node) or node.snode_tree_dependency_info
                    or node.publication_variant is not None):
                raise TaichiRuntimeError("Observed export requires flat scalar/ndarray dispatches")
            if self.compare:
                trial_kernels.update(d.kernel for d in node.recording_dispatches)
            sources = node.compiled_graph._physical_jit_execution_sources
            if len(sources) != node.dispatch_count:
                raise TaichiRuntimeError("Observation requires one physical kernel per dispatch")
            for dispatch, source in zip(node.recording_dispatches, sources):
                names = [arg.name for arg in dispatch.args]
                if (source[0] != "dispatch" or source[1] is not dispatch.kernel
                        or names != [arg.name for arg in source[2]]):
                    raise TaichiRuntimeError("Physical observation dispatch differs from its recording")
                self.arrays.update(arg.name for arg in dispatch.args if arg.tag == graph.ArgKind.NDARRAY
                                   and arg.name not in private)
                indices = [i for i, name in enumerate(names) if name in pending]
                if indices:
                    if (len(indices) != len(pending.intersection(names))
                            or not core._graph_overwrites_snapshot_scalars(dispatch.kernel, indices)):
                        raise TaichiRuntimeError("Observed export requires fresh private scalars on every replay")
                    pending.difference_update(names)
        # A selected range controller needs ordinary code and cannot share
        # this CUDA recording with a masked loop, even outside its body.
        if self.compare and any(task.requested_range_dispatch == "device"
                                for kernel in trial_kernels for task in graph._kernel_task_manifests(kernel)):
            self.compare = False
        self.skip = graph._snapshot_only_dispatches(spec)

    def _block_while(self, chunk, key, budget, manifests):
        from taichi_forge.lang import impl

        compose = getattr(core, "_compose_cuda_block_while", None)
        ranges = [t for tasks in manifests for t in tasks if t.task_type == "range_for"]
        if compose is None or not ranges:
            return None
        size = ranges[0].constant_range_size
        prefix = (len(manifests) == 3 and len(ranges) == 1 and size is not None and 256 < size <= 16384)
        if (not prefix and size not in (32, 64, 128, 256)
                or any(t.constant_range_size != size or t.source_block_size_explicit for t in ranges)):
            return None
        cache_key = ("block", budget, key)
        if cache_key not in self._tails:
            result = compose(impl.get_runtime().prog, chunk.compiled_graph, key[0], budget)
            if result is None:
                return None
            kernel, args = result._owned_jit_dispatch_sources[0]
            tasks = graph._kernel_task_manifests(kernel)
            width = (512 if size > 4096 else 256) if prefix else size
            if (len(tasks) != 1 or tasks[0].task_type != "range_for"
                    or tasks[0].constant_range_size != width or tasks[0].selected_grid_size != 1
                    or tasks[0].selected_block_size != width or not tasks[0].source_block_size_explicit
                    or tasks[0].actual_geometry_kind != "static_direct" or tasks[0].actual_grid_size != 1
                    or tasks[0].actual_block_size != width or tasks[0].range_mapping != "grid_stride"
                    or tasks[0].thread_local_bytes or tasks[0].static_shared_bytes or tasks[0].dynamic_shared_bytes
                    or tasks[0].dynamic_shared_bytes_runtime):
                return None
            self._tails[cache_key] = kernel, args
        self.block_budget = budget
        return self._tails[cache_key]

    def _guarded_iteration(self, chunk, sources, predicate, budget):
        from taichi_forge.lang import impl

        compose = getattr(core, "_compose_cuda_guarded_iteration", None)
        if (compose is None or not predicate or len(sources) < 3
                or any(kind != "dispatch" or label or launch is not None
                       or any(a.tag != graph.ArgKind.NDARRAY or a.name not in self.arrays or a.name == predicate
                              for a in args)
                       for kind, _, args, label, launch in sources[:-1])
                or predicate not in {a.name for a in sources[-1][2]}):
            return None
        key = predicate, tuple((kernel, tuple(a.name for a in args)) for _, kernel, args, _, _ in sources)
        manifests = [graph._kernel_task_manifests(k) for k, _ in key[1]]
        tasks = [tuple(t.task_type for t in group) for group in manifests]
        if (any(shape not in (("range_for",), ("serial", "range_for")) for shape in tasks[:-2])
                or tasks[-2] not in (("serial",), ("range_for", "serial")) or tasks[-1] != ("serial",)):
            return None
        block = self._block_while(chunk, key, budget, manifests)
        if block is not None:
            return block
        if key not in self._tails:
            result = compose(impl.get_runtime().prog, chunk.compiled_graph, predicate)
            if result is None:
                return None
            kernel, args = result._owned_jit_dispatch_sources[0]
            if tuple(t.task_type for t in graph._kernel_task_manifests(kernel)) != sum(tasks[:-1], ()):
                return None
            self._tails[key] = kernel, args
        return self._tails[key]

    def _tail(self, node, predicate):
        from taichi_forge.lang import impl

        compose = getattr(core, "_compose_cuda_while_tail", None)
        if self._tails is None or compose is None or node.condition_dispatch_count != 1:
            return None
        chunk = node._chunks[1]
        sources = chunk.compiled_graph._physical_jit_execution_sources
        if len(sources) < 2 or len(sources) != chunk.dispatch_count:
            return None
        # Restrict the new code to ordinary public arrays. The consumer
        # rechecks storage separation at binding time.
        tail = sources[-2:]
        if any(kind != "dispatch" or label or launch is not None
               or any(arg.tag != graph.ArgKind.NDARRAY or arg.name not in self.arrays for arg in args)
               for kind, _, args, label, launch in tail):
            return None
        condition = node._condition.compiled_graph._physical_jit_execution_sources
        if (len(condition) != 1 or condition[0][0] != "dispatch"
                or condition[0][3] or condition[0][4] is not None
                or condition[0][1] is not tail[1][1]
                or [a.name for a in condition[0][2]] != [a.name for a in tail[1][2]]):
            return None
        guarded = self._guarded_iteration(chunk, sources, predicate, node.max_iterations)
        if guarded is not None:
            self.direct = True
            return (), guarded
        key = tuple((kernel, tuple(a.name for a in args)) for _, kernel, args, _, _ in tail)
        if key not in self._tails:
            shapes = [tuple(t.task_type for t in graph._kernel_task_manifests(kernel)) for kernel, _ in key]
            if shapes[0] not in (("serial",), ("range_for", "serial")) or shapes[1] != ("serial",):
                return None
            result = compose(impl.get_runtime().prog, chunk.compiled_graph)
            if result is None:
                return None
            kernel, args = result._owned_jit_dispatch_sources[0]
            if tuple(t.task_type for t in graph._kernel_task_manifests(kernel)) != shapes[0]:
                return None
            self._tails[key] = kernel, args
        return sources[:-2], self._tails[key]

    def _masked_chunk(self, context, node, lower):
        loop = context.operations[-1]
        predicate = (loop["predicate"] if loop["kind"] == "while" and not loop["condition"]
                     and loop.get("continue_while_nonzero", True) and 0 < loop["max_iterations"] <= 16 else None)
        tail = self._tail(node, predicate)
        if tail is None:
            return context.region(lower, node._chunks[1], gated_body_begin=0)
        prefix, (kernel, args) = tail

        # Ordinary lowering already reconstructed bindings and checked
        # region barriers. Change only the private candidate.
        def emit(target, chunk):
            for index, dispatch in enumerate(prefix):
                target.kernel(*dispatch[1:], jit_source=(chunk.compiled_graph, index),
                              launch_abi="cuda_graph_gate_v1")
            if self.direct:
                target.guarded_iteration(kernel, args, block_budget=self.block_budget)
            else:
                target.kernel(kernel, args, launch_abi="cuda_graph_gate_v1")

        self.joined = True
        return context.region(emit, node._chunks[1])

    def emit(self, context, node, lower):
        if isinstance(node, graph._CompiledSequentialRegionNode):
            # Keep the enclosing operation boundary in lower_frozen_graph,
            # but apply observation and control handling to each child.
            for child in node.nodes:
                self.emit(context, child, lower)
            return
        start = len(context.operations)
        if not isinstance(node, graph._CompiledObservationGraphNode):
            lower(context, node)
            if isinstance(node, graph._CompiledWhileGraphNode):
                if self.compare:
                    # The same frozen chunk includes the tail condition.
                    # Gate every task, including any condition side effects.
                    self.masked_body = self._masked_chunk(context, node, lower)
                return
            if len(context.operations) - start != node.dispatch_count:
                raise TaichiRuntimeError("Observation dispatch boundaries changed during lowering")
            self.optional.update(
                start + index for index, d in enumerate(node.recording_dispatches) if id(d) in self.skip
            )
            return

        # Each named port writes one element of a typed result array. Keep
        # the original inline copy boundary even across multiple batches.
        inputs = [arg for _, arg in node._pack_inputs]
        for i in range(0, len(inputs), 4):
            batch = inputs[i:i + 4]
            outputs = [
                graph.Arg(graph.ArgKind.NDARRAY, f"{node.name}.{arg.name}", arg.dtype(), ndim=1)
                for arg in batch
            ]
            pad = 4 - len(batch)
            args = tuple(batch + batch[-1:] * pad + outputs + outputs[-1:] * pad)
            pack = graph._observation_pack_batch_kernel(tuple(arg.dtype() for arg in batch), (0,) * len(batch))
            context.kernel(graph.gen_cpp_kernel(pack, args), args, f"{node.name}:snapshot:{i // 4}")
        self.optional.update(range(start, len(context.operations)))

    def finish(self, context, constraints, public):
        kept = [op for i, op in enumerate(context.operations) if i not in self.optional]
        self.payload = ExecutionPlan(kept, resources=context.resources, constraints=constraints or None)
        if set(self.payload.argument_names) != set(public):
            raise TaichiRuntimeError("Observed payload must preserve every public argument")
        if self.masked_body is not None:
            alternate = []
            for op in kept:
                if op["kind"] != "while":
                    alternate.append(op)
                elif self.block_budget:
                    alternate.extend(self.masked_body)
                elif self.direct:
                    alternate.extend(self.masked_body * op["max_iterations"])
                else:
                    alternate.append(dict(op, body=self.masked_body, lowering=dict(kind="cuda_masked", version=1)))
            required = list(constraints)
            if self.joined:
                from taichi_forge_runtime.aot._observations import _tail_separation

                required.append(_tail_separation(self.masked_body[-1]["arguments"]))
            self.alternative = ExecutionPlan(alternate, resources=context.resources, constraints=required or None)
        context.resources.extend(self.views)
        for name, (dtype, count) in self.outputs.items():
            size = core.data_type_size(dtype)
            constraints.append(dict(kind="array_layout", array=name, dtype=str(dtype), exact_shape=[count],
                                    element_shape=[], record_bytes=size, alignment=size))
        constraints.append(dict(kind="disjoint_writes", reads=sorted(self.arrays),
                                writes=[dict(array=name) for name in self.outputs]))
        ExecutionPlan(context.operations, resources=context.resources, constraints=constraints)
