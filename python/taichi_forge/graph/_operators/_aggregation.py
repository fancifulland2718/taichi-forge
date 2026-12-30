"""Typed complete Graph recipes for fixed-resource keyed aggregation."""

from dataclasses import dataclass
import hashlib
import json

from taichi_forge.algorithms._algorithms import (
    GroupedReduceWorkspace,
    _dtype_nbytes,
    _primitive_view,
    _prog_available,
    experimental_grouped_reduce,
)
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._grouped_reduce import _check_grouped_reduce_storage
from taichi_forge.algorithms._planning._views import _primitive_view_descriptor_key
from taichi_forge.graph._operators._keyed_kernels import keyed_kernels
from taichi_forge.graph._operators._reduction_ops import partition_properties, reduction_backend
from taichi_forge.graph._recipes.deferred import FrozenNativeRecipeSource
from taichi_forge.graph._ir import (
    GraphAccess,
    NativeCallNode,
    ResourceEffect,
    SequentialRegion,
)
from taichi_forge.graph._native import (
    BackendCommandPlan,
    NativeGraphExecutable,
    NativeGraphNode,
)
from taichi_forge.hardware._memory import make_memory_report
from taichi_forge.lang import impl, ops, simt
from taichi_forge.lang._ndarray import Ndarray
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.kernel_impl import kernel
from taichi_forge.lang.misc import loop_config
from taichi_forge.types import ndarray_type
from taichi_forge.types.primitive_types import i32

_ATOMIC_STRATEGY = "global_atomic"
_BLOCK_SHARED_STRATEGY = "block_shared_dense"
_SCATTER_STRATEGY = "integer_scatter"
_ORDERED_STRATEGY = "ordered_scatter"
_STRATEGY_METHOD = {
    _SCATTER_STRATEGY: "forge_integer_scatter",
    _ORDERED_STRATEGY: "forge_ordered_scatter",
    _ATOMIC_STRATEGY: "cuda_device",
    _BLOCK_SHARED_STRATEGY: "forge_block_shared_dense_v1",
}
_SCHEMA_VERSION = 2
_BLOCK_SHARED_DIM = 256
_BLOCK_SHARED_MAX_GROUPS = 256
_GENERATED_BLOCK_SHARED_KERNELS = {}


def _optional_ports(count, groups, indexed, bounded):
    ports = {}
    if indexed:
        ports["indices"] = dict(dtype="i32", shape=[groups], fixed_resource=True, tie="first_input", absent=-1)
    if bounded:
        ports["extent"] = dict(dtype="i32", shape=[2], fixed_resource=True, capacity=count, access="read")
    return ports


def _disjoint_pairs(arrays):
    # Keys and values may share a read-only input. All other pairs
    # (including the two-word producer state) must be independent.
    for i, name in enumerate(arrays):
        if name not in ("keys", "values"):
            for earlier in tuple(arrays)[:i]:
                yield earlier, name


def _keyed_arrays(keys, values, output, op, indices, extent):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Graph keyed reduction does not support automatic differentiation")
    if op not in ("sum", "min", "max"):
        raise ValueError("Graph keyed reduction supports sum, min and max")
    if op == "sum" and (indices is not None or extent is not None):
        raise ValueError("Keyed indices and extent require min or max")
    arrays = dict(keys=keys, values=values, output=output)
    if indices is not None:
        arrays["indices"] = indices
    if extent is not None:
        if not isinstance(extent, DeviceExtent):
            raise TypeError("Keyed extent must be a DeviceExtent")
        arrays["state"] = extent.state
    views = {}
    for name, array in arrays.items():
        if not isinstance(array, Ndarray):
            raise TaichiRuntimeError("Graph keyed aggregation requires plain 1D ndarrays")
        array._check_runtime()
        view = _primitive_view(array)
        if view is None or not view.is_plain_ndarray or view.element_shape or len(array.shape) != 1:
            raise TaichiRuntimeError("Graph keyed aggregation requires plain scalar 1D ndarrays")
        views[name] = _primitive_view_descriptor_key(view)
    _check_grouped_reduce_storage(keys, values, output, "auto")
    if not all(0 < a.shape[0] <= 0x7FFFFFFF for a in (keys, output)):
        raise ValueError("Keyed capacity and group count must fit a positive i32")
    if extent is not None and extent.capacity != keys.shape[0]:
        raise ValueError("DeviceExtent capacity must match the keyed input length")
    if indices is not None:
        if indices.dtype != i32:
            raise TypeError("Keyed indices must have dtype i32")
        if indices.shape != output.shape:
            raise ValueError("Keyed indices must match the group count")
    for left, right in _disjoint_pairs(arrays):
        if views[left] == views[right]:
            raise ValueError(f"Graph keyed aggregation {right} must not alias {left}")
    return arrays


def run_keyed_extrema(keys, values, output, op, indices, extent, workspace):
    arrays = _keyed_arrays(keys, values, output, op, indices, extent)
    reduction_backend(values.dtype, op)
    count, groups = keys.shape[0], output.shape[0]
    if workspace is None:
        workspace = GroupedReduceWorkspace(max_items=count, max_groups=groups)
    elif not isinstance(workspace, GroupedReduceWorkspace):
        raise TypeError("workspace must be a GroupedReduceWorkspace instance or None.")
    workspace.check_shape(count, groups)
    clear, aggregate = keyed_kernels(
        values.dtype, op, count, groups, indexed=indices is not None, bounded=extent is not None
    )
    if indices is None:
        clear(output)
    else:
        clear(output, indices)
    aggregate(*arrays.values())
    return workspace


def _generated_block_shared_kernels(dtype, count, num_groups):
    """Build one fixed dense-range block aggregation route."""

    key = (dtype, int(count), int(num_groups))
    cached = _GENERATED_BLOCK_SHARED_KERNELS.get(key)
    if cached is not None:
        return cached
    if dtype != i32 or not 1 <= num_groups <= _BLOCK_SHARED_MAX_GROUPS:
        raise ValueError("block-shared keyed aggregation topology is unsupported")
    worker_count = ((count + _BLOCK_SHARED_DIM - 1) // _BLOCK_SHARED_DIM) * (
        _BLOCK_SHARED_DIM
    )
    zero = 0

    @kernel
    def clear_kernel(output: ndarray_type.ndarray(dtype=dtype, ndim=1)):
        for group in range(num_groups):
            output[group] = zero

    @kernel
    def aggregate_kernel(
        keys: ndarray_type.ndarray(dtype=i32, ndim=1),
        values: ndarray_type.ndarray(dtype=dtype, ndim=1),
        output: ndarray_type.ndarray(dtype=dtype, ndim=1),
    ):
        loop_config(block_dim=_BLOCK_SHARED_DIM)
        for worker in range(worker_count):
            lane = worker % _BLOCK_SHARED_DIM
            table = simt.block.SharedArray((num_groups,), dtype)
            if lane < num_groups:
                table[lane] = zero
            simt.block.sync()
            if worker < count:
                group = keys[worker]
                if group >= 0 and group < num_groups:
                    ops.atomic_add(table[group], values[worker])
            simt.block.sync()
            if lane < num_groups and table[lane] != zero:
                ops.atomic_add(output[lane], table[lane])
            # Do not clear the table for another tile while other warps read it.
            simt.block.sync()

    cached = (clear_kernel, aggregate_kernel)
    _GENERATED_BLOCK_SHARED_KERNELS[key] = cached
    return cached


def _canonical_json(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _canonical_hash(value):
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _GraphKeyedAggregationRecipeManifest:
    """One complete physical strategy for immutable keyed-reduce semantics."""

    recipe_id: str
    payload_json: str

    @classmethod
    def from_payload(cls, payload):
        payload = {"schema_version": _SCHEMA_VERSION, **dict(payload)}
        strategy = payload.get("strategy")
        if strategy not in _STRATEGY_METHOD:
            raise ValueError("keyed aggregation strategy is unsupported")
        payload_json = _canonical_json(payload)
        return cls(
            "graph-keyed-aggregation:"
            + strategy.replace("_", "-")
            + ":"
            + _canonical_hash(payload)[:24],
            payload_json,
        )

    def __post_init__(self):
        payload = json.loads(self.payload_json)
        if _canonical_json(payload) != self.payload_json:
            raise ValueError("keyed aggregation payload is not canonical")
        strategy = payload.get("strategy")
        if (
            payload.get("schema_version") != _SCHEMA_VERSION
            or strategy not in _STRATEGY_METHOD
            or not self.recipe_id.startswith(
                "graph-keyed-aggregation:" + strategy.replace("_", "-") + ":"
            )
        ):
            raise ValueError("keyed aggregation manifest identity is invalid")
        semantics = payload.get("semantics")
        if (
            not isinstance(semantics, dict)
            or semantics.get("invalid_key_policy") != "ignore"
            or any(type(semantics.get(k)) is not int or not 0 < semantics[k] <= 0x7FFFFFFF
                   for k in ("count", "num_groups"))
        ):
            raise ValueError("keyed aggregation semantics are incomplete")
        dtype, op = semantics.get("dtype"), semantics.get("operation")
        identity, associativity, determinism = partition_properties(dtype, op)
        if (
            semantics.get("associativity") != associativity
            or semantics.get("determinism") != determinism
            or semantics.get("value_bytes") != int(dtype[1:]) // 8
            or (op != "sum" and semantics.get("empty_group") != identity)
        ):
            raise ValueError("keyed aggregation numerical contract is invalid")
        ports = _optional_ports(semantics["count"], semantics["num_groups"], "indices" in semantics, "extent" in semantics)
        if ports and (op == "sum" or strategy != _ORDERED_STRATEGY or any(semantics[k] != v for k, v in ports.items())):
            raise ValueError("keyed aggregation extremum bindings are invalid")
        if strategy in (_ATOMIC_STRATEGY, _BLOCK_SHARED_STRATEGY):
            if dtype != "i32" or op != "sum":
                raise ValueError("specialized CUDA aggregation requires i32 sum")
        elif (strategy == _SCATTER_STRATEGY) != (not ports and dtype in ("i32", "u32")):
            raise ValueError("keyed aggregation dtype disagrees with its scatter strategy")
        workspace = payload.get("workspace")
        if not isinstance(workspace, dict):
            raise ValueError("keyed aggregation workspace is incomplete")
        topology = payload.get("topology")
        if strategy in (_SCATTER_STRATEGY, _ORDERED_STRATEGY):
            expected_topology = dict(
                kind=strategy, block_dim=0, stage_count=2, dense_group_limit=0, static_shared_bytes=0
            )
        elif strategy == _ATOMIC_STRATEGY:
            expected_topology = {
                "kind": _ATOMIC_STRATEGY,
                "block_dim": 0,
                "stage_count": 1,
                "dense_group_limit": 0,
                "static_shared_bytes": 0,
            }
        elif strategy == _BLOCK_SHARED_STRATEGY:
            expected_topology = {
                "kind": _BLOCK_SHARED_STRATEGY,
                "block_dim": _BLOCK_SHARED_DIM,
                "stage_count": 2,
                "dense_group_limit": _BLOCK_SHARED_MAX_GROUPS,
                "static_shared_bytes": (
                    semantics["num_groups"] * semantics["value_bytes"]
                ),
            }
        else:
            raise AssertionError("unreachable keyed aggregation strategy")
        if topology != expected_topology:
            raise ValueError("keyed aggregation physical topology is incomplete")
        if payload.get("physical_stages") != list(_physical_stages(strategy)):
            raise ValueError("keyed aggregation physical stages are incomplete")
        expected_bytes = 0
        if (
            workspace.get("ownership")
            != ("graph_native_action" if expected_bytes else "none")
            or workspace.get("action_owned_bytes") != expected_bytes
        ):
            raise ValueError("keyed aggregation workspace size is not exact")
        expected = (
            "graph-keyed-aggregation:"
            + strategy.replace("_", "-")
            + ":"
            + _canonical_hash(payload)[:24]
        )
        if self.recipe_id != expected:
            raise ValueError("keyed aggregation recipe ID does not match payload")

    @property
    def strategy(self):
        return json.loads(self.payload_json)["strategy"]

    def to_dict(self):
        return {"recipe_id": self.recipe_id, **json.loads(self.payload_json)}


def _physical_stages(strategy):
    if strategy == _ATOMIC_STRATEGY:
        return (
            {
                "name": "zero_and_global_atomic_reduce",
                "execution_kind": "cuda_program_call",
                "call_count": 1,
            },
        )
    if strategy in (_BLOCK_SHARED_STRATEGY, _SCATTER_STRATEGY, _ORDERED_STRATEGY):
        return (
            {
                "name": "clear_dense_output",
                "execution_kind": "fixed_taichi_kernel",
                "call_count": 1,
            },
            {
                "name": "block_shared_dense_reduce" if strategy == _BLOCK_SHARED_STRATEGY else strategy,
                "execution_kind": "fixed_taichi_kernel",
                "call_count": 1,
            },
        )
    raise AssertionError("unreachable keyed aggregation strategy")


class _GraphKeyedAggregationExecutable(NativeGraphExecutable):
    """Fixed-resource native route with a direct steady replay plan."""

    exclusive_graph_submission = True
    graph_runtime_lifetime_check_required = False

    def __init__(self, source, strategy):
        self._source = source
        self._strategy = strategy
        self._method = _STRATEGY_METHOD[strategy]
        self._workspace = GroupedReduceWorkspace(
            max_items=source.count,
            max_groups=source.num_groups,
        )
        self._nested_graph = None
        self._nested_bindings = None
        if strategy != _ATOMIC_STRATEGY:
            if strategy == _BLOCK_SHARED_STRATEGY:
                clear, aggregate = _generated_block_shared_kernels(source.values.dtype, source.count, source.num_groups)
            else:
                clear, aggregate = keyed_kernels(
                    source.values.dtype, source.operation, source.count, source.num_groups,
                    indexed="indices" in source.arrays, bounded=source.extent is not None,
                )
            from taichi_forge.graph._graph import Arg, ArgKind, GraphBuilder

            symbols = {name: Arg(ArgKind.NDARRAY, name, a.dtype, ndim=1) for name, a in source.arrays.items()}
            builder = GraphBuilder(_capture_recipe_sources=False, _explicit_map_source_groups=())
            builder.dispatch(clear, *(symbols[name] for name in ("output", "indices") if name in symbols))
            builder.dispatch(aggregate, *symbols.values())
            self._nested_graph = builder.freeze()._compile_baseline(retained=True)
            self._nested_bindings = self._nested_graph.bind(source.arrays)
        self._plan = None
        self._program = None
        self._preparations = 0

    def _freeze_graph_recipe_source(self):
        # Each materialization owns its plans and scratch. Keep the fixed
        # arrays alive but never carry a launch plan across runtime resets.
        return _GraphKeyedAggregationNode(self._source, self._strategy)

    @property
    def graph_physical_plan_id(self):
        if "indices" in self._source.arrays or self._source.extent is not None:
            return self._source.manifests()[0].recipe_id
        return f"graph-keyed-aggregation:{self._strategy}"

    @property
    def _retained_jit_graph(self):
        return self._nested_graph

    def run(self):
        if self._nested_graph is not None:
            self._nested_graph.run(self._nested_bindings)
            return
        if self._plan is None:
            experimental_grouped_reduce(
                self._source.keys,
                self._source.values,
                self._source.output,
                op=self._source.operation,
                method=self._method,
                workspace=self._workspace,
            )
            self._plan = self._workspace._native_grouped_reduce_plan
            self._program = impl.get_runtime().prog
            if self._plan is None or not self._plan.matches_program(self._program):
                raise TaichiRuntimeError(
                    "Graph keyed aggregation did not publish a stable native plan"
                )
            self._preparations += 1
            return
        # Resource identity, dtype, shape, and method were frozen by this
        # Graph-owned action. Graph.run() has already rejected runtime drift.
        self._plan.invoke(self._program)

    def _export_aot(self, context):
        source = self._source
        names = {key: context.retained_arrays.require(a) for key, a in source.arrays.items()}
        for left, right in dict.fromkeys((names[a], names[b]) for a, b in _disjoint_pairs(names)):
            context.binding_constraints.append(dict(kind="disjoint", left=left, right=right))
        if self._nested_graph is not None:
            context.bound_graph(self._nested_graph, self._nested_bindings)
            return

        # Only the CUDA global sum maps to the builtin. A selected shared
        # table or ordered kernel must retain its own dispatches on reload.
        from taichi_forge.algorithms._planning._primitive_definitions import GroupedReduceDefinition
        from taichi_forge.algorithms._planning._plans import _native_plan_request_matches

        arrays = source.keys, source.values, source.output
        definition = GroupedReduceDefinition(source.count, source.num_groups, i32)
        semantic = definition.value_type, definition.op_id, source.count, source.num_groups
        if self._strategy != _ATOMIC_STRATEGY or (self._plan is not None and (
            self._plan.definition != definition
            or self._plan.method_name != "cuda_device_grouped_reduce_atomic_ndarray"
            or not _native_plan_request_matches(self._plan, "cuda_device_atomic", arrays, semantic)
        )):
            raise TaichiRuntimeError("AOT cannot reconstruct the selected keyed reduction")
        definition.bind(*arrays).lower(context)

    @property
    def backend_command_plan(self):
        fixed_kernel_route = self._strategy != _ATOMIC_STRATEGY
        command_count = len(_physical_stages(self._strategy))
        if self._strategy == _BLOCK_SHARED_STRATEGY:
            command_count = 1
        return BackendCommandPlan(
            backend=self._source.backend,
            command_count=command_count,
            command_count_exact=fixed_kernel_route,
            provider_replay=not fixed_kernel_route,
            fragmentation_reason=(
                ("forge_block_shared_dense_pipeline" if self._strategy == _BLOCK_SHARED_STRATEGY else self._method)
                if fixed_kernel_route
                else "provider_command_not_graph_integrated"
            ),
        )

    @property
    def graph_ir_node(self):
        return self._source.semantic_root.children[0]

    @property
    def debug_info(self):
        return {
            "kind": "graph_keyed_aggregation",
            "strategy": self._strategy,
            "method": self._method,
            "provider_preparations": self._preparations,
            "kernel_plan_preparations": 0,
            "nested_graph_replay": self._nested_graph is not None,
            "action_owned_bytes": self._source.action_owned_bytes(self._strategy),
            "workspace_bytes_peak": self._workspace.workspace_bytes_peak,
        }

    def _graph_provider_memory_report(self):
        return make_memory_report(
            "graph_keyed_aggregation",
            self._source.backend,
            (),
            ownership_scope="graph_native_action",
        )

    def _graph_provider_memory_identity(self):
        return ("graph_keyed_aggregation", id(self))


class _GraphKeyedAggregationNode(NativeGraphNode, FrozenNativeRecipeSource):
    def __init__(self, source, strategy):
        self._source = source
        self._strategy = strategy

    def materialize(self):
        return self.compile()

    def compile(self):
        for array in self._source.arrays.values():
            array._check_runtime()
        if self._source.extent is not None:
            self._source.extent._validate_current()
        return _GraphKeyedAggregationExecutable(self._source, self._strategy)


class _GraphKeyedAggregationRecipeSource:
    """Frozen semantics and generated complete aggregation strategies."""

    def __init__(self, keys, values, output, *, operation, indices=None, extent=None):
        self.arrays = _keyed_arrays(keys, values, output, operation, indices, extent)
        self.extent = extent
        self.backend = reduction_backend(values.dtype, operation)
        self.keys = keys
        self.values = values
        self.output = output
        self.operation = operation
        self.count = int(keys.shape[0])
        self.num_groups = int(output.shape[0])
        self.selected_recipe_id = ""
        self.selected_strategy = ""
        self._manifests = self._build_manifests()

    @property
    def semantics(self):
        identity, associativity, determinism = partition_properties(self.values.dtype, self.operation)
        return {
            "operation": self.operation,
            "dtype": str(self.values.dtype),
            "count": self.count,
            "num_groups": self.num_groups,
            "value_bytes": _dtype_nbytes(self.values.dtype),
            "invalid_key_policy": "ignore",
            "associativity": associativity,
            "determinism": determinism,
            **({"empty_group": identity} if self.operation != "sum" else {}),
            **_optional_ports(self.count, self.num_groups, "indices" in self.arrays, self.extent is not None),
            "keys": {"dtype": "i32", "shape": [self.count], "fixed_resource": True},
            "values": {
                "dtype": str(self.values.dtype),
                "shape": [self.count],
                "fixed_resource": True,
            },
            "output": {
                "dtype": str(self.output.dtype),
                "shape": [self.num_groups],
                "fixed_resource": True,
            },
        }

    @property
    def semantic_root(self):
        return SequentialRegion(
            (
                NativeCallNode(
                    name="graph_keyed_aggregation",
                    effects=tuple(
                        ResourceEffect(
                            "fixed_aggregation_" + name,
                            GraphAccess.WRITE if name in ("output", "indices") else GraphAccess.READ,
                        )
                        for name in self.arrays
                    ),
                    bindings=(),
                    temporaries=(),
                    opaque=True,
                ),
            ),
            name="graph",
        )

    def action_owned_bytes(self, strategy):
        return 0

    def _build_manifests(self):
        result = []
        strategies = []
        if self.backend == "cuda" and self.values.dtype == i32 and self.operation == "sum":
            impl.get_runtime().materialize()
            if _prog_available(impl.get_runtime().prog, "cuda_device_grouped_reduce_available"):
                strategies.append(_ATOMIC_STRATEGY)
            if self.num_groups <= _BLOCK_SHARED_MAX_GROUPS and self.count <= 2**31 - _BLOCK_SHARED_DIM:
                strategies.append(_BLOCK_SHARED_STRATEGY)
        if not strategies:
            scatter = str(self.values.dtype) in ("i32", "u32") and "indices" not in self.arrays and self.extent is None
            strategies.append(_SCATTER_STRATEGY if scatter else _ORDERED_STRATEGY)
        for strategy in strategies:
            owned = self.action_owned_bytes(strategy)
            result.append(
                _GraphKeyedAggregationRecipeManifest.from_payload(
                    {
                        "algorithm": "keyed_aggregation",
                        "strategy": strategy,
                        "semantics": self.semantics,
                        "topology": {
                            "kind": strategy,
                            "block_dim": (
                                _BLOCK_SHARED_DIM
                                if strategy == _BLOCK_SHARED_STRATEGY
                                else 0
                            ),
                            "stage_count": len(_physical_stages(strategy)),
                            "dense_group_limit": (
                                _BLOCK_SHARED_MAX_GROUPS
                                if strategy == _BLOCK_SHARED_STRATEGY
                                else 0
                            ),
                            "static_shared_bytes": (
                                self.num_groups * _dtype_nbytes(self.values.dtype)
                                if strategy == _BLOCK_SHARED_STRATEGY
                                else 0
                            ),
                        },
                        "physical_stages": _physical_stages(strategy),
                        "workspace": {
                            "ownership": ("graph_native_action" if owned else "none"),
                            "action_owned_bytes": owned,
                            "provider_shared_scope": (
                                "cuda_grouped_reduce_provider"
                                if strategy == _ATOMIC_STRATEGY
                                else "none"
                            ),
                        },
                        "submission": {
                            "resource_binding": "fixed_graph_action",
                            "exclusive": True,
                        },
                    }
                )
            )
        return tuple(result)

    def manifests(self):
        return self._manifests

    def materialize(
        self,
        builder,
        requested_recipe_id=None,
        *,
        record_selection=True,
    ):
        by_id = {manifest.recipe_id: manifest for manifest in self._manifests}
        if requested_recipe_id is None:
            manifest = self._manifests[0]
        else:
            try:
                manifest = by_id[requested_recipe_id]
            except KeyError as error:
                raise TaichiRuntimeError(
                    "requested Graph keyed aggregation recipe is absent from "
                    "this typed definition"
                ) from error
        builder._append_native(
            _GraphKeyedAggregationNode(self, manifest.strategy),
            prewarm=False,
            admission="explicit",
        )
        if record_selection:
            self.selected_recipe_id = manifest.recipe_id
            self.selected_strategy = manifest.strategy
        return manifest


def append_graph_keyed_aggregation(
    builder,
    keys,
    values,
    output,
    *,
    op="sum",
    indices=None,
    extent=None,
    requested_recipe_id=None,
):
    source = _GraphKeyedAggregationRecipeSource(
        keys,
        values,
        output,
        operation=op,
        indices=indices,
        extent=extent,
    )
    source.materialize(builder, requested_recipe_id)
    return source


__all__ = []
