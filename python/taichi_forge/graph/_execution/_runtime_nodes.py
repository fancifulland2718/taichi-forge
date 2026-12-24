"""Runtime argument handling, compiled dispatches and native calls."""

from dataclasses import dataclass
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import Ndarray, ScalarNdarray, StructNdarray
from taichi_forge.lang._storage_view import (
    DenseNdarrayView,
    analyze_storage_alias,
    describe_storage,
    ndarray_view,
    validate_storage_owner,
)
from taichi_forge.lang._texture import Texture, TextureCollection
from taichi_forge.lang.argpack import ArgPack
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.field import ScalarField
from taichi_forge.lang.matrix import Matrix, MatrixField
from taichi_forge.types.ray_type import _AccelerationStructureResource
from taichi_forge.graph._native import (
    BackendCommandGraphAction,
    NativeActionManifest,
    ProviderOwnedNdarrayBinding,
    _CudaGraphCaptureRecipe,
    native_action_manifest,
)
from taichi_forge.graph._ir import DispatchNode, SequentialRegion
from taichi_forge.graph._construction._arguments import _runtime_arg_names
from taichi_forge.graph._construction._dispatch import _backend_name


def _optix_scene_signature(value):
    # Native-only scene ports never become Kernel IValues. Keep optional OptiX
    # imports off ordinary scalar/array Graph calls, and admit concrete owners.
    if type(value).__module__ != "taichi_forge.hardware._optix":
        return None
    from taichi_forge.hardware._optix import OptixInstanceScene, OptixTriangleScene

    if type(value) not in (OptixInstanceScene, OptixTriangleScene):
        return None
    value._validate_lifetime()
    if value._runtime_prog is not impl.get_runtime().prog:
        raise TaichiRuntimeError("Graph OptiX scene belongs to another runtime")
    return ("optix_scene", id(value), value._runtime_generation, value._scene.value)


class _NativeReplayExecutable:
    def __init__(self, nodes):
        self._nodes = tuple(nodes)

    def prewarm(self):
        for node in self._nodes:
            node.executable.prewarm()
        return self

    def run(self, context, temporaries=None):
        for node in self._nodes:
            node.run(context, temporaries)


@dataclass(frozen=True)
class _PublicationVariant:
    compiled_graph: object
    disjoint_pairs: tuple
    skipped_indices: frozenset

    @property
    def skipped(self):
        return len(self.skipped_indices)


class _PublicationGuard:
    """Certify one binding frame before entering the submission transaction."""

    def __init__(self, pairs):
        self.pairs = tuple(sorted(set(pairs)))
        self._tokens = None

    def admits(self, arguments):
        # Cache only successful proofs for ordinary immutable allocations.
        # Views can change owner or byte range. Re-describe those every time.
        tokens = []
        arrays = []
        for extent, writer in self.pairs:
            state = arguments[extent].state
            value = arguments[writer]
            if value is state:
                return False
            if type(value) is ScalarNdarray and value.grad is None:
                tokens.extend((state._runtime_binding_token, value._runtime_binding_token))
            elif not isinstance(value, DenseNdarrayView):
                return False
            arrays.append((state, value))
        stable = len(tokens) == 2 * len(arrays) and None not in tokens
        if stable and self._tokens == tokens:
            return True
        for state, value in arrays:
            try:
                left, right = describe_storage(state), describe_storage(value)
                if (
                    validate_storage_owner(left) != "kNone"
                    or validate_storage_owner(right) != "kNone"
                    or analyze_storage_alias(left, right) != "kProvenDisjoint"
                ):
                    return False
            except (TypeError, ValueError, RuntimeError):
                return False
        if stable:
            self._tokens = tokens
        return True


class _CGraphJITExecutable:
    def __init__(self, compiled_graph, publication_variant=None):
        self.compiled_graph = compiled_graph
        self._jit_cache = _ti_core.CompiledGraphJITCache()
        self.publication_variant = publication_variant
        self._publication_cache = None
        self._publication_selected = False

    def prewarm(self):
        return self

    def run(self, context, temporaries=None):
        args = context.flattened_args(getattr(self, "recording_runtime_arg_names", None))
        if self.publication_variant is not None and context.reuse_publications:
            if self._publication_cache is None:
                self._publication_cache = _ti_core.CompiledGraphJITCache()
            self.publication_variant.compiled_graph.jit_run_cached(
                context.compile_config(), args, self._publication_cache
            )
            self._publication_selected = True
            return
        self.compiled_graph.jit_run_cached(context.compile_config(), args, self._jit_cache)
        self._publication_selected = False

    def run_cuda_concurrent_batch(self, context):
        self.compiled_graph.jit_run_cached_cuda_concurrent_batch(
            context.compile_config(), context.flattened_args(), self._jit_cache
        )

    def invalidate_runtime(self, preserve_executables=False):
        for cache in (self._jit_cache, self._publication_cache):
            if cache is not None:
                if preserve_executables:
                    cache.retire_snode_tree_runtime_state()
                else:
                    cache.clear_runtime_state()

    def _selected_stats(self, diagnostic):
        ordinary = self._jit_cache._debug_graph_stats(diagnostic)
        if self._publication_cache is None:
            return ordinary
        reused = self._publication_cache._debug_graph_stats(diagnostic)
        if self._publication_selected:
            variant = self.publication_variant
            result, other = reused, ordinary
            result["publication_prepare_skips"] = variant.skipped
            result["variant_physical_dispatches"] = variant.compiled_graph._composer_stats[
                "physical_dispatches"
            ]
        else:
            result, other = ordinary, reused
        return self._include_other_cache(result, other)

    @staticmethod
    def _include_other_cache(result, other):
        # Task topology describes the last route. Both caches can retain
        # storage after rebinding. Per-route counters cannot then be complete.
        if other["known_compiled_dispatches"]:
            result["diagnostics_counters_complete"] = False
        for field in (
            "known_persistent_argument_bytes", "known_deferred_host_argument_bytes",
            "known_bounded_control_bytes",
        ):
            result[field] += other[field]
        return result

    @property
    def debug_graph_stats(self):
        return self._selected_stats(True)

    @property
    def snapshot_graph_stats(self):
        return self._selected_stats(False)


class _GraphRunContext:
    _empty_args = {}

    def __init__(self):
        self._args = None
        self._flattened_args = None
        self._compile_config = None
        self._last_arg_signature = None
        self._last_flattened = None
        self._scoped_arg_names = ()
        self._trace_recorder = None
        self._native_actions = None

    def begin(
        self,
        args,
        fixed_args=None,
        trace_recorder=None,
        *,
        flattened_args=None,
        native_actions=None,
        reuse_publications=False,
    ):
        self.reuse_publications = reuse_publications
        if flattened_args is not None and fixed_args:
            raise TaichiRuntimeError(
                "A preflattened Graph binding frame cannot be merged with fixed bindings"
            )
        if fixed_args:
            overlap = fixed_args.keys() & args.keys()
            if overlap:
                raise TaichiRuntimeError(
                    "Graph runtime arguments collide with provider-owned "
                    "fixed bindings: " + ", ".join(sorted(overlap))
                )
            merged = dict(fixed_args)
            merged.update(args)
            self._args = merged
        else:
            self._args = args
        self._flattened_args = flattened_args
        self._trace_recorder = trace_recorder
        self._native_actions = native_actions

    def end(self):
        # Runtime resource completion is owned by the native Program registry.
        # Keeping the Python argument dict here after submission only delays
        # wrapper retirement and can pin arbitrarily large user object graphs.
        # The generation-qualified flattened fast cache remains reusable.
        self._args = None
        self._flattened_args = None
        self._trace_recorder = None
        self._native_actions = None
        if self._scoped_arg_names:
            # Raw calls borrow these aliases for this invocation only. Pinning
            # them in the replay cache blocks safe shared-buffer recycling.
            # Explicit BindingVersions still retain their prepared snapshots;
            # native completion retains in-flight storage independently.
            for name in self._scoped_arg_names:
                self._last_flattened.pop(name, None)
            self._last_arg_signature = tuple(
                entry for entry in self._last_arg_signature
                if entry[0] not in self._scoped_arg_names
            )
            self._scoped_arg_names = ()

    def begin_control_trace(self, node):
        recorder = self._trace_recorder
        if recorder is None:
            return None
        return recorder.begin(node)

    def set_control_trace_iteration(self, node, iteration):
        recorder = self._trace_recorder
        if recorder is not None:
            recorder.set_iteration(node, iteration)

    def end_control_trace(self, frame, report):
        if frame is not None:
            self._trace_recorder.end(frame, report)

    def abort_control_trace(self, frame):
        if frame is not None:
            self._trace_recorder.abort(frame)

    def control_trace_enabled(self):
        return self._trace_recorder is not None

    def runtime_args(self):
        return self._args

    def compile_config(self):
        if self._compile_config is None:
            self._compile_config = impl.get_runtime().prog.config()
        return self._compile_config

    def flattened_args(self, arg_names=None):
        if self._flattened_args is None:
            self._flattened_args = self._flatten_runtime_args(self._args)
        if arg_names is not None and not arg_names.issubset(self._flattened_args):
            raise TaichiRuntimeError(
                "CGraph segment requested undeclared runtime arguments"
            )
        # The CompiledGraph Python binding iterates the compiled segment's own
        # declarations and constructs a node-local C++ IValue map. Passing the
        # shared flattened dict here is therefore a zero-copy filtered view;
        # slicing it again in Python adds two dict copies to every mixed run.
        return self._flattened_args

    def _flatten_runtime_args(self, args):
        if not args:
            return self._empty_args

        from taichi_forge.lang.device_extent import DeviceExtent

        signature = []
        dynamic_items = []
        scoped_names = []
        has_argpacks = False
        arch = self.compile_config().arch
        runtime_storage_backend = arch in (
            _ti_core.Arch.x64,
            _ti_core.Arch.arm64,
            _ti_core.Arch.cuda,
            _ti_core.Arch.vulkan,
        )
        if arch == _ti_core.Arch.cuda:
            ndarray_consumer = "graph_capture"
            ndarray_mode = "capture"
        else:
            ndarray_consumer = "graph_replay"
            ndarray_mode = "replay"
        for k, v in args.items():
            if isinstance(v, ArgPack):
                from taichi_forge.graph._argpack import runtime_pack

                has_argpacks = True
                signature.append((k, "argpack"))
                dynamic_items.append((k, runtime_pack(v, arch)))
            elif isinstance(v, DeviceExtent):
                v._validate_current()
                signature.append(
                    (
                        k, "device_extent", v.binding.allocation_identity,
                        v.state._runtime_binding_token,
                    )
                )
            elif isinstance(v, (Ndarray, ProviderOwnedNdarrayBinding)):
                if v.arr is None:
                    raise TaichiRuntimeError(
                        "Cannot submit an Ndarray to Graph.run() after its Taichi runtime has been reset"
                    )
                # Backend allocation IDs and pybind native wrappers may both
                # be reused after retirement. Retain a logical lifetime token,
                # without keeping the high-level array or its buffer alive.
                entry = (
                    k, "ndarray", v._runtime_allocation_identity,
                    v._runtime_binding_token,
                )
                if isinstance(v, Ndarray) and v.grad is not None:
                    entry += (
                        "gradient", v.grad._runtime_allocation_identity,
                        v.grad._runtime_binding_token,
                    )
                signature.append(entry)
            elif isinstance(v, (DenseNdarrayView, ScalarField, MatrixField)):
                signature.append((k, "dense_storage", id(v)))
                if getattr(v, "_graph_submission_guard", None) is not None:
                    scoped_names.append(k)
            elif isinstance(v, Texture):
                if v.tex is None:
                    raise TaichiRuntimeError(
                        "Cannot submit a Texture to Graph.run() after its Taichi runtime has been reset"
                    )
                signature.append((k, "texture", id(v), id(v.tex)))
            elif isinstance(v, TextureCollection):
                if v.collection is None:
                    raise TaichiRuntimeError(
                        "Cannot submit a TextureCollection to Graph.run() after "
                        "its Taichi runtime has been reset"
                    )
                signature.append((k, "texture_collection", v.snapshot_id))
            elif isinstance(v, _AccelerationStructureResource):
                v._validate_lifetime()
                if v._runtime_prog is not impl.get_runtime().prog:
                    raise TaichiRuntimeError(
                        "Graph acceleration structure belongs to another runtime"
                    )
                signature.append(
                    (k, "acceleration_structure", v._runtime_generation, v._handle)
                )
            elif isinstance(v, Matrix):
                signature.append((k, "matrix"))
                dynamic_items.append((k, v.entries))
            elif isinstance(v, (int, float)):
                signature.append((k, "scalar", type(v)))
                dynamic_items.append((k, v))
            elif (native_scene := _optix_scene_signature(v)) is not None:
                signature.append((k, *native_scene))
            else:
                raise TaichiRuntimeError(
                    "Only Python scalars, ti.Matrix, ti.Ndarray, ArgPack, DeviceExtent, "
                    "canonical dense Field, DenseNdarrayView, Texture, "
                    "TextureCollection, "
                    "and InstanceTLAS are supported "
                    "as "
                    f"runtime arguments but got {type(v)}"
                )

        signature = tuple(signature)
        if signature == self._last_arg_signature:
            flattened = self._last_flattened
        else:
            flattened = {}
            previous_signatures = {
                entry[0]: entry for entry in (self._last_arg_signature or ())
            }
            previous_flattened = self._last_flattened or {}
            for entry, (k, v) in zip(signature, args.items()):
                # A new result/terminal buffer must not force every unchanged
                # workspace/provider argument to rebuild its storage view.
                # Reuse the same generation-qualified identity as the whole-
                # frame fast path, and retain only the latest frame. Dynamic
                # scalar/matrix values are still refreshed below.
                if previous_signatures.get(k) == entry and k in previous_flattened:
                    flattened[k] = previous_flattened[k]
                    continue
                if isinstance(v, DeviceExtent):
                    state = v.state
                    if runtime_storage_backend:
                        flattened[k] = (
                            state.arr,
                            state._runtime_storage_argument(
                                ndarray_consumer, ndarray_mode
                            ),
                        )
                    else:
                        flattened[k] = state.arr
                elif isinstance(v, (Ndarray, ProviderOwnedNdarrayBinding)):
                    if runtime_storage_backend and not isinstance(v, StructNdarray):
                        flattened[k] = (
                            v.arr,
                            v._runtime_storage_argument(ndarray_consumer, ndarray_mode),
                        )
                        if has_argpacks and isinstance(v, Ndarray) and v.grad is not None:
                            flattened[k] += (v.grad.arr,)
                    else:
                        flattened[k] = v.arr
                elif isinstance(v, (DenseNdarrayView, ScalarField, MatrixField)):
                    if not runtime_storage_backend:
                        raise TaichiRuntimeError(
                            "Dense storage Graph runtime arguments are supported "
                            "on CPU, CUDA, and Vulkan"
                        )
                    view = v if isinstance(v, DenseNdarrayView) else ndarray_view(v)
                    # Managed CUDA imports are replay-only. Asking for capture
                    # first would raise on every one-shot borrow.
                    if getattr(view, "_cuda_dlpack", False):
                        flattened[k] = (
                            view, view._runtime_storage_argument("graph_replay", "replay")
                        )
                        continue
                    try:
                        runtime_argument = view._runtime_storage_argument(
                            ndarray_consumer, ndarray_mode
                        )
                    except ValueError:
                        if arch != _ti_core.Arch.cuda:
                            raise
                        runtime_argument = view._runtime_storage_argument(
                            "graph_replay", "replay"
                        )
                    flattened[k] = (view, runtime_argument)
                elif isinstance(v, Texture):
                    flattened[k] = v.tex
                elif isinstance(v, TextureCollection):
                    flattened[k] = v.collection
                elif isinstance(v, _AccelerationStructureResource):
                    flattened[k] = (
                        v._runtime_prog, v._kernel_resource_descriptor().handle
                    )
            self._last_arg_signature = signature
            self._last_flattened = flattened
        self._scoped_arg_names = tuple(scoped_names)
        for k, v in dynamic_items:
            flattened[k] = v
        return flattened


def _recordable_cuda_capture(action, backend):
    recording = action.backend_command_recording
    if backend != "cuda" or recording is None or recording.replay_mode != "stream_capture":
        return None
    recipe = getattr(recording, "_cuda_capture_recipe", None)
    return recipe if isinstance(recipe, _CudaGraphCaptureRecipe) else None


class _CompiledCGraphNode(_CGraphJITExecutable):
    needs_runtime_args = True

    def __init__(
        self,
        compiled_graph,
        dispatch_count,
        runtime_arg_names=(),
        ir_node=None,
        recording_dispatches=(),
        lifetime_leases=(),
        source_native_count=0,
        region_kind="cgraph",
        fixed_runtime_args=None,
        temporary_actions=(),
        native_action_manifests=(),
        recipe_operations=(),
        recording_operations=(),
        parallel_dispatch_groups=(),
        publication_variant=None,
    ):
        super().__init__(compiled_graph, publication_variant)
        self.dispatch_count = dispatch_count
        composer_stats = dict(getattr(compiled_graph, "_composer_stats", {}))
        self.physical_dispatch_count = int(
            composer_stats.get("physical_dispatches", dispatch_count)
        )
        self.composer_applied_groups = int(composer_stats.get("applied_groups", 0))
        self.composer_source_groups = tuple(
            tuple(None if item is None else f"dispatch:{int(item)}" for item in group)
            for group in composer_stats.get("source_groups", ())
        )
        self.composer_lowering_available = bool(
            composer_stats.get("lowering_available", False)
        )
        self.recording_runtime_arg_names = frozenset(runtime_arg_names)
        self.fixed_runtime_args = dict(
            {} if fixed_runtime_args is None else fixed_runtime_args
        )
        self.temporary_actions = tuple(temporary_actions)
        self.native_action_manifests = tuple(native_action_manifests)
        self.recipe_operations = tuple(recipe_operations)
        self.recording_operations = tuple(recording_operations)
        self.parallel_backend = _backend_name(_ti_core.arch_name(impl.current_cfg().arch))
        self.parallel_dispatch_groups = tuple(
            tuple(int(index) for index in group) for group in parallel_dispatch_groups
        )

        if not all(
            isinstance(manifest, NativeActionManifest)
            for manifest in self.native_action_manifests
        ):
            raise TaichiRuntimeError(
                "CGraph native action manifests must contain "
                "NativeActionManifest values"
            )
        self.temporary_runtime_arg_names = frozenset().union(
            *(frozenset(action.temporary_bindings) for action in self.temporary_actions)
        )
        self.derived_runtime_arg_names = frozenset(
            binding.name
            for manifest in self.native_action_manifests
            for binding in manifest.derived_runtime_bindings
        )
        if not self.fixed_runtime_args.keys() <= self.recording_runtime_arg_names:
            raise TaichiRuntimeError(
                "CGraph fixed bindings must be declared runtime arguments"
            )
        if not self.temporary_runtime_arg_names <= self.recording_runtime_arg_names:
            raise TaichiRuntimeError(
                "CGraph temporary bindings must be declared runtime arguments"
            )
        if not self.derived_runtime_arg_names <= self.recording_runtime_arg_names:
            raise TaichiRuntimeError(
                "CGraph derived bindings must be declared runtime arguments"
            )
        if self.fixed_runtime_args.keys() & self.temporary_runtime_arg_names:
            raise TaichiRuntimeError(
                "CGraph fixed and temporary bindings must be disjoint"
            )
        self.runtime_arg_names = self.recording_runtime_arg_names.difference(
            (
                *self.fixed_runtime_args,
                *self.temporary_runtime_arg_names,
                *self.derived_runtime_arg_names,
            )
        )
        self.recording_dispatches = tuple(
            _normalize_recording_dispatch(dispatch) for dispatch in recording_dispatches
        )
        self.lifetime_leases = tuple(lifetime_leases)
        self.source_native_count = int(source_native_count)
        if self.source_native_count != len(self.native_action_manifests):
            raise TaichiRuntimeError(
                "CGraph source_native_count must match its native action manifests"
            )
        self.region_kind = region_kind
        self.ir_node = ir_node or SequentialRegion(
            tuple(
                DispatchNode(name=f"dispatch_{index}")
                for index in range(dispatch_count)
            ),
            name="cgraph",
        )
        dependency_info = getattr(compiled_graph, "_snode_tree_dependency_info", None)
        if dependency_info is None:
            dependency_info = (
                (*dependency, 0)
                for dependency in getattr(
                    compiled_graph, "_snode_tree_dependencies", ()
                )
            )
        self.snode_tree_dependency_info = frozenset(
            tuple(dependency) for dependency in dependency_info
        )
        self.snode_tree_dependencies = frozenset(
            dependency[:2] for dependency in self.snode_tree_dependency_info
        )

    @property
    def debug_info(self):
        info = {"kind": self.region_kind, "dispatch_count": self.dispatch_count}
        if self.physical_dispatch_count != self.dispatch_count:
            info["physical_dispatch_count"] = self.physical_dispatch_count
        if self.composer_applied_groups:
            info["composed_two_map_groups"] = self.composer_applied_groups
        if self.source_native_count:
            info["lowered_native_count"] = self.source_native_count
        if self.parallel_dispatch_groups:
            info["parallel_dispatch_groups"] = self.parallel_dispatch_groups
        return info

_DEFAULT_NATIVE_RECORDABLE_ACTION = object()


class _CompiledNativeGraphNode:
    snode_tree_dependencies = frozenset()
    snode_tree_dependency_info = frozenset()
    dispatch_count = 0
    source_native_count = 1
    region_kind = "native"

    def __init__(
        self,
        executable,
        recordable_action=_DEFAULT_NATIVE_RECORDABLE_ACTION,
    ):
        self.executable = executable
        self.recordable_action = (
            executable.recordable_action
            if recordable_action is _DEFAULT_NATIVE_RECORDABLE_ACTION
            else recordable_action
        )
        self.action_manifest = native_action_manifest(
            executable, self.recordable_action
        )
        self.native_action_manifests = (self.action_manifest,)
        self.ir_node = executable.graph_ir_node
        schema = self.action_manifest.runtime_bindings
        derived_schema = self.action_manifest.derived_runtime_bindings
        if any(not binding.required for binding in schema):
            raise TaichiRuntimeError(
                "Optional native Graph runtime arguments are not supported"
            )
        if any(not binding.required for binding in derived_schema):
            raise TaichiRuntimeError(
                "Optional native Graph derived arguments are not supported"
            )
        public_runtime_arg_names = frozenset(binding.name for binding in schema)
        self.derived_runtime_arg_names = frozenset(
            binding.name for binding in derived_schema
        )
        self.temporary_names = frozenset(
            requirement.name for requirement in self.action_manifest.temporaries
        )
        self.fixed_runtime_args = (
            {}
            if self.recordable_action is None
            else dict(self.recordable_action.fixed_bindings)
        )
        temporary_binding_map = (
            {}
            if self.recordable_action is None
            else dict(self.recordable_action.temporary_bindings)
        )
        if any(
            not isinstance(symbol, str)
            or not symbol
            or not isinstance(requirement, str)
            or not requirement
            for symbol, requirement in temporary_binding_map.items()
        ):
            raise TaichiRuntimeError(
                "Recordable action temporary bindings must map nonempty "
                "symbol names to nonempty requirement names"
            )
        if (
            self.recordable_action is not None
            and set(temporary_binding_map.values()) != self.temporary_names
        ):
            raise TaichiRuntimeError(
                "Recordable action temporary bindings must cover exactly its "
                "Graph temporary requirements"
            )
        self.temporary_binding_map = temporary_binding_map
        self.temporary_runtime_arg_names = frozenset(temporary_binding_map)
        self.temporary_actions = (
            () if not temporary_binding_map else (self.recordable_action,)
        )
        overlap = public_runtime_arg_names & self.fixed_runtime_args.keys()
        if overlap:
            raise TaichiRuntimeError(
                "Recordable action fixed bindings overlap public runtime "
                "arguments: " + ", ".join(sorted(overlap))
            )
        private_overlap = self.temporary_runtime_arg_names & (
            public_runtime_arg_names
            | self.derived_runtime_arg_names
            | self.fixed_runtime_args.keys()
        )
        if private_overlap:
            raise TaichiRuntimeError(
                "Recordable action temporary symbols overlap public or fixed "
                "arguments: " + ", ".join(sorted(private_overlap))
            )
        derived_overlap = self.derived_runtime_arg_names & (
            public_runtime_arg_names | self.fixed_runtime_args.keys()
        )
        if derived_overlap:
            raise TaichiRuntimeError(
                "Recordable action derived bindings overlap public or fixed "
                "arguments: " + ", ".join(sorted(derived_overlap))
            )
        self.recording_runtime_arg_names = frozenset(
            (
                *public_runtime_arg_names,
                *self.derived_runtime_arg_names,
                *self.fixed_runtime_args.keys(),
                *self.temporary_runtime_arg_names,
            )
        )
        self.runtime_arg_names = public_runtime_arg_names
        # Even an argument-free backend recording needs the prepared native
        # action context. Its public argument schema can still be empty.
        self.needs_runtime_args = bool(self.recording_runtime_arg_names) or isinstance(
            self.recordable_action, BackendCommandGraphAction
        )
        self.lifetime_leases = (
            executable,
            *tuple(executable.lifetime_leases),
        )
        if self.recordable_action is not None:
            recording = self.recordable_action.backend_command_recording
            if recording is None:
                recorder_names = frozenset().union(
                    *(
                        _runtime_arg_names(args)
                        for _, args in self.recordable_action.dispatches
                    )
                )
            else:
                recorder_names = frozenset(recording.binding_names)
            required_private_names = frozenset(
                (
                    *self.fixed_runtime_args,
                    *self.temporary_runtime_arg_names,
                )
            )
            # A private parent can be consumed through a declared derived
            # view without becoming a redundant physical kernel argument.
            dependencies = dict(self.action_manifest.binding_dependencies)
            required_names = set(recorder_names)
            pending = list(recorder_names)
            for name in pending:
                for parent in dependencies.get(name, ()):
                    if parent not in required_names:
                        required_names.add(parent)
                        pending.append(parent)
            complete = required_names == self.recording_runtime_arg_names
            valid_subset = (
                self.recordable_action.allows_unused_public_bindings
                and recorder_names <= self.recording_runtime_arg_names
                and required_private_names <= required_names
            )
            if not complete and not valid_subset:
                raise TaichiRuntimeError(
                    "Recordable action bindings must match its public, "
                    "derived, temporary, and fixed bindings"
                )

    def run(self, context, temporaries=None):
        if isinstance(self.recordable_action, BackendCommandGraphAction):
            prepared = context._native_actions
            if prepared is not None and self in prepared:
                return prepared[self]()
            all_args = context.runtime_args()
            names = self.recordable_action.backend_command_recording.binding_names
            bindings = {name: all_args[name] for name in names}
            return self.recordable_action.execute_graph_validated(bindings)
        runtime_args = None
        if self.needs_runtime_args:
            all_args = context.runtime_args()
            runtime_args = {name: all_args[name] for name in self.runtime_arg_names}
        if not self.temporary_names:
            if runtime_args is None:
                return self.executable.run()
            return self.executable.run(runtime_args)
        if temporaries is None or not self.temporary_names.issubset(temporaries):
            raise TaichiRuntimeError(
                "Native Graph temporary requirements were not materialized"
            )
        bindings = {name: temporaries[name] for name in self.temporary_names}
        return self.executable.run_with_graph_temporaries(bindings, runtime_args)

    @property
    def debug_info(self):
        info = dict(self.executable.debug_info)
        if self.recordable_action is not None:
            info["recordable_action"] = self.recordable_action.capabilities.to_dict()
            info["fixed_binding_count"] = len(self.fixed_runtime_args)
        return info


class _FrozenNativeGraphNode(_CompiledNativeGraphNode):
    """Root native metadata without the executable or its resource owners.

    Only an explicit provider freeze hook can produce this node. It is replaced
    at compile/materialization, never dispatched or lazily restored at replay.
    """

    def __init__(self, node, source):
        self.__dict__.update(node.__dict__)
        self._frozen_debug_info = node.debug_info
        self.executable = source
        self.recordable_action = None
        self.lifetime_leases = ()

    @property
    def debug_info(self):
        return dict(self._frozen_debug_info)

    def materialize(self):
        return _CompiledNativeGraphNode(self.executable.materialize())


@dataclass(frozen=True)
class _RecordingDispatch:
    kernel: object
    args: tuple
    dispatch_packet: object = None
    # Only set on the conservative prepare following a specialized producer.
    publication_gap: int = 0


def _normalize_recording_dispatch(dispatch):
    if isinstance(dispatch, _RecordingDispatch):
        return _RecordingDispatch(
            dispatch.kernel,
            tuple(dispatch.args),
            dispatch.dispatch_packet,
            dispatch.publication_gap,
        )
    if len(dispatch) == 2:
        kernel, args = dispatch
        packet = None
    elif len(dispatch) == 3:
        kernel, args, packet = dispatch
    else:
        raise TaichiRuntimeError(
            "A Graph recording dispatch must contain kernel/args and an "
            "optional indirect packet"
        )
    return _RecordingDispatch(kernel, tuple(args), packet)
