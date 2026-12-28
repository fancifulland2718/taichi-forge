"""Cold adoption of a selected JIT recipe into an independent GPU instance."""

import ctypes
import hashlib

from taichi_forge._lib import core
from taichi_forge.graph._lowering import GraphLoweringContext, lower_frozen_graph
from taichi_forge.graph._lowering.array_sources import SourceArrayBindings
from taichi_forge.graph._lowering.arrays import RetainedArrayBindings
from taichi_forge.graph._lowering.constraints import export_constraints
from taichi_forge.graph._lowering.resource_bindings import ResourceInputBindings
from taichi_forge.graph._lowering.resource_sources import SourceResourceBindings
from taichi_forge.hardware._ray import AabbBLAS, InstanceTLAS, TriangleBLAS, TriangleScene
from taichi_forge.lang import impl
from taichi_forge.lang._ndarray import Ndarray, StructNdarray
from taichi_forge.lang._texture import Texture
from taichi_forge.lang.argpack import ArgPack
from taichi_forge.lang._storage_view import DenseNdarrayView, ndarray_view
from taichi_forge.lang.field import ScalarField
from taichi_forge.lang.matrix import MatrixField
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge_runtime.aot import ExecutionPlan, Scalar
from taichi_forge_runtime.aot._domain import ExecutionDomain
from taichi_forge_runtime.aot._runtime import Module, NativeResource, NdArray as AotNdArray


def execution_domain(*, capacity=2, instance_capacity=64, priority=0, gpu_timing=False, queue="compute"):
    """Create an independent CUDA stream or Vulkan queue on this Program.

    Prepare immutable instances with ``graph.prepare(..., execution_domain=...)``.
    Explicit close/reset drains accepted work. Dropping a domain handle only
    releases that handle; the Program retains its resources until retirement.
    Vulkan requires an unused device-created queue and timeline support.
    queue="graphics" requests a graphics+compute family. Qualified flat plans
    may borrow owned color/depth Textures. A writer holds an exclusive image
    loan until instance retirement; ordinary access is rejected during it.
    """
    from taichi_forge.aot import borrow_runtime

    owner = impl.get_runtime()
    with owner._graph_execution_runtime_lock:
        if impl.current_cfg().arch not in (core.Arch.cuda, core.Arch.vulkan):
            raise NotImplementedError("Graph execution domains require CUDA or Vulkan")
        runtime = owner._graph_execution_runtime
        if runtime is None:
            runtime = borrow_runtime()
            owner._graph_execution_runtime = runtime
        return runtime.execution_domain(
            capacity=capacity, instance_capacity=instance_capacity, priority=priority, gpu_timing=gpu_timing, queue=queue
        )


class _JitRetainedArrays(RetainedArrayBindings):
    def declare_snapshot(self, *args, **kwargs):
        return self.context.data_resource()

    def require(self, owner):
        if not isinstance(owner, (Ndarray, DenseNdarrayView, ScalarField, MatrixField)):
            return super().require(owner)
        context = self.context
        if isinstance(owner, Ndarray):
            private = self.private_arrays.get(context.source_arrays.identity(owner))
            if private is not None:
                return private
        if isinstance(owner, DenseNdarrayView) and isinstance(owner._source, Ndarray):
            if context.source_arrays.identity(owner._source) in self.private_arrays:
                return super().require(owner)
        identity = id(owner)
        previous = context.live_names.get(identity)
        if previous is not None:
            return previous
        view = owner if isinstance(owner, (Ndarray, DenseNdarrayView)) else ndarray_view(owner)
        name = context._name("live")
        context.live_arrays[name] = view
        context.live_names[identity] = name
        return name


class _JitContext(GraphLoweringContext):
    def __init__(self, graph, arguments):
        spec = graph._spec
        super().__init__(
            impl.current_cfg().arch,
            set(spec.runtime_arg_names) | set(spec.fixed_runtime_args),
            source_arrays=SourceArrayBindings(None, spec.fixed_runtime_args),
            source_resources=SourceResourceBindings(
                {name: value for name, value in arguments.items()
                 if isinstance(value, ArgPack) or type(value) in (Texture, InstanceTLAS)},
                spec.fixed_runtime_args,
            ),
            resource_inputs=ResourceInputBindings(None, spec.fixed_runtime_args),
        )
        self.imports = []
        self._source_arguments = dict(arguments)
        self.scalar_types = {}
        self.live_arrays = {}
        self.live_names = {id(value): name for name, value in arguments.items() if isinstance(value, (Ndarray, DenseNdarrayView))}
        self.live_blobs = {}
        self.live_images = {}
        self.live_acceleration_structures = {}
        self.data_payloads = {}
        self._readonly_data_owners = {}
        self.retained_arrays = _JitRetainedArrays(self)

    def _capture_private_array(self, owner):
        # Fixed recording inputs are live loans in JIT. The shared lowering
        # still checks each frozen binding; no AOT snapshot is taken here.
        return isinstance(owner, Ndarray) and not isinstance(owner, StructNdarray)

    def data_resource(
        self, owner=None, data=None, *, shape=(), dtype=None, element_shape=(), layout=None,
        name=None, readonly=False, usage=None,
    ):
        from taichi_forge.graph._lowering.array_data import array_resource_fields

        if not readonly or type(data) is not bytes or name is not None:
            raise TaichiRuntimeError("JIT preparation requires a live storage loan for retained Field views/provider data")
        fields = array_resource_fields(shape=shape, dtype=dtype, element_shape=element_shape, layout=layout)
        key = hashlib.sha256(data).hexdigest()
        if self.data_payloads.setdefault(key, data) != data:
            raise ValueError("JIT immutable data digest collision")
        identity = key, dtype, layout, tuple(shape), tuple(element_shape), tuple(sorted(usage or ()))
        owner = self._readonly_data_owners.setdefault(identity, owner)
        return self._resource(
            owner,
            dict(kind="ndarray", **fields, initial_data=key,
                 **({"usage": sorted(usage)} if usage is not None else {})),
        )

    provider_data_binding = data_resource

    def require_frozen_host_state(self):
        # prepare() already freezes this instance. This authorizes only the
        # producer's explicit immutable bytes, never snapshots of live storage.
        pass

    def retained_kernel(self, kernel, arguments, symbols, label, selected):
        if selected is None:
            raise TaichiRuntimeError("JIT retained helper requires its frozen physical dispatch")
        sources = selected._physical_jit_dispatch_sources
        if len(sources) != 1:
            raise TaichiRuntimeError("JIT retained helper requires one selected dispatch")
        compiled, original, _ = sources[0]
        layout = lambda args: tuple((arg.tag, str(arg.dtype()), arg.field_dim, tuple(arg.element_shape)) for arg in args)
        if layout(original) != layout(symbols):
            raise TaichiRuntimeError("JIT retained helper bindings differ from its selected dispatch")
        self.kernel(compiled, symbols, label, jit_source=(selected, 0))

    def host_blob_resource(self, data):
        if type(data) is not bytes:
            raise TypeError("JIT host blobs must be immutable bytes")
        name = self._name("blob")
        self.live_blobs[name] = data
        return name

    def immutable_resource_inputs(self, owner, assets):
        # Qualified producers supply the immutable artifacts in their frozen
        # definition. This borrows code bytes, never snapshots mutable storage.
        return dict(assets)

    def fixed_array_binding(self, name, owner):
        # Different public ports may alias one allocation. Check each named
        # owner without constructing AOT's one-name-per-allocation catalog.
        if self._source_arguments.get(name, self.private_bindings.get(name)) is not owner:
            raise TaichiRuntimeError("Fixed native Graph buffer differs from its recorded binding")
        return self.binding(name)

    def public_resource(self, owner):
        is_image = type(owner) is Texture
        if not is_image and type(owner) not in (TriangleScene, TriangleBLAS, AabbBLAS, InstanceTLAS):
            return super().public_resource(owner)
        previous = self._public_resource_owners.get(id(owner))
        if previous is not None:
            return previous[1]
        name = self._name("image" if is_image else "acceleration_structure")
        self._public_resource_owners[id(owner)] = (owner, name)
        resources = self.live_images if is_image else self.live_acceleration_structures
        resources[name] = owner
        return name

    def _kernel_entry(self, kernel, launch_abi, jit_source):
        if jit_source is None:
            raise TaichiRuntimeError(
                "JIT preparation requires a frozen physical dispatch"
            )
        graph, index = jit_source
        # A shared Kernel can occur with different frozen launch policies.
        # Native import borrows the selected dispatch, never recompiles Kernel.
        key = (id(graph), index, launch_abi)
        name = self._kernel_names.get(key)
        if name is None:
            name = self._name("kernel")
            self._kernel_names[key] = name
            self.imports.append((name, graph, index, launch_abi != "ordinary"))
        return name

    def field_state(self, dependencies):
        for dependency in dependencies:
            dependency = tuple(dependency)
            if (
                self._state_dependencies.setdefault(dependency[0], dependency)
                != dependency
            ):
                raise TaichiRuntimeError(
                    "JIT Graph has conflicting Field lifetime dependencies"
                )
        # The native loan validates these generations against the compiled
        # payload and retires dependent domains before freeing a live root.

    def kernel_binding(self, argument):
        name = super().kernel_binding(argument)
        if (
            argument.tag == core.ArgKind.SCALAR
            and argument.name not in self._scalar_values
        ):
            dtype = str(argument.dtype())
            if self.scalar_types.setdefault(name, dtype) != dtype:
                raise TaichiRuntimeError(
                    "One Graph scalar binding has conflicting compiled types"
                )
        return name


class GraphExecution:
    """An immutable selected Graph instance bound to one GPU execution domain.

    The native closure survives source Graph.close(). Explicit close waits for
    this instance's final submission and reclaims its resident capacity. Release
    or garbage collection keeps resources until domain close or Program reset.
    Explicit adjoint kernels are supported; automatic Tape/FwdMode is not.
    """

    def __init__(self, prepared, owner):
        self._prepared = prepared
        self._owner = owner

    def _begin(self):
        owner = self._owner
        if owner is not impl.get_runtime():
            raise TaichiRuntimeError("Graph execution was prepared before ti.reset()")
        count = owner._active_graph_submissions
        if (
            count < 0
            or owner.target_tape is not None
            or owner.fwd_mode_manager is not None
        ):
            raise TaichiRuntimeError(
                "Graph execution cannot run inside or during setup of automatic AD"
            )
        # Publish before ctypes/pybind releases the GIL. AD setup uses the same
        # counter as ordinary Graph submissions; no global submission lock.
        owner._active_graph_submissions = count + 1

    def initialize(self):
        self._begin()
        try:
            self._prepared.initialize()
        finally:
            self._owner._active_graph_submissions -= 1

    def submit(self, *, wait_for=(), ready_only=False, values=None, sample_gpu=False):
        """Return an exact completion, or None if busy, without a host wait."""
        self._begin()
        try:
            return self._prepared.submit(wait_for=wait_for, ready_only=ready_only, values=values, sample_gpu=sample_gpu)
        finally:
            self._owner._active_graph_submissions -= 1

    @property
    def info(self):
        return self._prepared.info

    def close(self):
        """Retire this instance at a cold boundary, preserving old completions."""
        self._prepared.close()

    def release(self):
        """Drop the host handle without waiting; retain the domain's resources."""
        self._prepared.release()

    def __enter__(self):
        self._prepared._check()
        return self

    def __exit__(self, *_):
        self.close()


def prepare_graph(graph, arguments, *, execution_domain, mutable_parameters=()):
    """Resolve immutable bindings once; submit reuses the native closure."""
    from taichi_forge.interop._torch_vulkan import TorchVulkanView

    # Access sessions order the Program compute queue, not an independent
    # execution domain. Importing their descriptor alone would lose that edge.
    if not isinstance(execution_domain, ExecutionDomain):
        raise TypeError("execution_domain must be an ExecutionDomain")
    runtime = execution_domain._runtime
    if runtime._borrower is None or runtime.arch not in ("cuda", "vulkan"):
        raise ValueError("A JIT Graph requires a domain borrowed from its GPU Program")
    runtime._check()
    with graph._lifecycle_lock:
        graph._check_runtime_valid()
        spec = graph._spec
        if (
            graph._execution_arch != execution_domain.backend
            or graph._workspace_lane_capacity != 1
            or graph._qualified_fusion_selector is not None
            or getattr(spec, "_binding_executor_factory", None) is not None
        ):
            raise TaichiRuntimeError(
                "JIT preparation requires a fixed single-frame recipe on the domain backend"
            )
        arguments, version = graph._snapshot_binding_source(arguments)
        if any(isinstance(value, TorchVulkanView) for value in arguments.values()):
            raise ValueError("Torch Vulkan views cannot be prepared on an independent execution domain")
        spec._validate_runtime_arg_names(arguments, "Graph.prepare")
        for shape in spec.declared_shapes:
            shape.validate(arguments)
        if spec.declared_disjoint:
            from taichi_forge.graph._construction._disjoint import validate_pairs

            validate_pairs(spec.declared_disjoint, arguments)
        context = _JitContext(graph, arguments)
        lower_frozen_graph(context, graph)
        plan = ExecutionPlan(
            context.operations,
            initialization=context.initialization or None,
            resources=context.resources,
            constraints=export_constraints(
                spec, context.binding, additional=context.binding_constraints
            )
            or None,
        )
        if (
            set(plan.argument_names)
            != (set(spec.runtime_arg_names) - context.source_resources.used)
            | context.live_arrays.keys() | context.live_blobs.keys() | context.live_images.keys()
            | context.live_acceleration_structures.keys()
        ):
            raise TaichiRuntimeError(
                "JIT preparation changed the complete Graph binding contract"
            )
        if not context.operations:
            raise TaichiRuntimeError(
                "JIT preparation requires a nonempty selected execution recipe"
            )
        # Reject unsupported inputs before importing code or storage. Original
        # fixed workspace is never silently shared between independent calls.
        arguments = dict(
            ((name, value) for name, value in arguments.items() if name not in context.source_resources.used),
            **context.live_arrays,
        )
        for name, value in arguments.items():
            if name in context.scalar_types:
                if type(value) not in (bool, int, float):
                    raise TypeError("Graph scalar inputs require bool, int or float")
            elif not isinstance(value, (Ndarray, DenseNdarrayView)) or isinstance(
                value, StructNdarray
            ):
                raise TypeError(
                    "Graph preparation requires scalar/tensor JIT ndarrays or dense views"
                )
            elif (
                isinstance(value, Ndarray) and value.arr is None
            ) or value._runtime_prog is not impl.get_runtime().prog:
                raise TaichiRuntimeError(
                    "Graph preparation requires arrays from the current Program"
                )
        # Native import takes SNode lifecycle before Program submission locks.
        # It must not run inside a borrowed Runtime scope (the inverse order).
        module = Module(runtime, runtime._borrower.import_jit_kernels(context.imports, context.data_payloads))
        imported = {}
        prepared = None
        try:

            def borrow(array):
                if not isinstance(array, (Ndarray, DenseNdarrayView)) or isinstance(
                    array, StructNdarray
                ):
                    raise TypeError(
                        "Graph gradients require scalar/tensor JIT ndarrays"
                    )
                if (
                    isinstance(array, Ndarray) and array.arr is None
                ) or array._runtime_prog is not impl.get_runtime().prog:
                    raise TaichiRuntimeError(
                        "Graph storage belongs to a retired or different Program"
                    )
                identity = (
                    ("view", id(array.descriptor))
                    if isinstance(array, DenseNdarrayView)
                    else array._runtime_allocation_identity
                )
                if identity not in imported:
                    imported[identity] = (
                        runtime.import_dense_view(array)
                        if isinstance(array, DenseNdarrayView)
                        else runtime.import_ndarray(array)
                    )
                return imported[identity]

            bindings = {}
            gradients = {}
            for name, value in arguments.items():
                dtype = context.scalar_types.get(name)
                if dtype is not None:
                    if dtype in ("f16", "f32"):
                        value = ctypes.c_float(float(value)).value
                    bindings[name] = Scalar(dtype, value)
                else:
                    bindings[name] = borrow(value)
                    if value.grad is not None:
                        gradients[name] = borrow(value.grad)
            for name, payload in context.live_blobs.items():
                blob = runtime.host_blob(payload)
                imported[("host_blob", name)] = bindings[name] = blob
            for name, image in context.live_images.items():
                borrowed = runtime.import_texture(image)
                imported[("image", name)] = bindings[name] = borrowed
            for name, resource in context.live_acceleration_structures.items():
                borrowed = runtime.import_acceleration_structure(resource)
                imported[("acceleration_structure", name)] = bindings[name] = borrowed
            with runtime._lock:
                prepared = module.prepare_execution(
                    plan,
                    bindings,
                    gradients=gradients,
                    execution_domain=execution_domain,
                    mutable_parameters=mutable_parameters,
                )
                # Keep source wrappers until cold domain retirement as well as
                # native code/storage leases. Dropping a call must not trigger
                # source Graph capture destruction or resource frees in submit.
                owners = (*prepared._owners, graph, tuple(arguments.values()), tuple(context.live_images.values()),
                          tuple(context.live_acceleration_structures.values()), version)
                prepared._owners = owners
                prepared._instance_imports = (
                    module,
                    *(item._memory if isinstance(item, AotNdArray) else item
                      for item in imported.values()
                      if isinstance(item, (AotNdArray, NativeResource))),
                )
                runtime._domain_owners[execution_domain._native_handle()][
                    prepared._handle
                ] = owners
            return GraphExecution(prepared, impl.get_runtime())
        except BaseException:
            if prepared is not None:
                prepared.close()
            module.close()
            for array in imported.values():
                array.close()
            raise
