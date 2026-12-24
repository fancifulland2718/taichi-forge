"""Dense group instance ownership; all layout decisions belong to native code."""

import ctypes as C
import json
import math
import weakref
from functools import cached_property

from . import _c_api as abi
from ._runtime import NdArray, _Memory, _dtype, _shape, _write_native_shape


class _DenseLayout:
    """Address-free native layout shared only within one runtime."""

    def __init__(self, document, key=None):
        self.key = key
        self.document = document
        self.size = json.loads(document)["root_size"]

    @cached_property
    def flat_children(self):
        # Only retain the facts needed to copy a whole packed cell, and
        # only for layouts that need this proof. Preserve child ordinals
        # when nesting, padding or reordered lanes disqualify a cell.
        layout = json.loads(self.document)
        if layout.get("version") != 1:
            return None
        cells = {}
        for index, node in enumerate(layout["nodes"]):
            parent = node["parent"]
            if parent == 0:
                cells[index] = (node, [])
            elif parent in cells:
                cells[parent][1].append(node)

        def project(cell, leaves):
            if cell["type"] != 1 or len(cell["shape"]) > 1 or not leaves:
                return None
            width, padding = divmod(cell["cell_size"], len(leaves))
            if padding or any(leaf["type"] != 6 or leaf["offset"] != lane * width
                              for lane, leaf in enumerate(leaves)):
                return None
            return tuple(cell["shape"]), len(leaves), width, cell["offset"]

        return tuple(project(cell, leaves) for cell, leaves in cells.values())


class _GroupMemory(_Memory):
    def _retire_idle(self):
        super()._retire_idle()
        # Closed instances may be kept indefinitely for diagnostics.
        self.layout = None


class DenseSNodeGroup:
    @classmethod
    def create(cls, runtime, schema, dimensions):
        if not isinstance(dimensions, dict) or any(
            not isinstance(key, str) or type(value) is not int for key, value in dimensions.items()
        ):
            raise TypeError("Dense group dimensions require explicit integer bindings")
        if not isinstance(schema, str):
            raise TypeError("Dense group schema must be serialized native schema JSON")
        key = schema.encode("utf8"), json.dumps(dimensions).encode("utf8")
        return cls._create(runtime, key)

    def _new_root(self):
        """Repeat the encoded request under the instance construction lock."""
        return self._create(self._memory._runtime, self._memory.layout.key)

    @classmethod
    def _create(cls, runtime, key):
        # The native compiler validates every complete request and allocates
        # an independent zeroed root even when its layout is already live.
        with runtime._lock:
            runtime._check()
            api = runtime._api
            api.load_dense_snode_groups()
            handle = api.call(api.ti_create_dense_snode_group_ext, runtime._handle, *key)
            memory = None
            try:
                if not hasattr(runtime, "_dense_layouts"):
                    runtime._dense_layouts = weakref.WeakValueDictionary()
                layout = runtime._dense_layouts.get(key)
                if layout is None:
                    size = C.c_uint64()
                    query = api.ti_get_dense_snode_group_layout_ext
                    api.call(query, runtime._handle, handle, C.byref(size), None)
                    buffer = C.create_string_buffer(size.value)
                    api.call(query, runtime._handle, handle, C.byref(size), buffer)
                    layout = _DenseLayout(buffer.value, key)
                    runtime._dense_layouts[key] = layout
                memory = _GroupMemory._from_import(runtime, handle, layout.size)
                memory.layout = layout
                result = cls()
                result._memory = memory
                return result
            except BaseException:
                if memory is not None:
                    memory.close()
                else:
                    api.call(api.ti_free_memory, runtime._handle, handle)
                raise

    @property
    def layout(self):
        layout = self._memory.layout
        self._memory._check()
        return json.loads(layout.document)

    @property
    def nbytes(self):
        return self._memory.size

    def _flat_span(self, paths, array):
        """Prove one complete, packed Dense child in native lane order."""
        if self.nbytes > 0xffffffff or not paths or len(array.shape) > 1 or len(paths[0]) != 2:
            return None
        self._memory._check()
        array._memory._check()
        roots = self._memory.layout.flat_children
        child = paths[0][0]
        if (roots is None or child < 0 or child >= len(roots) or roots[child] is None
                or paths != [[child, lane] for lane in range(len(paths))]):
            return None
        shape, lanes, width, offset = roots[child]
        if shape != array.shape or lanes != len(paths) or width != _dtype(array.dtype)[2]:
            return None
        if offset < 0 or not array.nbytes or offset + array.nbytes > self.nbytes:
            return None
        return offset, array.nbytes

    def _byte_binding(self):
        return NdArray(self._memory, "u8", _dtype("u8")[0], (self.nbytes,), ())

    def member(self, paths, dtype, *, element_shape=(), scalar_axes=False):
        """Bind native member paths, optionally promoting element axes to indices."""
        request = self._member_request(paths, dtype, element_shape, scalar_axes)
        return self._bind_member(request)

    def schema_member(self, nodes, dtype, *, element_shape=(), scalar_axes=False):
        """Bind stable recipe nodes; native instantiation resolves tensor lanes."""
        request = self._member_request(nodes, dtype, element_shape, scalar_axes, schema=True)
        return self._bind_member(request)

    @staticmethod
    def _member_request(indices, dtype, element_shape, scalar_axes, *, schema=False):
        """Encode only the declaration. The native group resolves every binding."""
        if schema:
            if not isinstance(indices, (tuple, list)) or not indices or any(type(i) is not int for i in indices):
                raise TypeError("Dense schema member requires integer recipe node indices")
            selection = dict(schema_nodes=indices, scalar_axes=scalar_axes)
        else:
            if (
                not isinstance(indices, (list, tuple))
                or not indices
                or any(not isinstance(path, (list, tuple)) or any(type(i) is not int for i in path) for path in indices)
            ):
                raise TypeError("Dense member requires explicit scalar-place child paths")
            selection = dict(paths=indices, scalar_axes=True) if scalar_axes else indices
        code, _, width = _dtype(dtype)
        if type(scalar_axes) is not bool:
            raise TypeError("scalar_axes must be a boolean")
        return json.dumps(selection).encode("utf8"), dtype, code, width, _shape(element_shape)

    def _bind_member(self, request):
        selection, dtype, code, width, element_shape = request
        shape = abi.Shape()
        _write_native_shape(shape, element_shape)
        runtime = self._memory._runtime
        with runtime._lock:
            self._memory._check()
            array = abi.NdArray()
            api = runtime._api
            api.call(
                api.ti_get_dense_snode_group_member_ext,
                runtime._handle,
                self._memory._handle,
                selection,
                code,
                C.byref(shape),
                C.byref(array),
            )
            memory = None
            try:
                index_shape = tuple(array.shape.dims[: array.shape.dim_count])
                result_element_shape = tuple(array.elem_shape.dims[: array.elem_shape.dim_count])
                size = math.prod(index_shape) * math.prod(result_element_shape) * width
                memory = _Memory._from_import(runtime, array.memory, size)
                result = NdArray(memory, dtype, code, index_shape, result_element_shape)
                # Python collection of the group must not retire live views.
                # Explicit group.close() still revokes the native family.
                result._group_owner = self
                return result
            except BaseException:
                if memory is not None:
                    memory.close()
                else:
                    api.call(api.ti_free_memory, runtime._handle, array.memory)
                raise

    def close(self):
        self._memory.close()

    def __enter__(self):
        self._memory._check()
        return self

    def __exit__(self, *_):
        self.close()
