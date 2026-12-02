import math
import numbers
import warnings

from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import expr, impl, matrix
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.field import BitpackedFields, Field
from taichi_forge.lang.util import get_traceback


_hash_snode_warning_emitted = False


def _hash_logical_elements(axes, dimensions):
    try:
        axis_count = len(axes)
    except TypeError:
        axis_count = 1
        axes = [axes]
    if isinstance(dimensions, numbers.Number):
        dimensions = [dimensions] * axis_count
    dimensions = list(dimensions)
    if len(dimensions) != axis_count:
        raise TaichiRuntimeError(
            f"axes and dimensions must have the same size, got {axis_count} "
            f"and {len(dimensions)}."
        )

    logical_elements = 1
    for dim in dimensions:
        if not isinstance(dim, numbers.Integral) or dim <= 0:
            raise TaichiRuntimeError(
                f"Every hash SNode dimension must be a positive integer, got {dim!r}."
            )
        logical_elements *= int(dim)
    if logical_elements > 2**31 - 1:
        raise TaichiRuntimeError(
            "Hash SNode currently uses 32-bit flattened keys; "
            f"got logical shape product {logical_elements} > 2**31-1."
        )
    return axes, dimensions, logical_elements


def _select_hash_snode_capacity(
    *,
    logical_elements,
    max_active=None,
    expected_active=None,
    capacity=None,
    hash_load_factor=None,
    default_load_factor=0.5,
):
    active_hints = [v is not None for v in (max_active, expected_active)]
    if (sum(active_hints) + (capacity is not None)) != 1:
        raise TaichiRuntimeError(
            "Specify exactly one of expected_active, max_active, or capacity "
            "for a hash SNode."
        )

    if capacity is not None:
        if not isinstance(capacity, numbers.Integral) or capacity <= 0:
            raise TaichiRuntimeError(
                f"capacity must be a positive integer, got {capacity!r}."
            )
        raw_capacity = int(capacity)
        active_hint = None
        effective_load_factor = None
    else:
        active_hint = expected_active if expected_active is not None else max_active
        hint_name = "expected_active" if expected_active is not None else "max_active"
        if not isinstance(active_hint, numbers.Integral) or active_hint <= 0:
            raise TaichiRuntimeError(
                f"{hint_name} must be a positive integer, got {active_hint!r}."
            )
        if hash_load_factor is None:
            hash_load_factor = default_load_factor
        if not isinstance(hash_load_factor, numbers.Real):
            raise TaichiRuntimeError(
                f"hash_load_factor must be numeric, got {hash_load_factor!r}."
            )
        effective_load_factor = float(hash_load_factor)
        if not (0 < effective_load_factor <= 1):
            raise TaichiRuntimeError(
                f"hash_load_factor must be in (0, 1], got {hash_load_factor!r}."
            )
        raw_capacity = int(math.ceil(int(active_hint) / effective_load_factor))

    table_capacity = 1 << (raw_capacity - 1).bit_length()
    if table_capacity > 2**31 - 1:
        raise TaichiRuntimeError(
            "Hash SNode table capacity must fit in 32-bit signed range, "
            f"got {table_capacity}."
        )
    if capacity is not None and table_capacity != raw_capacity:
        warnings.warn(
            f"Hash SNode capacity {raw_capacity} is rounded up to "
            f"{table_capacity} for power-of-two probing.",
            stacklevel=3,
        )
    if active_hint is not None and int(active_hint) > logical_elements:
        warnings.warn(
            f"active hint {int(active_hint)} exceeds the logical domain "
            f"size {logical_elements}; this is valid but wastes hash slots.",
            stacklevel=3,
        )
    return table_capacity, effective_load_factor, active_hint


class SNode:
    """A Python-side SNode wrapper.

    For more information on Taichi's SNode system, please check out
    these references:

    * https://docs.taichi-lang.org/docs/sparse
    * https://yuanming.taichi_forge.graphics/publication/2019-taichi/taichi-lang.pdf

    Arg:
        ptr (pointer): The C++ side SNode pointer.
    """

    def __init__(self, ptr, *, _lifetime=None):
        self._runtime_generation = impl.runtime_generation()
        self.ptr = ptr
        self._lifetime = impl.get_runtime().snode_layout_lifetime(ptr) if _lifetime is None else _lifetime

    @property
    def ptr(self):
        if self._runtime_generation != impl.runtime_generation():
            raise TaichiRuntimeError("SNode cannot be used after its Taichi runtime has been reset")
        if not self._lifetime.live:
            raise TaichiRuntimeError("SNode's tree has been destroyed; rebuild the SNode tree.")
        return self._ptr

    @ptr.setter
    def ptr(self, value):
        self._ptr = value

    def dense(self, axes, dimensions):
        """Adds a dense SNode as a child component of `self`.

        Args:
            axes (List[Axis]): Axes to activate.
            dimensions (Union[List[int], int]): Shape of each axis.

        Returns:
            The added :class:`~taichi_forge.lang.SNode` instance.
        """
        if isinstance(dimensions, numbers.Number):
            dimensions = [dimensions] * len(axes)
        return SNode(self.ptr.dense(axes, dimensions, _ti_core.DebugInfo(get_traceback())), _lifetime=self._lifetime)

    def pointer(self, axes, dimensions, vk_max_active=None):
        """Adds a pointer SNode as a child component of `self`.

        Args:
            axes (List[Axis]): Axes to activate.
            dimensions (Union[List[int], int]): Shape of each axis.
            vk_max_active (Optional[int]): Per-SNode hint for the maximum
                number of cells expected to be activated under this pointer
                SNode. Vulkan uses this directly as the pointer pool
                capacity, bypassing worst-case ``total_num_cells_from_root``
                and any global ``vulkan_pointer_pool_fraction``. CUDA uses
                it (when ``cuda_sparse_pool_auto_size`` is enabled) to size
                the sparse pool to ``ceil(hint / chunk_elements) * chunk_bytes``
                instead of the per-NodeManager worst-case, dramatically
                reducing first-activation footprint for large dense parents.
                LLVM backends also use it to choose downstream traversal-list
                chunk geometry. CPU sparse payload still allocates on demand,
                so this is not a hard CPU storage capacity. Out-of-range
                values are clamped (with a warning) on Vulkan; CUDA only
                enforces the per-container lower bound.

        Returns:
            The added :class:`~taichi_forge.lang.SNode` instance.
        """
        if not _ti_core.is_extension_supported(impl.current_cfg().arch, _ti_core.Extension.sparse):
            raise TaichiRuntimeError("Pointer SNode is not supported on this backend.")
        if isinstance(dimensions, numbers.Number):
            dimensions = [dimensions] * len(axes)
        dbg = _ti_core.DebugInfo(get_traceback())
        if vk_max_active is None:
            return SNode(self.ptr.pointer(axes, dimensions, dbg), _lifetime=self._lifetime)
        if not isinstance(vk_max_active, numbers.Integral) or vk_max_active <= 0:
            raise TaichiRuntimeError(
                f"vk_max_active must be a positive integer, got {vk_max_active!r}."
            )
        return SNode(self.ptr.pointer_with_hint(axes, dimensions, int(vk_max_active), dbg), _lifetime=self._lifetime)

    def hash(
        self,
        axes,
        dimensions,
        *,
        max_active=None,
        expected_active=None,
        capacity=None,
        hash_load_factor=None,
    ):
        """Adds an experimental hash SNode as a child component of `self`.

        Args:
            axes (List[Axis]): Axes to activate.
            dimensions (Union[List[int], int]): Shape of each axis.
            max_active (Optional[int]): Compatibility alias for
                ``expected_active``. Prefer ``expected_active`` in new code.
            expected_active (Optional[int]): Expected upper bound or
                high-watermark estimate of active hash entries known before
                SNodeTree materialization. The table capacity is derived from
                this and ``hash_load_factor``.
            capacity (Optional[int]): Explicit hash table slot count. Rounded
                up to a power of two for open-addressing performance.
            hash_load_factor (float): Target maximum load factor used with
                ``expected_active`` / ``max_active``. Defaults to
                ``ti.cfg.hash_snode_default_load_factor``.

        Returns:
            The added :class:`~taichi_forge.lang.SNode` instance.
        """
        global _hash_snode_warning_emitted
        cfg = impl.current_cfg()
        if not getattr(cfg, "hash_snode_experimental", False):
            raise TaichiRuntimeError(
                "Hash SNode has been disabled by "
                "ti.init(hash_snode_experimental=False)."
            )
        if cfg.arch not in (_ti_core.x64, _ti_core.arm64, _ti_core.cuda, _ti_core.vulkan):
            raise TaichiRuntimeError(
                "Hash SNode is currently implemented only on CPU, CUDA, and Vulkan backends."
            )
        if not _ti_core.is_extension_supported(cfg.arch, _ti_core.Extension.sparse):
            raise TaichiRuntimeError("Hash SNode is not supported on this backend.")
        if self.ptr.type in (
            _ti_core.SNodeType.quant_array,
            _ti_core.SNodeType.bit_struct,
        ):
            raise TaichiRuntimeError(
                "Hash SNode cannot be created under quant_array or bit_struct "
                "parents. Supported parents are root, dense, pointer, "
                "bitmasked, dynamic, and hash."
            )
        if not _hash_snode_warning_emitted:
            _hash_snode_warning_emitted = True
            warnings.warn(
                "Hash SNode is experimental and enabled by default in "
                "Taichi Forge. Its API is fixed-capacity: pass exactly one "
                "of expected_active, max_active, or capacity, and expect "
                "overflow diagnostics instead of runtime growth. Pass "
                "ti.init(hash_snode_experimental=False) to disable it.",
                stacklevel=2,
            )

        axes, dimensions, logical_elements = _hash_logical_elements(axes, dimensions)
        table_capacity, _, active_hint = _select_hash_snode_capacity(
            logical_elements=logical_elements,
            max_active=max_active,
            expected_active=expected_active,
            capacity=capacity,
            hash_load_factor=hash_load_factor,
            default_load_factor=getattr(cfg, "hash_snode_default_load_factor", 0.5),
        )

        dbg = _ti_core.DebugInfo(get_traceback())
        if active_hint is not None:
            return SNode(
                self.ptr.hash_with_capacity_and_active_hint(
                    axes, dimensions, int(table_capacity), int(active_hint), dbg
                ),
                _lifetime=self._lifetime,
            )
        return SNode(self.ptr.hash_with_capacity(axes, dimensions, int(table_capacity), dbg), _lifetime=self._lifetime)

    def _hash(self, axes, dimensions, **kwargs):
        return self.hash(axes, dimensions, **kwargs)

    def dynamic(self, axis, dimension, chunk_size=None):
        """Adds a dynamic SNode as a child component of `self`.

        Args:
            axis (List[Axis]): Axis to activate, must be 1.
            dimension (int): Shape of the axis.
            chunk_size (int): Chunk size.

        Returns:
            The added :class:`~taichi_forge.lang.SNode` instance.
        """
        if not _ti_core.is_extension_supported(impl.current_cfg().arch, _ti_core.Extension.sparse):
            raise TaichiRuntimeError("Dynamic SNode is not supported on this backend.")
        assert len(axis) == 1
        if chunk_size is None:
            chunk_size = dimension
        return SNode(
            self.ptr.dynamic(axis[0], dimension, chunk_size, _ti_core.DebugInfo(get_traceback())),
            _lifetime=self._lifetime,
        )

    def bitmasked(self, axes, dimensions):
        """Adds a bitmasked SNode as a child component of `self`.

        Args:
            axes (List[Axis]): Axes to activate.
            dimensions (Union[List[int], int]): Shape of each axis.

        Returns:
            The added :class:`~taichi_forge.lang.SNode` instance.
        """
        if not _ti_core.is_extension_supported(impl.current_cfg().arch, _ti_core.Extension.sparse):
            raise TaichiRuntimeError("Bitmasked SNode is not supported on this backend.")
        if isinstance(dimensions, numbers.Number):
            dimensions = [dimensions] * len(axes)
        return SNode(self.ptr.bitmasked(axes, dimensions, _ti_core.DebugInfo(get_traceback())), _lifetime=self._lifetime)

    def quant_array(self, axes, dimensions, max_num_bits):
        """Adds a quant_array SNode as a child component of `self`.

        Args:
            axes (List[Axis]): Axes to activate.
            dimensions (Union[List[int], int]): Shape of each axis.
            max_num_bits (int): Maximum number of bits it can hold.

        Returns:
            The added :class:`~taichi_forge.lang.SNode` instance.
        """
        if isinstance(dimensions, numbers.Number):
            dimensions = [dimensions] * len(axes)
        return SNode(
            self.ptr.quant_array(axes, dimensions, max_num_bits, _ti_core.DebugInfo(get_traceback())),
            _lifetime=self._lifetime,
        )

    def place(self, *args, offset=None):
        """Places a list of Taichi fields under the `self` container.

        Args:
            *args (List[ti.field]): A list of Taichi fields to place.
            offset (Union[Number, tuple[Number]]): Offset of the field domain.

        Returns:
            The `self` container.
        """
        if offset is None:
            offset = ()
        if isinstance(offset, numbers.Number):
            offset = (offset,)

        for arg in args:
            if isinstance(arg, BitpackedFields):
                bit_struct_type = arg.bit_struct_type_builder.build()
                bit_struct_snode = self.ptr.bit_struct(bit_struct_type, _ti_core.DebugInfo(get_traceback()))
                for field, id_in_bit_struct in arg.fields:
                    bit_struct_snode.place(field, offset, id_in_bit_struct)
            elif isinstance(arg, Field):
                for var in arg._get_field_members():
                    self.ptr.place(var.ptr, offset, -1)
            elif isinstance(arg, list):
                for x in arg:
                    self.place(x, offset=offset)
            else:
                raise ValueError(f"{arg} cannot be placed")
        return self

    def lazy_grad(self):
        """Automatically place the adjoint fields following the layout of their primal fields.

        Users don't need to specify ``needs_grad`` when they define scalar/vector/matrix fields (primal fields) using autodiff.
        When all the primal fields are defined, using ``taichi_forge.root.lazy_grad()`` could automatically generate
        their corresponding adjoint fields (gradient field).

        To know more details about primal, adjoint fields and ``lazy_grad()``,
        please see Page 4 and Page 13-14 of DiffTaichi Paper: https://arxiv.org/pdf/1910.00935.pdf
        """
        self.ptr.lazy_grad()

    def lazy_dual(self):
        """Automatically place the dual fields following the layout of their primal fields."""
        self.ptr.lazy_dual()

    def _allocate_adjoint_checkbit(self):
        """Automatically place the adjoint flag fields following the layout of their primal fields for global data access rule checker"""
        self.ptr.allocate_adjoint_checkbit()

    def parent(self, n=1):
        """Gets an ancestor of `self` in the SNode tree.

        Args:
            n (int): the number of levels going up from `self`.

        Returns:
            Union[None, _Root, SNode]: The n-th parent of `self`.
        """
        p = self.ptr
        while p and n > 0:
            p = p.parent
            n -= 1
        if p is None:
            return None

        if p.type == _ti_core.SNodeType.root:
            return impl.root

        return SNode(p, _lifetime=self._lifetime)

    def _path_from_root(self):
        """Gets the path from root to `self` in the SNode tree.

        Returns:
            List[Union[_Root, SNode]]: The list of SNodes on the path from root to `self`.
        """
        p = self
        res = [p]
        while p != impl.root:
            p = p.parent()
            res.append(p)
        res.reverse()
        return res

    @property
    def _dtype(self):
        """Gets the data type of `self`.

        Returns:
            DataType: The data type of `self`.
        """
        return self.ptr.data_type()

    @property
    def _id(self):
        """Gets the id of `self`.

        Returns:
            int: The id of `self`.
        """
        return self.ptr.id

    @property
    def _snode_tree_id(self):
        return self.ptr.get_snode_tree_id()

    @property
    def shape(self):
        """Gets the number of elements from root in each axis of `self`.

        Returns:
            Tuple[int]: The number of elements from root in each axis of `self`.
        """
        dim = self.ptr.num_active_indices()
        ret = tuple(self.ptr.get_shape_along_axis(i) for i in range(dim))

        return ret

    def _loop_range(self):
        """Gets the taichi_python.SNode to serve as loop range.

        Returns:
            taichi_python.SNode: See above.
        """
        return self.ptr

    @property
    def _name(self):
        """Gets the name of `self`.

        Returns:
            str: The name of `self`.
        """
        return self.ptr.name()

    @property
    def _snode(self):
        """Gets `self`.
        Returns:
            SNode: `self`.
        """
        return self

    def _get_children(self):
        """Gets all children components of `self`.

        Returns:
            List[SNode]: All children components of `self`.
        """
        children = []
        for i in range(self.ptr.get_num_ch()):
            children.append(SNode(self.ptr.get_ch(i), _lifetime=self._lifetime))
        return children

    @property
    def _num_dynamically_allocated(self):
        runtime = impl.get_runtime()
        runtime.materialize_root_fb(False)
        return runtime.prog.get_snode_num_dynamically_allocated(self.ptr)

    @property
    def _cell_size_bytes(self):
        impl.get_runtime().materialize_root_fb(False)
        return self.ptr.cell_size_bytes

    @property
    def _offset_bytes_in_parent_cell(self):
        impl.get_runtime().materialize_root_fb(False)
        return self.ptr.offset_bytes_in_parent_cell

    def deactivate_all(self, *, builder=None):
        """Deactivate this subtree, or append the same kernels to a Graph.

        With ``builder``, execution is deferred until the Graph runs. Both
        modes retain the original child-before-parent order and fused pair.
        """
        SNodeType = _ti_core.SNodeType
        # G11-D2 (P-Vulkan-Sparse-Deact-Merge): fast-path for the canonical
        # two-level sparse layout (pointer→bitmasked, or any pointer/bitmasked
        # parent with a single pointer/bitmasked child whose grandchildren are
        # only `place`). The recursive default issues two separate Python
        # @kernel calls = two vk command-buffer submits per `deactivate_all`,
        # and Vulkan submit overhead alone is ~0.13 ms on RTX-class HW. Fusing
        # them into one `@kernel` keeps the two struct-fors as two offloads
        # but only one submit; the inter-offload pipeline barrier preserves
        # child-mask-cleared-before-parent-slot-freed ordering.
        if self.ptr.type in (SNodeType.pointer, SNodeType.bitmasked):
            ch = self._get_children()
            if (
                len(ch) == 1
                and ch[0].ptr.type in (SNodeType.pointer, SNodeType.bitmasked)
                and all(g.ptr.type == SNodeType.place for g in ch[0]._get_children())
            ):
                from taichi_forge._kernels import (  # pylint: disable=C0415
                    snode_deactivate_pair,
                )

                if builder is None:
                    snode_deactivate_pair(self, ch[0])
                else:
                    builder.dispatch(snode_deactivate_pair, template_args={"parent": self, "child": ch[0]})
                return
        # Fallback: original recursive path (covers >2 sparse layers, dynamic,
        # mixed dense/sparse trees, etc.).
        ch = self._get_children()
        for c in ch:
            c.deactivate_all(builder=builder)
        if self.ptr.type in (SNodeType.pointer, SNodeType.hash, SNodeType.bitmasked):
            from taichi_forge._kernels import snode_deactivate  # pylint: disable=C0415

            if builder is None:
                snode_deactivate(self)
            else:
                builder.dispatch(snode_deactivate, template_args={"b": self})
        if self.ptr.type == SNodeType.dynamic:
            # Note that dynamic nodes are different from other sparse nodes:
            # instead of deactivating each element, we only need to deactivate
            # its parent, whose linked list of chunks of elements will be deleted.
            from taichi_forge._kernels import (  # pylint: disable=C0415
                snode_deactivate_dynamic,
            )

            if builder is None:
                snode_deactivate_dynamic(self)
            else:
                builder.dispatch(snode_deactivate_dynamic, template_args={"b": self})

    def __repr__(self):
        type_ = str(self.ptr.type)[len("SNodeType.") :]
        return f"<ti.SNode of type {type_}>"

    def __str__(self):
        # ti.root.dense(ti.i, 3).dense(ti.jk, (4, 5)).place(x)
        # ti.root => dense [3] => dense [3, 4, 5] => place [3, 4, 5]
        type_ = str(self.ptr.type)[len("SNodeType.") :]
        shape = str(list(self.shape))
        parent = str(self.parent())
        return f"{parent} => {type_} {shape}"

    def __eq__(self, other):
        return self.ptr == other.ptr

    def _physical_index_position(self):
        """Gets mappings from virtual axes to physical axes.

        Returns:
            Dict[int, int]: Mappings from virtual axes to physical axes.
        """
        ret = {}
        for virtual, physical in enumerate(self.ptr.get_physical_index_position()):
            if physical != -1:
                ret[virtual] = physical
        return ret


def rescale_index(a, b, I):
    """Rescales the index 'I' of field (or SNode) 'a' to match the shape of SNode 'b'.

    Args:

        a, b (Union[:class:`~taichi_forge.Field`, :class:`~taichi_forge.MatrixField`): Input taichi fields or snodes.
        I (Union[list, :class:`~taichi_forge.Vector`]): grouped loop index.

    Returns:
        Ib (:class:`~taichi_forge.Vector`): rescaled grouped loop index
    """

    assert isinstance(a, (Field, SNode)), "The first argument must be a field or an SNode"
    assert isinstance(b, (Field, SNode)), "The second argument must be a field or an SNode"
    if isinstance(I, list):
        n = len(I)
    else:
        assert isinstance(
            I, (expr.Expr, matrix.Matrix)
        ), "The third argument must be an index (list, ti.Vector, or Expr with TensorType)"
        n = I.n

    from taichi_forge.lang.kernel_impl import pyfunc  # pylint: disable=C0415

    @pyfunc
    def _rescale_index():
        result = matrix.Vector([I[i] for i in range(n)])
        for i in impl.static(range(min(n, min(len(a.shape), len(b.shape))))):
            if a.shape[i] > b.shape[i]:
                result[i] = I[i] // (a.shape[i] // b.shape[i])
            if a.shape[i] < b.shape[i]:
                result[i] = I[i] * (b.shape[i] // a.shape[i])
        return result

    return _rescale_index()


def append(node, indices, val):
    """Append a value `val` to a SNode `node` at index `indices`.

    Args:
        node (:class:`~taichi_forge.SNode`): Input SNode.
        indices (Union[int, :class:`~taichi_forge.Vector`]): the indices to visit.
        val (Union[:mod:`~taichi_forge.types.primitive_types`, :mod:`~taichi_forge.types.compound_types`]): the data to be appended.
    """
    ptrs = expr._get_flattened_ptrs(val)
    append_expr = expr.Expr(
        impl.get_runtime()
        .compiling_callable.ast_builder()
        .expr_snode_append(node._snode.ptr, expr.make_expr_group(indices), ptrs),
        dbg_info=_ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
    )
    a = impl.expr_init(append_expr)
    return a


def is_active(node, indices):
    """Explicitly query whether a cell in a SNode `node` at location
    `indices` is active or not.

    Args:
        node (:class:`~taichi_forge.SNode`): Must be a pointer, hash or bitmasked node.
        indices (Union[int, list, :class:`~taichi_forge.Vector`]): the indices to visit.

    Returns:
        bool: the cell `node[indices]` is active or not.
    """
    return expr.Expr(
        impl.get_runtime()
        .compiling_callable.ast_builder()
        .expr_snode_is_active(node._snode.ptr, expr.make_expr_group(indices)),
        dbg_info=_ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
    )


def activate(node, indices):
    """Explicitly activate a cell of `node` at location `indices`.

    Args:
        node (:class:`~taichi_forge.SNode`): Must be a pointer, hash or bitmasked node.
        indices (Union[int, :class:`~taichi_forge.Vector`]): the indices to activate.
    """
    impl.get_runtime().compiling_callable.ast_builder().insert_activate(
        node._snode.ptr, expr.make_expr_group(indices), _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    )


def deactivate(node, indices):
    """Explicitly deactivate a cell of `node` at location `indices`.

    After deactivation, the Taichi runtime automatically recycles and zero-fills
    the memory of the deactivated cell.

    Args:
        node (:class:`~taichi_forge.SNode`): Must be a pointer, hash or bitmasked node.
        indices (Union[int, :class:`~taichi_forge.Vector`]): the indices to deactivate.
    """
    impl.get_runtime().compiling_callable.ast_builder().insert_deactivate(
        node._snode.ptr, expr.make_expr_group(indices), _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
    )


def length(node, indices):
    """Return the length of the dynamic SNode `node` at index `indices`.

    Args:
        node (:class:`~taichi_forge.SNode`): a dynamic SNode.
        indices (Union[int, :class:`~taichi_forge.Vector`]): the indices to query.

    Returns:
        int: the length of cell `node[indices]`.
    """
    return expr.Expr(
        impl.get_runtime()
        .compiling_callable.ast_builder()
        .expr_snode_length(node._snode.ptr, expr.make_expr_group(indices)),
        dbg_info=_ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
    )


def get_addr(f, indices):
    """Query the memory address (on CUDA/x64) of field `f` at index `indices`.

    Currently, this function can only be called inside a taichi kernel.

    Args:
        f (Union[:class:`~taichi_forge.Field`, :class:`~taichi_forge.MatrixField`]): Input taichi field for memory address query.
        indices (Union[int, :class:`~taichi_forge.Vector`]): The specified field indices of the query.

    Returns:
        ti.u64: The memory address of `f[indices]`.
    """
    return expr.Expr(
        impl.get_runtime()
        .compiling_callable.ast_builder()
        .expr_snode_get_addr(f._snode.ptr, expr.make_expr_group(indices)),
        dbg_info=_ti_core.DebugInfo(impl.get_runtime().get_current_src_info()),
    )


__all__ = [
    "activate",
    "append",
    "deactivate",
    "get_addr",
    "is_active",
    "length",
    "rescale_index",
    "SNode",
]
