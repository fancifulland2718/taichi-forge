from typing import Any, Optional, Sequence, Union

from taichi_forge._lib import core as _ti_core
from taichi_forge._snode.snode_tree import SNodeTree
from taichi_forge.lang import impl, snode
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.util import warning

_snode_registry = _ti_core.SNodeRegistry()

_Axis = _ti_core.Axis


class FieldsBuilder:
    """A builder that constructs a SNodeTree instance.

    Example::

        x = ti.field(ti.i32)
        y = ti.field(ti.f32)
        fb = ti.FieldsBuilder()
        fb.dense(ti.ij, 8).place(x)
        fb.pointer(ti.ij, 8).dense(ti.ij, 4).place(y)

        # After this line, `x` and `y` are placed. No more fields can be placed
        # into `fb`.
        #
        # The tree looks like the following:
        # (implicit root)
        #  |
        #  +-- dense +-- place(x)
        #  |
        #  +-- pointer +-- dense +-- place(y)
        fb.finalize()
    """

    def __init__(self):
        self._runtime_generation = impl.runtime_generation()
        self._lifetime = impl._FieldLayoutLifetime()
        self.ptr = _snode_registry.create_root(impl.get_runtime().prog)
        self.root = snode.SNode(self.ptr, _lifetime=self._lifetime)
        self.finalized = False
        self.empty = True
        impl.get_runtime().initialize_fields_builder(self)

    @classmethod
    def _finalized_roots(cls):
        """Gets the roots of all currently active finalized SNodeTrees.

        Returns:
            A list of roots whose native SNodeTrees are still active.
        """
        prog = impl.get_runtime().prog
        return [
            snode.SNode(prog.get_snode_root(tree_id))
            for tree_id in prog.get_active_snode_tree_ids()
        ]

    # TODO: move this to SNodeTree class.
    def deactivate_all(self):
        """Same as :func:`taichi_forge.lang.snode.SNode.deactivate_all`"""
        self._check_runtime()
        if self.finalized:
            self.root.deactivate_all()
        else:
            warning("""'deactivate_all()' would do nothing if FieldsBuilder is not finalized""")

    def dense(
        self,
        indices: Union[Sequence[_Axis], _Axis],
        dimensions: Union[Sequence[int], int],
    ):
        """Same as :func:`taichi_forge.lang.snode.SNode.dense`"""
        self._check_not_finalized()
        self.empty = False
        return self.root.dense(indices, dimensions)

    def pointer(
        self,
        indices: Union[Sequence[_Axis], _Axis],
        dimensions: Union[Sequence[int], int],
        vk_max_active: Optional[int] = None,
    ):
        """Same as :func:`taichi_forge.lang.snode.SNode.pointer`"""
        self._check_not_finalized()
        if not _ti_core.is_extension_supported(impl.current_cfg().arch, _ti_core.Extension.sparse):
            raise TaichiRuntimeError("Pointer SNode is not supported on this backend.")
        self.empty = False
        return self.root.pointer(indices, dimensions, vk_max_active=vk_max_active)

    def hash(
        self,
        indices: Union[Sequence[_Axis], _Axis],
        dimensions: Union[Sequence[int], int],
        *,
        max_active: Optional[int] = None,
        expected_active: Optional[int] = None,
        capacity: Optional[int] = None,
        hash_load_factor: Optional[float] = None,
    ):
        """Same as :func:`taichi_forge.lang.snode.SNode.hash`"""
        self._check_not_finalized()
        self.empty = False
        return self.root.hash(
            indices,
            dimensions,
            max_active=max_active,
            expected_active=expected_active,
            capacity=capacity,
            hash_load_factor=hash_load_factor,
        )

    def _hash(self, indices, dimensions, **kwargs):
        return self.hash(indices, dimensions, **kwargs)

    def dynamic(
        self,
        index: Union[Sequence[_Axis], _Axis],
        dimension: Union[Sequence[int], int],
        chunk_size: Optional[int] = None,
    ):
        """Same as :func:`taichi_forge.lang.snode.SNode.dynamic`"""
        self._check_not_finalized()
        if not _ti_core.is_extension_supported(impl.current_cfg().arch, _ti_core.Extension.sparse):
            raise TaichiRuntimeError("Dynamic SNode is not supported on this backend.")

        if dimension >= 2**31:
            raise TaichiRuntimeError(
                f"The maximum dimension of a dynamic SNode cannot exceed the maximum value of a 32-bit signed integer: Got {dimension} > 2**31-1"
            )
        if chunk_size is not None and chunk_size >= 2**31:
            raise TaichiRuntimeError(
                f"Chunk size cannot exceed the maximum value of a 32-bit signed integer: Got {chunk_size} > 2**31-1"
            )

        self.empty = False
        return self.root.dynamic(index, dimension, chunk_size)

    def bitmasked(
        self,
        indices: Union[Sequence[_Axis], _Axis],
        dimensions: Union[Sequence[int], int],
    ):
        """Same as :func:`taichi_forge.lang.snode.SNode.bitmasked`"""
        self._check_not_finalized()
        if not _ti_core.is_extension_supported(impl.current_cfg().arch, _ti_core.Extension.sparse):
            raise TaichiRuntimeError("Bitmasked SNode is not supported on this backend.")
        self.empty = False
        return self.root.bitmasked(indices, dimensions)

    def quant_array(
        self,
        indices: Union[Sequence[_Axis], _Axis],
        dimensions: Union[Sequence[int], int],
        max_num_bits: int,
    ):
        """Same as :func:`taichi_forge.lang.snode.SNode.quant_array`"""
        self._check_not_finalized()
        self.empty = False
        return self.root.quant_array(indices, dimensions, max_num_bits)

    def place(self, *args: Any, offset: Optional[Union[Sequence[int], int]] = None):
        """Same as :func:`taichi_forge.lang.snode.SNode.place`"""
        self._check_not_finalized()
        self.empty = False
        self.root.place(*args, offset=offset)

    def lazy_grad(self):
        """Same as :func:`taichi_forge.lang.snode.SNode.lazy_grad`"""
        # TODO: This complicates the implementation. Figure out why we need this
        self._check_not_finalized()
        self.empty = False
        self.root.lazy_grad()

    def _allocate_adjoint_checkbit(self):
        """Same as :func:`taichi_forge.lang.snode.SNode._allocate_adjoint_checkbit`"""
        self._check_not_finalized()
        self.empty = False
        self.root._allocate_adjoint_checkbit()

    def lazy_dual(self):
        """Same as :func:`taichi_forge.lang.snode.SNode.lazy_dual`"""
        # TODO: This complicates the implementation. Figure out why we need this
        self._check_not_finalized()
        self.empty = False
        self.root.lazy_dual()

    def finalize(self, raise_warning=True):
        """Constructs the SNodeTree and finalizes this builder.

        Args:
            raise_warning (bool): Raise warning or not."""
        return self._finalize(raise_warning, compile_only=False)

    def _finalize_for_aot(self):
        """Constructs the SNodeTree and compiles the type for AOT purpose."""
        return self._finalize(raise_warning=False, compile_only=True)

    def _finalize(self, raise_warning, compile_only):
        self._check_not_finalized()
        runtime = impl.get_runtime()
        if runtime.prog._inside_runtime_submission():
            raise TaichiRuntimeError(
                "Cannot finalize a FieldsBuilder while this thread is submitting work. "
                "Finalize the field layout before opening the submission, or after it finishes."
            )
        if self.empty and raise_warning:
            warning("Finalizing an empty FieldsBuilder!")
        self.finalized = True
        runtime.finalize_fields_builder(self)
        tree = SNodeTree(_ti_core.finalize_snode_tree(_snode_registry, self.ptr, runtime.prog, compile_only))
        runtime._field_layout_lifetimes[tree.id] = self._lifetime
        if compile_only:
            runtime._pending_aot_snode_trees.append(tree)
        return tree

    def _check_not_finalized(self):
        self._check_runtime()
        if self.finalized:
            raise TaichiRuntimeError("FieldsBuilder finalized")

    def _check_runtime(self):
        if self._runtime_generation != impl.runtime_generation():
            raise TaichiRuntimeError("FieldsBuilder cannot be used after its Taichi runtime has been reset")
