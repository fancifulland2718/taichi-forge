from dataclasses import replace
import operator

import numpy as np
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.lang._texture_definition import TextureCollectionDefinition, TextureDefinition
from taichi_forge.lang.expr import Expr, make_expr_group
from taichi_forge.lang.matrix import Matrix
from taichi_forge.lang.util import taichi_scope
from taichi_forge.types import vector
from taichi_forge.types.primitive_types import f32
from taichi_forge.types.texture_type import (
    is_float_sampled_texture_format,
    rw_texture_sampled_type,
)


def _get_entries(mat):
    if isinstance(mat, Matrix):
        return mat.entries
    return [mat]


class TextureSampler:
    def __init__(self, ptr_expr, num_dims) -> None:
        self.ptr_expr = ptr_expr
        self.num_dims = num_dims

    @taichi_scope
    def sample_lod(self, uv, lod):
        """Sample normalized coordinates at an explicit floating-point LOD."""
        ast_builder = impl.get_runtime().compiling_callable.ast_builder()
        dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
        args_group = make_expr_group(*_get_entries(uv), lod)
        v = ast_builder.make_texture_op_expr(_ti_core.TextureOpType.kSampleLod, self.ptr_expr, args_group, dbg_info)
        r = impl.call_internal("composite_extract_0", v, with_runtime_context=False)
        g = impl.call_internal("composite_extract_1", v, with_runtime_context=False)
        b = impl.call_internal("composite_extract_2", v, with_runtime_context=False)
        a = impl.call_internal("composite_extract_3", v, with_runtime_context=False)
        return vector(4, f32)([r, g, b, a])

    @taichi_scope
    def sample_compare(self, uv, reference):
        """Return the filtered depth comparison at mip zero (2D Vulkan).

        The depth32f Texture must use ``SamplerConfig(compare_op=...)``.
        The operation compares ``reference`` against stored depth, then filters
        comparison results. UV uses the same axis order as ``sample_lod``.
        Depth convention and receiver bias belong to the caller.
        """
        ast_builder = impl.get_runtime().compiling_callable.ast_builder()
        dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
        value = ast_builder.make_texture_op_expr(
            _ti_core.TextureOpType.kSampleCompare, self.ptr_expr,
            make_expr_group(*_get_entries(uv), reference), dbg_info,
        )
        return impl.call_internal("composite_extract_0", value, with_runtime_context=False)

    @taichi_scope
    def sample_grad(self, uv, duvdx, duvdy):
        """Sample a 2D CUDA or Vulkan texture with caller-provided UV derivatives.

        Gradients are in normalized UV units per output pixel (or caller-defined
        sample footprint), in the same axis order as ``uv``. No screen-space
        derivatives are inferred in compute kernels. Sampler mip/LOD controls
        and anisotropy apply. Texture collections use this same operation.
        """
        coordinates = (uv, duvdx, duvdy)
        for value in coordinates:
            valid = (
                value.get_shape() == (2,)
                if isinstance(value, Expr) and value.is_tensor()
                else isinstance(value, Matrix) and value.n == 2 and value.m == 1
            )
            if self.num_dims != 2 or not valid:
                raise ValueError("sample_grad requires a 2D texture and three 2-component f32 vectors")
        ast_builder = impl.get_runtime().compiling_callable.ast_builder()
        dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
        args_group = make_expr_group(*(item for value in coordinates for item in _get_entries(value)))
        value = ast_builder.make_texture_op_expr(
            _ti_core.TextureOpType.kSampleGrad, self.ptr_expr, args_group, dbg_info
        )
        components = [
            impl.call_internal(f"composite_extract_{i}", value, with_runtime_context=False)
            for i in range(4)
        ]
        return vector(4, f32)(components)

    @taichi_scope
    def fetch(self, index, lod):
        """Read one texel at an integer mip level, ignoring sampler clamps."""
        ast_builder = impl.get_runtime().compiling_callable.ast_builder()
        dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
        args_group = make_expr_group(*_get_entries(index), lod)
        v = ast_builder.make_texture_op_expr(_ti_core.TextureOpType.kFetchTexel, self.ptr_expr, args_group, dbg_info)
        r = impl.call_internal("composite_extract_0", v, with_runtime_context=False)
        g = impl.call_internal("composite_extract_1", v, with_runtime_context=False)
        b = impl.call_internal("composite_extract_2", v, with_runtime_context=False)
        a = impl.call_internal("composite_extract_3", v, with_runtime_context=False)
        return vector(4, f32)([r, g, b, a])


class TextureCollectionAccessor:
    """Kernel-scope view of one fixed-capacity sampled texture table."""

    def __init__(self, arg_id, num_dims, capacity) -> None:
        self.arg_id = arg_id
        self.num_dims = num_dims
        self.capacity = capacity

    @taichi_scope
    def __getitem__(self, index):
        index = Expr(index)
        dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
        ptr_expr = _ti_core.make_texture_collection_ptr_expr(
            self.arg_id,
            self.num_dims,
            0,
            self.capacity,
            index.ptr,
            dbg_info,
        )
        ptr_expr.type_check(impl.get_runtime().prog.config())
        return TextureSampler(ptr_expr, self.num_dims)


class RWTextureAccessor:
    def __init__(self, ptr_expr, num_dims, buffer_format, lod=0) -> None:
        # taichi_python.TexturePtrExpression.
        self.ptr_expr = ptr_expr
        self.num_dims = num_dims
        self.fmt = buffer_format
        self.lod = lod
        self.sampled_type = rw_texture_sampled_type(buffer_format)

    def _extract_component(self, value, index):
        suffix = f"_{index}"
        if self.sampled_type != f32:
            suffix = f"_{self.sampled_type}_{index}"
        return impl.call_internal(
            f"composite_extract{suffix}", value, with_runtime_context=False
        )

    @taichi_scope
    def load(self, index):
        ast_builder = impl.get_runtime().compiling_callable.ast_builder()
        dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
        args_group = make_expr_group(*_get_entries(index))
        v = ast_builder.make_texture_op_expr(_ti_core.TextureOpType.kLoad, self.ptr_expr, args_group, dbg_info)
        values = [self._extract_component(v, i) for i in range(4)]
        return vector(4, self.sampled_type)(values)

    @taichi_scope
    def store(self, index, value):
        ast_builder = impl.get_runtime().compiling_callable.ast_builder()
        dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
        args_group = make_expr_group(*_get_entries(index), *_get_entries(value))
        # A storage-image write has no result. Binding it to a temporary would
        # leave an unknown-typed alloca when optional optimizations are disabled.
        ast_builder.insert_expr_stmt(
            ast_builder.make_texture_op_expr(_ti_core.TextureOpType.kStore, self.ptr_expr, args_group, dbg_info)
        )

    @property
    @taichi_scope
    def shape(self):
        """A list containing sizes for each dimension. Note that element shape will be excluded.

        Returns:
            List[Int]: The result list.
        """
        dim = _ti_core.get_external_tensor_dim(self.ptr_expr)
        dbg_info = _ti_core.DebugInfo(impl.get_runtime().get_current_src_info())
        ret = [Expr(_ti_core.get_external_tensor_shape_along_axis(self.ptr_expr, i, dbg_info)) for i in range(dim)]
        return ret

    @taichi_scope
    def _loop_range(self):
        """Gets the corresponding taichi_python.Expr to serve as loop range.

        Returns:
            taichi_python.Expr: See above.
        """
        return self.ptr_expr


class Texture:
    """Taichi Texture class.

    On ti.cpu, use single-level 2D or 3D r32f and rgba32f textures for
    kernel reads and writes. A 2D r32f mip chain supports software sampling,
    per-level ndarray uploads and generate_mips. See SamplerConfig for options.

    Args:
        fmt (ti.Format): Color format of the texture.
        shape (Tuple[int]): Shape of the Texture.
        mip_levels (int): Allocated levels, including the base level. More than
            one level requires a 2D image on CPU (r32f), Vulkan or CUDA. Contents are not generated
            automatically; uploads without an explicit region target level zero.
    """

    def __init__(self, fmt, arr_shape, *, sampler=None, mip_levels=1):
        try:
            arr_shape = tuple(arr_shape)
        except TypeError as exc:
            raise TypeError("Texture shape must be an iterable of dimensions") from exc
        if not 1 <= len(arr_shape) <= 3:
            raise ValueError("Texture shape must have one, two, or three dimensions")
        normalized_shape = []
        for axis, extent in enumerate(arr_shape):
            if isinstance(extent, bool):
                raise TypeError(f"Texture shape axis {axis} must be an integer")
            try:
                extent = operator.index(extent)
            except TypeError as exc:
                raise TypeError(
                    f"Texture shape axis {axis} must be an integer"
                ) from exc
            if not 0 < extent <= 0x7FFFFFFF:
                raise ValueError(
                    f"Texture shape axis {axis} must be in [1, 2^31 - 1]"
                )
            normalized_shape.append(extent)
        arr_shape = tuple(normalized_shape)
        runtime = impl.get_runtime()
        self._runtime_prog = runtime.prog
        arch = impl.current_cfg().arch
        if isinstance(mip_levels, bool):
            raise TypeError("Texture mip_levels must be an integer")
        try:
            mip_levels = operator.index(mip_levels)
        except TypeError as exc:
            raise TypeError("Texture mip_levels must be an integer") from exc
        if not 1 <= mip_levels <= max(arr_shape).bit_length():
            raise ValueError("Texture mip_levels is outside the complete mip chain")
        if mip_levels > 1:
            if arch == _ti_core.host_arch():
                if len(arr_shape) != 2 or fmt != _ti_core.Format.r32f:
                    raise ValueError("CPU mip chains require a 2D r32f Texture")
            elif arch not in (_ti_core.Arch.vulkan, _ti_core.Arch.cuda) or len(arr_shape) != 2:
                raise ValueError("Managed mip chains require a 2D Vulkan or CUDA Texture")
        texture_arches = (
            _ti_core.host_arch(),
            _ti_core.Arch.cuda,
            _ti_core.Arch.vulkan,
            _ti_core.Arch.opengl,
            _ti_core.Arch.gles,
            _ti_core.Arch.metal,
            _ti_core.Arch.dx11,
        )
        if arch not in texture_arches:
            self._runtime_prog = None
            raise RuntimeError(
                f"Texture resources are unavailable on the {arch.name} backend; "
                "this backend does not implement graphics texture allocation "
                "and TextureOp lowering"
            )
        from taichi_forge.hardware._sampling import SamplerConfig

        if sampler is None:
            sampler = SamplerConfig()
        if not isinstance(sampler, SamplerConfig):
            raise TypeError(
                "sampler must be a ti.hardware.sampling.SamplerConfig"
            )
        # Check the request before conversion to the native f32 sampler.
        # Even a fraction close to an integer must not be silently rounded.
        if arch == _ti_core.Arch.cuda and not sampler.max_anisotropy.is_integer():
            raise ValueError("CUDA max_anisotropy must be an integer in [1, 16]")
        self._definition = definition = TextureDefinition(fmt, arr_shape, mip_levels, sampler)
        if arch == _ti_core.host_arch():
            if len(arr_shape) not in (2, 3) or fmt not in (_ti_core.Format.r32f, _ti_core.Format.rgba32f):
                raise ValueError("CPU textures require single-level 2D/3D r32f or rgba32f images")
            modes = (sampler.address_mode_u, sampler.address_mode_v, sampler.address_mode_w)
            allowed = definition.basic_sampler
            if mip_levels > 1:
                allowed = replace(allowed, mip_filter=sampler.mip_filter)
            if sampler != allowed or any(mode not in ("repeat", "clamp_to_edge") for mode in modes):
                raise ValueError(
                    "CPU textures require matching basic min/mag filters and repeat or clamp_to_edge"
                )
        sampler_config = definition.sampler._as_core_config()
        self.tex = self._runtime_prog.create_texture(
            definition.format, definition.shape, sampler_config, definition.mip_levels
        )
        self.fmt = definition.format
        self.num_dims = len(definition.shape)
        self.shape = definition.shape
        runtime.register_runtime_object(self)

    @property
    def _creation_metadata(self):
        return self._definition.metadata

    @property
    def mip_levels(self):
        return self._definition.mip_levels

    def _mip_index(self, level):
        if isinstance(level, bool):
            raise TypeError("Texture mip level must be an integer")
        level = operator.index(level)
        if not 0 <= level < self.mip_levels:
            raise ValueError("Texture mip level is outside the allocated chain")
        return level

    def mip_shape(self, level):
        """Return the allocated mip extent; odd dimensions round down."""
        level = self._mip_index(level)
        return tuple(max(1, extent >> level) for extent in self.shape)

    def _invalidate_runtime(self):
        self.tex = None
        self._runtime_prog = None

    def _delete_runtime_texture(self):
        prog = self._runtime_prog
        tex = self.tex
        self._invalidate_runtime()
        if prog is not None and tex is not None:
            prog.delete_texture(tex)

    def __del__(self):
        if impl is not None:
            try:
                self._delete_runtime_texture()
            except Exception:
                pass

    def from_ndarray(self, ndarray, *, mip_level=0):
        """Upload one complete level without changing other levels.

        CPU and CUDA preserve logical ndarray axes. Vulkan copies matching extents and texel sizes in raw
        memory order. The texture varies fastest in x, a dense ndarray in
        its last axis. To preserve logical indices, use a kernel with
        `rw_texture.store` or supply x-fastest data in the original shape.

        Args:
            ndarray (ti.Ndarray): Source ndarray to load from.
            mip_level (int): Destination level, with shape returned by `mip_shape`.
        """
        self.tex.from_ndarray_level(ndarray.arr, self._mip_index(mip_level))

    def generate_mips(self, pixels=None, *, source_level=0, reduction="mean"):
        """Generate a 2D r32f mip chain on CPU, CUDA or Vulkan.

        Supply a complete f32 ndarray in logical [x, y] order to replace the
        base and generate all coarser levels. Omit it to read an initialized
        source_level and replace only the coarser levels. Reduce adjacent
        pairs, with a final triple for odd lengths and no change at 1.
        Choose "mean" (default), "min" or "max". A nonfinite input opens
        the corresponding coarse bound to -inf (min) or +inf (max).
        """
        from taichi_forge.graph._operators._mip_generation import generate

        generate(self, pixels, source_level, reduction)

    def from_field(self, field):
        """Loads a field to texture.

        Vulkan requires matching shape/type and tightly packed root-dense
        storage. Only mip zero is updated; other allocated levels are preserved.
        As with `from_ndarray`, Vulkan reads raw texels in x-fastest order.
        Use a kernel with `rw_texture.store` for coordinate-wise updates.

        Args:
            field (ti.Field): Source field to load from.
        """
        self.tex.from_snode(field.snode.ptr)

    def _device_allocation_ptr(self):
        return self.tex.device_allocation_ptr()

    def from_image(self, image):
        """Load a PIL image into a 2D RGBA8 texture.

        The image is converted to RGB, discarding any source alpha. Uploaded
        pixels are opaque. Use from_ndarray to upload explicit alpha values.

        Args:
            image (PIL.Image.Image): Source PIL image to load from.

        """
        from PIL import Image  # pylint: disable=import-outside-toplevel

        assert isinstance(image, Image.Image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        assert image.size == tuple(self.shape)

        assert self.num_dims == 2
        # Don't use transpose method since its enums are too new
        image = image.rotate(90, expand=True)
        arr = np.asarray(image)
        from taichi_forge._kernels import (  # pylint: disable=import-outside-toplevel
            load_texture_from_numpy,
        )

        load_texture_from_numpy(self, arr)

    def to_image(self):
        """Saves a texture to a PIL image in RGB mode. This method is only allowed a 2D texture with `ti.Format.rgba8`.

        Returns:
            img (PIL.Image.Image): a PIL image in RGB mode, with the same size as source texture.
        """
        assert self.num_dims == 2
        from PIL import Image  # pylint: disable=import-outside-toplevel

        res = np.empty(self.shape + (3,), np.uint8)
        from taichi_forge._kernels import (  # pylint: disable=import-outside-toplevel
            save_texture_to_numpy,
        )

        save_texture_to_numpy(self, res)
        return Image.fromarray(res).rotate(270, expand=True)


class TextureCollection:
    """Immutable collection of managed Vulkan or 2D CUDA sampled textures.

    All slots use the same rank and may have different sizes, mip counts
    and samplers. Supply i32 or u32 indices in [0, capacity). On CUDA,
    out-of-range indices return a zero vector without accessing a member.
    Upload every CUDA mip before the first use.

    Replacing a member is expressed by constructing a new collection and, for
    Graph execution, explicitly publishing that collection through ``bind`` or
    ``GraphBindingSet.update``.
    """

    def __init__(self, textures):
        try:
            members = tuple(textures)
        except TypeError as exc:
            raise TypeError("TextureCollection members must be iterable") from exc
        if not members:
            raise ValueError("TextureCollection requires at least one member")
        if any(not isinstance(texture, Texture) for texture in members):
            raise TypeError("TextureCollection members must all be Textures")
        if any(texture.tex is None for texture in members):
            raise RuntimeError("TextureCollection members must be live Textures")
        owner = members[0]._runtime_prog
        if owner is None or any(
            texture._runtime_prog is not owner for texture in members
        ):
            raise RuntimeError(
                "TextureCollection members must belong to one Taichi runtime"
            )
        ndim = members[0].num_dims
        if any(texture.num_dims != ndim for texture in members):
            raise ValueError(
                "TextureCollection members must have the same dimensionality"
            )
        if any(
            not is_float_sampled_texture_format(texture.fmt)
            for texture in members
        ):
            raise ValueError(
                "TextureCollection requires floating-point or normalized sampled formats"
            )

        self._members = members
        self._definition = definition = TextureCollectionDefinition(ndim, len(members))
        self._runtime_prog = owner
        self.collection = _ti_core.TextureCollection(
            [texture.tex for texture in definition.member_links(members).values()]
        )
        self.num_dims = definition.dimensions
        self.capacity = definition.image_count
        self._snapshot_id = self.collection.snapshot_id()
        impl.get_runtime().register_runtime_object(self)

    @property
    def members(self):
        return self._members

    @property
    def snapshot_id(self):
        return self._snapshot_id

    def _invalidate_runtime(self):
        self.collection = None
        self._runtime_prog = None


__all__ = ["Texture", "TextureCollection"]
