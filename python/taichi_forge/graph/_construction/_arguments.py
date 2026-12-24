"""Symbolic arguments and flattened dispatch signatures."""

import warnings
from typing import Any, Dict, List
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import enums, impl
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import MatrixType
from taichi_forge.types._argument_descriptor import describe_element_type
from taichi_forge.types.primitive_types import u64
from taichi_forge.types.texture_type import FORMAT2TY_CH, TY_CH2FORMAT

ArgKind = _ti_core.ArgKind


def flatten_args(args):
    """Normalize symbolic args while accepting the pre-native Matrix adapter."""

    normalized_args = []
    for arg in args:
        if isinstance(arg, list):
            if not all(isinstance(row, (list, tuple)) for row in arg):
                raise TaichiRuntimeError(
                    "Legacy Matrix Graph arguments must be a nested list of "
                    "symbolic scalar arguments"
                )
            for row in arg:
                normalized_args.extend(row)
        else:
            normalized_args.append(arg)
    return normalized_args


def _runtime_arg_names(args):
    return {arg.name for arg in args}


def _deprecate_arg_args(kwargs: Dict[str, Any]):
    if "field_dim" in kwargs:
        warnings.warn(
            "The field_dim argument for ndarray will be deprecated in v1.6.0, use ndim instead.",
            DeprecationWarning,
        )
        if "ndim" in kwargs:
            raise TaichiRuntimeError(
                "field_dim is deprecated, please do not specify field_dim and ndim at the same time."
            )
        kwargs["ndim"] = kwargs["field_dim"]
        del kwargs["field_dim"]
    tag = kwargs["tag"]

    if tag == ArgKind.SCALAR:
        if "element_shape" in kwargs:
            raise TaichiRuntimeError(
                "The element_shape argument for scalar is deprecated in v1.6.0, and is removed in v1.7.0. "
                "Please remove them."
            )

    if tag == ArgKind.NDARRAY:
        if "element_shape" in kwargs:
            raise TaichiRuntimeError(
                "The element_shape argument for ndarray is deprecated in v1.6.0, and it is removed in v1.7.0. "
                "Please use vector or matrix data type instead."
            )

    if tag == ArgKind.RWTEXTURE or tag == ArgKind.TEXTURE:
        if "dtype" in kwargs:
            warnings.warn(
                "The dtype argument for texture will be deprecated in v1.6.0, use format instead.",
                DeprecationWarning,
            )
            del kwargs["dtype"]

        if "shape" in kwargs:
            raise TaichiRuntimeError(
                "The shape argument for texture is deprecated in v1.6.0, and it is removed in v1.7.0. "
                "Please use ndim instead. (Note that you no longer need the exact texture size.)"
            )

        if "channel_format" in kwargs or "num_channels" in kwargs:
            if "fmt" in kwargs:
                raise TaichiRuntimeError(
                    "channel_format and num_channels are deprecated, please do not specify channel_format/num_channels and fmt at the same time."
                )
            if tag == ArgKind.RWTEXTURE:
                fmt = TY_CH2FORMAT[(kwargs["channel_format"], kwargs["num_channels"])]
                kwargs["fmt"] = fmt
                raise TaichiRuntimeError(
                    "The channel_format and num_channels arguments for texture are deprecated in v1.6.0, "
                    "and they are removed in v1.7.0. Please use fmt instead."
                )
            else:
                raise TaichiRuntimeError(
                    "The channel_format and num_channels arguments are no longer required for non-RW textures "
                    "since v1.6.0, and they are removed in v1.7.0. Please remove them."
                )


def _check_args(kwargs: Dict[str, Any], allowed_kwargs: List[str]):
    for k, v in kwargs.items():
        if k not in allowed_kwargs:
            raise TaichiRuntimeError(
                f"Invalid argument: {k}, you can only create a graph argument with: {allowed_kwargs}"
            )
        if k == "tag":
            if not isinstance(v, ArgKind):
                raise TaichiRuntimeError(
                    f"tag must be a ArgKind variant, but found {type(v)}."
                )
        if k == "name":
            if not isinstance(v, str):
                raise TaichiRuntimeError(f"name must be a string, but found {type(v)}.")


def _make_arg_scalar(kwargs: Dict[str, Any]):
    allowed_kwargs = [
        "tag",
        "name",
        "dtype",
    ]
    _check_args(kwargs, allowed_kwargs)
    name = kwargs["name"]
    dtype = kwargs["dtype"]
    descriptor = describe_element_type(dtype)
    if descriptor.category != "scalar":
        raise TaichiRuntimeError(
            f"Tag ArgKind.SCALAR must specify a scalar type, but found {type(dtype)}."
        )
    return _ti_core.Arg(ArgKind.SCALAR, name, descriptor.logical_type, 0, [])


def _make_arg_ndarray(kwargs: Dict[str, Any]):
    allowed_kwargs = [
        "tag",
        "name",
        "dtype",
        "ndim",
    ]
    _check_args(kwargs, allowed_kwargs)
    name = kwargs["name"]
    ndim = kwargs["ndim"]
    dtype = kwargs["dtype"]
    descriptor = describe_element_type(dtype)
    if not descriptor.is_complete:
        raise TaichiRuntimeError(
            f"Tag ArgKind.NDARRAY requires a concrete scalar, vector, matrix, "
            f"or struct element type, but found {dtype}."
        )
    if descriptor.category == "tensor" and len(descriptor.shape) not in (1, 2):
        raise TaichiRuntimeError(
            "Graph ndarray tensor elements support vector (rank 1) and "
            f"matrix (rank 2) types only, but got shape {descriptor.shape}."
        )
    return _ti_core.Arg(ArgKind.NDARRAY, name, descriptor.logical_type, ndim, [])


def _make_arg_matrix(kwargs: Dict[str, Any]):
    allowed_kwargs = [
        "tag",
        "name",
        "dtype",
    ]
    _check_args(kwargs, allowed_kwargs)
    name = kwargs["name"]
    dtype = kwargs["dtype"]
    descriptor = describe_element_type(dtype)
    if not isinstance(dtype, MatrixType) or descriptor.category != "tensor":
        raise TaichiRuntimeError(
            f"Tag ArgKind.MATRIX must specify matrix type, but got {dtype}."
        )
    return _ti_core.Arg(ArgKind.MATRIX, f"{name}", descriptor.logical_type, 0, [])


def _make_arg_texture(kwargs: Dict[str, Any]):
    allowed_kwargs = [
        "tag",
        "name",
        "ndim",
    ]
    _check_args(kwargs, allowed_kwargs)
    name = kwargs["name"]
    ndim = kwargs["ndim"]
    return _ti_core.Arg(ArgKind.TEXTURE, name, impl.f32, 4, [2] * ndim)


def _make_arg_texture_collection(kwargs: Dict[str, Any]):
    allowed_kwargs = ["tag", "name", "ndim", "capacity"]
    _check_args(kwargs, allowed_kwargs)
    name = kwargs["name"]
    ndim = kwargs["ndim"]
    capacity = kwargs["capacity"]
    if isinstance(ndim, bool) or not isinstance(ndim, int) or not 1 <= ndim <= 3:
        raise TaichiRuntimeError(
            "Tag ArgKind.TEXTURE_COLLECTION requires ndim in [1, 3]."
        )
    if (
        isinstance(capacity, bool)
        or not isinstance(capacity, int)
        or not 1 <= capacity <= 0x7FFFFFFF
    ):
        raise TaichiRuntimeError(
            "Tag ArgKind.TEXTURE_COLLECTION requires capacity in [1, 2^31 - 1]."
        )
    return _ti_core.Arg(
        ArgKind.TEXTURE_COLLECTION, name, impl.f32, ndim, [capacity]
    )


def _make_arg_rwtexture(kwargs: Dict[str, Any]):
    allowed_kwargs = [
        "tag",
        "name",
        "ndim",
        "fmt",
    ]
    _check_args(kwargs, allowed_kwargs)
    name = kwargs["name"]
    ndim = kwargs["ndim"]
    fmt = kwargs["fmt"]
    if fmt == enums.Format.unknown:
        raise TaichiRuntimeError(
            f"Tag ArgKind.RWTEXTURE must specify a valid color format, but found {fmt}."
        )
    channel_format, num_channels = FORMAT2TY_CH[fmt]
    return _ti_core.Arg(
        ArgKind.RWTEXTURE, name, channel_format, num_channels, [2] * ndim, fmt
    )


def _make_arg_acceleration_structure(kwargs: Dict[str, Any]):
    _check_args(kwargs, ["tag", "name"])
    return _ti_core.Arg(ArgKind.ACCELERATION_STRUCTURE, kwargs["name"], u64, 0, [])


def _make_arg_argpack(kwargs: Dict[str, Any]):
    from taichi_forge.graph._argpack import symbolic_pack

    _check_args(kwargs, ["tag", "name", "dtype"])
    return symbolic_pack(kwargs["name"], kwargs["dtype"])


def _make_arg(kwargs: Dict[str, Any]):
    assert "tag" in kwargs
    _deprecate_arg_args(kwargs)
    proc = {
        ArgKind.SCALAR: _make_arg_scalar,
        ArgKind.NDARRAY: _make_arg_ndarray,
        ArgKind.MATRIX: _make_arg_matrix,
        ArgKind.TEXTURE: _make_arg_texture,
        ArgKind.RWTEXTURE: _make_arg_rwtexture,
    }
    tag = kwargs["tag"]
    if tag == getattr(ArgKind, "ARGPACK", None):
        return _make_arg_argpack(kwargs)
    if tag == getattr(ArgKind, "TEXTURE_COLLECTION", None):
        return _make_arg_texture_collection(kwargs)
    if tag == getattr(ArgKind, "ACCELERATION_STRUCTURE", None):
        return _make_arg_acceleration_structure(kwargs)
    return proc[tag](kwargs)


def _kwarg_rewriter(args, kwargs):
    for i, arg in enumerate(args):
        rewrite_map = {
            0: "tag",
            1: "name",
            2: "dtype",
            3: "ndim",
            4: "field_dim",
            5: "element_shape",
            6: "channel_format",
            7: "shape",
            8: "num_channels",
            9: "capacity",
        }
        if i in rewrite_map:
            kwargs[rewrite_map[i]] = arg
        else:
            raise TaichiRuntimeError(f"Unexpected {i}th positional argument")


def Arg(*args, **kwargs):
    _kwarg_rewriter(args, kwargs)
    return _make_arg(kwargs)
