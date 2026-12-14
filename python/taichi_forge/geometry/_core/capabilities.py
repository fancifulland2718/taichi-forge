"""Scalar arithmetic supported by the current device, independent of query type."""

import taichi_forge as _ti


def has_i64():
    if _ti.cfg.arch == _ti.vulkan:
        return bool(_ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"))
    return _ti.lang.misc.is_extension_supported(_ti.cfg.arch, _ti.extension.data64)


def has_f64():
    if _ti.cfg.arch == _ti.vulkan:
        return bool(_ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_float64"))
    return _ti.lang.misc.is_extension_supported(_ti.cfg.arch, _ti.extension.data64)
