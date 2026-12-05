"""Public target-qualified names for the existing AOT encodings.

Normalize only at producer entry points. Archive identifiers and cache keys keep
their established spelling so a name change does not change the code contract.
"""

from taichi_forge.lang.exception import TaichiRuntimeError


_FORMATS = {
    "x64-bitcode": ("bc", "x64"),
    "arm64-bitcode": ("bc", "arm64"),
    "cuda-bitcode": ("bc", "cuda"),
    "x64-bitcode-library": ("bc-library", "x64"),
    "cuda-bitcode-library": ("bc-library", "cuda"),
    "cuda-ptx": ("ptx", "cuda"),
    "cuda-cubin": ("cubin", "cuda"),
    "vulkan-spirv": (None, "vulkan"),
    "unified-bitcode-library": ("unified-bc-library", None),
}
_LEGACY_FORMATS = (None, "bc", "bc-library", "unified-bc-library", "ptx", "cubin")


def normalize_artifact_format(value, *, arch=None):
    if value in _LEGACY_FORMATS:
        return value
    if not isinstance(value, str) or value not in _FORMATS:
        raise ValueError(
            "AOT artifact_format must be " + ", ".join(_FORMATS)
            + "; legacy bc, bc-library, unified-bc-library, ptx and cubin remain accepted"
        )
    encoding, target = _FORMATS[value]
    if arch is not None and target is not None and arch.name != target:
        raise TaichiRuntimeError(
            f"AOT artifact_format {value!r} requires arch={target}, but the export target is {arch.name}. "
            "Select a format matching the target; format names do not enable cross-arch compilation."
        )
    return encoding
