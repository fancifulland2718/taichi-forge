import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("bits", [32, 64])
@pytest.mark.parametrize("with_external_array", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_scalar_alias_type_errors_and_recovery(bits, with_external_array):
    @ti.kernel
    def scalar(x: float, y: int) -> int:
        return y + int(x)

    @ti.kernel
    def external(out: ti.types.ndarray(ti.i64, ndim=1), x: float, y: int):
        out[0] = y + int(x)

    # Reuse the annotations across init; messages must use the new defaults.
    ti.init(
        arch=ti.cpu,
        default_fp=getattr(ti, f"f{bits}"),
        default_ip=getattr(ti, f"i{bits}"),
        offline_cache=False,
    )
    output = np.zeros(1, dtype=np.int64)

    def call(x, y):
        if with_external_array:
            external(output, x, y)
            return output[0]
        return scalar(x=x, y=y)

    value = 2**40 if bits == 64 else 17
    for _ in range(2):
        # Cover both the initial call and calls after successful compilation.
        with pytest.raises(ti.TaichiRuntimeTypeError, match=f"required type f{bits}"):
            call("bad", value)
        with pytest.raises(ti.TaichiRuntimeTypeError, match=f"required type i{bits}"):
            call(1.25, 3.5)
        assert call(1.25, value) == value + 1
