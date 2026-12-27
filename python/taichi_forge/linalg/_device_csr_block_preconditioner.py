"""Device Cholesky blocks for one fixed preconditioner per CSR solve."""

import taichi_forge as ti
from taichi_forge.algorithms._operations._device_sparse import bind_array
from taichi_forge.lang._ndarray import ScalarNdarray


def bind_blocks(arrays, pair, dtype, order, slots, method, preconditioner):
    if pair is None:
        return 0
    if method not in ("cg", "minres", "gmres") or preconditioner is not None:
        raise ValueError("block_cholesky requires CG, MINRES or GMRES without another preconditioner")
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise TypeError("block_cholesky must be a (factor, factor_status) tuple")
    factor, status = pair
    if not isinstance(factor, ScalarNdarray) or len(factor.shape) != 3:
        raise TypeError("block_factor must be a rank-three scalar ndarray")
    width = int(factor.shape[-1])
    if width <= 0 or order % width:
        raise ValueError("block width must be positive and divide the maximum order")
    count = slots * (order // width)
    if count * width * width * (8 if dtype == ti.f64 else 4) > 0x7FFFFFFF:
        raise ValueError("block_factor exceeds the signed 32-bit byte range")
    bind_array(arrays, "block_factor", factor, dtype, (count, width, width))
    bind_array(arrays, "block_status", status, ti.i32, (count,))
    return width


def block_actions(width, order, arithmetic):
    blocks = order // width
    _, invalid, _, _, ratio, _, accumulate, _, _ = arithmetic

    @ti.func
    def check(factor: ti.template(), state: ti.template(), slot, n):
        code = 0
        if n % width != 0:
            code = 2
        else:
            for k in range(n // width):
                block = slot * blocks + k
                if state[block] != 0:
                    code = 5
            if code == 0:
                for k in range(n // width):
                    block = slot * blocks + k
                    for i in range(width):
                        for j in range(i + 1):
                            v = factor[block, i, j]
                            if invalid(v) or (i == j and v <= 0):
                                code = 2
        return code

    @ti.func
    def triangular(factor: ti.template(), src: ti.template(), dst: ti.template(),
                   first, target, slot, n, transpose: ti.template()):
        # In-place is safe. Only previously solved components are read from dst.
        bad = False
        for k in range(n // width):
            block = slot * blocks + k
            base = k * width
            for step in range(width):
                i = width - 1 - step if ti.static(transpose) else step
                v = src[first + base + i]
                for t in range(step):
                    j = width - 1 - t if ti.static(transpose) else t
                    a = factor[block, j, i] if ti.static(transpose) else factor[block, i, j]
                    v, lost = accumulate(v, -a, dst[target + base + j])
                    bad = bad or lost
                q, failed = ratio(v, factor[block, i, i])
                dst[target + base + i] = q
                bad = bad or failed
        return bad

    @ti.func
    def inverse(factor: ti.template(), src: ti.template(), dst: ti.template(), first, target, slot, n):
        bad = triangular(factor, src, dst, first, target, slot, n, False)
        if not bad:
            bad = triangular(factor, dst, dst, target, target, slot, n, True)
        return bad

    return check, triangular, inverse
