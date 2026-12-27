"""Assemble a symmetric two-by-two system directly from three dynamic CSR prefixes."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_sparse_arrays
from taichi_forge.lang.device_extent import DeviceExtent
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_assembly import check_storage, csr_tuple, publisher, row_inserter
from taichi_forge.linalg._device_csr_krylov import _arithmetic
from taichi_forge.linalg._device_csr_matvec import _csr_index_check


@dataclass(frozen=True)
class BlockLayout:
    n: int
    m: int
    ca: int
    cj: int
    ch: int
    capacity: int
    dtype: object
    check_a: bool
    check_j: bool
    check_h: bool


def prepare_block(a, j, h, out, status, a_extent, j_extent, h_extent, extent, a_status, j_status, h_status):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR block assembly does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR block assembly requires CPU, CUDA or Vulkan")
    tables = (("a_", a, a_extent), ("j_", j, j_extent), ("h_", h, h_extent), ("", out, extent))
    arrays = {}
    for prefix, buffers, count in tables:
        if not isinstance(count, DeviceExtent):
            raise TypeError("Each block and the result require a DeviceExtent")
        arrays[prefix + "offsets"], arrays[prefix + "columns"], arrays[prefix + "values"] = csr_tuple(buffers)
        arrays[prefix + "state"] = count.state
    arrays["status"] = status
    ports = tuple(arrays)
    for key, prior in (("a_status", a_status), ("j_status", j_status), ("h_status", h_status)):
        if prior is not None:
            arrays[key] = prior
        # Missing upstream checks are specialized out and reuse an existing read port.
        ports += (key if prior is not None else "a_state",)
    dtype = check_sparse_arrays(arrays, arrays.keys() - {"a_values", "j_values", "h_values", "values"})
    for prefix, _, count in tables:
        check_storage(arrays, prefix, count, dtype)
        key = prefix + "status"
        if key in arrays and arrays[key].shape != (1,):
            raise ValueError("Each status must have length one")
    n = int(arrays["a_offsets"].shape[0]) - 1
    m = int(arrays["h_offsets"].shape[0]) - 1
    if n <= 0 or m <= 0 or (n + m + 1) * 4 > 0x7FFFFFFF:
        raise ValueError("Expected positive block orders and offsets within the signed 32-bit byte range")
    if arrays["j_offsets"].shape != (m + 1,) or arrays["offsets"].shape != (n + m + 1,):
        raise ValueError("J must have m rows and the output must have n + m rows")
    layout = BlockLayout(n, m, a_extent.capacity, j_extent.capacity, h_extent.capacity, extent.capacity, dtype,
                         a_status is not None, j_status is not None, h_status is not None)
    return _block_kernel(layout), ports, arrays, layout


@lru_cache(maxsize=128)
def _block_kernel(o):
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(o.dtype, 1)
    check_a = _csr_index_check(o.n, o.n, o.ca)
    check_j = _csr_index_check(o.m, o.n, o.cj)
    check_h = _csr_index_check(o.m, o.m, o.ch)
    _, invalid, _, add, _, _, _, _, _ = _arithmetic(o.dtype, o.n + o.m, o.capacity)
    insert = row_inserter(o.capacity, add)
    finish = publisher(o.n + o.m, o.capacity)

    @ti.func
    def append_row(src: ti.template(), js: ti.template(), vs: ti.template(), r, shift,
                   cols: ti.template(), vals: ti.template(), start, end):
        code = 0
        for k in range(src[r], src[r + 1]):
            if invalid(vs[k]):
                code = 4
            else:
                end, code = insert(cols, vals, start, end, shift + js[k], vs[k])
            if code != 0:
                break
        return end, code

    @ti.kernel
    def assemble(ao: index, aj: index, av: vector, sa: index, jo: index, jj: index, jv: vector, sj: index,
                 ho: index, hj: index, hv: vector, sh: index, offsets: index, cols: index, vals: vector,
                 state: index, status: index, pa: index, pj: index, ph: index):
        for writer in range(1):
            prior = 0
            if ti.static(o.check_a):
                if pa[0] != 0:
                    prior = 5
            if ti.static(o.check_j):
                if pj[0] != 0:
                    prior = 5
            if ti.static(o.check_h):
                if ph[0] != 0:
                    prior = 5
            code = check_a(ao, aj, sa, prior)
            if code == 0:
                code = check_j(jo, jj, sj, 0)
            if code == 0:
                code = check_h(ho, hj, sh, 0)
            total = 0
            if code == 0:
                for r in range(o.n):
                    start = total
                    offsets[r] = start
                    total, code = append_row(ao, aj, av, r, 0, cols, vals, start, total)
                    if code != 0:
                        break
                    # Stream J in storage order in both halves, so duplicate
                    # entries at a given coordinate have identical summation order.
                    source_row = 0
                    for k in range(sj[0]):
                        if jj[k] == r:
                            while k >= jo[source_row + 1]:
                                source_row += 1
                            if invalid(jv[k]):
                                code = 4
                            else:
                                total, code = insert(cols, vals, start, total, o.n + source_row, jv[k])
                            if code != 0:
                                break
                    if code != 0:
                        break
            if code == 0:
                for r in range(o.m):
                    start = total
                    offsets[o.n + r] = start
                    total, code = append_row(jo, jj, jv, r, 0, cols, vals, start, total)
                    if code == 0:
                        total, code = append_row(ho, hj, hv, r, o.n, cols, vals, start, total)
                    if code != 0:
                        break
            finish(offsets, cols, vals, state, status, total, code)

    return assemble


def device_csr_symmetric_block(a, j, h, out, status, *, a_extent, j_extent, h_extent, extent,
                               a_status=None, j_status=None, h_status=None):
    """Assemble [[A, J.T], [J, H]] with full symmetric A and H supplied by the caller.

    Bind four disjoint CSR triples and extents. Duplicate coordinates coalesce
    in storage order. Allow one slot per distinct position, counting J twice.
    Use an empty prefix for a zero H. The block orders must be positive.
    """
    kernel, ports, arrays, _ = prepare_block(
        a, j, h, out, status, a_extent, j_extent, h_extent, extent, a_status, j_status, h_status,
    )
    kernel(*(arrays[name] for name in ports))
