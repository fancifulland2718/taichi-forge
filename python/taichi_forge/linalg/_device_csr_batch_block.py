"""Device-resident batches of symmetric two-by-two systems."""

from dataclasses import dataclass
from functools import lru_cache

import taichi_forge as ti
from taichi_forge.algorithms._autodiff import is_fwd_mode_active, is_tape_active
from taichi_forge.algorithms._operations._device_sparse import check_sparse_arrays
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.linalg._device_csr_assembly import csr_tuple
from taichi_forge.linalg._device_csr_block import BlockLayout, block_rows
from taichi_forge.linalg._device_csr_krylov import _batch_index_check


@dataclass(frozen=True)
class BatchBlockLayout(BlockLayout):
    slots: int


def prepare_batch_block(a, j, h, out, status, shapes, a_states, j_states, h_states, states, orders,
                        a_status, j_status, h_status):
    if is_tape_active() or is_fwd_mode_active():
        raise TaichiRuntimeError("Device CSR block assembly does not support automatic differentiation")
    if ti.cfg.arch not in (ti.x64, ti.arm64, ti.cuda, ti.vulkan):
        raise TaichiRuntimeError("Device CSR block assembly requires CPU, CUDA or Vulkan")
    arrays = {}
    for prefix, triple, counts in (("a_", a, a_states), ("j_", j, j_states), ("h_", h, h_states), ("", out, states)):
        arrays[prefix + "offsets"], arrays[prefix + "columns"], arrays[prefix + "values"] = csr_tuple(triple)
        arrays[prefix + "states"] = counts
    arrays.update(status=status, shapes=shapes, orders=orders)
    ports = tuple(arrays)
    for key, prior in (("a_status", a_status), ("j_status", j_status), ("h_status", h_status)):
        if prior is not None:
            arrays[key] = prior
        ports += (key if prior is not None else "a_states",)
    dtype = check_sparse_arrays(arrays, arrays.keys() - {"a_values", "j_values", "h_values", "values"})
    slots = int(orders.shape[0])
    if slots <= 0 or shapes.shape != (2 * slots,):
        raise ValueError("Supply one order and a pair of dimensions per slot")
    for key, buf in arrays.items():
        if key.endswith("status") and buf.shape != (slots,):
            raise ValueError(f"{key} must have one entry per slot")

    def stride(key):
        size, extra = divmod(int(arrays[key].shape[0]), slots)
        if extra or size <= 0:
            raise ValueError(f"{key} must have a positive equal capacity per slot")
        return size

    n = stride("a_offsets") - 1
    m = stride("h_offsets") - 1
    if min(n, m) <= 0 or stride("j_offsets") != m + 1 or stride("offsets") != n + m + 1:
        raise ValueError("Expected positive row bounds N, M, M and N+M for A, J, H and the output")
    capacities = []
    for prefix in ("a_", "j_", "h_", ""):
        capacity = stride(prefix + "values")
        if stride(prefix + "columns") != capacity or stride(prefix + "states") != 2:
            raise ValueError("Each CSR requires matching column/value storage and two state entries per slot")
        capacities.append(capacity)
    layout = BatchBlockLayout(n, m, *capacities, dtype, a_status is not None, j_status is not None,
                              h_status is not None, slots)
    return _batch_block_kernel(layout), ports, arrays, layout


@lru_cache(maxsize=128)
def _batch_block_kernel(o):
    index = ti.types.ndarray(ti.i32, 1)
    vector = ti.types.ndarray(o.dtype, 1)
    check_a = _batch_index_check(o.n, o.ca, o.n)
    check_j = _batch_index_check(o.m, o.cj, o.n)
    check_h = _batch_index_check(o.m, o.ch, o.m)
    emit = block_rows(o)
    bound = o.n + o.m

    @ti.kernel
    def assemble(ao: index, aj: index, av: vector, sa: index, jo: index, jj: index, jv: vector, sj: index,
                 ho: index, hj: index, hv: vector, sh: index, offsets: index, cols: index, vals: vector,
                 states: index, status: index, shapes: index, orders: index, pa: index, pj: index, ph: index):
        for slot in range(o.slots):
            n, m = shapes[2 * slot], shapes[2 * slot + 1]
            order, code = -1, 0
            if n == 0 and m == 0:
                order, code = 0, 6
            elif n <= 0 or n > o.n or m < 0 or m > o.m:
                code = 2
            else:
                order = n + m
                if ti.static(o.check_a):
                    if pa[slot] != 0:
                        code = 5
                if m > 0:
                    if ti.static(o.check_j):
                        if pj[slot] != 0:
                            code = 5
                    if ti.static(o.check_h):
                        if ph[slot] != 0:
                            code = 5
            if code == 0:
                code = check_a(ao, aj, sa, 0, slot, n, n)
            count = 0
            if code == 0 and m > 0:
                code = check_j(jo, jj, sj, 0, slot, m, n)
                if code == 0:
                    code = check_h(ho, hj, sh, 0, slot, m, m)
                    count = sj[2 * slot]
            total = 0
            if code == 0:
                total, error = emit(ao, aj, av, jo, jj, jv, count, ho, hj, hv, offsets, cols, vals, slot, n, m)
                # Translate the single-system writer's errors into batch codes.
                if error != 0:
                    code = 1 if error == 6 else 3
            if code != 0:
                total = 0
            first = order if code == 0 else 0
            for r in range(first, bound + 1):
                offsets[slot * (bound + 1) + r] = total
            for k in range(total, o.capacity):
                cols[slot * o.capacity + k], vals[slot * o.capacity + k] = -1, 0
            states[2 * slot], states[2 * slot + 1] = total, ti.cast(code != 0, ti.i32)
            # Only disabled slots publish zero order. An invalid shape must
            # remain distinguishable from a disabled slot downstream.
            orders[slot], status[slot] = order, code

    return assemble


def device_csr_batch_symmetric_block(
    a, j, h, out, status, *, shapes, a_states, j_states, h_states, states, orders,
    a_status=None, j_status=None, h_status=None,
):
    """Assemble [[A, J.T], [J, H]] for independent bounded CSR slots.

    Supply four disjoint flat CSR triples with local offsets and columns.
    Each shapes pair gives active (n, m), each states pair (count, overflow).
    A and H must be fully stored and symmetric. For m=0 only A is read.
    (0, 0) disables the slot. Bind the output orders, states and status
    directly to device_csr_batch_solve. Codes match device_coo_batch_to_csr.
    """
    kernel, ports, arrays, _ = prepare_batch_block(
        a, j, h, out, status, shapes, a_states, j_states, h_states, states, orders, a_status, j_status, h_status,
    )
    kernel(*(arrays[name] for name in ports))
