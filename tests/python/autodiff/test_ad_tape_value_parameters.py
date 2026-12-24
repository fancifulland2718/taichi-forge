import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@pytest.mark.parametrize("reused", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_tape_vector_preserves_each_call(reused):
    x = ti.field(ti.f32, shape=(), needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)

    @ti.kernel
    def add(k: ti.types.vector(2, ti.f32)):
        loss[None] += x[None] * k[0]

    x[None] = 2
    p = ti.Vector([3.0, 0.0])
    with ti.ad.Tape(loss):
        add(p)
        p[0] = -1
        if reused:
            add(k=p)
    assert loss[None] == (4 if reused else 6)
    assert x.grad[None] == (2 if reused else 3)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_tape_matrix_and_nested_struct_are_values():
    x = ti.field(ti.f32, shape=127, needs_grad=True)
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    matrix = ti.types.matrix(2, 2, ti.f32)
    inner = ti.types.struct(coeff=ti.types.vector(2, ti.f32))
    outer = ti.types.struct(inner=inner, bias=ti.f32)

    @ti.kernel
    def evaluate(m: matrix, p: outer):
        for i in x:
            loss[None] += x[i] * (m[0, 1] + p.inner.coeff[0] + p.bias)

    x.fill(2)
    m = np.array([[0.0, 2.0], [0.0, 0.0]], np.float32)
    p = outer(inner=inner(coeff=[3.0, 1.0]), bias=4.0)
    with ti.ad.Tape(loss):
        evaluate(m, p)
        m[0, 1] = -2
        p.inner.coeff[0] = 5
        p.bias = 0.0
        evaluate(m, p)
    assert loss[None] == 2 * 127 * 12
    np.testing.assert_array_equal(x.grad.to_numpy(), 12)


@pytest.mark.parametrize("nested", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_tape_argpack_versions_share_unchanged_storage_and_retain_arrays(nested):
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    x = ti.ndarray(ti.f32, shape=127, needs_grad=True)
    x.fill(2)
    child = ti.types.argpack(k=ti.f32, x=ti.types.ndarray(ti.f32, ndim=1, needs_grad=True))
    pack = ti.types.argpack(child=child) if nested else child

    @ti.kernel
    def add(p: pack):
        for i in range(127):
            if ti.static(nested):
                loss[None] += p.child.x[i] * p.child.k
            else:
                loss[None] += p.x[i] * p.k

    p = pack(child=child(k=3, x=x)) if nested else pack(k=3, x=x)
    member = p.child if nested else p
    with ti.ad.Tape(loss) as tape:
        add(p)
        add(p)
        assert tape.calls[0][1][0] is tape.calls[1][1][0] is p
        member.k = -1
        add(p)
        snapshot = tape.calls[0][1][0]
        assert snapshot is tape.calls[1][1][0] and snapshot is not p
        assert (snapshot.child if nested else snapshot).x is x
    assert loss[None] == 2 * 127 * 5
    np.testing.assert_array_equal(x.grad.to_numpy(), 5)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_tape_argpack_joint_and_direct_uses_follow_reassignment():
    loss = ti.field(ti.f32, shape=(), needs_grad=True)
    x = ti.field(ti.f32, shape=(), needs_grad=True)
    child = ti.types.argpack(k=ti.f32)
    parent = ti.types.argpack(child=child)

    @ti.kernel
    def evaluate(p: parent, c: child):
        loss[None] += x[None] * (p.child.k + 2 * c.k)

    x[None] = 2
    p = parent(child=child(k=3))
    with ti.ad.Tape(loss):
        evaluate(p, p.child)
        p.child.k = -1
        evaluate(p, p.child)
        p.child = child(k=2)
        evaluate(p, p.child)
        p.child.k = 0
    assert loss[None] == 24
    assert x.grad[None] == 12
