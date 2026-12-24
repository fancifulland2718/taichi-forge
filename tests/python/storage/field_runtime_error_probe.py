"""Run separately: missing lifetime guards can crash in native SNode access."""

import sys

import numpy as np

import taichi_forge as ti


def run(kind, reinitialize):
    ti.init(arch=ti.cpu, offline_cache=False)
    if kind == "scalar":
        old = ti.field(ti.f32, shape=4, needs_grad=True)
    elif kind == "vector":
        old = ti.Vector.field(2, ti.f32, shape=4, needs_grad=True)
    elif kind == "matrix":
        old = ti.Matrix.field(2, 2, ti.f32, shape=4, needs_grad=True)
    else:
        old = ti.types.struct(x=ti.f32, index=ti.i32).field(shape=4)
    old.fill(3)
    values = old.to_numpy()
    saved = old[0]
    grad = old.grad if kind != "struct" else None
    if grad is not None:
        grad.fill(2)

    @ti.kernel
    def read() -> ti.f32:
        result = 0.0
        for i in old:
            if ti.static(kind == "scalar"):
                result += old[i]
            elif ti.static(kind == "vector"):
                result += old[i][0]
            elif ti.static(kind == "matrix"):
                result += old[i][0, 0]
            else:
                result += old[i].x
        return result

    assert read() == 12
    ti.reset()
    if reinitialize:
        ti.init(arch=ti.cpu, offline_cache=False)
        fresh = ti.field(ti.f32, shape=4)
        fresh.fill(23)

    operations = [
        old.to_numpy,
        lambda: old.from_numpy(values),
        lambda: old.fill(1),
        lambda: old.copy_from(old),
        lambda: old[0],
    ]
    if kind == "scalar":
        operations.append(lambda: old.__setitem__(0, 1))
    elif kind == "struct":
        operations.extend([lambda: saved.x, lambda: setattr(saved, "x", 1)])
    else:
        component = 0 if kind == "vector" else (0, 0)
        operations.extend(
            [
                lambda: saved[component],
                lambda: saved.__setitem__(component, 1),
                lambda: old.get_scalar_field(0),
            ]
        )
    if grad is not None:
        operations.extend([grad.to_numpy, lambda: grad.__setitem__(0, 1 if kind == "scalar" else values[0])])
    if reinitialize:
        operations.append(read)
    for operation in operations:
        try:
            operation()
        except Exception as exc:
            assert "Field cannot be used after its Taichi runtime has been reset" in str(exc), repr(exc)
        else:
            raise AssertionError(f"Retired {kind} field was accepted: {operation}")
    if reinitialize:
        np.testing.assert_array_equal(fresh.to_numpy(), np.full(4, 23, np.float32))
    ti.reset()
    print(f"PASS {kind} reinitialize={reinitialize}")


def run_snode(reinitialize):
    ti.init(arch=ti.cpu, offline_cache=False)
    field = ti.field(ti.i32, shape=4)
    field.fill(17)
    leaf = field.snode
    parent = leaf.parent()
    assert leaf.shape == parent.shape == (4,)
    ti.reset()
    if reinitialize:
        ti.init(arch=ti.cpu, offline_cache=False)
        fresh = ti.field(ti.i32, shape=4)
        fresh.fill(23)
    for node in (leaf, parent):
        for operation in (lambda: node.shape, node.parent, node.deactivate_all, lambda: str(node)):
            try:
                operation()
            except ti.TaichiRuntimeError as exc:
                assert "SNode cannot be used after its Taichi runtime has been reset" in str(exc)
            else:
                raise AssertionError("Retired SNode was accepted")
    if reinitialize:
        assert fresh.snode.shape == (4,)
        np.testing.assert_array_equal(fresh.to_numpy(), np.full(4, 23))
    ti.reset()
    print(f"PASS SNode reinitialize={reinitialize}")


def run_destroy(kind):
    ti.init(arch=ti.cpu, offline_cache=False)
    dtype = {
        "vector": ti.types.vector(2, ti.f32),
        "matrix": ti.types.matrix(2, 2, ti.f32),
        "struct": ti.types.struct(x=ti.f32, index=ti.i32),
    }[kind]
    old = dtype.field()
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, 4).place(old)
    tree = builder.finalize()
    tree_id = tree.id
    old.fill(17)
    saved = old[0]
    component = (0, 0) if kind == "matrix" else 0
    assert (saved.x if kind == "struct" else saved[component]) == 17

    unrelated = ti.field(ti.i32, shape=4)
    unrelated.fill(29)
    tree.destroy()
    fresh = dtype.field()
    replacement_builder = ti.FieldsBuilder()
    replacement_builder.dense(ti.i, 4).place(fresh)
    replacement_tree = replacement_builder.finalize()
    assert replacement_tree.id == tree_id
    fresh.fill(23)
    operations = (
        [lambda: saved.x, lambda: setattr(saved, "x", 99)]
        if kind == "struct"
        else [lambda: saved[component], lambda: saved.__setitem__(component, 99)]
    )
    for operation in operations:
        try:
            operation()
        except ti.TaichiRuntimeError as exc:
            assert "SNodeTree has been destroyed" in str(exc)
        else:
            raise AssertionError("Retired SNode element was accepted")
    arrays = fresh.to_numpy()
    for array in arrays.values() if kind == "struct" else [arrays]:
        np.testing.assert_array_equal(array, np.full_like(array, 23))
    np.testing.assert_array_equal(unrelated.to_numpy(), np.full(4, 29))
    ti.reset()
    print(f"PASS {kind} tree destruction")


if __name__ == "__main__":
    if sys.argv[1] == "snode":
        run_snode(sys.argv[2] == "1")
    elif sys.argv[2] == "destroy":
        run_destroy(sys.argv[1])
    else:
        run(sys.argv[1], sys.argv[2] == "1")
