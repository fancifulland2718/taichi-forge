"""Subprocess checks: stale SNode deactivation used to crash the interpreter."""

import sys

import numpy as np
import taichi_forge as ti


def check_destroy():
    ti.init(arch=ti.cpu, offline_cache=False)
    first, second = ti.FieldsBuilder(), ti.FieldsBuilder()
    old, live = ti.field(ti.i32), ti.field(ti.i32)
    parent = first.pointer(ti.i, 4)
    dense = parent.dense(ti.i, 8)
    dense.place(old)
    live_node = second.dense(ti.i, 7)
    live_node.place(live)
    # All these wrappers exist before a final tree id is assigned.
    saved = [first.root, parent, dense, old.snode, dense._get_children()[0]]
    tree = first.finalize()
    other_tree = second.finalize()
    tree_id = tree.id
    saved.extend([old.snode, old.snode.parent()])
    saved.extend(node for node in ti.FieldsBuilder._finalized_roots() if node._snode_tree_id == tree_id)
    old[0] = 17
    live.fill(29)

    # A failed retirement must not invalidate otherwise live wrappers.
    runtime = ti.lang.impl.get_runtime()
    original = runtime.begin_snode_tree_destroy

    def reject(dependency):
        raise RuntimeError("injected retirement rejection")

    runtime.begin_snode_tree_destroy = reject
    try:
        tree.destroy()
    except RuntimeError as exc:
        assert "injected retirement rejection" in str(exc)
    else:
        raise AssertionError("Expected retirement rejection")
    finally:
        runtime.begin_snode_tree_destroy = original
    assert parent.shape == (4,) and old[0] == 17

    tree.destroy()
    replacement = ti.FieldsBuilder()
    fresh = ti.field(ti.i32)
    replacement.pointer(ti.i, 4).dense(ti.i, 8).place(fresh)
    replacement_tree = replacement.finalize()
    assert replacement_tree.id == tree_id
    fresh[0] = 23

    for node in saved:
        for operation in (lambda: node.shape, node.parent, node.deactivate_all, lambda: str(node)):
            try:
                operation()
            except ti.TaichiRuntimeError as exc:
                assert "SNode's tree has been destroyed" in str(exc)
            else:
                raise AssertionError("Retired SNode was accepted")
    assert live_node.shape == (7,)
    np.testing.assert_array_equal(live.to_numpy(), np.full(7, 29))
    assert fresh[0] == 23
    fresh.parent().parent().deactivate_all()
    assert fresh[0] == 0
    assert not other_tree.destroyed
    ti.reset()
    print("PASS tree retirement, id reuse, and retained pre/post-finalize nodes")


def check_builder(reinitialize):
    ti.init(arch=ti.cpu, offline_cache=False)
    builder = ti.FieldsBuilder()
    value = ti.field(ti.i32)
    builder.dense(ti.i, 4).place(value)
    ti.reset()
    if reinitialize:
        ti.init(arch=ti.cpu, offline_cache=False)
    operations = [
        builder.finalize,
        builder.deactivate_all,
        builder.lazy_grad,
        lambda: builder.dense(ti.i, 4),
        lambda: builder.pointer(ti.i, 4),
        lambda: builder.bitmasked(ti.i, 4),
        lambda: builder.dynamic(ti.i, 4),
        lambda: builder.place(value),
    ]
    for operation in operations:
        try:
            operation()
        except ti.TaichiRuntimeError as exc:
            assert "FieldsBuilder cannot be used after its Taichi runtime has been reset" in str(exc)
        else:
            raise AssertionError("Retired builder was accepted")
        assert not builder.finalized
    if reinitialize:
        fresh_builder = ti.FieldsBuilder()
        fresh = ti.field(ti.i32)
        fresh_builder.dense(ti.i, 4).place(fresh)
        fresh_tree = fresh_builder.finalize()
        fresh.fill(23)
        np.testing.assert_array_equal(fresh.to_numpy(), np.full(4, 23))
        assert not fresh_tree.destroyed
    ti.reset()
    print(f"PASS builder reinitialize={reinitialize}")


if __name__ == "__main__":
    if sys.argv[1] == "destroy":
        check_destroy()
    else:
        check_builder(sys.argv[1] == "builder_reinit")
