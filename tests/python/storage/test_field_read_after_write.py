"""Intra-invocation field dependencies, independent of scan and sort."""

import json

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


def _instructions(path):
    words = np.fromfile(path, "<u4")
    i = 5
    while i < len(words):
        size, opcode = divmod(int(words[i]), 65536)
        assert size > 0 and i + size <= len(words)
        yield opcode, words[i + 1 : i + size]
        i += size


@pytest.mark.parametrize("dtype", [ti.i32, ti.f32])
@test_utils.test()
def test_field_read_after_write(dtype):
    n = 513
    x = ti.field(dtype, n, offset=-17)
    y = ti.field(dtype, n, offset=-17)

    @ti.kernel
    def copy(seed: ti.i32):
        for i in x:
            x[i] = i + seed
            y[i] = x[i]

    @ti.kernel
    def update(seed: ti.i32):
        for j in range(n):
            i = j - 17
            x[i] = j + seed
            x[i] = x[i] * 2
            y[i] = x[i] + 1

    # A stale read can produce either the sentinel or the previous dispatch.
    x.fill(-1000)
    for seed in (23, 42):
        copy(seed)
        expected = np.arange(n) - 17 + seed
        np.testing.assert_array_equal(x.to_numpy(), expected)
        np.testing.assert_array_equal(y.to_numpy(), expected)
        update(seed)
        expected = (np.arange(n) + seed) * 2
        np.testing.assert_array_equal(x.to_numpy(), expected)
        np.testing.assert_array_equal(y.to_numpy(), expected + 1)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_dense_coherence_scope(tmp_path):
    n = 513
    x, y = ti.field(ti.i32), ti.field(ti.i32)
    ti.root.dense(ti.i, n).place(x, y)
    v = ti.Vector.field(2, ti.i32, n)

    @ti.kernel
    def disjoint():
        for i in range(n):
            y[i] = x[i] + x[(i + 1) % n]

    @ti.kernel
    def loop_carried():
        for i in range(n):
            for j in range(3):
                x[i] = x[i] + 1

    @ti.kernel
    def indirect():
        for i in range(n):
            v[i][i & 1] = i + 1
            y[i] = v[i][0]

    a = np.arange(n, dtype=np.int32)
    x.from_numpy(a)
    disjoint()
    np.testing.assert_array_equal(y.to_numpy(), a + np.roll(a, -1))
    loop_carried()
    np.testing.assert_array_equal(x.to_numpy(), a + 3)
    v.fill(-7)
    indirect()
    np.testing.assert_array_equal(y.to_numpy(), np.where(a & 1, -7, a + 1))

    module = ti.aot.Module(ti.vulkan)
    for kernel in (disjoint, loop_carried, indirect):
        module.add_kernel(kernel)
    module.save(str(tmp_path))

    # Inspect instructions, not byte substrings that can match embedded data.
    for name, required in (
        ("disjoint", False),
        ("loop_carried", True),
        ("indirect", True),
    ):
        (path,) = tmp_path.glob(f"{name}*.spv")
        coherent = any(op == 71 and args[1] == 23 for op, args in _instructions(path))
        assert coherent == required, name


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_mixed_dense_coherence(tmp_path):
    n = 513
    src = ti.field(ti.f32)
    x, y, count = (ti.field(ti.i32) for _ in range(3))
    v = ti.Vector.field(2, ti.i32)
    ti.root.dense(ti.i, n).place(src, x, y, count, v)

    @ti.kernel
    def mixed():
        for i in range(n):
            x[i] = i + 1
            for j in range(3):
                x[i] = x[i] + 1
            y[i] = x[i] + ti.cast(src[(i + 1) % n], ti.i32)

    @ti.kernel
    def atomic():
        for i in range(n):
            ti.atomic_add(count[i % 2], ti.cast(src[i], ti.i32))
            x[i] = i + 1
            y[i] = x[i]

    @ti.kernel
    def late_write():
        for i in range(n):
            x[i] = i + 1
            y[i] = x[i] + ti.cast(src[i], ti.i32)
            if i & 1:
                src[i] = 7.0

    @ti.kernel
    def indirect_write():
        for i in range(n):
            v[i][i & 1] = i + 1
            y[i] = v[i][0] + ti.cast(src[i], ti.i32)

    @ti.kernel
    def initialize(seed: ti.i32):
        for i in range(n):
            src[i] = ti.cast(i + seed, ti.f32)
            x[i] = -1000

    @ti.kernel
    def gather(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(n):
            out[i] = y[i]

    a = np.arange(n, dtype=np.int32)
    for seed in (1, 17):
        src.from_numpy((a + seed).astype(np.float32))
        x.fill(-1000)
        mixed()
        np.testing.assert_array_equal(y.to_numpy(), a + 4 + np.roll(a + seed, -1))
        count.fill(0)
        atomic()
        np.testing.assert_array_equal(count.to_numpy()[:2], [(a[k::2] + seed).sum() for k in (0, 1)])
        np.testing.assert_array_equal(y.to_numpy(), a + 1)
        v.fill(-7)
        indirect_write()
        np.testing.assert_array_equal(y.to_numpy(), np.where(a & 1, -7, a + 1) + a + seed)
        late_write()
        np.testing.assert_array_equal(y.to_numpy(), 2 * a + seed + 1)
        np.testing.assert_array_equal(src.to_numpy(), np.where(a & 1, 7, a + seed))

    module = ti.aot.Module(ti.vulkan)
    for kernel in (mixed, atomic, late_write, indirect_write, initialize, gather):
        module.add_kernel(kernel)
    module.save(str(tmp_path))

    # Rebind the AOT root and exercise consecutive dispatches. A lost or
    # incorrectly relocated view can pass the JIT and decoration checks.
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(str(tmp_path)) as loaded:
        out = runtime.ndarray("i32", (n,))
        for seed in (2, 31):
            loaded.kernel("initialize")(seed)
            loaded.kernel("mixed")()
            loaded.kernel("gather")(out)
            runtime.wait()
            np.testing.assert_array_equal(np.frombuffer(out.read(), np.int32), a + 4 + np.roll(a + seed, -1))

    metadata = json.loads((tmp_path / "metadata.json").read_text())
    tasks = {k["name"]: k["tasks_attribs"][0] for k in metadata["kernels"]}
    for name, split in (("mixed", True), ("atomic", True), ("late_write", False), ("indirect_write", False)):
        (path,) = tmp_path.glob(f"{name}*.spv")
        instructions = list(_instructions(path))
        # OpDecorate, Binding, Coherent, NonWritable. An unrelated input
        # descriptor is not evidence of a split on the read/write root.
        flags = [(a[0], a[1]) for op, a in instructions if op == 71]
        bindings = {a[0]: a[2] for op, a in instructions if op == 71 and a[1] == 33}
        protected = {v for v, flag in flags if flag == 23}
        readonly = {v for v, flag in flags if flag == 24}
        assert protected and not protected & readonly, name
        descriptors = {b["binding"]: b for b in tasks[name]["buffer_binds"]}
        assert len(bindings) == len(set(bindings.values())), name
        assert set(bindings.values()) == set(descriptors), name
        assert len(readonly) == int(split), name
        if name == "atomic":
            # The signed atomic uses a distinct alias from the ordinary
            # unsigned loads/stores. Only x has a store/reload dependency.
            base = {a[1]: a[2] for op, a in instructions if op in (65, 66)}
            atomic_vars = {base[a[2]] for op, a in instructions if op == 234}
            assert atomic_vars and atomic_vars.isdisjoint(protected | readonly)
            assert all(descriptors[bindings[v]]["access"] == 3 for v in atomic_vars)
        if split:
            # Different descriptor numbers with a shared block type still
            # incurred the coherent cost on the affected NVIDIA driver.
            types = {a[1]: a[0] for op, a in instructions if op == 59}  # OpVariable
            assert {types[v] for v in readonly}.isdisjoint(types[v] for v in protected)
            # Both descriptors must still track the same read/write root.
            root = descriptors[bindings[next(iter(protected))]]["buffer"]
            for v in protected | readonly:
                desc = descriptors[bindings[v]]
                assert desc["access"] == 3
                assert desc["buffer"] == root
            # OpAccessChain / OpInBoundsAccessChain, OpLoad, OpStore.
            pointers = {a[1]: a[2] for op, a in instructions if op in (65, 66)}
            loads = {pointers.get(a[2]) for op, a in instructions if op == 61}
            stores = {pointers.get(a[0]) for op, a in instructions if op == 62}
            assert readonly <= loads and not readonly & stores, name
            assert protected & loads & stores, name


@pytest.mark.parametrize("dtype", [ti.i32, ti.f32])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_dense_atomic_coherence(tmp_path, dtype):
    n = 8192
    count, src, ticket = (ti.field(dtype) for _ in range(3))
    ti.root.dense(ti.i, n).place(count, src, ticket)

    @ti.kernel
    def initialize(seed: ti.i32):
        for i in range(n):
            count[i] = seed
            src[i] = 1

    @ti.kernel
    def allocate():
        for i in range(n):
            ticket[i] = ti.atomic_add(count[i % 2], src[i])

    @ti.kernel
    def gather(out: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(n):
            out[i] = ti.cast(ticket[i] + count[i % 2], ti.i32)

    @ti.kernel
    def mixed():
        for i in range(n):
            # Disjoint indices avoid a data race. The same place still has
            # both access kinds, potentially through different typed aliases.
            ticket[i] = ti.atomic_add(count[i % 2], 1) + count[i % 2 + 2]

    @ti.kernel
    def late_store():
        for i in range(n):
            ti.atomic_add(count[i % 2], 1)
            if i >= 2:
                count[i] = 17

    @ti.kernel
    def multiply():
        for i in range(8):
            ticket[i] = ti.atomic_mul(count[0], ti.cast(2, dtype))

    out = np.empty(n, dtype=np.int32)
    for seed in (1, 39):
        initialize(seed)
        allocate()
        gather(out)
        for lane in (0, 1):
            np.testing.assert_array_equal(np.sort(out[lane::2]), np.arange(n // 2) + 2 * seed + n // 2)
    initialize(3)
    mixed()
    for lane in (0, 1):
        np.testing.assert_array_equal(np.sort(ticket.to_numpy()[lane::2]), np.arange(n // 2) + 6)
    initialize(5)
    late_store()
    np.testing.assert_array_equal(count.to_numpy(), np.where(np.arange(n) < 2, 5 + n // 2, 17))
    initialize(1)
    multiply()
    np.testing.assert_array_equal(np.sort(ticket.to_numpy()[:8]), 2 ** np.arange(8))

    caps = ["spirv_has_atomic_float_add"] if dtype == ti.f32 else []
    module = ti.aot.Module(ti.vulkan, caps=caps)
    for kernel in (allocate, mixed, late_store, multiply):
        module.add_kernel(kernel)
    module.save(str(tmp_path))
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    tasks = {k["name"]: k["tasks_attribs"][0] for k in metadata["kernels"]}
    # OpAtomicIAdd, OpAtomicFAddEXT, OpAtomicCompareExchange.
    add = 234 if dtype == ti.i32 else 6035
    for name, opcode in (("allocate", add), ("mixed", add), ("late_store", add), ("multiply", 230)):
        (path,) = tmp_path.glob(f"{name}*.spv")
        ops = list(_instructions(path))
        assert any(op == opcode for op, _ in ops), name
        assert {b["access"] for b in tasks[name]["buffer_binds"]} == {3}, name
        coherent = {a[0] for op, a in ops if op == 71 and a[1] == 23}
        if name == "allocate":
            assert not coherent
            assert not any(op == 71 and a[1] == 24 for op, a in ops)
        else:
            base = {a[1]: a[2] for op, a in ops if op in (65, 66)}
            assert all(base[a[2]] in coherent for op, a in ops if op == opcode), name
            if name == "mixed":
                assert any(op == 61 and base.get(a[2]) in coherent for op, a in ops)
            if name == "late_store":
                assert any(op == 62 and base.get(a[0]) in coherent for op, a in ops)


@pytest.mark.parametrize("indirect", [False, True])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_dense_output_alias_coherence(tmp_path, indirect):
    if not ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_int64"):
        pytest.skip("requires 64-bit integer storage")
    n = 257
    x = ti.Vector.field(2, ti.i32)
    y = ti.field(ti.i64)
    ti.root.dense(ti.i, n).place(x, y)

    @ti.kernel
    def copy():
        for i in range(n):
            x[i] = ti.Vector([i, i + 1])
            if ti.static(indirect):
                y[i] = x[i][i % 2]
            else:
                y[i] = x[i][0]

    copy()
    a = np.arange(n)
    np.testing.assert_array_equal(y.to_numpy(), a + a % 2 if indirect else a)
    module = ti.aot.Module(ti.vulkan, caps=["spirv_has_int64"])
    module.add_kernel(copy)
    module.save(str(tmp_path))
    (path,) = tmp_path.glob("copy*.spv")
    ops = list(_instructions(path))
    base = {a[1]: a[2] for op, a in ops if op in (65, 66)}
    loads = {base[a[2]] for op, a in ops if op == 61 and a[2] in base}
    stores = {base[a[0]] for op, a in ops if op == 62 and a[0] in base}
    protected = {a[0] for op, a in ops if op == 71 and a[1] == 23}
    assert len(stores) == 2 and len(stores & loads) == 1
    assert protected == (stores if indirect else stores & loads)


@pytest.mark.parametrize("randomized", [False, True])
@test_utils.test(arch=ti.vulkan, compile_tier="fast", advanced_optimization=False, offline_cache=False)
def test_dense_index_reuse(tmp_path, randomized):
    n = 256
    x, y = ti.field(ti.f32, n), ti.field(ti.f32, n)

    @ti.kernel
    def fill():
        for i in range(n):
            bias = 13.625
            if ti.static(randomized):
                bias += ti.random()
            x[(i * 13 + 5) & 255] = ti.cast(i, ti.f32) + bias
            y[(i * 13 + 5) & 255] = ti.cast(i, ti.f32) - 13.625

    fill()
    a = np.arange(n)
    idx = (a * 13 + 5) & 255
    delta = x.to_numpy()[idx] - (a + 13.625)
    if randomized:
        assert np.all((delta >= 0) & (delta <= 1)) and np.any(delta > 0)
    else:
        np.testing.assert_array_equal(delta, 0)
    np.testing.assert_array_equal(y.to_numpy()[idx], a - 13.625)
    module = ti.aot.Module(ti.vulkan)
    module.add_kernel(fill)
    module.save(str(tmp_path))
    (path,) = tmp_path.glob("fill*.spv")
    ops = list(_instructions(path))
    # The two fields still require different stores. Only the integer
    # expression forming the common index can share an SSA value.
    thirteen = {a[1] for op, a in ops if op == 43 and len(a) == 3 and a[2] == 13}
    multiplies = sum(op == 132 and bool(thirteen.intersection(a[2:])) for op, a in ops)
    assert multiplies == (2 if randomized else 1)
    assert sum(op == 62 for op, _ in ops) >= 2


@test_utils.test(
    arch=ti.vulkan, compile_tier="fast", advanced_optimization=False, offline_cache=False, fast_math=False
)
def test_dense_index_reuse_preserves_bits_and_branches():
    n = 257
    result = ti.Vector.field(4, ti.u32, n)

    @ti.kernel
    def fill():
        for i in range(n):
            j = (i * 13 + 5) % n
            value = ti.u32(0)
            if i & 1:
                value = ti.cast((i * 13 + 5) % n, ti.u32)
            else:
                value = ti.cast((i * 13 + 7) % n, ti.u32)
            result[j] = ti.Vector([ti.bit_cast(0.0, ti.u32), ti.bit_cast(-0.0, ti.u32), value, ti.u32(0xFFFFFFFF)])

    fill()
    a = np.arange(n)
    idx = (a * 13 + 5) % n
    values = result.to_numpy()[idx]
    np.testing.assert_array_equal(values[:, 0], 0)
    np.testing.assert_array_equal(values[:, 1], 0x80000000)
    np.testing.assert_array_equal(values[:, 2], np.where(a & 1, idx, (idx + 2) % n))
    np.testing.assert_array_equal(values[:, 3], 0xFFFFFFFF)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_dense_coherence_binding_budget(tmp_path):
    n = 64
    x, y, src = (ti.field(ti.i32) for _ in range(3))
    ti.root.dense(ti.i, n).place(x, y, src)
    other = []
    for _ in range(3):
        ti.sync()
        other.append(ti.field(ti.i32, n))

    @ti.kernel
    def crowded():
        for i in range(n):
            x[i] = i
            y[i] = x[i] + src[i] + other[0][i] + other[1][i] + other[2][i]

    src.fill(1)
    for field in other:
        field.fill(2)
    crowded()
    np.testing.assert_array_equal(y.to_numpy(), np.arange(n) + 7)
    module = ti.aot.Module(ti.vulkan)
    module.add_kernel(crowded)
    module.save(str(tmp_path))
    (path,) = tmp_path.glob("crowded*.spv")
    flags = [a[1] for op, a in _instructions(path) if op == 71]
    assert flags.count(33) == 4  # Binding
    assert flags.count(23) == 1  # Coherent


@pytest.mark.parametrize("word_bits", [32, 64])
@pytest.mark.parametrize("layout", ["packed", "packed_cas", "array"])
@test_utils.test(arch=ti.vulkan, vulkan_quant_experimental=True, offline_cache=False)
def test_packed_physical_word_effects(tmp_path, layout, word_bits):
    caps = ti.lang.impl.get_runtime().prog.get_device_caps()
    if word_bits == 64 and not caps.get("spirv_has_atomic_int64"):
        pytest.skip("64-bit packed atomics require device integer atomics")
    ti.cfg.quant_opt_atomic_demotion = layout == "packed"
    n = 512
    x = ti.field(ti.types.quant.int(7, signed=True))
    neighbor = ti.field(ti.types.quant.int(9, signed=True)) if layout != "array" else None
    if layout == "array":
        ti.root.dense(ti.i, n // 4).quant_array(ti.i, 4, max_num_bits=word_bits).place(x)
    else:
        packed = ti.BitpackedFields(max_num_bits=word_bits)
        packed.place(x, neighbor)
        ti.root.dense(ti.i, n).place(packed)
    # A normal store to the same root would hide a missing packed write.
    ti.sync()
    y, later = ti.field(ti.i32, n), ti.field(ti.i32, n)
    untouched = ti.field(ti.i32, n) if neighbor is not None else None

    @ti.kernel
    def seed_word():
        for i in range(n):
            x[i] = -63
            if ti.static(layout != "array"):
                neighbor[i] = 117

    @ti.kernel
    def copyback(seed: ti.i32):
        for i in range(n):
            x[i] = (i + seed) % 64 - 32
            y[i] = x[i]

    @ti.kernel
    def partial_store():
        # No explicit read of x. A partial store still reads the word.
        for i in range(n):
            if i % 4 == 1:
                x[i] = -61

    @ti.kernel
    def gather():
        for i in range(n):
            later[i] = x[i]
            if ti.static(layout != "array"):
                untouched[i] = neighbor[i]

    for seed in (3, 27):
        seed_word()
        copyback(seed)
        gather()  # No host fence before the next dispatch.
        expected = (np.arange(n) + seed) % 64 - 32
        np.testing.assert_array_equal(y.to_numpy(), expected)
        np.testing.assert_array_equal(later.to_numpy(), expected)
        if untouched is not None:
            np.testing.assert_array_equal(untouched.to_numpy(), 117)
        partial_store()
        gather()
        expected[1::4] = -61
        np.testing.assert_array_equal(later.to_numpy(), expected)
        if untouched is not None:
            np.testing.assert_array_equal(untouched.to_numpy(), 117)

    required = ["spirv_has_int64", "spirv_has_atomic_int64"] if word_bits == 64 else []
    module = ti.aot.Module(ti.vulkan, caps=required)
    module.add_kernel(seed_word)
    module.add_kernel(copyback)
    module.add_kernel(partial_store)
    module.save(str(tmp_path))
    for kernel in json.loads((tmp_path / "metadata.json").read_text())["kernels"]:
        (task,) = kernel["tasks_attribs"]
        (packed_bind,) = (b for b in task["buffer_binds"] if b["buffer"]["root_id"] == [0])
        assert packed_bind["access"] == 3  # physical read + write
        ops = list(_instructions(tmp_path / (task["name"] + ".spv")))
        (var,) = (a[0] for op, a in ops if op == 71 and a[1] == 33 and a[2] == packed_bind["binding"])
        assert any(op == 71 and a[0] == var and a[1] == 23 for op, a in ops)
        if kernel["name"] == "copyback":
            assert any(op == 230 for op, _ in ops) == (layout != "packed")  # OpAtomicCompareExchange


@pytest.mark.parametrize("dtype", [ti.i8, ti.u8, ti.i16, ti.u16, ti.f16, ti.i64, ti.u64, ti.f64])
@pytest.mark.parametrize("overlap", [False, True])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_dense_coherence_storage_width(tmp_path, dtype, overlap):
    width = 1 if dtype in (ti.i8, ti.u8) else 2 if dtype in (ti.i16, ti.u16, ti.f16) else 8
    caps = ti.lang.impl.get_runtime().prog.get_device_caps()
    required = [f"spirv_has_int{8 * width}"]
    if width < 4:
        required.append(f"spirv_has_int{8 * width}_storage")
    if dtype in (ti.f16, ti.f64):
        required.append(f"spirv_has_float{8 * width}")
    if not all(caps.get(cap) for cap in required):
        pytest.skip(f"requires {required}")
    n = 257
    x, src = ti.field(dtype), ti.field(dtype)
    y, bias = ti.field(ti.i32), ti.field(ti.i32)
    ti.root.dense(ti.i, n).place(x, y, src, bias)

    @ti.kernel
    def initialize():
        for i in range(n):
            src[i] = ti.cast(i % 61, dtype)
            bias[i] = i * 3

    @ti.kernel
    def mixed_width():
        for i in range(n):
            x[i] = ti.cast(i % 31, dtype)
            y[i] = ti.cast(x[i], ti.i32) + ti.cast(src[(i + 1) % n], ti.i32) + bias[i]
            if ti.static(overlap):
                y[i] = y[i] + 1

    initialize()
    mixed_width()
    a = np.arange(n)
    np.testing.assert_array_equal(y.to_numpy(), a % 31 + np.roll(a % 61, -1) + 3 * a + int(overlap))
    module = ti.aot.Module(ti.vulkan, caps=required)
    module.add_kernel(mixed_width)
    module.save(str(tmp_path))
    (path,) = tmp_path.glob("mixed_width*.spv")
    ops = list(_instructions(path))
    # Follow OpVariable -> OpTypePointer -> OpTypeStruct -> ArrayStride.
    coherent = {a[0] for op, a in ops if op == 71 and a[1] == 23}
    readonly = {a[0] for op, a in ops if op == 71 and a[1] == 24}
    assert coherent.isdisjoint(readonly)
    types = {a[1]: a[0] for op, a in ops if op == 59}
    pointee = {a[0]: a[2] for op, a in ops if op == 32}
    members = {a[0]: a[1] for op, a in ops if op == 30 and len(a) == 2}
    strides = {a[0]: a[2] for op, a in ops if op == 71 and a[1] == 6}
    # A disjoint y/bias pair needs neither protection nor a new view.
    expected = {width, 4} if overlap else {width}
    bindings = {a[0] for op, a in ops if op == 71 and a[1] == 33}
    assert len(bindings) == 2 + len(expected)
    for variables in (coherent, readonly):
        assert len(variables) == len(expected)
        assert {strides[members[pointee[types[v]]]] for v in variables} == expected
