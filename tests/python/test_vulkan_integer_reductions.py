"""Vulkan grid-stride reductions must preserve integer bits and visible atomics."""

import json
import shutil
import subprocess

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


GRID = 131072
COUNT = 4 * GRID + 3


def expected_grid(n, block):
    cfg = ti.lang.impl.current_cfg()
    units, lanes = cfg.gpu_compute_unit_count, cfg.gpu_subgroup_size
    if not units or lanes not in (1, 2, 4, 8, 16, 32, 64, 128) or block % lanes:
        return GRID
    threads = max(32768, units * lanes * 16, (n + 7) // 8)
    return min(GRID, ((threads + block - 1) // block) * block)


def check_grid(task, n=COUNT):
    grid = expected_grid(n, task["advisory_num_threads_per_group"])
    assert task["advisory_total_num_threads"] == (n if n < 4 * grid else grid)


def export(kernel, directory, *args):
    manifest = ti.tools.export_vulkan_kernel(
        kernel, *args, directory=directory, validate=bool(shutil.which("spirv-val"))
    )
    return manifest["metadata"]["kernel_attribs"]["tasks_attribs"]


@pytest.mark.parametrize("unsigned", [False, True])
@pytest.mark.parametrize("name", ["add", "sub", "min", "max", "and", "or", "xor"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_integer_grid_reduction(tmp_path, unsigned, name):
    dtype = ti.u32 if unsigned else ti.i32
    host = np.uint32 if unsigned else np.int32
    inputs = ti.field(dtype, shape=COUNT)
    total = ti.field(dtype, shape=())
    op = getattr(ti, "atomic_" + name)
    combine = {
        "add": np.add,
        "sub": np.subtract,
        "min": np.minimum,
        "max": np.maximum,
        "and": np.bitwise_and,
        "or": np.bitwise_or,
        "xor": np.bitwise_xor,
    }[name]

    @ti.kernel
    def reduce():
        for i in range(7, COUNT + 7):
            op(total[None], inputs[i - 7])

    directory = tmp_path / "shader"
    (task,) = export(reduce, directory)
    check_grid(task)
    if shutil.which("spirv-dis"):
        (shader,) = directory.glob("*.spv")
        text = subprocess.check_output(["spirv-dis", str(shader)], text=True)
        assert "OpMemoryBarrier" in text
        assert text.count("OpAtomic") == 1
        assert "OpGroupNonUniform" not in text

    # Nonzero seeds, wraparound, and a winner only in the partial last stride.
    values = np.random.default_rng(61).integers(0, 2**32, COUNT, dtype=np.uint32).view(host)
    values[-1] = np.iinfo(host).min if name == "min" else np.iinfo(host).max
    if name in ("or", "and"):
        bits = values.view(np.uint32)
        bits[:-1] = bits[:-1] & 0x7FFFFFFF if name == "or" else bits[:-1] | 0x80000000
        bits[-1] = 0x80000000 if name == "or" else 0x7FFFFFFF
    inputs.from_numpy(values)
    initial = np.uint32(0xD5123456 if name == "and" else 0x61234567).view(host)
    total[None] = int(initial)
    partial = (np.add if name == "sub" else combine).reduce(values, dtype=host)
    expected = initial
    for _ in range(2):
        reduce()
        expected = combine(expected, partial, dtype=host)
        assert total[None] == int(expected)

    # A zero initializer for min (or for a negative signed max) is invalid.
    if name in ("min", "max"):
        extreme = np.iinfo(host).max if name == "min" else np.iinfo(host).min
        inputs.fill(int(extreme))
        total[None] = int(extreme)
        reduce()
        assert total[None] == int(extreme)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_integer_reduction_fallbacks(tmp_path):
    target = ti.field(ti.i32, ())
    second = ti.field(ti.i32, ())
    tickets = ti.field(ti.i32, COUNT)
    bins = ti.field(ti.i32, 2)

    @ti.kernel
    def issue():
        for i in range(COUNT):
            tickets[i] = ti.atomic_add(target[None], 1)

    @ti.kernel
    def scatter():
        for i in range(COUNT):
            bins[i & 1] += 1

    @ti.kernel
    def two_updates():
        for i in range(COUNT):
            target[None] += 1
            second[None] += i & 1

    @ti.kernel
    def masked():
        for i in range(COUNT):
            if (i & 1) != 0:
                target[None] += 1

    @ti.kernel
    def sized(n: ti.template()):
        for i in range(n):
            target[None] += 1

    for kernel in (issue, scatter):
        (task,) = export(kernel, tmp_path / kernel.__name__)
        assert task["advisory_total_num_threads"] == COUNT
    for kernel in (masked, two_updates):
        (task,) = export(kernel, tmp_path / kernel.__name__)
        check_grid(task)
    floor = 4 * expected_grid(0, task["advisory_num_threads_per_group"])
    for n in sorted({floor - 1, floor, 4 * GRID - 1, 4 * GRID, 8 * GRID + 3}):
        (task,) = export(sized, tmp_path / str(n), n)
        check_grid(task, n)
        target[None] = 23
        sized(n)
        assert target[None] == n + 23

    target[None] = 0
    issue()
    np.testing.assert_array_equal(np.sort(tickets.to_numpy()), np.arange(COUNT))
    scatter()
    np.testing.assert_array_equal(bins.to_numpy(), [(COUNT + 1) // 2, COUNT // 2])
    two_updates()
    masked()
    assert target[None] == 2 * COUNT + COUNT // 2
    assert second[None] == COUNT // 2


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_integer_temporary_grid_reduction(tmp_path):
    inputs = ti.field(ti.i32, COUNT)
    target = ti.field(ti.i32, ())

    @ti.kernel
    def returned(seed: ti.i32) -> ti.i32:
        result = seed
        ti.loop_config(block_dim=256)
        for i in range(COUNT):
            result += inputs[i]
        return result

    @ti.kernel
    def mixed() -> ti.i32:
        result = 0
        for i in range(COUNT):
            result += inputs[i]
            target[None] += 1
        return result

    @ti.kernel
    def dynamic(n: ti.i32) -> ti.i32:
        result = 31
        for i in range(n):
            result += inputs[i]
        return result

    tasks = export(returned, tmp_path / "returned", 7)
    check_grid(tasks[1])
    assert [task["advisory_total_num_threads"] for task in tasks[::2]] == [1, 1]
    tasks = export(mixed, tmp_path / "mixed")
    check_grid(tasks[1])
    assert [task["advisory_total_num_threads"] for task in tasks[::2]] == [1, 1]
    values = np.arange(COUNT, dtype=np.int32) % 43 - 10
    inputs.from_numpy(values)
    for seed in (7, -23):
        assert returned(seed) == seed + values.sum()
    assert mixed() == values.sum()
    assert target[None] == COUNT
    for n in (0, 29, COUNT):
        assert dynamic(n) == 31 + values[:n].sum()


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_grid_reduction_keeps_other_launches(tmp_path):
    target = ti.field(ti.i32, ())
    real = ti.field(ti.f32, ())

    @ti.kernel
    def random_input():
        for i in range(COUNT):
            target[None] += ti.random(ti.i32)

    @ti.kernel
    def small_block():
        ti.loop_config(block_dim=16)
        for i in range(COUNT):
            target[None] += 1

    @ti.kernel
    def external(a: ti.types.ndarray(ti.i32, 1)):
        for i in range(COUNT):
            target[None] += a[i]

    @ti.kernel
    def floating():
        for i in range(COUNT):
            real[None] += 1.0

    cases = [
        (random_input, ()),
        (small_block, ()),
        (floating, ()),
        (external, (ti.ndarray(ti.i32, COUNT),)),
    ]
    if ti.lang.impl.get_runtime().prog.get_device_caps().get("spirv_has_atomic_int64"):
        wide = ti.field(ti.i64, ())

        @ti.kernel
        def wide_add():
            for i in range(COUNT):
                wide[None] += ti.i64(1)

        cases.append((wide_add, ()))
    for kernel, args in cases:
        (task,) = export(kernel, tmp_path / kernel.__name__, *args)
        assert task["advisory_total_num_threads"] == COUNT


@pytest.mark.parametrize("tier", ["fast", "balanced", "full"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_uniform_integer_inputs(tmp_path, tier):
    ti.init(arch=ti.vulkan, offline_cache=False, enable_fallback=False,
            compile_tier=tier, advanced_optimization=tier != "fast")
    values = ti.field(ti.i32, COUNT)
    total = ti.field(ti.i32, ())
    cells = ti.field(ti.i32)
    ti.root.dense(ti.i, 2).dense(ti.j, 4).place(cells)

    @ti.kernel
    def shifted(k: ti.i32):
        for i in range(COUNT):
            total[None] += values[i] + k

    @ti.kernel
    def comparison(k: ti.i32):
        for i in range(COUNT):
            total[None] += ti.cast(values[i] > k, ti.i32)

    @ti.kernel
    def chained(k: ti.i32):
        for i in range(COUNT):
            total[None] += ti.cast(k < values[i] < 7, ti.i32)

    @ti.kernel
    def fixed():
        for i in range(COUNT):
            cells[1, 3] += values[i]

    @ti.kernel
    def varying():
        for i in range(COUNT):
            cells[i & 1, 3] += 1

    @ti.kernel
    def same_place():
        for i in range(COUNT):
            cells[1, 3] += cells[0, 0]

    for kernel, args in ((shifted, (2,)), (comparison, (3,)), (fixed, ())):
        (task,) = export(kernel, tmp_path / kernel.__name__, *args)
        check_grid(task)
    if tier == "fast" and shutil.which("spirv-dis"):
        (shader,) = (tmp_path / "comparison").glob("*.spv")
        code = subprocess.check_output(["spirv-dis", str(shader)], text=True)
        # Loop condition and final publication only.
        assert code.count("OpBranchConditional") == 2
    for kernel in (varying, same_place):
        (task,) = export(kernel, tmp_path / kernel.__name__)
        assert task["advisory_total_num_threads"] == COUNT

    data = np.arange(COUNT, dtype=np.int32) % 9
    values.from_numpy(data)
    for k in (-1, 3, 9):
        total[None] = 13
        shifted(k)
        assert total[None] == 13 + (data + k).sum()
        comparison(k)
        assert total[None] == 13 + (data + k).sum() + (data > k).sum()
        total[None] = 0
        chained(k)
        assert total[None] == ((data > k) & (data < 7)).sum()

    cells.fill(2)
    fixed()
    varying()
    same_place()
    expected = np.full((2, 4), 2, dtype=np.int32)
    expected[1, 3] += int(data.sum()) + COUNT // 2 + 2 * COUNT
    expected[0, 3] += (COUNT + 1) // 2
    np.testing.assert_array_equal(cells.to_numpy(), expected)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_dynamic_predicated_integer_reduction(tmp_path):
    total = ti.field(ti.i32, ())
    values = ti.field(ti.i32, COUNT)

    @ti.kernel
    def count(n: ti.i32, cutoff: ti.i32):
        for i in range(n):
            if i < cutoff:
                total[None] += 1

    @ti.kernel
    def guarded_load():
        for i in range(COUNT):
            if i > 0:
                total[None] += values[i - 1]

    @ti.kernel
    def with_else():
        for i in range(COUNT):
            if i & 1:
                total[None] += 1
            else:
                total[None] += 2

    @ti.kernel
    def isolated(n: ti.i32):
        for i in range(n):
            total[None] += values[i]

    for kernel, args in ((count, (COUNT, 2)), (isolated, (COUNT,))):
        directory = tmp_path / kernel.__name__
        (task,) = export(kernel, directory, *args)
        # Both the original and folded dynamic shaders advertise GRID.
        # Check for the loop-carried partial in addition to the index.
        if shutil.which("spirv-dis"):
            (shader,) = directory.glob("*.spv")
            code = subprocess.check_output(["spirv-dis", str(shader)], text=True)
            assert code.count("OpPhi") >= 2
            assert code.count("OpAtomicIAdd") == 1
            assert "OpMemoryBarrier" in code
    values.fill(3)
    for n in (0, 1, 63, GRID - 1, GRID, GRID + 1, COUNT):
        for cutoff in (0, 2, GRID, COUNT):
            total[None] = 7
            count(n, cutoff)
            assert total[None] == 7 + min(n, cutoff)
        total[None] = 5
        isolated(n)
        assert total[None] == 5 + 3 * n

    (task,) = export(guarded_load, tmp_path / "guarded_load")
    check_grid(task)
    (task,) = export(with_else, tmp_path / "with_else")
    assert task["advisory_total_num_threads"] == COUNT
    total[None] = 0
    guarded_load()
    assert total[None] == 3 * (COUNT - 1)
    with_else()
    assert total[None] == 3 * (COUNT - 1) + COUNT + (COUNT + 1) // 2


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_independent_integer_reductions(tmp_path):
    first = ti.field(ti.i32, ())
    second = ti.field(ti.u32, ())
    third = ti.field(ti.i32, ())

    @ti.kernel
    def guarded(n: ti.i32, limit: ti.i32):
        for i in range(n):
            if i < limit:
                first[None] += 1
            ti.atomic_max(second[None], ti.cast(i, ti.u32))

    @ti.kernel
    def dependent():
        for i in range(COUNT):
            third[None] += ti.atomic_add(first[None], 1)

    @ti.kernel
    def same():
        for i in range(COUNT):
            first[None] += 1
            first[None] += 2

    @ti.kernel
    def three():
        for i in range(COUNT):
            first[None] += 1
            second[None] += ti.u32(1)
            third[None] += 2

    @ti.kernel
    def read_destination():
        for i in range(COUNT):
            if i < 0:
                third[None] += first[None]
            first[None] += 1

    directory = tmp_path / "guarded"
    export(guarded, directory, COUNT, 5)
    if shutil.which("spirv-dis"):
        (shader,) = directory.glob("*.spv")
        code = subprocess.check_output(["spirv-dis", str(shader)], text=True)
        assert code.count("OpPhi") >= 3
        assert "OpAtomicIAdd" in code and "OpAtomicUMax" in code
    for n in (0, GRID + 1, COUNT):
        first[None] = -5
        second[None] = 41
        guarded(n, 5)
        assert first[None] == min(n, 5) - 5
        assert second[None] == max(41, n - 1)

    (task,) = export(three, tmp_path / "three")
    check_grid(task)
    first[None] = 0
    second[None] = 0
    three()
    assert (first[None], second[None], third[None]) == (COUNT, COUNT, 2 * COUNT)
    for kernel in (dependent, same, read_destination):
        (task,) = export(kernel, tmp_path / kernel.__name__)
        assert task["advisory_total_num_threads"] == COUNT

    first[None] = 0
    third[None] = 0
    dependent()
    assert first[None] == COUNT
    assert third[None] == (COUNT * (COUNT - 1) // 2) % (2**32)
    same()
    assert first[None] == 4 * COUNT


@pytest.mark.parametrize("width", [4, 8, 16])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_many_integer_reductions(tmp_path, width):
    totals = [ti.field(ti.i32, ()) for _ in range(width)]

    @ti.kernel
    def update(repeat: ti.template()):
        for i in range(COUNT):
            for j in ti.static(range(width)):
                totals[j][None] += (i & 7) + j
            if ti.static(repeat):
                totals[0][None] += 1

    for repeat in (False, True):
        directory = tmp_path / str(repeat)
        (task,) = export(update, directory, repeat)
        if repeat:
            assert task["advisory_total_num_threads"] == COUNT
        else:
            check_grid(task)
        if not repeat and shutil.which("spirv-dis"):
            (shader,) = directory.glob("*.spv")
            code = subprocess.check_output(["spirv-dis", str(shader)], text=True)
            assert code.count("OpPhi") >= width + 1
            assert code.count("OpAtomicIAdd") == width
        for j, field in enumerate(totals):
            field[None] = -j
        update(repeat)
        base = (np.arange(COUNT, dtype=np.int32) & 7).sum()
        for j, field in enumerate(totals):
            extra = COUNT if repeat and j == 0 else 0
            assert field[None] == base + j * (COUNT - 1) + extra


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_mixed_reduction_values_and_guards(tmp_path):
    positives = ti.field(ti.i32, ())
    bits = ti.field(ti.u32, ())
    maximum = ti.field(ti.i32, ())

    @ti.kernel
    def mixed(n: ti.i32) -> ti.i32:
        total = -17
        for i in range(n):
            if i < 3:
                positives[None] += 1
            ti.atomic_max(maximum[None], i - 5)
            ti.atomic_xor(bits[None], ti.cast(i, ti.u32))
            total += i & 15
        return total

    export(mixed, tmp_path / "mixed", COUNT)
    for n in (0, 5, GRID + 1, COUNT):
        positives[None] = -1
        bits[None] = 0x80000000
        maximum[None] = -11
        values = np.arange(n, dtype=np.uint32)
        assert mixed(n) == int((values & 15).sum()) - 17
        assert positives[None] == min(n, 3) - 1
        assert bits[None] == int(np.bitwise_xor.reduce(values, initial=np.uint32(0x80000000)))
        assert maximum[None] == (n - 6 if n else -11)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_portable_integer_grid_does_not_capture_producer(tmp_path):
    total = ti.field(ti.i32, ())

    @ti.kernel
    def medium():
        for i in range(400003):
            total[None] += i & 3

    @ti.kernel
    def larger():
        for i in range(COUNT):
            total[None] += i & 3

    for kernel, size in ((medium, 400003), (larger, COUNT)):
        (task,) = export(kernel, tmp_path / kernel.__name__)
        check_grid(task, size)
        total[None] = 17
        kernel()
        assert total[None] == 17 + int((np.arange(size) & 3).sum())
    module = ti.aot.Module(ti.vulkan)
    module.add_kernel(medium)
    module.add_kernel(larger)
    module.save(str(tmp_path / "aot"))
    obj = json.loads((tmp_path / "aot" / "metadata.json").read_text())
    sizes = {k["name"]: k["tasks_attribs"][0]["advisory_total_num_threads"] for k in obj["kernels"]}
    assert sizes == {"medium": 400003, "larger": GRID}


@pytest.mark.parametrize("tier", ["fast", "balanced", "full"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_flat_integer_reduction_cells(tmp_path, tier):
    ti.init(arch=ti.vulkan, offline_cache=False, enable_fallback=False,
            compile_tier=tier, advanced_optimization=tier != "fast")
    cells = ti.field(ti.i32, 8)

    @ti.kernel
    def counters():
        for i in range(COUNT):
            cells[0] += i & 3
            ti.atomic_max(cells[3], i - 5)
            ti.atomic_min(cells[7], -i)
            ti.atomic_xor(cells[2], i)

    @ti.kernel
    def repeated():
        for i in range(COUNT):
            cells[2] += 1
            cells[5] += i & 1
            ti.atomic_max(cells[2], i)

    @ti.kernel
    def indexed():
        for i in range(COUNT):
            cells[5] += 1
            cells[i & 3] += 1

    @ti.kernel
    def ordinary_read():
        for i in range(COUNT):
            cells[2] += cells[4]
            cells[5] += 1

    (task,) = export(counters, tmp_path / "counters")
    check_grid(task)
    for kernel in (repeated, indexed, ordinary_read):
        (task,) = export(kernel, tmp_path / kernel.__name__)
        assert task["advisory_total_num_threads"] == COUNT

    values = np.arange(COUNT, dtype=np.int32)
    initial = np.arange(8, dtype=np.int32) + 7
    cells.from_numpy(initial)
    counters()
    expected = initial.copy()
    expected[0] += int((values & 3).sum())
    expected[2] ^= np.bitwise_xor.reduce(values)
    expected[3] = COUNT - 6
    expected[7] = 1 - COUNT
    np.testing.assert_array_equal(cells.to_numpy(), expected)
    ordinary_read()
    expected[2] += COUNT * int(initial[4])
    expected[5] += COUNT
    np.testing.assert_array_equal(cells.to_numpy(), expected)


@pytest.mark.parametrize("tier", ["fast", "balanced", "full"])
@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_guarded_contributions(tmp_path, tier):
    ti.init(arch=ti.vulkan, offline_cache=False, enable_fallback=False,
            compile_tier=tier, advanced_optimization=tier != "fast")
    src = ti.field(ti.i32, COUNT)
    total = ti.field(ti.i32, ())
    minimum = ti.field(ti.i32, ())

    @ti.kernel
    def reduce(limit: ti.i32):
        for i in range(COUNT):
            if i > limit:
                total[None] += src[i - 1] // i
            if i < limit:
                ti.atomic_min(minimum[None], src[i] + 2)

    directory = tmp_path / "conditional"
    (task,) = export(reduce, directory, 1)
    check_grid(task)
    if tier == "fast" and shutil.which("spirv-dis"):
        (shader,) = directory.glob("*.spv")
        code = subprocess.check_output(["spirv-dis", str(shader)], text=True)
        # The divisor can be zero on the untaken edge. The division must
        # still be inside a conditional block preceding the input phi.
        division = code.index("OpSDiv")
        guard = code.rindex("OpBranchConditional", 0, division)
        taken = code[guard:].splitlines()[0].split()[2]
        assert code.rindex(taken + " = OpLabel", 0, division) > guard
        assert code.index("OpPhi", division) < code.index("OpAtomicIAdd", division)
    data = np.arange(1, COUNT + 1, dtype=np.int32) * 3
    src.from_numpy(data)
    for limit in (0, 1, 7, GRID + 1, COUNT):
        total[None] = 23
        minimum[None] = 999
        reduce(limit)
        assert total[None] == 23 + 3 * max(0, COUNT - limit - 1)
        assert minimum[None] == (5 if limit else 999)
