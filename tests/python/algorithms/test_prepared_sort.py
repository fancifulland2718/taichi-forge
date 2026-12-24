"""Prepared native sort contracts, not another primitive algorithm suite."""

import numpy as np
import pytest

import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_prepared_sort_misaligned_wide_keys_and_views():
    # Scalar-aligned slices need not satisfy storage descriptor alignment.
    # Cover the index-sort/gather path and preserve both surrounding sentinels.
    count = 19
    keys = ti.ndarray(ti.u64, count)
    values = ti.ndarray(ti.i32, count)
    key_view = ti.experimental.ndarray_view(keys, slices=(slice(1, 18),))
    value_view = ti.experimental.ndarray_view(values, slices=(slice(1, 18),))
    plan = ti.algorithms.prepare_sort(key_view, value_view)
    builder = ti.graph.GraphBuilder()
    builder.append_native(plan.record())
    graph = builder.compile()
    workspace_bytes = plan.report()["workspace_bytes_last_observed"]
    for step, execute in enumerate((plan.run, lambda: graph.run({}), plan.run)):
        source = (np.arange(count, dtype=np.uint64) * 7 + step) % 11 + np.uint64(1 << 40)
        payload = np.arange(count, dtype=np.int32)
        keys.from_numpy(source)
        values.from_numpy(payload)
        execute()
        if workspace_bytes is None:
            workspace_bytes = plan.report()["workspace_bytes_last_observed"]
        order = np.argsort(source[1:18], kind="stable")
        expected, expected_payload = source.copy(), payload.copy()
        expected[1:18], expected_payload[1:18] = source[1:18][order], payload[1:18][order]
        np.testing.assert_array_equal(keys.to_numpy(), expected)
        np.testing.assert_array_equal(values.to_numpy(), expected_payload)
    assert plan.report()["workspace_bytes_last_observed"] == workspace_bytes
    graph.close()
    plan.close()


@pytest.mark.parametrize("value_dtype", [None, ti.u32, ti.u64])
@test_utils.test(arch=[ti.cuda, ti.vulkan])
def test_prepared_sort_mixed_radix_partitions(value_dtype):
    # Two complete partitions share the same low byte, separated by a mixed
    # partition. The final, short partition includes real maximum keys.
    n = 3 * 2048 + 33
    rng = np.random.default_rng(5090)
    source = rng.integers(0, 16, n, dtype=np.uint32) << 8
    source[:2048] |= 127
    source[2048:4096] |= rng.integers(0, 256, 2048, dtype=np.uint32)
    source[4096:6144] |= 127
    keys = ti.ndarray(ti.u32, n)
    values = ti.ndarray(value_dtype, n) if value_dtype is not None else None
    if values is not None:
        ordinals = np.arange(n, dtype=np.uint32 if value_dtype == ti.u32 else np.uint64)
        if value_dtype == ti.u64:
            ordinals |= np.uint64(1 << 40)
    with ti.algorithms.prepare_sort(keys, values) as plan:
        # The final live digit can match or differ from the virtual padding.
        for tail in (np.iinfo(np.uint32).max, 127):
            source[6144:] = tail
            keys.from_numpy(source)
            if values is not None:
                values.from_numpy(ordinals)
            plan.run()
            order = np.argsort(source, kind="stable")
            np.testing.assert_array_equal(keys.to_numpy(), source[order])
            if values is not None:
                np.testing.assert_array_equal(values.to_numpy(), ordinals[order])


@pytest.mark.parametrize("storage", ("ndarray", "field", "view"))
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], vulkan_sparse_experimental=False)
def test_prepared_sort_cold_binding_stability_and_graph(storage, monkeypatch):
    n = 4097
    if storage == "field":
        # Separate trees give both scalar types their natural alignment. Vulkan
        # mixed-width root siblings can otherwise place u64 at a 4-byte offset;
        # that existing layout is not qualified for native bulk operations.
        keys, values = ti.field(ti.u64), ti.field(ti.i32)
        key_builder, value_builder = ti.FieldsBuilder(), ti.FieldsBuilder()
        key_builder.dense(ti.i, n + 2).place(keys)
        value_builder.dense(ti.i, n + 2).place(values)
        key_tree, value_tree = key_builder.finalize(), value_builder.finalize()
    else:
        keys = ti.ndarray(ti.u64, shape=n + 2)
        values = ti.ndarray(ti.i32, shape=n + 2)
    keys_np = (np.arange(n + 2, dtype=np.uint64) * 397 % 61) + np.uint64(1 << 40)
    values_np = np.arange(n + 2, dtype=np.int32)
    keys.from_numpy(keys_np)
    values.from_numpy(values_np)
    if storage == "view":
        key_binding = ti.experimental.ndarray_view(keys, slices=(slice(1, n + 1),))
        value_binding = ti.experimental.ndarray_view(values, slices=(slice(1, n + 1),))
        selection = slice(1, n + 1)
    else:
        key_binding, value_binding = keys, values
        selection = slice(None)
    ti.sync()
    program = ti.lang.impl.get_runtime().prog
    before = program._runtime_statistics_snapshot()
    plan = ti.algorithms.prepare_sort(key_binding, value_binding)
    builder = ti.graph.GraphBuilder()
    builder.append_native(plan.record())
    graph = builder.compile()
    after = program._runtime_statistics_snapshot()
    assert after["submission"] == before["submission"]
    assert after["synchronization"] == before["synchronization"]
    np.testing.assert_array_equal(keys.to_numpy(), keys_np)
    np.testing.assert_array_equal(values.to_numpy(), values_np)
    assert plan.report()["workspace_bytes_last_observed"] is None
    expected_owner = "prepared_plan" if ti.lang.impl.current_cfg().arch == ti.cpu else "program_primitive_arena"
    assert plan.report()["workspace_owner"] == expected_owner
    physical_id = plan.report()["physical_plan_id"]

    # Execution must not rebuild Python storage descriptors or call public sort.
    import taichi_forge.algorithms._prepared._prepared_primitive as prepared

    def unexpected(*args, **kwargs):
        raise AssertionError("cold preparation repeated in steady execution")

    monkeypatch.setattr(prepared, "describe_storage", unexpected)
    monkeypatch.setattr(ti.algorithms, "sort", unexpected)
    for execute in (plan.run, lambda: graph.run({}), plan.run):
        keys.from_numpy(keys_np)
        values.from_numpy(values_np)
        execute()
        expected_order = np.argsort(keys_np[selection], kind="stable")
        expected_keys, expected_values = keys_np.copy(), values_np.copy()
        expected_keys[selection] = keys_np[selection][expected_order]
        expected_values[selection] = values_np[selection][expected_order]
        np.testing.assert_array_equal(keys.to_numpy(), expected_keys)
        np.testing.assert_array_equal(values.to_numpy(), expected_values)
        keys_np = keys_np[::-1].copy()
    assert plan.report()["physical_plan_id"] == physical_id
    assert plan.report()["workspace_bytes_last_observed"] > 0
    assert not plan.report()["device_capture"]
    plan.close()
    plan.close()
    with pytest.raises(RuntimeError, match="closed"):
        graph.run({})
    graph.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], vulkan_sparse_experimental=False)
def test_prepared_sort_lifetime_and_failed_preparation():
    builder = ti.FieldsBuilder()
    keys = ti.field(ti.i32)
    builder.dense(ti.i, 33).place(keys)
    tree = builder.finalize()
    keys.from_numpy(np.arange(33, dtype=np.int32)[::-1].copy())
    plan = ti.algorithms.prepare_sort(keys)
    plan.run()
    # Retirement, not a repeated full field-layout check, invalidates a packet.
    tree.destroy()
    with pytest.raises(RuntimeError, match="retired|destroyed|generation|stale|inactive"):
        plan.run()
    plan.close()

    values = ti.ndarray(ti.i32, shape=33)
    initial = np.arange(33, dtype=np.int32)[::-1].copy()
    values.from_numpy(initial)
    with pytest.raises(RuntimeError, match="overlap"):
        ti.algorithms.prepare_sort(values, values)
    with pytest.raises(RuntimeError, match="compact"):
        ti.algorithms.prepare_sort(ti.experimental.ndarray_view(values, slices=(slice(None, None, 2),)))
    np.testing.assert_array_equal(values.to_numpy(), initial)
    fresh = ti.algorithms.prepare_sort(values)
    fresh.run()
    np.testing.assert_array_equal(values.to_numpy(), np.sort(initial))
    ti.reset()
    with pytest.raises(RuntimeError, match="another runtime"):
        fresh.run()
    fresh.close()


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], vulkan_sparse_experimental=False)
def test_prepared_sort_float_nan_and_tiny_ranges():
    keys = ti.ndarray(ti.f32, shape=7)
    payload = ti.ndarray(ti.i32, shape=7)
    initial = np.array([np.nan, -3, 1, np.inf, -np.inf, 1, np.nan], dtype=np.float32)
    initial.view(np.uint32)[0] = 0xFFC00001
    for policy in (("last", "bitwise") if ti.lang.impl.current_cfg().arch == ti.cuda else ("last",)):
        keys.from_numpy(initial)
        payload.from_numpy(np.arange(7, dtype=np.int32))
        with ti.algorithms.prepare_sort(keys, payload, nan_policy=policy) as plan:
            plan.run()
            bits = initial.view(np.uint32)
            sortable = np.where(bits >> 31, ~bits, bits ^ np.uint32(1 << 31))
            expected = [4, 1, 2, 5, 3, 0, 6] if policy == "last" else np.argsort(sortable, kind="stable")
            np.testing.assert_array_equal(payload.to_numpy(), expected)
            np.testing.assert_array_equal(keys.to_numpy(), initial[expected])
    one = ti.ndarray(ti.i32, shape=1)
    one.from_numpy(np.array([19], dtype=np.int32))
    with ti.algorithms.prepare_sort(one) as plan:
        plan.run()
        assert plan.report()["workspace_bytes_last_observed"] == 0
    np.testing.assert_array_equal(one.to_numpy(), [19])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_prepared_cpu_sort_rejects_unsupported_policy_before_execution():
    values = ti.ndarray(ti.f32, 3)
    data = np.array([2, np.nan, -1], np.float32)
    values.from_numpy(data)
    before = ti.lang.impl.get_runtime().prog._runtime_statistics_snapshot()
    with pytest.raises(RuntimeError, match="nan_policy='last'"):
        ti.algorithms.prepare_sort(values, nan_policy="bitwise")
    after = ti.lang.impl.get_runtime().prog._runtime_statistics_snapshot()
    assert before["submission"] == after["submission"]
    np.testing.assert_array_equal(values.to_numpy(), data)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_prepared_cpu_sort_wide_keys_and_payload_bits():
    for dtype, data in (
        (ti.i64, np.array([2**40, -(2**40), 0, 2**40, -1], np.int64)),
        (ti.f64, np.array([np.nan, -0.0, 0.0, -np.inf, np.nan], np.float64)),
    ):
        keys, values = ti.field(dtype, 5), ti.ndarray(ti.f64, 5)
        bits = np.array([0xFFF8000000000001, 0x8000000000000000, 0x7FF8000000001234, 0, 0x3FF0000000000000], np.uint64)
        keys.from_numpy(data)
        values.from_numpy(bits.view(np.float64))
        with ti.algorithms.prepare_sort(keys, values) as plan:
            plan.run()
            expected = np.argsort(data, kind="stable")
            np.testing.assert_array_equal(keys.to_numpy(), data[expected])
            np.testing.assert_array_equal(values.to_numpy().view(np.uint64), bits[expected])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], vulkan_sparse_experimental=False)
def test_prepared_sort_between_producer_and_consumer_and_async_close():
    n = 1025
    keys, payload, output = (ti.ndarray(ti.i32, n) for _ in range(3))

    @ti.kernel
    def produce(k: ti.types.ndarray(), v: ti.types.ndarray(), seed: ti.i32):
        for i in k:
            k[i] = (i * 17 + seed) % 31
            v[i] = i

    @ti.kernel
    def consume(k: ti.types.ndarray(), v: ti.types.ndarray(), out: ti.types.ndarray()):
        for i in out:
            out[i] = k[i] * 10000 + v[i]

    plan = ti.algorithms.prepare_sort(keys, payload)
    builder = ti.graph.GraphBuilder()
    k, v, out = (ti.graph.Arg(ti.graph.ArgKind.NDARRAY, name, ti.i32, ndim=1) for name in ("k", "v", "out"))
    builder.dispatch(produce, k, v, ti.graph.Arg(ti.graph.ArgKind.SCALAR, "seed", ti.i32))
    builder.append_native(plan.record())
    builder.dispatch(consume, k, v, out)
    graph = builder.compile()
    binding = graph.bind({"k": keys, "v": payload, "out": output, "seed": 7})
    graph.run(binding)
    binding.update(seed=11)
    ticket = graph.submit(binding)
    graph.close()
    plan.close()
    ticket.wait()
    original = (np.arange(n) * 17 + 11) % 31
    order = np.argsort(original, kind="stable")
    np.testing.assert_array_equal(output.to_numpy(), original[order] * 10000 + order)


@pytest.mark.parametrize("dtype,np_type,begin,end", [
    (ti.u32, np.uint32, 7, 11), (ti.i32, np.int32, 29, 32),
    (ti.f32, np.float32, 3, 9), (ti.u64, np.uint64, 31, 36),
    (ti.i64, np.int64, 0, 44), (ti.f64, np.float64, 34, 63),
])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_prepared_sort_selected_bits(dtype, np_type, begin, end):
    n = 2057
    width = np.dtype(np_type).itemsize * 8
    word = np.dtype(f"uint{width}").type
    bits = np.random.default_rng(42).integers(0, np.iinfo(word).max, n, dtype=word)
    sign = word(1 << (width - 1))
    bits[:8] = [0, sign, 7, 7, 0, np.iinfo(word).max, sign | word(7), 7]
    source = bits.view(np_type)
    normalized = bits
    if np.issubdtype(np_type, np.floating):
        normalized = np.where(bits & sign, ~bits, bits ^ sign)
        normalized[source == 0] = sign
        normalized[np.isnan(source)] = np.iinfo(word).max
    elif np.issubdtype(np_type, np.signedinteger):
        normalized = bits ^ sign
    mask = word(((1 << end) - 1) ^ ((1 << begin) - 1))
    order = np.argsort(normalized & mask, kind="stable")
    keys = ti.ndarray(dtype, n)
    values = ti.Vector.ndarray(2, ti.i32, n)
    payload = np.column_stack((np.arange(n), -np.arange(n))).astype(np.int32)
    with ti.algorithms.prepare_sort(keys, values, begin_bit=begin, end_bit=end) as plan:
        builder = ti.graph.GraphBuilder()
        builder.append_native(plan.record(persistent=plan.report()["persistent_recording_available"]))
        graph = builder.compile()
        try:
            for run in (plan.run, lambda: graph.run({})):
                keys.from_numpy(source)
                values.from_numpy(payload)
                run()
                np.testing.assert_array_equal(keys.to_numpy().view(word), bits[order])
                np.testing.assert_array_equal(values.to_numpy(), payload[order])
        finally:
            graph.close()
    with ti.algorithms.prepare_sort(keys, begin_bit=begin, end_bit=end) as plan:
        keys.from_numpy(source)
        plan.run()
        np.testing.assert_array_equal(keys.to_numpy().view(word), bits[order])


@pytest.mark.parametrize("dtype,np_type", [(ti.u32, np.uint32), (ti.u64, np.uint64)])
@pytest.mark.parametrize("begin,end", [(7, 11), (7, 15)])
@pytest.mark.parametrize("payload_words", [0, 1, 3])
@test_utils.test(arch=ti.cuda)
def test_prepared_sort_cuda_gather_scratch_reuse(dtype, np_type, begin, end, payload_words):
    # Odd/even radix pass counts leave opposite sides of the ping-pong buffers
    # dead. Preserve full source bits outside the selected range on both routes.
    n = 4097
    keys = ti.ndarray(dtype, n)
    values = None
    ordinal = np.arange(n, dtype=np.int32)
    payload = None
    if payload_words == 1:
        values, payload = ti.ndarray(ti.i32, n), -ordinal
    elif payload_words:
        values = ti.Vector.ndarray(payload_words, ti.i32, n)
        payload = np.column_stack((ordinal, -ordinal, ordinal ^ 0x5A5A5A5A))
    rng = np.random.default_rng(5090)
    mask = np_type(((1 << end) - 1) ^ ((1 << begin) - 1))
    with ti.algorithms.prepare_sort(keys, values, begin_bit=begin, end_bit=end) as plan:
        recording = plan.record(persistent=True)
        # Allow alignment/histogram overhead, but not a separate key output or
        # scalar payload output. Wider payloads still need their own output.
        extra_payload_bytes = payload_words * 4 if payload_words > 1 else 0
        budget = (2 * np.dtype(np_type).itemsize + 16 + extra_payload_bytes) * n
        assert recording.workspace_bytes <= budget
        builder = ti.graph.GraphBuilder()
        builder.append_native(recording)
        graph = builder.compile()
        try:
            for execute in (plan.run, lambda: graph.run({}), plan.run, lambda: graph.run({})):
                source = rng.integers(0, np.iinfo(np_type).max, n, dtype=np_type)
                source[::7] = np_type(0xDAED)  # Ties must preserve payload order.
                order = np.argsort(source & mask, kind="stable")
                keys.from_numpy(source)
                if values is not None:
                    values.from_numpy(payload)
                execute()
                np.testing.assert_array_equal(keys.to_numpy(), source[order])
                if values is not None:
                    np.testing.assert_array_equal(values.to_numpy(), payload[order])
        finally:
            graph.close()


@test_utils.test(arch=ti.cpu)
def test_prepared_sort_invalid_bit_ranges():
    keys = ti.ndarray(ti.u32, 4)
    for begin, end in ((0, 33), (-1, 7), (7, 7), (10, 3), (0, -1), (32, None)):
        with pytest.raises((ValueError, RuntimeError)):
            ti.algorithms.prepare_sort(keys, begin_bit=begin, end_bit=end)
    with pytest.raises(TypeError):
        ti.algorithms.prepare_sort(keys, end_bit=True)
    with pytest.raises(ValueError, match="prefix"):
        ti.algorithms.prepare_sort(keys, count=ti.DeviceExtent(4), end_bit=9)


@pytest.mark.parametrize("dtype,np_type", [(ti.u32, np.uint32), (ti.u64, np.uint64)])
@test_utils.test(arch=ti.cuda)
def test_cuda_packed_radix_pairs_preserve_word_bits(dtype, np_type):
    # A nonzero offset on each input, plus one incomplete rank tile.
    n = 4097
    rng = np.random.default_rng(1907)
    keys = ti.ndarray(dtype, n + 3)
    values = ti.ndarray(ti.f32, n + 5)
    key_slice = slice(1, n + 1)
    val_slice = slice(2, n + 2)
    with ti.algorithms.prepare_sort(
        ti.experimental.ndarray_view(keys, slices=(key_slice,)),
        ti.experimental.ndarray_view(values, slices=(val_slice,)),
    ) as plan:
        builder = ti.graph.GraphBuilder()
        builder.append_native(plan.record(persistent=True))
        graph = builder.compile()
        try:
            for execute in (plan.run, lambda: graph.run({}), plan.run):
                source = rng.integers(0, np.iinfo(np_type).max, n + 3, dtype=np_type)
                source[1::5] = np.iinfo(np_type).max
                # Include signed zeroes and NaN bit patterns as opaque payloads.
                words = rng.integers(0, 1 << 32, n + 5, dtype=np.uint32)
                words[2:6] = [0, 0x80000000, 0x7FC01111, 0xFFC00001]
                keys.from_numpy(source)
                values.from_numpy(words.view(np.float32))
                order = np.argsort(source[key_slice], kind="stable")
                execute()
                source[key_slice] = source[key_slice][order]
                words[val_slice] = words[val_slice][order]
                np.testing.assert_array_equal(keys.to_numpy(), source)
                np.testing.assert_array_equal(values.to_numpy().view(np.uint32), words)
        finally:
            graph.close()


@test_utils.test(arch=ti.cuda)
def test_cuda_radix_prefix_across_histogram_tiles():
    # Cross the 1024-block histogram boundary and exercise the uniform add.
    # The first tile needs every local rank from 0 through 1023.
    tile = 1024
    n = tile * tile + 3
    keys = ti.ndarray(ti.i32, n)
    values = ti.ndarray(ti.u32, n)
    rows = np.arange(n, dtype=np.uint32)
    source = ((rows * 7) % 31).astype(np.int32) - 15
    source[:tile] = -1
    source[-3:] = [-1, -15, 15]
    keys.from_numpy(source)
    values.from_numpy(rows)
    with ti.algorithms.prepare_sort(keys, values) as plan:
        plan.run()
    order = np.argsort(source, kind="stable")
    np.testing.assert_array_equal(keys.to_numpy(), source[order])
    np.testing.assert_array_equal(values.to_numpy(), rows[order])
