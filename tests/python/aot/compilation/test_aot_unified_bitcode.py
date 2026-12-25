import hashlib
import importlib
import json
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import pytest
import taichi_forge as ti
from tests import test_utils


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_template_only_requires_unresolved_ndarrays(tmp_path):
    from contextlib import closing
    import numpy as np
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def choose(points: ti.types.ndarray(ti.math.vec3, 1),
               indices: ti.types.ndarray(dtype=ti.i32),
               mode: ti.template(),
               out: ti.types.ndarray(ti.f32, 1)):
        for i in out:
            if ti.static(mode == "left"):
                out[i] = points[indices[i]].x
            else:
                out[i] = points[indices[i]].z

    module = ti.aot.Module(artifact_format="unified-bc-library")
    ids = ti.ndarray(ti.i32, 2)
    with pytest.raises(ti.TaichiCompilationError, match=r"missing \['indices'\]"):
        module.add_kernel(choose, template_args={"mode": "left"})
    with pytest.raises(ti.TaichiCompilationError, match=r"missing \['mode'\]"):
        module.add_kernel(choose, template_args={"indices": ids})
    with pytest.raises(ti.TaichiCompilationError, match="unexpected"):
        module.add_kernel(choose, template_args={"mode": "left", "indices": ids, "typo": 1})
    for mode in ("left", "right"):
        module.add_kernel(choose, template_args={"indices": ids, "mode": mode}, name=mode)
    path = tmp_path / "choices.tcm"
    module.archive(str(path))
    ti.reset()
    with Runtime("cpu") as runtime, runtime.load_module(path) as library:
        with closing(runtime.ndarray("f32", (5,), element_shape=(3,))) as points, \
                closing(runtime.ndarray("i32", (5,))) as indices, closing(runtime.ndarray("f32", (5,))) as out:
            values = np.arange(15, dtype=np.float32).reshape(5, 3)
            points.from_numpy(values)
            indices.from_numpy(np.arange(4, -1, -1, dtype=np.int32))
            for mode, column in (("left", 0), ("right", 2)):
                library.kernel(mode).bind(points, indices, out).run()
                np.testing.assert_array_equal(out.to_numpy(), values[::-1, column])


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_cpu_export_without_standalone_runtime(tmp_path):
    """The Python producer must work without a separate AOT C runtime."""

    @ti.kernel
    def fill(out: ti.types.ndarray(ti.i32, ndim=1)):
        for i in out:
            out[i] = i + 3

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(fill)
    path = tmp_path / "fill.tcm"
    producer.archive(str(path))
    with zipfile.ZipFile(path) as archive:
        roots = {row["key"]: row["value"] for row in json.loads(archive.read("unified_llvm.json"))}
        assert set(roots) == {"fill"}
        assert archive.read(f'code_units/{roots["fill"]}.bc').startswith(b"BC\xc0\xde")
        signatures = {row["key"]: row["value"] for row in json.loads(archive.read("unified_abi.json"))}
        assert set(signatures) == {"fill"}
        assert json.loads(archive.read(f'signatures/{signatures["fill"]}.json'))

    # Exporting must leave ordinary Python/JIT use available in this session.
    output = ti.ndarray(ti.i32, shape=4)
    fill(output)
    assert output.to_numpy().tolist() == [3, 4, 5, 6]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_cgraph_owns_loaded_dispatches(tmp_path):
    """Restore exported CGraphs and resolve each entry in the current module."""
    from contextlib import closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def add(x: ti.types.ndarray(ti.i32, 1), value: ti.i32):
        for i in x:
            x[i] += value

    @ti.kernel
    def double_in_place(x: ti.types.ndarray(ti.i32, 1)):
        for i in x:
            x[i] *= 2

    x = ti.graph.Arg(ti.graph.ArgKind.NDARRAY, "numbers", ti.i32, ndim=1)
    value = ti.graph.Arg(ti.graph.ArgKind.SCALAR, "amount", ti.i32)
    builder = ti.graph.GraphBuilder()
    builder.dispatch(add, x, value)
    builder.dispatch(double_in_place, x)
    builder.dispatch(add, x, value)
    package = ti.aot.Module(artifact_format="unified-bitcode-library")
    # Mix an aliased public kernel with a graph-only dependency.
    package.add_kernel(add, name="exposed")
    package.add_graph("step", builder.compile())
    path = tmp_path / "graph.tcm"
    package.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()

    with Runtime(arch) as runtime, closing(runtime.ndarray("i32", (5,))) as data:
        expected = np.arange(5, dtype=np.int32)
        data.write(expected.tobytes())
        with runtime.load_module(path) as module:
            entry = module.graph("step")
            entry.bind(dict(numbers=data, amount=3))()
            runtime.wait()
            expected = 2 * expected + 9
            np.testing.assert_array_equal(np.frombuffer(data.read(), np.int32), expected)
        with runtime.load_module(path) as module:
            with module.graph("step").prepare(dict(numbers=data, amount=-1)) as call:
                for _ in range(2):
                    call.run()
                    runtime.wait()
                    expected = 2 * expected - 3
                    np.testing.assert_array_equal(np.frombuffer(data.read(), np.int32), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_reverse_order_and_aliases(tmp_path):
    """Reverse the second loop before differentiating the first, for an aliased reverse-first export."""
    from taichi_forge_runtime.aot import Runtime
    from tests.python.aot.graph.aot_graph_recording_probe import read, write

    vec = ti.types.ndarray(ti.f32, ndim=1, needs_grad=True)

    @ti.kernel
    def chain(x: vec, middle: vec, y: vec):
        for i in x:
            middle[i] = 2 * x[i]
        for i in x:
            y[i] = 3 * middle[i]

    producer = ti.aot.Module(artifact_format="unified-bitcode-library")
    producer.add_kernel(chain.grad, name="left")
    producer.add_kernel(chain, name="right")
    archive = tmp_path / "chain.tcm"
    producer.archive(str(archive))
    with zipfile.ZipFile(archive) as source:
        for index in ("unified_llvm.json", "unified_abi.json"):
            units = {row["key"]: row["value"] for row in json.loads(source.read(index))}
            assert units["left"] != units["right"]

    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(archive) as module:
        x, middle, y, dx, dm, dy = (runtime.ndarray("f32", 3) for _ in range(6))
        gradients = {0: dx, 1: dm, 2: dy}
        with module.kernel("left").prepare(x, middle, y, gradients=gradients) as reverse:
            for seed in (1, -2):
                write(x, [-1, 0, 5])
                write(dx, [0] * 3)
                write(dm, [0] * 3)
                write(dy, [seed] * 3)
                module.kernel("right")(x, middle, y, gradients=gradients)
                reverse.run()
                runtime.wait()
                assert read(y) == [-6, 0, 30]
                assert read(dx) == [6 * seed] * 3


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_reverse_rejects_implicit_field_adjoints(tmp_path):
    a = ti.field(ti.f32, shape=4, needs_grad=True)
    b = ti.field(ti.f32, shape=4, needs_grad=True)

    @ti.kernel
    def copy():
        for i in range(4):
            b[i] = a[i]

    with pytest.raises(RuntimeError, match="explicit ndarray gradients"):
        producer = ti.aot.Module(artifact_format="unified-bitcode-library")
        producer.add_kernel(copy.grad, name="adjoint")
        producer.archive(str(tmp_path / "fields.tcm"))


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_reverse_rejects_ambiguous_abi(tmp_path):
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def square(x: ti.types.ndarray(ti.f32, 1, needs_grad=True), y: ti.types.ndarray(ti.f32, 1, needs_grad=True)):
        for i in x:
            y[i] = x[i] * x[i]

    module = ti.aot.Module(artifact_format="unified-bitcode-library")
    module.add_kernel(square.grad, name="alias")
    directory = tmp_path / "recipe"
    module.save(str(directory))
    ti.reset()
    index = directory / "unified_abi.json"
    (entry,) = json.loads(index.read_text())
    signature = json.loads((directory / "signatures" / (entry["value"] + ".json")).read_text())
    assert signature.pop("autodiff") == "entry.reverse.v1"
    for mode, message in ((None, "Re-export legacy"), ("entry", "Mismatched"), ("unknown", "Unsupported")):
        if mode is not None:
            signature["autodiff"] = mode
        encoded = json.dumps(signature).encode()
        entry["value"] = hashlib.sha256(encoded).hexdigest()
        (directory / "signatures" / (entry["value"] + ".json")).write_bytes(encoded)
        index.write_text(json.dumps([entry]))
        with Runtime("cpu") as runtime, pytest.raises(RuntimeError, match=message):
            with runtime.load_module(directory) as loaded:
                loaded.kernel("alias")


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_unified_preserves_remainder_sign_and_unordered_comparison(tmp_path):
    from contextlib import ExitStack, closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def evaluate(a: ti.types.ndarray(ti.u32, 1), b: ti.types.ndarray(ti.u32, 1),
                 x: ti.types.ndarray(ti.f64, 1), y: ti.types.ndarray(ti.f64, 1),
                 result: ti.types.ndarray(ti.u32, 1), flags: ti.types.ndarray(ti.i32, 2)):
        for i in range(a.shape[0]):
            result[i] = ti.raw_mod(a[i], b[i])
            flags[i, 0] = ti.raw_mod(ti.i32(a[i]), 7)
            flags[i, 1] = x[i] != y[i]
            flags[i, 2] = x[i] != x[i]
            flags[i, 3] = x[i] != 0.0
            flags[i, 4] = ti.math.isinf(x[i])

    package = ti.aot.Module(artifact_format="unified-bc-library")
    package.add_kernel(evaluate)
    path = tmp_path / "arithmetic.tcm"
    package.archive(str(path))
    arch = ti.lang.impl.current_cfg().arch.name
    ti.reset()

    maximum = 2**32 - 1
    a = np.array([maximum, 1, maximum - 1, 2**31, 7], np.uint32)
    b = np.array([7, maximum, 5, maximum, 3], np.uint32)
    values = np.array([np.nan, 0.0, -np.inf, 1e300, 1.0], np.float64)
    with ExitStack() as stack:
        runtime = stack.enter_context(Runtime(arch))
        library = stack.enter_context(runtime.load_module(path))
        arrays = [stack.enter_context(closing(runtime.ndarray(dtype, shape))) for dtype, shape in (
            ("u32", (5,)), ("u32", (5,)), ("f64", (5,)), ("f64", (5,)), ("u32", (5,)), ("i32", (5, 5)),
        )]
        with library.kernel("evaluate").bind(*arrays).prepare(specialize=True) as prepared:
            for shift in (0, 1):
                x, y = np.roll(values, shift), np.roll(values, shift + 1)
                for target, data in zip(arrays, (a, b, x, y)):
                    target.write(data.tobytes())
                prepared.submit().wait()
                np.testing.assert_array_equal(np.frombuffer(arrays[4].read(), np.uint32), a % b)
                expected = np.column_stack((np.fmod(a.view(np.int32), 7), x != y, x != x, x != 0, np.isinf(x)))
                np.testing.assert_array_equal(np.frombuffer(arrays[5].read(), np.int32).reshape(5, 5), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_unified_frexp_and_wide_popcnt(tmp_path):
    from contextlib import ExitStack, closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime

    if ti.cfg.arch == ti.vulkan:
        caps = ti.lang.impl.get_runtime().prog.get_device_caps()
        if not (caps.get("spirv_has_float64") and caps.get("spirv_has_int64")):
            pytest.skip("This combined kernel requires shaderFloat64 and shaderInt64")

    @ti.kernel
    def split_bits(x: ti.types.ndarray(ti.f64, 1), mantissa: ti.types.ndarray(ti.f64, 1),
                   result: ti.types.ndarray(ti.i32, 2)):
        for i in x:
            a, b = ti.frexp(x[i])
            mantissa[i] = a
            result[i, 0] = b
            result[i, 1] = ti.math.popcnt(ti.bit_cast(x[i], ti.u64))

    package = ti.aot.Module(artifact_format="unified-bc-library")
    package.add_kernel(split_bits)
    path = tmp_path / "split_bits.tcm"
    package.archive(str(path))
    arch = ti.lang.impl.current_cfg().arch.name
    ti.reset()

    values = np.array([0., 1.75, -0.125, 2.0**-600, np.finfo(np.float64).max])
    with ExitStack() as stack:
        runtime = stack.enter_context(Runtime(arch))
        library = stack.enter_context(runtime.load_module(path))
        arrays = [stack.enter_context(closing(runtime.ndarray(dtype, shape))) for dtype, shape in (
            ("f64", values.shape), ("f64", values.shape), ("i32", (len(values), 2)),
        )]
        with library.kernel("split_bits").bind(*arrays).prepare(specialize=True) as prepared:
            for shift in (0, 1):
                x = np.roll(values, shift)
                arrays[0].write(x.tobytes())
                prepared.submit().wait()
                m, e = np.frexp(x)
                counts = [int(bits).bit_count() for bits in x.view(np.uint64)]
                np.testing.assert_array_equal(np.frombuffer(arrays[1].read(), np.float64), m)
                np.testing.assert_array_equal(np.frombuffer(arrays[2].read(), np.int32).reshape(-1, 2),
                                              np.column_stack((e, counts)))


def test_shared_array_contract_key_survives_producer_cache_round_trip():
    from taichi_forge.aot._component import _ComponentCode, _digest

    contract = {"model_shared_arrays": {
        2: {"dtype": "f32", "shape": [8]}, 10: {"dtype": "i32", "shape": [16]},
    }}
    cold_key = _digest(contract)
    stored = json.loads(json.dumps(contract))
    assert _ComponentCode.contract_key(contract) == _ComponentCode.contract_key(stored) == cold_key
    stored["model_shared_arrays"]["10"]["shape"] = [32]
    assert _ComponentCode.contract_key(stored) != cold_key


def test_unified_host_projection_preserves_external_bytecode_cache(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot._unified_library import HostProjection

    package = tmp_path / "package"
    host = package / "host"
    host.mkdir(parents=True)
    source = host / "__init__.py"
    source.write_text("value = 37\n")
    external = tmp_path / "bytecode"
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.setattr(sys, "pycache_prefix", str(external))
    projection = HostProjection("_test_host_cache", package, {"files": {"host/__init__.py": ""}})
    spec = projection.find_spec("_test_host_cache")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.value == 37
    assert not list(package.rglob("*.pyc"))
    cached, = external.rglob("*.pyc")
    before = cached.read_bytes(), cached.stat().st_mtime_ns
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert (cached.read_bytes(), cached.stat().st_mtime_ns) == before


def test_unified_declaration_publication_preserves_identical_pins(tmp_path):
    import json
    from taichi_forge.aot._unified_package import _publish_declarations
    from taichi_forge_build._toolchain import source_records

    stamp = dict(stamp=[2, 3], sha256="tool", forge_syntax_v1=["source", "capture"])
    memo = {"tool.py": stamp}
    reloaded = json.loads(json.dumps(memo, sort_keys=True))
    assert json.dumps(source_records(memo)) == json.dumps(source_records(reloaded))

    latest, staged, pin = (tmp_path / name for name in ("latest", "staged", "pin"))
    data = b"x" * (1 << 20) + b"1"
    latest.write_bytes(data)
    pin.hardlink_to(latest)
    staged.write_bytes(data)
    _publish_declarations(staged, latest)
    assert latest.samefile(pin)
    # Equal length, with a difference after the first comparison block.
    updated = data[:-1] + b"2"
    staged.write_bytes(updated)
    _publish_declarations(staged, latest)
    assert latest.read_bytes() == updated and pin.read_bytes() == data
    staged.write_bytes(data)
    _publish_declarations(staged, latest)
    assert latest.read_bytes() == data


def test_incremental_catalog_publication_repairs_only_changed_files(tmp_path, monkeypatch):
    from taichi_forge.aot import _unified_package as producer

    workspace, cache = tmp_path / "work", tmp_path / "cache"
    bodies = workspace / "bodies"
    bodies.mkdir(parents=True)
    installed = []
    publish = producer._publish_cache_file

    def observe(source, target):
        if target.suffix == ".tcb":
            installed.append(target)
        publish(source, target)

    monkeypatch.setattr(producer, "_publish_cache_file", observe)

    def save():
        (workspace / "portable-statistics.json").write_text("{}")
        (workspace / "portable-declarations.json").write_text("{}")
        for name in ("roots.tcb", "helpers.tcb"):
            (bodies / name).write_bytes(name.encode())
        installed.clear()
        producer._record_leaf_cache(cache, workspace, tmp_path / "output", None)
        return list(installed)

    first = save()
    assert len(first) == 2
    assert save() == []
    first[0].write_bytes(b"damaged")
    assert save() == first[:1]
    assert first[0].read_bytes() == b"roots.tcb"


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_unified_preserves_per_kernel_prepare_budget(tmp_path):
    from array import array
    from contextlib import closing
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.kernel(opt_level="fast")
    def fast(data: ti.types.ndarray(ti.i32, 1), n: ti.i32):
        for i in range(n):
            data[i] = 2 * i

    @ti.kernel(opt_level="full")
    def full(data: ti.types.ndarray(ti.i32, 1), n: ti.i32):
        for i in range(n):
            data[i] += 1

    @ti.kernel
    def default(data: ti.types.ndarray(ti.i32, 1), n: ti.i32):
        for i in range(n):
            data[i] += 2

    package = ti.aot.Module(artifact_format="unified-bc-library",
                            compile_options={"full_simplify_global_iter_cap": 1})
    package.add_kernel(fast)
    package.add_kernel(full)
    package.add_kernel(default)
    path = tmp_path / "budgets.tcm"
    package.archive(str(path))
    with zipfile.ZipFile(path) as archive:
        budgets = {}
        for entry in json.loads(archive.read("unified_abi.json")):
            signature = json.loads(archive.read(f'signatures/{entry["value"]}.json'))
            budgets[entry["key"]] = (signature.get("compile_tier"), signature["full_simplify_global_iter_cap"])
        assert budgets == {"fast": ("fast", 1), "full": ("full", 1), "default": (None, 1)}
    ti.reset()
    with Runtime("vulkan") as runtime, runtime.load_module(path) as library, closing(runtime.ndarray("i32", (4,))) as output:
        for name in ("fast", "full", "default"):
            with ti.compile_profile() as profile:
                bound = library.kernel(name).bind(output, Scalar("i32", 4))
                with bound.prepare(specialize=True, constant_args=(1,)) as prepared:
                    prepared.submit().wait()
            trace = tmp_path / f"{name}.json"
            assert profile.dump_chrome_trace(trace)
            stages = {event["name"] for event in json.loads(trace.read_bytes())}
            assert ("cpp.compile.spirv.optimize_task" in stages) == (name != "fast")
        assert array("i", output.read()).tolist() == [3, 5, 7, 9]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_native_sparse_iteration_and_instance_isolation(tmp_path):
    from array import array
    from contextlib import closing
    from taichi_forge_runtime.aot import Runtime, Scalar

    fields = ti.FieldsBuilder()
    blocks = fields.pointer(ti.ij, 4, vk_max_active=8)
    cells = blocks.bitmasked(ti.ij, 4)
    data = ti.field(ti.i32)
    cells.place(data)
    fields.finalize()

    @ti.kernel
    def store(x: ti.i32, y: ti.i32, value: ti.i32):
        data[x, y] = value

    @ti.kernel
    def visit(result: ti.types.ndarray(ti.i32, 1)):
        for i, j in data:
            result[0] += 1
            result[1] += (17 * i + j) * data[i, j]

    @ti.kernel
    def remove(x: ti.i32, y: ti.i32):
        ti.deactivate(cells, [x, y])

    package = ti.aot.Module(artifact_format="unified-bc-library")
    slot = package._aot_builder._declare_unified_storage(
        fields.root.ptr, [(blocks.ptr, axis, "blocks") for axis in (0, 1)], "grid")
    # Two capture witnesses for the same logical allocation share exactly one
    # binding even when the concrete samples differ on a model axis.
    witness = ti.FieldsBuilder()
    outer = witness.pointer(ti.ij, 6, vk_max_active=8)
    outer.bitmasked(ti.ij, 4).place(ti.field(ti.i32))
    witness.finalize()
    assert package._aot_builder._declare_unified_storage(
        witness.root.ptr, [(outer.ptr, axis, "blocks") for axis in (0, 1)], "grid") == slot
    for kernel in (store, visit, remove):
        package.add_kernel(kernel)
    path = tmp_path / "active.tcm"
    package.archive(str(path))
    arch = ti.lang.impl.current_cfg().arch.name
    ti.reset()

    def scalar(value):
        return Scalar("i32", value)

    with Runtime(arch) as runtime, runtime.load_module(path) as library:
        with library._bind_native_storage({slot: {"blocks": 3}}) as first, library._bind_native_storage(
            {slot: {"blocks": 6}}
        ) as second, closing(
            runtime.ndarray("i32", (2,))
        ) as output:
            def active(module):
                output.write(bytes(8))
                module.kernel("visit")(output)
                return array("i", output.read()).tolist()

            assert active(first) == [0, 0]
            first.kernel("store")(scalar(1), scalar(2), scalar(3))
            second.kernel("store")(scalar(0), scalar(20), scalar(7))
            assert active(first) == [1, 57]
            assert active(second) == [1, 140]
            first.kernel("remove")(scalar(1), scalar(2))
            assert active(first) == [0, 0]
            assert active(second) == [1, 140]


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_standalone_unified_compiler_uses_existing_cuda_runtime(tmp_path):
    from array import array
    from contextlib import closing
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def fill(data: ti.types.ndarray(ti.i32, 1)):
        for i in range(data.shape[0]):
            data[i] = data.shape[0] + i

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(fill)
    path = tmp_path / "fill.tcm"
    producer.archive(str(path))
    ti.reset()

    with Runtime("cuda") as runtime, runtime.load_module(path) as library:
        with ti.compile_profile() as profile:
            kernel = library.kernel("fill")
        stages = {row["path"].split("/")[-1] for row in profile.records(include_python=False)}
        assert "cpp.unified.prepare.read_kernel" in stages
        assert "cuda_driver_module_load" not in stages
        with closing(runtime.ndarray("i32", (4,))) as data:
            with kernel.bind(data).prepare(specialize=True) as call:
                call.submit().wait()
            assert array("i", data.read()).tolist() == [4, 5, 6, 7]


@test_utils.test(arch=[ti.cuda, ti.vulkan], fast_math=False, offline_cache=False)
def test_unified_strict_projected_edges_round_products_before_subtraction(tmp_path):
    from contextlib import closing
    import numpy as np
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def turns(points: ti.types.ndarray(ti.f32, 2), out: ti.types.ndarray(ti.f32, 1)):
        for i in out:
            out[i] = points[i, 0] * points[i, 3] - points[i, 1] * points[i, 2]

    # Equal projected endpoints have zero orientation. An FMA with only
    # one rounded product can change a strict inside/outside predicate.
    x, y = 1 + 2**-23, 1 - 2**-23
    points = np.array([[x, y, x, y], [x, y, 0, 1], [x, y, 1, 0]], dtype=np.float32)
    expected = np.array([0, x, -y], dtype=np.float32)
    result = np.empty_like(expected)
    turns(points, result)
    np.testing.assert_array_equal(result, expected)

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(turns)
    path = tmp_path / "turns.tcm"
    producer.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(path) as module:
        for n in (3, 9, 6):
            with closing(runtime.ndarray("f32", (n, 4))) as src, closing(runtime.ndarray("f32", (n,))) as out:
                src.from_numpy(np.tile(points, (n // 3, 1)))
                with module.kernel("turns").bind(src, out).prepare(specialize=True) as ready:
                    with closing(ready.submit()) as ticket:
                        ticket.wait()
                np.testing.assert_array_equal(out.to_numpy(), np.tile(expected, n // 3))


@test_utils.test(arch=ti.cuda, offline_cache=False, fast_math=False, print_kernel_asm=True)
def test_unified_cuda_exact_products_without_bound_constants(tmp_path, monkeypatch):
    import re
    from array import array
    from contextlib import ExitStack, closing

    @ti.kernel
    def products(a: ti.types.ndarray(ti.i16, 1), b: ti.types.ndarray(ti.u8, 1),
                 wide: ti.types.ndarray(ti.i32, 1), x: ti.types.ndarray(ti.f64, 1),
                 result: ti.types.ndarray(ti.f64, 1)):
        result[0] = ti.f64(a[0]) * ti.f64(b[0])
        result[1] = ti.f64(wide[0]) * ti.f64(b[0])
        # Narrowing this second, exact product could move the FMA to x[0]*x[1].
        result[2] = ti.f64(a[1]) * ti.f64(b[1]) - x[0] * x[1]

    monkeypatch.chdir(tmp_path)
    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(products)
    path = tmp_path / "products.tcm"
    module.archive(str(path))

    option = "TI_AOT_EXPERIMENTAL_EXACT_PRODUCTS"
    with ExitStack() as stack:
        runtime = stack.enter_context(ti.aot.borrow_runtime())
        monkeypatch.delenv(option, raising=False)
        original = stack.enter_context(runtime.load_module(path))
        monkeypatch.setenv(option, "1")
        experimental = stack.enter_context(runtime.load_module(path))
        monkeypatch.delenv(option)
        a, b, wide, x, out = [stack.enter_context(closing(runtime.ndarray(t, (n,))))
                              for t, n in (("i16", 2), ("u8", 2), ("i32", 1), ("f64", 2), ("f64", 3))]
        wide.write(array("i", [16777217]).tobytes())
        x.write(array("d", [1 + 2**-52, 1 - 2**-52]).tobytes())
        cancellations = []
        for library, narrowed in ((experimental, True), (original, False)):
            before = {p: p.stat().st_mtime_ns for p in tmp_path.glob("*.ptx")}
            with library.kernel("products").bind(a, b, wide, x, out).prepare() as ready:
                for left, right in ((-32768, 255), (32767, 127)):
                    a.write(array("h", [left, 1]).tobytes())
                    b.write(bytes([right, 1]))
                    with closing(ready.submit()) as ticket:
                        ticket.wait()
                    values = array("d", out.read())
                    assert list(values[:2]) == [left * right, 16777217 * right]
                    cancellations.append(values[2:].tobytes())
            changed = [p for p in tmp_path.glob("*.ptx") if before.get(p) != p.stat().st_mtime_ns]
            assert len(changed) == 1
            asm = changed[0].read_text()
            assert len(re.findall(r"\bmul(?:\.[a-z]+)*\.f32\b", asm)) == int(narrowed)
        assert len(set(cancellations)) == 1


@test_utils.test(arch=ti.cuda, offline_cache=False, fast_math=False, print_kernel_asm=True)
def test_unified_cuda_exact_products_use_prepared_shape(tmp_path, monkeypatch):
    import re
    from array import array
    from contextlib import ExitStack, closing

    @ti.kernel
    def scale(samples: ti.types.ndarray(ti.u16, 1), result: ti.types.ndarray(ti.f64, 1)):
        result[0] = ti.f64(samples[0]) * ti.f64(samples.shape[0])

    monkeypatch.chdir(tmp_path)
    source = ti.aot.Module(artifact_format="unified-bc-library")
    source.add_kernel(scale)
    path = tmp_path / "shape.tcm"
    source.archive(str(path))
    monkeypatch.setenv("TI_AOT_EXPERIMENTAL_EXACT_PRODUCTS", "1")
    with ExitStack() as stack:
        rt = stack.enter_context(ti.aot.borrow_runtime())
        library = stack.enter_context(rt.load_module(path))
        out = stack.enter_context(closing(rt.ndarray("f64", (1,))))
        for n, narrowed in ((251, True), (65521, False)):
            data = stack.enter_context(closing(rt.ndarray("u16", (n,))))
            data.write((array("H", [65535]) * n).tobytes())
            before = {p: p.stat().st_mtime_ns for p in tmp_path.glob("*.ptx")}
            with library.kernel("scale").bind(data, out).prepare(specialize=True) as ready:
                with closing(ready.submit()) as ticket:
                    ticket.wait()
            assert array("d", out.read()).tolist() == [65535 * n]
            changed = [p for p in tmp_path.glob("*.ptx") if before.get(p) != p.stat().st_mtime_ns]
            assert len(changed) == 1
            assert bool(re.search(r"\bmul(?:\.[a-z]+)*\.f32\b", changed[0].read_text())) == narrowed


@test_utils.test(arch=ti.cuda, offline_cache=False, fast_math=False, print_kernel_asm=True)
def test_unified_cuda_exact_products_keep_wide_sum(tmp_path, monkeypatch):
    from array import array
    from contextlib import ExitStack, closing
    import re
    from taichi_forge_runtime.aot import Scalar

    @ti.kernel
    def dot(a: ti.types.ndarray(ti.i16, 2), b: ti.types.ndarray(ti.u8, 2),
            result: ti.types.ndarray(ti.f64, 1), seed: ti.f64):
        for i in result:
            total = seed
            for j in ti.static(range(4)):
                total += ti.f64(a[j, i]) * ti.f64(b[j, i])
            result[i] = total

    monkeypatch.chdir(tmp_path)
    source = ti.aot.Module(artifact_format="unified-bc-library")
    source.add_kernel(dot)
    path = tmp_path / "sum.tcm"
    source.archive(str(path))
    monkeypatch.setenv("TI_AOT_EXPERIMENTAL_EXACT_PRODUCTS", "1")
    with ExitStack() as stack:
        runtime = stack.enter_context(ti.aot.borrow_runtime())
        library = stack.enter_context(runtime.load_module(path))
        a, b, out = [stack.enter_context(closing(runtime.ndarray(t, shape))) for t, shape in
                     (("i16", (4, 1)), ("u8", (4, 1)), ("f64", (1,)))]
        a.write(array("h", [32767, -32767, 1, -1]).tobytes())
        b.write(bytes([255, 255, 1, 1]))
        # The seed survives each FP64 add but would disappear in an FP32 sum.
        seed = 2.0 ** -20
        with library.kernel("dot").bind(a, b, out, Scalar("f64", seed)).prepare(specialize=True) as ready:
            with closing(ready.submit()) as ticket:
                ticket.wait()
        assert array("d", out.read()).tolist() == [seed]
        (ptx,) = tmp_path.glob("*.ptx")
        asm = ptx.read_text()
        assert len(re.findall(r"\bmul(?:\.[a-z]+)*\.f32\b", asm)) == 4
        assert len(re.findall(r"\badd(?:\.[a-z]+)*\.f64\b", asm)) == 4


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_gpu_distinguishes_grid_from_body_extents(tmp_path):
    from contextlib import ExitStack, closing
    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.kernel
    def scatter(out: ti.types.ndarray(ti.i32, 1), bias: ti.i32):
        for i in range(out.shape[0]):
            out[i] = i + bias

    @ti.kernel
    def pairs(out: ti.types.ndarray(ti.i32, 1)):
        for i in range((out.shape[0] + 1) // 2):
            out[i] = i + 1

    @ti.kernel
    def mixed(out: ti.types.ndarray(ti.i32, 1)):
        for i in range(out.shape[0]):
            out[i] = out.shape[0] - i

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    for kernel in (scatter, pairs, mixed):
        producer.add_kernel(kernel)
    path = tmp_path / "grids.tcm"
    producer.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(path) as module, ExitStack() as stack:
        kept = []
        for name in ("scatter", "pairs", "mixed"):
            kernel = module.kernel(name)
            seen = set()
            for n, bias in ((5, 4), (513, 4), (8195, 4), (257, 7), (5, 4)):
                out = stack.enter_context(closing(runtime.ndarray("i32", (n,))))
                out.fill(0)
                if name == "scatter":
                    bound = kernel.bind(out, Scalar("i32", bias))
                    constants = (1,)
                    identity = bias
                    expected = np.arange(n) + bias
                elif name == "pairs":
                    bound = kernel.bind(out)
                    constants = ()
                    identity = None
                    expected = np.zeros(n)
                    expected[: (n + 1) // 2] = np.arange((n + 1) // 2) + 1
                else:
                    bound = kernel.bind(out)
                    constants = ()
                    identity = n
                    expected = n - np.arange(n)
                if arch == "vulkan" and name != "mixed":
                    identity = (identity, n == 5)
                with ti.compile_profile() as profile:
                    call = stack.enter_context(bound.prepare(specialize=True, constant_args=constants))
                    with closing(call.submit()) as ticket:
                        ticket.wait()
                compiled = any(row["path"].endswith("cpp.compile.kernel")
                               for row in profile.records(include_python=False))
                assert compiled == (identity not in seen), (name, n, bias)
                seen.add(identity)
                np.testing.assert_array_equal(out.to_numpy(), expected)
                kept.append((call, out, expected))
        for call, out, expected in reversed(kept):
            out.fill(0)
            with closing(call.submit()) as ticket:
                ticket.wait()
            np.testing.assert_array_equal(out.to_numpy(), expected)


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_gpu_keeps_independent_ranges_out_of_layout_variants(tmp_path):
    from contextlib import ExitStack, closing
    import numpy as np
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def fill(x: ti.types.ndarray(ti.i32, 1), y: ti.types.ndarray(ti.i32, 1)):
        for i in range(x.shape[0]):
            x[i] = 1 + i
        for j in range(y.shape[0]):
            y[j] = 3 - j

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(fill)
    path = tmp_path / "independent.tcm"
    producer.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(path) as module:
        with ti.compile_profile() as lookup:
            kernel = module.kernel("fill")
        if arch == "vulkan":
            assert not any(row["path"].endswith("cpp.unified.prepare.read_kernel")
                           for row in lookup.records(include_python=False))
        for index, (a, b) in enumerate(((7, 11), (17, 11), (7, 1025), (17, 1025), (7, 11))):
            with ExitStack() as stack:
                x = stack.enter_context(closing(runtime.ndarray("i32", a)))
                y = stack.enter_context(closing(runtime.ndarray("i32", b)))
                with ti.compile_profile() as profile, kernel.bind(x, y).prepare(specialize=True) as call:
                    with closing(call.submit()) as ticket:
                        ticket.wait()
                compiled = any(row["path"].endswith("cpp.compile.kernel")
                               for row in profile.records(include_python=False))
                assert compiled == (index == 0 or (index == 1 and arch == "vulkan"))
                np.testing.assert_array_equal(x.to_numpy(), 1 + np.arange(a))
                np.testing.assert_array_equal(y.to_numpy(), 3 - np.arange(b))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_index_check_uses_current_extent_and_device_values(tmp_path):
    from contextlib import ExitStack, closing
    import numpy as np
    from taichi_forge_runtime.aot import Runtime

    vec = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def lookup(keys: vec, values: vec, result: vec):
        for i in range(6):
            k = keys[i]
            result[i] = -1
            if 0 <= k < values.shape[0]:
                result[i] = values[k]

    @ti.kernel
    def mixed(keys: vec, values: vec, result: vec):
        for i in range(6):
            k = keys[i]
            result[i] = -1
            if 0 <= k < values.shape[0]:
                result[i] = values[k] + values.shape[0]

    source = ti.aot.Module(artifact_format="unified-bc-library")
    source.add_kernel(lookup)
    source.add_kernel(mixed)
    path = tmp_path / "indices.tcm"
    source.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(path) as module, ExitStack() as stack:
        keys = stack.enter_context(closing(runtime.ndarray("i32", 6)))
        result = stack.enter_context(closing(runtime.ndarray("i32", 6)))
        for name in ("lookup", "mixed"):
            kernel = module.kernel(name)
            for step, n in enumerate((3, 7, 4, 3)):
                values = stack.enter_context(closing(runtime.ndarray("i32", n)))
                values.from_numpy(np.arange(n, dtype=np.int32) + 10 * step)
                with ti.compile_profile() as profile, kernel.bind(keys, values, result).prepare(specialize=True) as call:
                    for k in (np.array([-1, 0, 2, 3, 4, 6], np.int32), np.arange(n - 2, n + 4, dtype=np.int32)):
                        keys.from_numpy(k)
                        with closing(call.submit()) as ticket:
                            ticket.wait()
                        expected = np.where((k >= 0) & (k < n), k + 10 * step + (n if name == "mixed" else 0), -1)
                        np.testing.assert_array_equal(result.to_numpy(), expected)
                compiled = any(r["path"].endswith("cpp.compile.kernel")
                               for r in profile.records(include_python=False))
                limit = 3 if name == "mixed" else (1 if arch == "cuda" else 2)
                assert compiled == (step < limit), (name, n)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_unified_vulkan_rebinds_pitches_without_freezing_adjacent_storage(tmp_path):
    from contextlib import ExitStack, closing
    import numpy as np
    from taichi_forge._lib import core
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def update(x: ti.types.ndarray(ti.i32, 1), y: ti.types.ndarray(ti.i32, 2)):
        for i in range(17):
            x[i] += y[i, 1]

    ti.init(arch=ti.cpu, offline_cache=False)
    source = ti.aot.Module(artifact_format="unified-bc-library")
    prototype = ti.ndarray(ti.i32, 34)
    source.add_kernel(update, template_args={
        "x": ti.experimental.ndarray_view(prototype, slices=(slice(0, 34, 2),)),
        "y": ti.ndarray(ti.i32, (17, 3)),
    })
    path = tmp_path / "pitches.tcm"
    source.archive(str(path))
    schemas = {}
    for width in (2, 3, 5):
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, 17).place(*(ti.field(ti.i32) for _ in range(width)))
        schemas[width] = core.DenseSNodeSchema.capture(builder.ptr, []).to_json()
        builder.finalize()
    ti.reset()
    with Runtime("vulkan") as runtime, runtime.load_module(path) as module, ExitStack() as stack:
        kernel = module.kernel("update")
        saved = []
        for width, pitch, miss in ((2, 3, True), (3, 5, True), (5, 7, False), (2, 3, False)):
            group = stack.enter_context(runtime.dense_snode_group(schemas[width], {}))
            x = group.member([[0, 0]], "i32")
            pad = group.member([[0, 1]], "i32")
            pad.fill(77)
            x.fill(0)
            y = stack.enter_context(closing(runtime.ndarray("i32", (17, pitch))))
            values = np.arange(17 * pitch, dtype=np.int32).reshape(17, pitch)
            y.from_numpy(values)
            with ti.compile_profile() as profile:
                call = stack.enter_context(kernel.bind(x, y).prepare(specialize=True))
                with closing(call.submit()) as ticket:
                    ticket.wait()
            emitted = any(r["path"].endswith("cpp.unified.prepare.specialize_shader_layout")
                          for r in profile.records(include_python=False))
            assert emitted == miss, (width, pitch)
            np.testing.assert_array_equal(x.to_numpy(), values[:, 1])
            saved.append((call, x, pad, values[:, 1]))
        for call, x, pad, expected in reversed(saved):
            with closing(call.submit()) as ticket:
                ticket.wait()
            np.testing.assert_array_equal(x.to_numpy(), 2 * expected)
            np.testing.assert_array_equal(pad.to_numpy(), np.full(17, 77))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_ndarray_tiles_keep_live_coordinates_and_reduction_bounds(tmp_path):
    from contextlib import ExitStack, closing
    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    matrix = ti.types.ndarray(ti.i32, 2)
    vector = ti.types.ndarray(ti.i32, 1)

    @ti.kernel
    def tiles(src: matrix, partial: matrix, count: ti.i32):
        for i, j in partial:
            total = 0
            for k in range(j * 4, ti.min(count, (j + 1) * 4)):
                total += src[i, k]
            partial[i, j] = total

    @ti.kernel
    def reduce_rows(partial: matrix, out: vector):
        for i in out:
            total = 0
            for j in range(partial.shape[1]):
                total += partial[i, j]
            out[i] = total

    @ti.kernel
    def numeric(partial: matrix, out: vector):
        for i in out:
            total = 0
            for j in range(partial.shape[1]):
                total += partial[i, j]
            out[i] = total + partial.shape[1]

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    for fn in (tiles, reduce_rows, numeric):
        producer.add_kernel(fn)
    path = tmp_path / "rows.tcm"
    producer.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(path) as module, ExitStack() as stack:
        kept = []
        # Change width alone, then both axes, then restore just the row
        # count. A per-axis fixed/live key would prepare extra combinations.
        for step, (rows, width) in enumerate(((2, 3), (2, 7), (9, 4), (2, 13), (7, 6), (2, 3))):
            count = 4 * width - 1
            src = stack.enter_context(closing(runtime.ndarray("i32", (rows, 64))))
            partial = stack.enter_context(closing(runtime.ndarray("i32", (rows, width))))
            out = stack.enter_context(closing(runtime.ndarray("i32", (rows,))))
            values = np.arange(rows * count, dtype=np.int32).reshape(rows, count) + step + 1
            src.from_numpy(np.pad(values, ((0, 0), (0, 64 - count)), constant_values=-99))
            calls = []
            for name, args in (
                ("tiles", (src, partial, Scalar("i32", count))),
                ("reduce_rows", (partial, out)),
                ("numeric", (partial, out)),
            ):
                with ti.compile_profile() as profile:
                    call = stack.enter_context(module.kernel(name).bind(*args).prepare(specialize=True))
                    with closing(call.submit()) as ticket:
                        ticket.wait()
                compiled = any(row["path"].endswith("cpp.compile.kernel")
                               for row in profile.records(include_python=False))
                if name == "numeric":
                    assert compiled == (step < 5)
                else:
                    assert compiled == (step < (1 if arch == "cuda" else 2)), (name, step)
                    if step >= 2:
                        assert not any(row["path"].endswith("cpp.unified.prepare.compile")
                                       for row in profile.records(include_python=False))
                    calls.append(call)
                if name != "tiles":
                    bias = width if name == "numeric" else 0
                    np.testing.assert_array_equal(out.to_numpy(), values.sum(axis=1) + bias)
            kept.append((calls, partial, out, values))

        # New preparations must not rewrite the descriptor of an older call.
        for calls, partial, out, values in reversed(kept):
            partial.fill(-1)
            out.fill(-1)
            for call in calls:
                with closing(call.submit()) as ticket:
                    ticket.wait()
            np.testing.assert_array_equal(out.to_numpy(), values.sum(axis=1))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_ndrange_keeps_address_width_live(tmp_path):
    from contextlib import ExitStack, closing
    import numpy as np
    from taichi_forge_runtime.aot import Runtime

    vec = ti.types.ndarray(ti.i32, 1)
    matrix = ti.types.ndarray(ti.i32, 2)

    @ti.kernel
    def scatter(ids: vec, src: matrix, out: vec):
        for i, j in ti.ndrange(ids.shape[0], src.shape[1]):
            out[ids[i] * src.shape[1] + j] = src[i, j]

    @ti.kernel
    def numeric(ids: vec, src: matrix, out: vec):
        for i, j in ti.ndrange(ids.shape[0], src.shape[1]):
            out[ids[i] * src.shape[1] + j] = src[i, j] + src.shape[1]

    source = ti.aot.Module(artifact_format="unified-bc-library")
    source.add_kernel(scatter)
    source.add_kernel(numeric)
    path = tmp_path / "scatter.tcm"
    source.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(path) as module, ExitStack() as stack:
        ids = stack.enter_context(closing(runtime.ndarray("i32", 2)))
        ids.from_numpy(np.array([1, 0], dtype=np.int32))
        for name in ("scatter", "numeric"):
            kernel = module.kernel(name)
            for step, width in enumerate((3, 11, 257, 7, 3)):
                src = stack.enter_context(closing(runtime.ndarray("i32", (2, width))))
                out = stack.enter_context(closing(runtime.ndarray("i32", 2 * width)))
                values = np.arange(2 * width, dtype=np.int32).reshape(2, width) + step
                src.from_numpy(values)
                with ti.compile_profile() as profile, kernel.bind(ids, src, out).prepare(specialize=True) as call:
                    with closing(call.submit()) as ticket:
                        ticket.wait()
                expected = values[::-1].ravel() + (width if name == "numeric" else 0)
                np.testing.assert_array_equal(out.to_numpy(), expected)
                compiled = any(r["path"].endswith("cpp.compile.kernel")
                               for r in profile.records(include_python=False))
                limit = 4 if name == "numeric" else (1 if arch == "cuda" else 2)
                assert compiled == (step < limit), (name, width)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_unified_cuda_reuses_reverse_grid_without_reusing_gradients(tmp_path):
    from contextlib import ExitStack, closing
    import numpy as np
    from taichi_forge_runtime.aot import AotError, Runtime

    vec = ti.types.ndarray(ti.f32, 1, needs_grad=True)

    @ti.kernel
    def square(x: vec, y: vec):
        for i in range(y.shape[0]):
            y[i] = x[i] * x[i]

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(square.grad, name="reverse")
    path = tmp_path / "reverse.tcm"
    producer.archive(str(path))
    ti.reset()
    with Runtime("cuda") as runtime, runtime.load_module(path) as module, ExitStack() as stack:
        kernel = module.kernel("reverse")
        for n, seed, miss in ((17, -2, True), (1025, 3, False), (17, 1, False)):
            x, y, dx, dy = (stack.enter_context(closing(runtime.ndarray("f32", n))) for _ in range(4))
            values = np.arange(n, dtype=np.float32) * 0.25
            x.write(values.tobytes())
            dx.fill(0)
            dy.write(np.full(n, seed, np.float32).tobytes())
            if n == 1025:
                with pytest.raises(AotError):
                    kernel.bind(x, y, gradients={0: dx}).prepare(specialize=True)
            bound = kernel.bind(x, y, gradients={0: dx, 1: dy})
            with ti.compile_profile() as profile, bound.prepare(specialize=True) as call:
                with closing(call.submit()) as ticket:
                    ticket.wait()
            compiled = any(row["path"].endswith("cpp.compile.kernel")
                           for row in profile.records(include_python=False))
            assert compiled == miss
            np.testing.assert_array_equal(dx.to_numpy(), 2 * values * seed)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_cpu_reuses_varying_dispatch_extents(tmp_path):
    from array import array
    from contextlib import closing

    @ti.real_func
    def increment(i: ti.i32) -> ti.i32:
        return i + 1

    @ti.kernel
    def dispatch_only(data: ti.types.ndarray(ti.i32, 1)):
        for i in range(data.shape[0]):
            data[i] = i + 1

    @ti.kernel
    def dispatch_with_helper(data: ti.types.ndarray(ti.i32, 1)):
        for i in range(data.shape[0]):
            data[i] = increment(i)

    @ti.kernel
    def also_used_in_body(data: ti.types.ndarray(ti.i32, 1)):
        for i in range(data.shape[0]):
            data[i] = i + data.shape[0]

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(dispatch_only)
    producer.add_kernel(dispatch_with_helper)
    producer.add_kernel(also_used_in_body)
    path = tmp_path / "dispatch.tcm"
    producer.archive(str(path))

    with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as module:
        for name in ("dispatch_only", "dispatch_with_helper", "also_used_in_body"):
            kernel = module.kernel(name)
            for size in (4, 11, 23, 4):
                with closing(runtime.ndarray("i32", (size,))) as data:
                    bound = kernel.bind(data)
                    with ti.compile_profile() as profile, bound.prepare(specialize=True) as call:
                        call.submit().wait()
                    offset = size if name == "also_used_in_body" else 1
                    assert array("i", data.read()).tolist() == [i + offset for i in range(size)]
                    if size == 23:
                        materialized = any("cpp.unified.prepare.compile" in row["path"]
                                           for row in profile.records(include_python=False))
                        assert materialized == (name == "also_used_in_body")


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_cpu_folds_only_proven_helper_arguments(tmp_path):
    from array import array
    from contextlib import closing
    from taichi_forge_runtime.aot import Scalar

    @ti.real_func
    def choose(value: ti.i32, policy: ti.i32) -> ti.i32:
        result = value + 2
        if policy & 1:
            result = ti.simt.warp.active_mask()
        return result

    @ti.kernel
    def route(data: ti.types.ndarray(ti.i32, 1), policy: ti.i32, live: ti.i32):
        for i in range(data.shape[0]):
            data[i] = choose(live + i, policy) + choose(i, 0)

    @ti.kernel
    def known(data: ti.types.ndarray(ti.i32, 1), live: ti.i32):
        data[0] = choose(live, 0)

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(route)
    producer.add_kernel(known)
    path = tmp_path / "helper_args.tcm"
    producer.archive(str(path))
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as module:
        kernel = module.kernel("route")
        with closing(runtime.ndarray("i32", (9,))) as data:
            # A literal at the call site is fixed even without a Prepare binding.
            with module.kernel("known").bind(data, Scalar("i32", 13)).prepare() as call:
                call.submit().wait()
            assert array("i", data.read())[0] == 15
            for policy, live in ((0, 11), (3, 4), (2, -3), (0, 7)):
                bound = kernel.bind(data, Scalar("i32", policy), Scalar("i32", live))
                if policy & 1:
                    with pytest.raises(RuntimeError, match="requires CUDA"):
                        bound.prepare(specialize=True, constant_args=(1,))
                else:
                    with bound.prepare(specialize=True, constant_args=(1,)) as call:
                        call.submit().wait()
                    assert array("i", data.read()).tolist() == [live + 2 * i + 4 for i in range(9)]
            # A live value that happens to be zero does not prove the branch dead.
            with pytest.raises(RuntimeError, match="requires CUDA"):
                kernel.bind(data, Scalar("i32", 0), Scalar("i32", 1)).prepare(specialize=True)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_cpu_nested_helper_keeps_tensor_and_guard_independent(tmp_path):
    from array import array
    from contextlib import closing
    from taichi_forge_runtime.aot import Scalar

    @ti.real_func
    def leaf(pair: ti.types.vector(2, ti.i32), mode: ti.i32) -> ti.i32:
        result = pair[0] + 3 * pair[1]
        if mode:
            result = ti.simt.warp.active_mask()
        return result

    @ti.real_func
    def forward(value: ti.i32, mode: ti.i32) -> ti.i32:
        return leaf(ti.Vector([value, value + 1]), mode)

    @ti.kernel
    def step(data: ti.types.ndarray(ti.i32, 1), mode: ti.i32, live: ti.i32):
        for i in range(data.shape[0]):
            data[i] = forward(live + i, mode)

    @ti.kernel
    def sibling(data: ti.types.ndarray(ti.i32, 1), mode: ti.i32):
        for i in range(data.shape[0]):
            data[i] = 2 * forward(i, mode)

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(step)
    producer.add_kernel(sibling)
    stats = producer._aot_builder._streaming_export_statistics()
    assert stats["unified_helper_emissions"] == 2
    assert stats["unified_branch_reuses"] == 1
    path = tmp_path / "nested_guard.tcm"
    producer.archive(str(path))
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as module:
        kernel = module.kernel("step")
        with closing(runtime.ndarray("i32", (7,))) as data:
            for live in (3, -4):
                bound = kernel.bind(data, Scalar("i32", 0), Scalar("i32", live))
                with bound.prepare(specialize=True, constant_args=(1,)) as call:
                    call.submit().wait()
                assert array("i", data.read()).tolist() == [4 * (live + i) + 3 for i in range(7)]
            bound = module.kernel("sibling").bind(data, Scalar("i32", 0))
            with bound.prepare(specialize=True, constant_args=(1,)) as call:
                call.submit().wait()
            assert array("i", data.read()).tolist() == [8 * i + 6 for i in range(7)]
            # A live zero cannot establish the guard, nor can a previous binding.
            for mode, fixed in ((0, ()), (1, (1,))):
                bound = kernel.bind(data, Scalar("i32", mode), Scalar("i32", 2))
                with pytest.raises(RuntimeError, match="requires CUDA"):
                    bound.prepare(specialize=True, constant_args=fixed)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_cpu_reuses_only_dead_forwarded_policy(tmp_path):
    from contextlib import closing
    from taichi_forge_runtime.aot import Scalar

    @ti.real_func
    def leaf(pair: ti.types.vector(2, ti.i32), active: ti.i32, mode: ti.i32) -> ti.i32:
        result = pair[0] - pair[1]
        if active:
            result += 3 * mode
        return result

    @ti.real_func
    def forward(x: ti.i32, active: ti.i32, mode: ti.i32) -> ti.i32:
        return leaf(ti.Vector([x, -x]), active, mode)

    @ti.kernel
    def choose(out: ti.types.ndarray(ti.i32, 1), active: ti.i32, mode: ti.i32, live: ti.i32):
        out[0] = forward(live, active, mode)

    @ti.kernel
    def limit(out: ti.types.ndarray(ti.i32, 1), active: ti.i32, mode: ti.i32, live: ti.i32):
        for i in range(mode):
            out[i] = forward(live, active, mode)

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(choose)
    producer.add_kernel(limit)
    path = tmp_path / "forwarded.tcm"
    producer.archive(str(path))
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as module:
        with closing(runtime.ndarray("i32", (4,))) as data:
            for name in ("choose", "limit"):
                kernel = module.kernel(name)
                for active, mode, live, miss in ((0, 2, 7, True), (0, 3, -5, name == "limit"),
                                                  (0, 4, 3, name == "limit"), (1, 2, 8, True), (1, 3, 6, True), (0, 3, 9, False)):
                    data.fill(0)
                    bound = kernel.bind(data, Scalar("i32", active), Scalar("i32", mode), Scalar("i32", live))
                    with ti.compile_profile() as profile, bound.prepare(specialize=True, constant_args=(1, 2)) as call:
                        call.submit().wait()
                    count = 1 if name == "choose" else mode
                    assert data.to_numpy().tolist() == [2 * live + 3 * mode * active] * count + [0] * (4 - count)
                    compiled = any(row["path"].endswith("cpp.unified.prepare.compile")
                                   for row in profile.records(include_python=False))
                    # A use in the launch bound survives even with the helper arm disabled.
                    assert compiled == miss, (name, active, mode)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_cpu_extent_decisions_keep_exact_capacity(tmp_path):
    from array import array
    from contextlib import closing

    @ti.kernel
    def measure(src: ti.types.ndarray(ti.i32, 1), out: ti.types.ndarray(ti.i32, 1)):
        limit = src.shape[0] // 3
        if src.shape[0] >= 12:
            out[0] = limit + 100
        else:
            out[0] = limit
        if src.shape[0] < 6:
            out[0] += 10

    @ti.kernel
    def iterate(src: ti.types.ndarray(ti.i32, 1), out: ti.types.ndarray(ti.i32, 1)):
        for i in range(src.shape[0]):
            out[i] = i + (src.shape[0] >= 12)

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(measure)
    producer.add_kernel(iterate)
    path = tmp_path / "extent_decisions.tcm"
    producer.archive(str(path))

    with ti.aot.borrow_runtime() as runtime, runtime.load_module(path) as module:
        for name in ("measure", "iterate"):
            kernel = module.kernel(name)
            seen = set()
            for size in (12, 18, 11, 6, 5, 3, 15, 12):
                # The second kernel also reads the extent as its launch bound.
                key = (size >= 12, size < 6) if name == "measure" else size
                with closing(runtime.ndarray("i32", (size,))) as src, closing(
                    runtime.ndarray("i32", (size,))
                ) as out:
                    with ti.compile_profile() as profile, kernel.bind(src, out).prepare(specialize=True) as call:
                        call.submit().wait()
                    data = array("i", out.read())
                    if name == "measure":
                        assert data[0] == size // 3 + (100 if size >= 12 else 10 if size < 6 else 0)
                    else:
                        assert data.tolist() == [i + int(size >= 12) for i in range(size)]
                    compiled = any(row["path"].endswith("cpp.unified.prepare.compile")
                                   for row in profile.records(include_python=False))
                    assert compiled == (key not in seen), (name, size)
                    seen.add(key)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_unified_vulkan_reuses_specialization_in_new_process(tmp_path, monkeypatch):
    import pytest
    from taichi_forge_runtime.aot import AotError
    from taichi_forge_runtime.aot._unified_library import select_manifest

    source = tmp_path / "cached_portable.py"
    source.write_text("""import taichi_forge as ti
@ti.kernel
def fill(data: ti.types.ndarray(ti.i32, 1), bias: ti.i32):
    for i in range(data.shape[0]):
        data[i] = i + bias + data.shape[0]
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(source.stem)
    output = tmp_path / "library"
    try:
        document = ti.aot.export_package(module, output, arch=ti.vulkan, artifact_format="unified-bc-library")
    finally:
        sys.modules.pop(source.stem, None)
    symbol, = select_manifest(document, "vulkan")["entries"]
    consumer = textwrap.dedent("""
        from array import array
        from pathlib import Path
        import json, sys
        import taichi_forge as ti
        from taichi_forge._lib import core
        from taichi_forge_runtime.aot import load_package

        directory, symbol, cache, size, bias, enabled = sys.argv[1:]
        size, bias = int(size), int(bias)
        ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=enabled == "1",
                offline_cache_file_path=cache)
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, directory) as package:
            data = runtime.ndarray("i32", (size,))
            frontend = ti.lang.impl.get_runtime()
            frontend.set_kernel_executable_lifecycle_telemetry_enabled(True)
            frontend.debug_kernel_executable_lifecycle_stats(True)
            core.set_compile_profile_runtime_enabled(True)
            bound = package._module.kernel(symbol).bind(data, bias)
            with bound.prepare(specialize=True) as prepared:
                prepared.submit().wait()
            core.set_compile_profile_runtime_enabled(False)
            trace = Path(cache).parent / "prepare-trace.json"
            assert core.export_compile_profile_trace(str(trace))
            restores = sum(e["name"] == "cpp.unified.prepare.read_kernel"
                           for e in json.loads(trace.read_bytes()))
            stats = frontend.debug_kernel_executable_lifecycle_stats()
            assert array("i", data.read()).tolist() == [i + bias + size for i in range(size)]
            assert restores == stats["compiler_invocations"], (restores, stats)
            print("REUSE=" + json.dumps([stats["compiler_invocations"], stats["disk_loads"]]))
    """)
    cache = tmp_path / "cache"

    def consume(size, bias, enabled, expected):
        result = subprocess.run(
            [sys.executable, "-c", consumer, str(output), symbol, str(cache),
             str(size), str(bias), str(enabled)], capture_output=True, text=True, timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        record, = (line[6:] for line in result.stdout.splitlines() if line.startswith("REUSE="))
        assert json.loads(record) == expected

    # A new allocation and ordinary scalar can reuse the shader. Recover a
    # truncated local cache object by compiling the intact TCM again.
    consume(4, 2, 1, [1, 0])
    consume(4, -7, 1, [0, 1])
    artifact, = cache.rglob("*.tic")
    artifact.write_bytes(b"incomplete")
    consume(4, 6, 1, [1, 0])
    consume(4, 3, 1, [0, 1])
    consume(9, 3, 1, [1, 0])
    consume(4, 8, 0, [1, 0])

    # A cached device shader cannot supply a required unit missing from a newly loaded archive.
    damaged = tmp_path / "missing-root.tcm"
    with zipfile.ZipFile(output / "code.tcm") as archive, zipfile.ZipFile(damaged, "w") as copy:
        root = json.loads(archive.read("unified_llvm.json"))["entries"][symbol]
        for member in archive.infolist():
            if member.filename != f"code_units/{root}.bc":
                copy.writestr(member, archive.read(member))
    ti.reset()
    ti.init(arch=ti.vulkan, enable_fallback=False, offline_cache=True, offline_cache_file_path=str(cache))
    with ti.aot.borrow_runtime() as runtime, runtime.load_module(damaged) as loaded:
        with pytest.raises(AotError, match="Incomplete unified LLVM library member") as error:
            loaded.kernel(symbol)
        assert error.value.code == -2  # TI_ERROR_CORRUPTED_DATA
        assert f"code_units/{root}.bc" in str(error.value)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_predicated_store_to_promoted_helper_slot(tmp_path, monkeypatch):
    """An unused argument has no pointer. Keep live stores in the same arm."""
    import numpy as np
    from taichi_forge_runtime.aot import load_package

    source = tmp_path / "conditional_helper.py"
    source.write_text("""import taichi_forge as ti

@ti.func
def align(index):
    pass

@ti.kernel
def copy(ids: ti.types.ndarray(ti.i32, 1), data: ti.types.ndarray(ti.i32, 1), flag: ti.i32):
    for i in range(ids.shape[0]):
        index = ids[i] + 1
        data[i] = index
        if flag:
            align(index)

@ti.kernel
def select_value(ids: ti.types.ndarray(ti.i32, 1), data: ti.types.ndarray(ti.i32, 1), flag: ti.i32):
    for i in range(ids.shape[0]):
        index = ids[i] + 1
        selected = -1
        if flag:
            selected = index
            align(index)
        data[i] = selected
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(source.stem)
    output = tmp_path / "library"
    try:
        ti.aot.export_package(module, output, artifact_format="unified-bc-library")
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            ids = np.array([2, 3, 0, 1], np.int32)
            for flag in (0, 1):
                data = np.zeros_like(ids)
                package.host.copy(ids, data, flag)
                np.testing.assert_array_equal(data, ids + 1)
                data.fill(0)
                package.host.select_value(ids, data, flag)
                np.testing.assert_array_equal(data, ids + 1 if flag else -np.ones_like(ids))
    finally:
        sys.modules.pop(module.__name__, None)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_unified_shader_loop_local_and_carried_values(tmp_path, monkeypatch):
    import numpy as np
    from taichi_forge_runtime.aot import load_package

    source = tmp_path / "source"
    source.mkdir()
    (source / "loop_slots.py").write_text("""import taichi_forge as ti
@ti.kernel
def update(data: ti.types.ndarray(ti.i32, 1), steps: ti.i32):
    for i in range(data.shape[0]):
        value = data[i]
        previous = 3
        for j in range(steps):
            term = i + j
            if (i + j) % 2 == 0:
                term = value + j
                previous = term - i
            value += term + previous
        data[i] = value
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(source))
    module = importlib.import_module("loop_slots")
    output = tmp_path / "library"
    try:
        ti.aot.export_package(module, output, arch=ti.vulkan, artifact_format="unified-bc-library")
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            data = runtime.ndarray("i32", (9,))
            for steps in (0, 1, 5):
                expected = np.arange(-4, 5, dtype=np.int32)
                data.write(expected.tobytes())
                for i, value in enumerate(expected):
                    previous = 3
                    for j in range(steps):
                        term = i + j
                        if (i + j) % 2 == 0:
                            term = value + j
                            previous = term - i
                        value += term + previous
                    expected[i] = value
                package.host.update(data, steps)
                np.testing.assert_array_equal(np.frombuffer(data.read(), np.int32), expected)
    finally:
        sys.modules.pop(module.__name__, None)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_unified_preserves_quarter_turn_rounding_for_prepare(tmp_path, monkeypatch):
    import numpy as np
    from taichi_forge_runtime.aot import load_package

    src = tmp_path / "source"
    src.mkdir()
    path = src / "portable_rotation.py"
    path.write_text("""import taichi_forge as ti
@ti.func
def normalized(q):
    length = ti.sqrt(q.dot(q))
    unit = ti.Vector([1., 0., 0., 0.])
    if length >= 1e-8:
        unit = q / length
    return unit

@ti.kernel
def rotate(quaternions: ti.types.ndarray(ti.f32, 2), matrices: ti.types.ndarray(ti.f32, 3)):
    for i in range(quaternions.shape[0]):
        q = normalized(ti.Vector([quaternions[i, j] for j in ti.static(range(4))]))
        w, x, y, z = q
        rotation = ti.Matrix([
            [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
            [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
            [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
        ])
        for row, col in ti.static(ti.ndrange(3, 3)):
            matrices[i, row, col] = rotation[row, col]
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(src))
    module = importlib.import_module(path.stem)
    output = tmp_path / "library"
    try:
        ti.aot.export_package(module, output, arch=[ti.vulkan], artifact_format="unified-bc-library")
        half = np.float32(np.sqrt(0.5))
        rotations = np.array([[half, 0, 0, half], [half, 0, 0, -half]], dtype=np.float32)
        source = ti.ndarray(ti.f32, rotations.shape)
        source.from_numpy(rotations)
        dest = ti.ndarray(ti.f32, (2, 3, 3))
        module.rotate(source, dest)
        expected = dest.to_numpy()
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            data = runtime.ndarray("f32", rotations.shape)
            data.write(rotations.tobytes())
            result = runtime.ndarray("f32", expected.shape)
            package.host.rotate(data, result)
            actual = np.frombuffer(result.read(), np.float32).reshape(expected.shape)
            # Near zero, the change in contraction caused by producer-side
            # expression sharing was large in ULPs despite a tiny absolute delta.
            np.testing.assert_array_max_ulp(actual, expected, maxulp=1)
    finally:
        sys.modules.pop(path.stem, None)


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_unified_sampled_image_keeps_numeric_options_for_prepare(tmp_path, monkeypatch):
    import numpy as np
    from taichi_forge_runtime.aot import load_package
    from taichi_forge_runtime.aot._unified_library import select_manifest

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    (src / "portable_sampler.py").write_text("""import taichi_forge as ti
@ti.data_oriented
class Sampler:
    def __init__(self, bright):
        self.bright = bright
        scope = ti.experimental.ResourceScope(self)
        scope.static("bright", choices=(False, True), kernel_only=True)
    @ti.kernel
    def read(self, image: ti.types.texture(2), out: ti.types.ndarray(ti.f32, 1)):
        for i in range(4):
            value = image.fetch(ti.Vector([0, 0]), 0).x
            if ti.static(self.bright):
                value *= 2.0
            out[i] = value
""", encoding="utf8")
    output = tmp_path / "library"
    document = ti.aot.export_package(importlib.import_module("portable_sampler"), output,
                                     arch=["cpu", "cuda", "vulkan"], source_root=src,
                                     artifact_format="unified-bc-library")
    manifest = select_manifest(document, "vulkan")
    assert len(manifest["entries"]) == 1
    entry = next(iter(manifest["entries"].values()))
    assert any(capture.get("prepare_static") for capture in entry["captures"])
    with zipfile.ZipFile(output / "code.tcm") as archive:
        assert len(json.loads(archive.read("unified_llvm.json"))["entries"]) == 1
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
        pixels = runtime.ndarray("f32", (2, 2))
        pixels.write(np.full((2, 2), 3, np.float32))
        image = runtime.native_resource("image", "sampled", parameters=dict(shape=(2, 2), format="r32f",
                                        filter="nearest"), bindings=dict(pixels=pixels))
        result = runtime.ndarray("f32", (4,))
        for bright in (False, True):
            sampler = package.host.Sampler(bright)
            for _ in range(2):
                sampler.read(image, result)
                np.testing.assert_array_equal(np.frombuffer(result.read(), np.float32), [6 if bright else 3] * 4)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_grouped_unified_roots_verify_the_requested_lane(tmp_path):
    import pytest
    from taichi_forge.aot._unified_unit_blocks import block_name, stripe_units
    from taichi_forge_runtime.aot import Runtime

    @ti.kernel
    def first() -> ti.i32:
        return 11

    @ti.kernel
    def second() -> ti.i32:
        return 29

    builder = ti.aot.Module(artifact_format="unified-bc-library")
    builder.add_kernel(first)
    builder.add_kernel(second)
    direct = tmp_path / "direct.tcm"
    builder.archive(str(direct))
    damaged = tmp_path / "damaged.tcm"
    with zipfile.ZipFile(direct) as source, zipfile.ZipFile(damaged, "w") as target:
        entries = {row["key"]: row["value"] for row in json.loads(source.read("unified_llvm.json"))}
        units = [source.read("code_units/" + entries[name] + ".bc") for name in ("first", "second")]
        group = [(entries[name], len(unit)) for name, unit in zip(("first", "second"), units)]
        units[1] = units[1][:-1] + bytes([units[1][-1] ^ 1])
        target.writestr(block_name(group), stripe_units(units))
        members = {}
        for name in source.namelist():
            if name == "unified_llvm.json" or name.startswith("code_units/"):
                continue
            data = source.read(name)
            physical = "records/" + hashlib.sha256(data).hexdigest()
            if physical not in target.NameToInfo:
                target.writestr(physical, data)
            members[name] = physical
        target.writestr("unified_llvm.json", json.dumps(dict(version=3, entries=entries,
                                                              members=members, unit_blocks=[group])))
    ti.reset()
    with Runtime("cpu") as runtime, runtime.load_module(damaged) as module:
        assert module.kernel("first").bind().run() == 11
        with pytest.raises(RuntimeError, match="Changed unified LLVM numerical unit"):
            module.kernel("second")


@pytest.mark.parametrize("siblings", [False, True])
def test_grouped_unified_units_relink_only_changed_blocks(tmp_path, siblings):
    from contextlib import nullcontext
    from random import Random
    from taichi_forge.aot._unified_package import _CompressedMembers, _write_member, _write_units
    from taichi_forge.aot._unified_unit_blocks import BLOCK_LIMIT, block_name, unpack_units

    # Several non-identical variants share incompressible bytes with their siblings.
    common = Random(13).randbytes(3000 if siblings else 8100)
    bodies = {str(i): b"BC\xc0\xde" + common + bytes([i]) * (100 + i) for i in range(8)}
    bodies["large"] = b"BC\xc0\xde" + bytes(BLOCK_LIMIT)
    manifest = {"entries": {name: {"definition": "fixture.variant"} for name in bodies}}
    if siblings:
        for i in range(8):
            manifest["entries"][str(i)]["definition"] = f"fixture.owner{i // 4}.step{i}"

    def link(name, baseline_path=None, changed=()):
        path = tmp_path / name
        roots = {key: hashlib.sha256(body).hexdigest() for key, body in bodies.items()}
        with (tmp_path / "units.bin").open("wb") as stream, (tmp_path / "units.index").open("w") as index:
            for key, body in bodies.items():
                if baseline_path and key not in changed:
                    index.write(f"{roots[key]} baseline\n")
                else:
                    index.write(f"{roots[key]} {stream.tell()} {len(body)}\n")
                    stream.write(body)
        prior = zipfile.ZipFile(baseline_path) if baseline_path else nullcontext(None)
        with prior as source, zipfile.ZipFile(path, "w") as target:
            baseline = _CompressedMembers(source)
            if source:
                read_unit = baseline.read_unit

                def read_edited_group(digest):
                    # The second group's compressed ZIP record can transfer verbatim.
                    assert digest not in {roots[str(i)] for i in range(4, 8)}
                    return read_unit(digest)

                baseline.read_unit = read_edited_group
            groups = _write_units(target, tmp_path, baseline, roots, manifest)
            assert len(groups) == 2
            _write_member(target, "unified_llvm.json", json.dumps(dict(version=3, unit_blocks=groups)).encode())
        with zipfile.ZipFile(path) as archive:
            decoded = {roots["large"]: archive.read("code_units/" + roots["large"] + ".bc")}
            for group in groups:
                decoded.update(unpack_units(group, archive.read(block_name(group))))
        assert all(decoded[roots[key]] == body for key, body in bodies.items())
        return path

    seed = link("initial.tcm")
    bodies["0"] = bodies["0"][:-1] + b"x"
    assert link("incremental.tcm", seed, {"0"}).read_bytes() == link("clean.tcm").read_bytes()


def test_small_unit_blocks_keep_insertions_local_and_aliases_unique():
    from taichi_forge.aot._unified_unit_blocks import SIBLING_LIMIT, block_candidates

    entries, roots, sizes = {}, {}, {}

    def add(name, unit, size=1700):
        entries[name] = {"definition": name}
        roots[name] = unit
        sizes[unit] = size

    def groups():
        return set(block_candidates(entries, roots, sizes))

    for i in range(64):
        add(f"sim.solver.step{i}", str(i))
    add("sim.solver.huge", "large", SIBLING_LIMIT + 1)
    add("sim.other.alias", "0")
    add("sim.other.only", "other")
    before = groups()
    lanes = [key for group in before for key, _ in group]
    assert len(set(lanes)) == len(lanes)
    assert "large" not in lanes
    assert (("0", 1700), ("other", 1700)) in before
    assert len(before) > 2 and all(2 <= len(group) <= 4 for group in before)
    # A new early name must not shift all later groups. Neither symbol
    # traversal order nor changes to a body determine the partition.
    add("sim.solver.advance", "new")
    after = groups()
    assert len(before - after) <= 1
    entries = dict(reversed(entries.items()))
    assert groups() == after
    add("sim.solver.step5", "revised", 1600)
    assert len(after - groups()) <= 1


def test_damaged_baseline_recovers_only_requested_intact_roots(tmp_path):
    import os
    from contextlib import ExitStack
    from taichi_forge.aot._unified_package import _packed_root_recovery
    from taichi_forge.aot._unified_unit_blocks import block_name, stripe_units

    units = [b"BC\xc0\xde" + bytes([n]) * 1400 for n in range(5)]
    rows = [(hashlib.sha256(raw).hexdigest(), len(raw)) for raw in units]
    groups = [rows[:2], rows[2:]]
    damaged = tmp_path / "old.tcm"
    with zipfile.ZipFile(damaged, "w") as archive:
        archive.writestr("unified_llvm.json", json.dumps(dict(version=3, unit_blocks=groups)))
        # First block gone, second block still has valid ZIP size and CRC.
        archive.writestr(block_name(groups[1]), stripe_units([units[2], units[3][:-1] + b"x", units[4]]))
    (tmp_path / "baseline-path").write_bytes(os.fsencode(damaged))
    with ExitStack() as files:
        recover = _packed_root_recovery(tmp_path, files)
        for number in (0, 3, 2):
            recover(json.dumps(dict(unit=rows[number][0])))
    saved = tmp_path / "relinked"
    assert {path.name: path.read_bytes() for path in saved.iterdir()} == {rows[2][0]: units[2]}
    assert not (tmp_path / "baseline-members.index").exists()


def test_slice_cache_restores_packed_units_without_authorizing_archive_reuse(tmp_path):
    from types import SimpleNamespace
    from taichi_forge.aot._unified_package import _record_leaf_cache, _restore_leaf_cache, _reuse_archive
    from taichi_forge.aot._unified_unit_blocks import block_name, stripe_units

    directory = tmp_path / "build"
    bodies = directory / "bodies"
    bodies.mkdir(parents=True)
    for name in ("helpers.tcb", "roots.tcb"):
        (bodies / name).write_bytes(name.encode("ascii"))
    stats = dict(version=3, context="producer", link_inputs=None)
    (directory / "portable-statistics.json").write_text(json.dumps(stats), encoding="utf8")
    (directory / "portable-declarations.json").write_text("{}", encoding="utf8")
    output = tmp_path / "slice"
    output.mkdir()
    units = (b"first", b"second")
    group = tuple((hashlib.sha256(unit).hexdigest(), len(unit)) for unit in units)
    with zipfile.ZipFile(output / "code.tcm", "w") as archive:
        archive.writestr(block_name(group), stripe_units(units))
        archive.writestr("unified_llvm.json", json.dumps(dict(version=3, unit_blocks=[group])))
    digest = hashlib.sha256((output / "code.tcm").read_bytes()).hexdigest()
    cache = tmp_path / "cache"
    _record_leaf_cache(cache, directory, output, digest)
    replay = tmp_path / "replay"
    replay.mkdir()
    previous = _restore_leaf_cache(cache / "unified", replay, SimpleNamespace(object_context="producer"))
    assert previous["tcm_sha256"] == digest and "link" not in previous
    members = (replay / "bodies/baseline-members.index").read_text(encoding="ascii").splitlines()
    assert set(members) == {"code_units/" + key + ".bc" for key, _ in group}
    assert not _reuse_archive(previous, ["other"], replay / "baseline.tcm", replay / "code.tcm")


def test_unified_incremental_cache_keys_follow_compiler_stages(tmp_path, monkeypatch):
    import taichi_forge_runtime
    from taichi_forge.aot._package_export.compilation.build_cache import PackageBuildCache
    from taichi_forge.aot._unified_package import _restore_leaf_cache

    # Exercise source hashing on private compiler trees without modifying an
    # installed producer. The native runtime and the shim are the loaded ones.
    ti.init(arch=ti.cpu, enable_fallback=False)
    for module in (ti, taichi_forge_runtime):
        root = tmp_path / module.__name__
        (root / "aot").mkdir(parents=True)
        monkeypatch.setattr(module, "__file__", str(root / "__init__.py"))
    sources = tmp_path / ti.__name__ / "aot"
    projection = sources / "_package_export/resources/declarations.py"
    projection.parent.mkdir(parents=True)
    frontend = sources / "_component.py"
    projection.write_text("projection = 1", encoding="utf8")
    frontend.write_text("lowering = 1", encoding="utf8")
    helper = sources.parent / "helper.py"
    helper_body = "import taichi_forge as ti\n@ti.func\ndef scale(x): return x * 2\n"
    helper.write_text(helper_body, encoding="utf8")
    try:
        def keys():
            cache = PackageBuildCache(tmp_path / "declarations", [], {}, (), (), "unified-bc-library")
            assert cache.object_context and cache.native_context
            return cache

        first = keys()
        frontend.write_text("# explanation\nlowering = 1", encoding="utf8")
        assert keys().object_context == first.object_context
        helper.write_text(helper_body.replace("* 2", "* 5"), encoding="utf8")
        assert keys().object_context == first.object_context
        helper.write_text(helper_body.replace("scale(x)", "scale(x, y)"), encoding="utf8")
        assert keys().object_context != first.object_context
        helper.write_text(helper_body + "def host(x): return x\n", encoding="utf8")
        assert keys().object_context != first.object_context
        helper.write_text(helper_body, encoding="utf8")
        projection.write_text("projection = 2", encoding="utf8")
        projected = keys()
        assert projected.object_context == first.object_context
        frontend.write_text("lowering = 2", encoding="utf8")
        captured = keys()
        assert captured.object_context != first.object_context
        assert captured.native_context == first.native_context

        with zipfile.ZipFile(tmp_path / "code.tcm", "w") as archive:
            archive.writestr("unit", b"body")
        catalog = b"catalog"
        digest = hashlib.sha256(catalog).hexdigest()
        (tmp_path / (digest + ".tcb")).write_bytes(catalog)
        receipt = dict(version=3, context=first.object_context, native_context=first.native_context,
                       output=str(tmp_path), catalog=digest)
        (tmp_path / "latest.json").write_text(json.dumps(receipt), encoding="utf8")
        work = tmp_path / "recapture"
        work.mkdir()
        assert _restore_leaf_cache(tmp_path, work, captured) is None
        assert (work / "bodies/roots.tcb").read_bytes() == catalog

        # Older receipts only establish compatibility for the original producer.
        del receipt["native_context"]
        (tmp_path / "latest.json").write_text(json.dumps(receipt), encoding="utf8")
        work = tmp_path / "legacy"
        work.mkdir()
        assert _restore_leaf_cache(tmp_path, work, captured) is None
        assert not (work / "bodies").exists()
        assert _restore_leaf_cache(tmp_path, work, first) == receipt
    finally:
        ti.reset()


def _use_producer_cache_only(monkeypatch):
    # Exercise producer recovery even when a source-export receipt could
    # satisfy the request before the producer opens its declaration cache.
    from taichi_forge_build import FrozenBuildCache

    monkeypatch.setattr(FrozenBuildCache, "_for_source_export", staticmethod(lambda directory, source_root: None))


@pytest.mark.parametrize("producer_only", [False, True], ids=["directory", "producer"])
def test_unified_tensor_constructor_helper_keeps_typed_returns(tmp_path, monkeypatch, producer_only):
    import re
    from taichi_forge.aot._unified_package import _CompressedMembers
    from taichi_forge_runtime.aot import load_package

    folder = tmp_path / "source"
    folder.mkdir()
    monkeypatch.syspath_prepend(str(folder))
    if producer_only:
        _use_producer_cache_only(monkeypatch)
    path = folder / "tensor_result_types.py"
    source = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.func
        def expand(x):
            d = x[0] - x[1]
            return ti.Matrix([[x[0], d], [d, x[1]]])
        @ti.func
        def truncate(x):
            return ti.Vector([x], dt=ti.i32)
        @ti.kernel
        def narrow(x: ti.types.vector(2, ti.f32)) -> ti.f32:
            result = 0.0
            for i in range(1):
                result = expand(x)[i, 1]
            return result
        @ti.kernel
        def wide(x: ti.types.vector(2, ti.f64)) -> ti.f64:
            result = ti.cast(0, ti.f64)
            for i in range(1):
                result = expand(x)[i, 1]
            return result
        @ti.kernel
        def integral(x: ti.f32) -> ti.i32:
            result = 0
            for i in range(1):
                result = truncate(x)[i]
            return result
        """)
    old_bodies = None
    try:
        for label, text, increment in (("original", source, 0),
                                       ("edited", source.replace("d = x[0]", "d = 1 + x[0]"), 1)):
            path.write_text(text, encoding="utf8")
            output = tmp_path / label
            ti.aot.export_package(importlib.import_module(path.stem), output, arch=[ti.cpu], source_root=folder,
                                  artifact_format="unified-bc-library", build_cache=tmp_path / "cache")
            sys.modules.pop(path.stem)
            with zipfile.ZipFile(output / "code.tcm") as archive:
                units = _CompressedMembers(archive)
                roots = json.loads(archive.read("unified_llvm.json"))["entries"]
                bodies = {bytes(units.read_unit(key)) for key in roots.values()}
                refs = rb"forge\.fn\.[0-9a-f]{64}"
                assert len(bodies) == 3 and all(re.search(refs, body) for body in bodies)
                if old_bodies is not None and not producer_only:
                    # The local edit replaces both typed implementations in
                    # place. The same three caller units must execute new math.
                    stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
                    assert stats["standalone_value_functions"] == [path.stem + ".expand"]
                    assert stats["value_function_emissions"] == 2
                    assert stats["unified_root_emissions"] == 0
                    assert bodies == old_bodies
                elif old_bodies is not None:
                    # Both expand callers only change their callee reference.
                    # The third caller and its integral helper stay reusable.
                    assert len(bodies & old_bodies) == 1
                    assert sorted(re.sub(refs, b"callee", b) for b in bodies) == sorted(
                        re.sub(refs, b"callee", b) for b in old_bodies)
                old_bodies = bodies
            ti.init(arch=ti.cpu, enable_fallback=False)
            with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as pkg:
                assert pkg.host.narrow([3.5, 0.25]) == increment + 3.25
                assert pkg.host.wide([1.0 + 2.0**-40, 1.0]) == increment + 2.0**-40
                assert pkg.host.integral(-2.75) == -2
            ti.reset()
    finally:
        sys.modules.pop(path.stem, None)
        ti.reset()


@pytest.mark.parametrize("producer_only", [False, True], ids=["directory", "producer"])
def test_unified_formula_edit_relinks_callers_and_separates_equal_helpers(tmp_path, monkeypatch, producer_only):
    from taichi_forge_runtime.aot import load_package

    if producer_only:
        _use_producer_cache_only(monkeypatch)
    folder = tmp_path / "src"
    folder.mkdir()
    monkeypatch.syspath_prepend(str(folder))
    path = folder / "formula_edit.py"
    original = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.func
        def edited(x):
            return ti.Vector([x[0] + 2])
        @ti.func
        def twin(x):
            return ti.Vector([x[0] + 2])
        @ti.kernel
        def first(x: ti.types.vector(1, ti.i32)) -> ti.i32:
            y = 0
            for i in range(1):
                y = edited(x)[i]
            return y
        @ti.kernel
        def other(x: ti.types.vector(1, ti.i32)) -> ti.i32:
            y = 0
            for i in range(1):
                y = 3 * edited(x)[i]
            return y
        @ti.kernel
        def together(x: ti.types.vector(1, ti.i32)) -> ti.i32:
            y = 0
            for i in range(1):
                y = edited(x)[i] - twin(x)[i]
            return y
        @ti.data_oriented
        class Model:
            def __init__(self, offset: int):
                self.offset = offset
                scope = ti.experimental.ResourceScope(self)
                scope.static("offset", choices=(1, 3))
            @ti.kernel
            def shifted(self, x: ti.types.vector(1, ti.i32)) -> ti.i32:
                y = 0
                for i in range(1):
                    y = edited(x)[i] + ti.static(self.offset)
                return y
        """)
    edited = original.replace("return ti.Vector([x[0] + 2])",
                              "result = 19 + x[0]\n    return ti.Vector([result])", 1)
    for label, source, cache in (("old", original, "cache"), ("recaptured", original, "cache"),
                                 ("hot", edited, "cache"), ("warm", edited, "cache"),
                                 ("fresh", edited, "fresh-cache"), ("reverted", original, "cache")):
        if not producer_only and label in ("recaptured", "fresh"):
            continue
        if label == "recaptured":
            # A frontend rebaseline can retain native roots while rebuilding all capture receipts.
            (tmp_path / cache / "portable/declarations/latest.json").unlink()
        path.write_text(source, encoding="utf8")
        try:
            ti.aot.export_package(importlib.import_module(path.stem), tmp_path / label, arch=[ti.cpu],
                                  artifact_format="unified-bc-library", source_root=folder, build_cache=tmp_path / cache)
        finally:
            sys.modules.pop(path.stem, None)
        if not producer_only:
            continue
        if label == "recaptured":
            stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
            assert stats["unified_capture_restores"] == 0
            assert stats["unified_root_reuses"] >= 5
        if label in ("hot", "reverted"):
            stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
            assert stats["helper_caller_relinks"] == 3
            assert stats["entry_projection_reuses"] >= 3
            assert stats["unified_root_emissions"] == 2  # First typed compile and the caller of both helpers.
            assert stats["entry_family_reuses"] == 1
        if label == "warm":
            stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
            assert stats["entry_family_reuses"] == 1 and stats["unified_root_emissions"] == 0

    def contents(root):
        return {file.relative_to(root): file.read_bytes() for file in root.rglob("*") if file.is_file()}

    assert contents(tmp_path / "hot") == contents(tmp_path / "warm")
    if producer_only:
        assert contents(tmp_path / "hot") == contents(tmp_path / "fresh")
        assert contents(tmp_path / "reverted") == contents(tmp_path / "recaptured") == contents(tmp_path / "old")
    ti.init(arch=ti.cpu, enable_fallback=False)
    try:
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "reverted") as pkg:
            assert pkg.host.first([5]) == 7
            assert pkg.host.together([5]) == 0
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "hot") as pkg:
            assert pkg.host.first([5]) == 24
            assert pkg.host.other([5]) == 72
            assert pkg.host.together([5]) == 17
            assert [pkg.host.Model(n).shifted([5]) for n in (1, 3)] == [25, 27]
    finally:
        ti.reset()


def test_standard_unified_recipe_tracks_declared_external_inputs(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache

    source = tmp_path / "src"
    source.mkdir()
    config = tmp_path / "config.json"
    config.write_text("{}")
    plugin = tmp_path / "compiler-plugin"
    plugin.mkdir()
    cache = tmp_path / "producer"
    monkeypatch.delenv("PYTHONPATH", raising=False)
    recipe = FrozenBuildCache.for_unified(cache, source, inputs=[config], toolchain=[str(plugin)])
    assert recipe.kernel_root == source.resolve()
    assert recipe.producer_cache == cache.resolve()
    assert config.resolve() in recipe.inputs
    assert plugin.resolve() in recipe.toolchain
    assert FrozenBuildCache.for_unified(source / "cache", source) is None
    assert FrozenBuildCache.for_unified(plugin / "cache", source, toolchain=[plugin]) is None
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert FrozenBuildCache.for_unified(cache, source) is None


def test_standard_unified_recipe_tracks_site_path_inputs(tmp_path, monkeypatch):
    import os
    import site

    from taichi_forge_build import FrozenBuildCache

    source = tmp_path / "src"
    vendor = tmp_path / "vendor"
    installed = tmp_path / "env/site-packages"
    for path in (source, vendor, installed):
        path.mkdir(parents=True)
    archive = tmp_path / "plugin.zip"
    archive.touch()
    interpreter_archive = tmp_path / f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    interpreter_archive.touch()
    # site adds both relative directories and archives. An executable line
    # belongs to interpreter startup and must only run once.
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(sys, "path", [*sys.path, str(interpreter_archive)])
    monkeypatch.setattr(sys, "_forge_pth_runs", 0, raising=False)
    (installed / "plugin.pth").write_text(
        "import sys; sys._forge_pth_runs += 1\n"
        + "\n".join(os.path.relpath(p, installed) for p in (vendor, archive, source))
        + "\nmissing\n", encoding="ascii")
    site.addsitedir(str(installed))
    recipe = FrozenBuildCache.for_unified(tmp_path / "cache", source)
    assert {vendor, archive, installed, interpreter_archive} <= set(recipe.toolchain)
    assert source in recipe.inputs and source not in recipe.toolchain
    assert installed / "missing" not in recipe.toolchain
    assert FrozenBuildCache.for_unified(vendor / "cache", source) is None
    assert sys._forge_pth_runs == 1


@pytest.mark.parametrize("outlined_baseline", [False, True])
def test_new_kernel_publishes_first_use_of_value_helper(tmp_path, monkeypatch, outlined_baseline):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "first_use.py"
    initial = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.func
        def advance(x: ti.i32) -> ti.i32:
            return x + 3
        @ti.func
        def scale(x: ti.i32) -> ti.i32:
            return x * 2
        @ti.kernel
        def existing(x: ti.i32) -> ti.i32:
            return x + 1
        """)
    if outlined_baseline:
        initial = initial.replace("return x + 1", "return advance(x)")
    added = initial + "@ti.kernel\ndef added(x: ti.i32) -> ti.i32:\n    return scale(x)\n"
    for label, source, expected in (("seed", initial, None), ("insert", added, 10),
                                    ("edit", added.replace("x * 2", "x * 4"), 20)):
        path.write_text(source, encoding="utf8")
        sys.modules.pop(path.stem, None)
        cache = tmp_path / "cache"
        frozen = FrozenBuildCache(cache / "receipt", inputs=[src], toolchain=[], settings="first-use",
                                  unified_library=(src, cache))
        output = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(path.stem), output, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=frozen)
        finally:
            sys.modules.pop(path.stem, None)
        state = json.loads((cache / "unified/latest.json").read_bytes())
        with zipfile.ZipFile(output / "code.tcm") as archive:
            index = json.loads(archive.read("unified_llvm.json"))
        if label == "seed":
            assert (index["version"] == 5) == outlined_baseline
        elif label == "insert":
            assert state["produce"]["rebuilt_kernel"] == "first_use.added"
            assert "first_use.scale" in state["value_types"]
            inserted_roots = index["entries"]
        else:
            assert state["produce"]["standalone_value_functions"] == ["first_use.scale"]
            assert state["produce"]["value_function_emissions"] == 1
            assert state["produce"]["helper_caller_relinks"] == 0
            assert state["produce"]["unified_root_emissions"] == 0
            assert index["entries"] == inserted_roots
        with Runtime("cpu") as rt, load_package(rt, output) as pkg:
            assert pkg.host.existing(5) == (8 if outlined_baseline else 6)
            if expected is not None:
                assert pkg.host.added(5) == expected


def test_frozen_independent_kernel_insertions_follow_names(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    name = "kernel_insertions"
    path = src / (name + ".py")
    index = tmp_path / "index"

    def build(label, order, *, cold=False):
        path.write_text("import taichi_forge as ti\n" + "".join(
            f"@ti.kernel\ndef {k}(x: ti.i32) -> ti.i32:\n    return x + {v}\n" for k, v in order))
        sys.modules.pop(name, None)
        cache = index if not cold else tmp_path / "reference-index"
        frozen = FrozenBuildCache(cache / "frozen", inputs=[src], toolchain=[], settings="insert",
                                  unified_library=(src, cache))
        destination = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(name), destination, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=frozen)
        finally:
            sys.modules.pop(name, None)
        with zipfile.ZipFile(destination / "code.tcm") as archive:
            library = json.loads(archive.read("unified_llvm.json"))
        with Runtime("cpu") as rt, load_package(rt, destination) as pkg:
            assert [getattr(pkg.module(name), k)(10) for k, _ in order] == [10 + v for _, v in order]
        return destination, library, json.loads((cache / "unified/latest.json").read_bytes())["produce"]

    a, b, c = ("first", 1), ("second", 2), ("third", 3)
    _, seed, _ = build("seed", [a, b])
    inserted, linked, report = build("insert", [b, c, a])
    assert report["rebuilt_kernel"] == name + ".third" and report["unified_root_emissions"] == 1
    assert seed["entries"].items() <= linked["entries"].items()
    reordered, _, report = build("rotate", [a, c, b])
    assert report["unified_root_emissions"] == 0 and report["compiled_definitions"] == []
    assert (reordered / "code.tcm").read_bytes() == (inserted / "code.tcm").read_bytes()
    changed, _, report = build("update", [a, ("third", 4), b])
    assert report["rebuilt_kernel"] == name + ".third"
    reference, _, _ = build("reference", [a, ("third", 4), b], cold=True)
    assert (changed / "code.tcm").read_bytes() == (reference / "code.tcm").read_bytes()
    assert (changed / "host" / path.name).read_bytes() == (reference / "host" / path.name).read_bytes()


def test_independent_kernel_ignores_unrelated_storage_accessors():
    from types import SimpleNamespace
    from taichi_forge_build._kernel_update import _independent

    name, symbol = "mod.offset", "definition_offset"
    view = SimpleNamespace(manifest={"entries": {symbol: {"definition": name, "definitions": [name], "captures": []}},
                                     "entry_families": {}}, index={"members": {}})
    deps = {"imports": {symbol: []}, "users": {}, "missing": {}}
    accessors = {"storage_key": {"native": "{}", "digest": "unused-in-entry-link"}}
    assert _independent(view, deps, (), accessors) == {}
    assert _independent(view, deps, [name], accessors) == {name: symbol}
    deps["imports"].clear()
    with pytest.raises(ValueError, match="independently captured"):
        _independent(view, deps, [name], accessors)


def test_unused_helper_edit_then_first_caller(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    name = "unused_helper_example"
    path = src / (name + ".py")
    index = tmp_path / "index"

    def build(label, factor, caller=False, *, reference=False):
        code = f"import taichi_forge as ti\n@ti.func\ndef scale(x):\n    return x * {factor}\n"
        code += "@ti.kernel\ndef active(x: ti.i32) -> ti.i32:\n    return x + 1\n"
        if caller:
            code += "@ti.kernel\ndef apply(x: ti.i32) -> ti.i32:\n    return scale(x)\n"
        path.write_text(code)
        cache = tmp_path / "reference-index" if reference else index
        frozen = FrozenBuildCache(cache / "frozen", inputs=[src], toolchain=[], settings="helper",
                                  unified_library=(src, cache))
        destination = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(name), destination, arch=[ti.cpu], source_root=src,
                                  artifact_format="unified-bc-library", build_cache=frozen)
        finally:
            sys.modules.pop(name, None)
        with Runtime("cpu") as rt, load_package(rt, destination) as pkg:
            assert pkg.module(name).active(7) == 8
            if caller:
                assert pkg.module(name).apply(7) == 7 * factor
        return destination, json.loads((cache / "unified/latest.json").read_bytes())["produce"]

    initial, _ = build("initial", 2)
    changed, report = build("changed", 3)
    assert report["compiled_definitions"] == [] and report["unified_root_emissions"] == 0
    assert (changed / "code.tcm").read_bytes() == (initial / "code.tcm").read_bytes()
    used, report = build("used", 3, caller=True)
    assert report["unified_root_emissions"] == 1
    reference, _ = build("reference", 3, caller=True, reference=True)
    assert (used / "code.tcm").read_bytes() == (reference / "code.tcm").read_bytes()


def test_unused_helper_requires_complete_device_and_host_evidence(tmp_path):
    from taichi_forge_build._helper_relink import unreferenced_helpers, unused_helper

    src = tmp_path / "src"
    src.mkdir()
    (tmp_path / "host").mkdir()
    (tmp_path / "host/mathlib.py").write_text("__all__ = ['scale']")
    (src / "mathlib.py").write_text("import taichi_forge as ti\n@ti.func\ndef scale(x):\n    return 3*x\n")
    (src / "consumer.py").write_text("from mathlib import another")
    modules = {"mathlib": {}, "consumer": {}}
    imports = dict(missing_modules={m: {"path": m + ".py"} for m in modules}, wildcard_import_sites=[],
                   import_edges=[dict(importer="consumer", module="mathlib", kind="from")])
    manifest = dict(sources=modules, files={"host/mathlib.py": ""}, entries={}, closure_entries={}, dependencies=imports)
    deps = dict(uncaptured_imports=[], unreplayable_callables=[], users={}, rejected={})
    name = "mathlib.scale"

    def unused(**changes):
        return unused_helper(manifest, {**deps, **changes}, name, src, tmp_path)

    assert unused()
    assert not unused(rejected={name: ["failed configuration"]})
    assert not unused(unreplayable_callables=[name])
    assert not unused(uncaptured_imports=["unmapped native dependency"])
    # A previously inlined call can survive in an old entry without a typed route.
    entry = dict(definitions=["consumer.run"], dependencies={"functions": [["scale", ["mathlib", "scale"]]]})
    assert unreferenced_helpers(dict(manifest, entries={"run": entry}), deps, {name, "mathlib.other"}) == {"mathlib.other"}
    observed = dict(deps, users={name: ["run"]})
    previous = dict(manifest, entries={"run": entry})
    assert unreferenced_helpers(previous, observed, {name}, replaced={"run"}) == {name}
    for blocked in (dict(users={name: ["run", "other"]}), dict(rejected={name: ["failed"]}),
                    dict(unreplayable_callables=[name]), dict(uncaptured_imports=["opaque"])):
        assert not unreferenced_helpers(previous, {**observed, **blocked}, {name}, replaced={"run"})
    assert not unreferenced_helpers(dict(manifest, entries={"run": entry, "inlined": entry}),
                                    observed, {name}, replaced={"run"})
    (src / "consumer.py").write_text("from mathlib import scale as graph_callback")
    assert not unused()
    (src / "consumer.py").write_text("import mathlib as lib")
    imports["import_edges"][0]["kind"] = "import"
    assert not unused()


def test_frozen_host_switches_published_kernel_calls(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    kernels = src / "routing_kernels.py"
    adapter = src / "routing_script.py"
    functions = """import taichi_forge as ti
@ti.kernel
def forward(x: ti.i32) -> ti.i32:
    return x + 1
@ti.kernel
def backward(x: ti.i32) -> ti.i32:
    return x - 4
"""
    index = tmp_path / "cache"
    previous_tcm = None
    for label, target, expected in (("seed", "forward", 11), ("switch", "backward", 6), ("restore", "forward", 11)):
        call = f"def step(x):\n    return {target}(x)\n"
        kernels.write_text(functions + call)
        adapter.write_text(f"from routing_kernels import {target} as active\n"
                           f"from routing_kernels import {target}\n"
                           "import routing_kernels as ops\n" + call +
                           f"def qualified(x):\n    return ops.{target}(x)\n"
                           "def via_import(x):\n    return active(x)\n")
        roots = [importlib.import_module(n.stem) for n in (kernels, adapter)]
        cache = FrozenBuildCache(index / "frozen", inputs=[src], toolchain=[], settings="host-routing",
                                 unified_library=(src, index))
        output = tmp_path / label
        try:
            with monkeypatch.context() as scoped:
                if previous_tcm is not None:
                    def no_device_worker(*args, **kwargs):
                        raise AssertionError("Switching ordinary Host calls launched the numerical producer")
                    scoped.setattr(subprocess, "Popen", no_device_worker)
                ti.aot.export_package(roots, output, arch=[ti.cpu], source_root=src,
                                      artifact_format="unified-bc-library", build_cache=cache)
        finally:
            for n in (kernels, adapter):
                sys.modules.pop(n.stem, None)
        current = (output / "code.tcm").read_bytes()
        if previous_tcm is not None:
            assert current == previous_tcm
        previous_tcm = current
        with Runtime("cpu") as rt, load_package(rt, output) as pkg:
            assert pkg.module(kernels.stem).step(10) == pkg.module(adapter.stem).step(10) == expected
            assert pkg.module(adapter.stem).qualified(10) == pkg.module(adapter.stem).via_import(10) == expected


def test_host_dispatch_projection_respects_python_scope(tmp_path):
    import ast

    from taichi_forge_build._host_arguments import projected_kernel_calls

    host = tmp_path / "host"
    host.mkdir()
    bindings = "first = _forge_package_runtime.entry('definition_first')\n"
    bindings += "second = _forge_package_runtime.entry('definition_second')\n"
    for fn in ("def run(first, x):\n    return first(x)\n",
               "def run(x=first(4)):\n    return x\n",
               "def run(x):\n    first = x.callback\n    return first(x)\n"):
        (host / "dispatch.py").write_text(bindings + fn)
        digest = hashlib.sha256(ast.dump(ast.parse(fn)).encode()).hexdigest()
        edited = fn.replace("first(", "second(").encode()
        assert projected_kernel_calls(edited, tmp_path, "dispatch.py", digest) is None


def test_frozen_host_query_dependencies():
    from taichi_forge_build._numerical_slice import HostDeclarationQueries

    def allocate():
        pass

    sources = [("model",)]
    edited = f"{allocate.__module__}.{allocate.__qualname__}"
    work = []

    def run(baseline, current, previous, *, helper=edited, reads_helper=False, field="force"):
        queries = HostDeclarationQueries((baseline, current), helper, sources, previous)
        receivers, guards = {allocate: set()}, {}

        def observe(sources, imported, *, preparation_receivers, preparation_guards, resource_inventory, consulted):
            work.append(resource_inventory or "guards")
            if resource_inventory:
                if reads_helper:
                    consulted.add(allocate)
                return {("model.Body", (field,))}, []
            preparation_receivers[allocate].add(("body", "model.Body"))
            preparation_guards[allocate, "model.Body"] = {"enabled"}
            return {}, []

        assert queries.discover(observe, sources, {}, receivers, guards, None) == ({}, [])
        assert receivers == {allocate: {("body", "model.Body")}}
        assert guards == {(allocate, "model.Body"): {"enabled"}}
        fields, failures = queries.discover(observe, sources, {}, None, None, ("model.Body", "record"))
        assert fields == {("model.Body", (field,))} and not failures
        return json.loads(json.dumps(queries.record))

    record = run("base", "first", None, reads_helper=True)
    assert len(work) == 2
    other = run("first", "second", record, helper="model.rotation")
    assert other["queries"] == record["queries"] and len(work) == 2
    changed = run("second", "third", other, reads_helper=True, field="torque")
    assert len(work) == 3 and work[-1] == ("model.Body", "record")
    run("unrelated baseline", "fourth", changed)
    assert len(work) == 5
    sources.append(("other",))
    run("third", "fourth", changed)
    assert len(work) == 7


def test_unified_helper_value_abi_controls_caller_relocation(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import load_package
    from taichi_forge_build import FrozenBuildCache, _frozen
    from taichi_forge_build._kernel_edits import source_bodies

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "typed_value_edit.py"
    initial = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.real_func
        def amount(x: ti.i64) -> ti.i32:
            return x + 1
        @ti.kernel
        def first(x: ti.i64) -> ti.i64:
            return amount(x)
        @ti.kernel
        def second(x: ti.i64) -> ti.i64:
            return 2 * amount(x)
        """)
    edit = initial.replace("return x + 1", "delta = x * 3\n    return 2 + delta")
    wide = edit.replace("-> ti.i32:", "-> ti.i64:")
    interface, old = source_bodies(initial.encode())
    current, new = source_bodies(edit.encode())
    assert interface == current and old["amount"] != new["amount"]
    for changed in (wide, edit.replace("amount(x: ti.i64)", "amount(x: ti.i32)"),
                    edit.replace("delta = x * 3", "field[0] = x\n    delta = x * 3")):
        assert interface != source_bodies(changed.encode())[0]

    for label, text, cache, expected in (("seed", initial, "cache", 6), ("body", edit, "cache", 17),
                                         ("abi", wide, "cache", 3 * 2**32 + 17),
                                         ("fresh", wide, "fresh-cache", 3 * 2**32 + 17)):
        path.write_text(text, encoding="utf8")
        index = FrozenBuildCache(tmp_path / (cache + "-receipt"), inputs=[src], toolchain=[], settings="value-helper",
                                 unified_library=(src, tmp_path / cache))
        try:
            output = tmp_path / label
            files_only = label in ("body", "fresh")
            with monkeypatch.context() as checks:
                read_digest = _frozen.file_digest
                def read_without_rehashing_tcm(path):
                    assert Path(path) != output / "code.tcm"
                    return read_digest(path)
                checks.setattr(_frozen, "file_digest", read_without_rehashing_tcm)
                if label == "body":
                    read_bytes = Path.read_bytes

                    def read_without_reopening_manifest(file):
                        assert file != output / "package.json"
                        return read_bytes(file)

                    checks.setattr(Path, "read_bytes", read_without_reopening_manifest)
                manifest = ti.aot.export_package(importlib.import_module(path.stem), output, arch=[ti.cpu],
                                                 artifact_format="unified-bc-library", source_root=src,
                                                 build_cache=index, files_only=files_only)
            from taichi_forge_runtime.aot import open_indexed_library

            reader = open_indexed_library(output)
            published = reader.unified_document()
            published["base"]["files"]["catalog.json"] = reader.document["catalog_sha256"]
            published["base"]["files"].update({"objects/" + key + ".json.z": key
                                                for key in reader.document["sections"].values()})
            _, raw = (index.directory / "last-build").read_bytes().split(b"\n", 1)
            recorded = json.loads(raw)["files"]["code.tcm"]
            assert recorded == published["tcm_sha256"] == hashlib.sha256((output / "code.tcm").read_bytes()).hexdigest()
            if files_only:
                assert "entries" not in manifest["base"] and "entries" in published["base"]
                assert manifest["base"]["files"] == published["base"]["files"]
                assert manifest["tcm_sha256"] == published["tcm_sha256"]
                assert manifest["targets"] == published["targets"]
            else:
                assert manifest == published
        finally:
            sys.modules.pop(path.stem, None)
        stats = json.loads((tmp_path / cache / "unified/latest.json").read_bytes())["produce"]
        if label == "body":
            assert stats["rebuilt_helpers"] == [path.stem + ".amount"]
            assert stats["compiled_definitions"] == []
            assert stats["sealed_caller_relinks"] == stats["helper_caller_relinks"] == 0
        if label == "abi":
            assert stats["helper_caller_relinks"] == 0 and stats["unified_root_emissions"] == 2
        ti.init(arch=ti.cpu, enable_fallback=False)
        try:
            with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / label) as pkg:
                assert pkg.host.first(2**32 + 5) == expected
                assert pkg.host.second(2**32 + 5) == 2 * expected
        finally:
            ti.reset()
    for name in ("code.tcm", "package.json"):
        assert (tmp_path / "abi" / name).read_bytes() == (tmp_path / "fresh" / name).read_bytes()


@pytest.mark.parametrize(("frozen", "tuple_result"), [(False, False), (True, False), (True, True)],
                         ids=["producer", "scheduler", "tensor-to-tuple"])
def test_unified_changed_inferred_result_type_recompiles_callers(tmp_path, monkeypatch, frozen, tuple_result):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_build._kernel_edits import source_bodies
    from taichi_forge_runtime.aot import load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "inferred_result.py"
    source = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.func
        def scale(x: ti.types.vector(1, ti.i32)):
            return ti.Vector([x[0] * 2])
        @ti.kernel
        def first(x: ti.types.vector(1, ti.i32)) -> ti.f32:
            result = 0.0
            for i in range(1):
                result = scale(x)[i]
            return result
        @ti.kernel
        def second(x: ti.types.vector(1, ti.i32)) -> ti.f32:
            result = 0.0
            for i in range(1):
                result = 3 * scale(x)[i]
            return result
        """)
    if not frozen:
        _use_producer_cache_only(monkeypatch)
        source = source.replace("def scale(x: ti.types.vector(1, ti.i32)):", "def scale(x):")
    if tuple_result:
        source = source.replace("scale(x)[i]", "scale(x)[0]")
    edited = source.replace("x[0] * 2", "x[0] * 0.5")
    if tuple_result:
        edited = edited.replace("ti.Vector([x[0] * 0.5])", "(x[0] * 0.5, x[0])")
    else:
        assert source_bodies(source.encode())[0] == source_bodies(edited.encode())[0]
    for label, text in (("seed", source), ("same-type", source.replace("x[0] * 2", "x[0] * 11")), ("hot", edited)):
        path.write_text(text, encoding="utf8")
        cache = tmp_path / "cache"
        if frozen:
            cache = FrozenBuildCache(tmp_path / "receipt", inputs=[src], toolchain=[], settings="inferred",
                                     unified_library=(src, cache))
        try:
            ti.aot.export_package(importlib.import_module(path.stem), tmp_path / label, arch=[ti.cpu],
                                  artifact_format="unified-bc-library", source_root=src, build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        if label == "same-type":
            stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
            if frozen:
                assert stats["sealed_caller_relinks"] == stats["helper_caller_relinks"] == 0
                assert stats["compiled_definitions"] == []
            else:
                assert stats["helper_caller_relinks"] == 1
    stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
    if frozen:
        assert stats["rebuilt_helpers"] == [path.stem + ".scale"] and "sealed_caller_relinks" not in stats
        assert set(stats["rebuilt_kernels"]) == {path.stem + ".first", path.stem + ".second"}
    if tuple_result:
        # Both consumers need the new result structure. No other public
        # declaration changed, so check the linked package against a cold one.
        assert set(stats["rebuilt_kernels"]) == {path.stem + ".first", path.stem + ".second"}
        cold = tmp_path / "cold"
        fresh = FrozenBuildCache(tmp_path / "fresh-receipt", inputs=[src], toolchain=[], settings="inferred",
                                 unified_library=(src, tmp_path / "fresh-cache"))
        try:
            ti.aot.export_package(importlib.import_module(path.stem), cold, arch=[ti.cpu],
                                  artifact_format="unified-bc-library", source_root=src, build_cache=fresh)
        finally:
            sys.modules.pop(path.stem, None)

        def contents(root):
            return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

        assert contents(tmp_path / "hot") == contents(cold)
    assert stats["helper_caller_relinks"] == 0 and stats["unified_root_emissions"] == 2
    ti.init(arch=ti.cpu, enable_fallback=False)
    try:
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "hot") as pkg:
            assert (pkg.host.first([5]), pkg.host.second([5])) == (2.5, 7.5)
    finally:
        ti.reset()


def test_unified_reference_edit_preserves_last_valid_build(tmp_path, monkeypatch):
    import numpy as np
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "writeback.py"
    original = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.real_func
        def add(dst: ti.ref(ti.i32), src: ti.ref(ti.i32)):
            dst = dst + 1
            dst = dst + src
        @ti.kernel
        def update(data: ti.types.ndarray(ti.i32, 1), j: ti.i32):
            add(data[0], data[j])
        """)
    receipt = tmp_path / "receipt"

    def export(name, source):
        path.write_text(source, encoding="utf8")
        cache = FrozenBuildCache(receipt, inputs=[src], toolchain=[], settings="writeback",
                                 unified_library=(src, tmp_path / "cache"))
        try:
            ti.aot.export_package(importlib.import_module(path.stem), tmp_path / name, arch=[ti.cpu],
                                  artifact_format="unified-bc-library", source_root=src, build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)

    def verify(name, same, separate):
        with Runtime("cpu") as rt, load_package(rt, tmp_path / name) as pkg:
            data = rt.ndarray("i32", (2,))
            for index, expected in enumerate((same, separate)):
                data.write(np.array([10, 4], np.int32).tobytes())
                pkg.host.update(data, index)
                np.testing.assert_array_equal(np.frombuffer(data.read(), np.int32), [expected, 4])

    export("seed", original)
    published = (receipt / "last-build").read_bytes()
    with pytest.raises(ti.aot.PackageExportError, match="Reference argument 'dst' expects f32, got i32"):
        export("invalid", original.replace("dst: ti.ref(ti.i32)", "dst: ti.ref(ti.f32)") + "\n")
    assert not (tmp_path / "invalid").exists()
    assert (receipt / "last-build").read_bytes() == published
    verify("seed", 22, 15)

    edited = original.replace("dst + 1", "dst + 3")
    export("repaired", edited)
    verify("repaired", 26, 17)
    export("by_value", edited.replace("src: ti.ref(ti.i32)", "src: ti.i32"))
    verify("by_value", 23, 17)


def test_unified_scalar_return_cast_only_rebuilds_users_when_result_type_changes(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "scalar_result.py"
    source = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.func
        def amount(x: ti.i32):
            return x
        @ti.kernel
        def first(x: ti.i32) -> ti.f32:
            return amount(x)
        @ti.kernel
        def second(x: ti.i32) -> ti.f32:
            return 2.0 * amount(x)
        @ti.kernel
        def unrelated(x: ti.i32) -> ti.i32:
            return x + 4
        """)
    for label, expression, expected in (
        ("seed", "x", 7),
        ("cast_to_int", "ti.cast(x * 0.5, ti.i32)", 3),
        ("float_result", "x * 0.5", 3.5),
        ("still_float", "ti.cast(x * 0.25, ti.f32)", 1.75),
        ("int_again", "int(x * 0.5)", 3),
        ("still_int", "int(x + 0.75)", 7),
    ):
        path.write_text(source.replace("return x\n", f"return {expression}\n"), encoding="utf8")
        cache = FrozenBuildCache(tmp_path / "receipt", inputs=[src], toolchain=[], settings="scalar-result",
                                 unified_library=(src, tmp_path / "cache"))
        out = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(path.stem), out, arch=[ti.cpu],
                                  artifact_format="unified-bc-library", source_root=src, build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
        if label in ("cast_to_int", "still_float", "still_int"):
            assert stats["standalone_value_functions"] == ["scalar_result.amount"]
            assert stats["helper_caller_relinks"] == stats["unified_root_emissions"] == 0
        elif label in ("float_result", "int_again"):
            assert set(stats["rebuilt_kernels"]) == {"scalar_result.first", "scalar_result.second"}
            assert stats["unified_root_emissions"] == 2
        ti.init(arch=ti.cpu, enable_fallback=False)
        try:
            with ti.aot.borrow_runtime() as runtime, load_package(runtime, out) as package:
                assert (package.host.first(7), package.host.second(7), package.host.unrelated(7)) == (
                    expected, 2 * expected, 11)
        finally:
            ti.reset()


def test_unified_value_edits_bind_equal_implementations_independently(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import load_package

    # Consumers must leave published files intact even when Python normally
    # writes .pyc files. Otherwise the next edit silently loses caller reuse.
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.setattr(sys, "pycache_prefix", None)
    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "separate_values.py"
    initial = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.real_func
        def left(x: ti.i64) -> ti.i32:
            return x + 1
        @ti.real_func
        def right(x: ti.i64) -> ti.i32:
            return x + 1
        @ti.kernel
        def a(x: ti.i64) -> ti.i64:
            return left(x)
        @ti.kernel
        def b(x: ti.i64) -> ti.i64:
            return right(x)
        """)
    second = initial.replace("return x + 1", "return x + 4", 1).replace(
        "left(x: ti.i64) -> ti.i32", "left(x: (ti.i64)) -> (ti.i32)")
    second = second.replace("return x + 4", "return (\n        x + 4\n    )") + "\n# Module note.\n"
    comment = second.replace("return (", "# Same expression.\n    return (", 1) + "# Another note.\n"
    changed_kernel = comment.replace("return right(x)", "return right(x) + 2")
    third = changed_kernel.replace("x + 4", "x + 7").replace("def right(x: ti.i64) -> ti.i32", "def right(x: ti.i64) -> ti.i64")
    value = 2**32 + 3
    for label, text, expected in (("seed", initial, (4, 4)), ("body", second, (7, 4)),
                                  ("comment", comment, (7, 4)), ("kernel", changed_kernel, (7, 6)), ("mixed", third, (10, value + 3)),
                                  ("again", third.replace("x + 7", "x - 1"), (2, value + 3))):
        path.write_text(text, encoding="utf8")
        sys.modules.pop(path.stem, None)
        cache = FrozenBuildCache(tmp_path / "receipt", inputs=[src], toolchain=[], settings="value-edits",
                                 unified_library=(src, tmp_path / "cache"))
        output = tmp_path / label
        try:
            with monkeypatch.context() as scoped:
                if label == "comment":
                    def unexpected_worker(*args, **kwargs):
                        raise AssertionError("A comment-only edit started a producer process")
                    scoped.setattr("subprocess.Popen", unexpected_worker)
                ti.aot.export_package(importlib.import_module(path.stem), output, arch=[ti.cpu],
                                      artifact_format="unified-bc-library", source_root=src, build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
        if label in ("body", "again"):
            assert stats["compiled_definitions"] == []
        if label == "mixed":
            assert stats["standalone_value_functions"] == ["separate_values.left"]
            assert stats["rebuilt_kernels"] == ["separate_values.b"]
        with zipfile.ZipFile(output / "code.tcm") as archive:
            roots = json.loads(archive.read("unified_llvm.json"))["entries"]
            fixed = {name: archive.read(name) for name in archive.namelist()
                     if name != "value_implementations.json" and not name.startswith("value_functions/")}
            selected = json.loads(archive.read("value_implementations.json"))
        if label == "seed":
            original_roots = roots
            original_fixed = fixed
        if label == "body":
            assert roots == original_roots
            assert fixed == original_fixed
            assert stats["value_function_emissions"] == 1
            from taichi_forge_runtime.aot import open_indexed_library
            published = open_indexed_library(output).unified_document()["base"]
            assert published["sources"][path.stem] == hashlib.sha256(text.encode("utf8")).hexdigest()
            assert list(selected) == ["separate_values.left"]
            assert len(selected["separate_values.left"]) == 1
        if label == "comment":
            assert (output / "code.tcm").read_bytes() == (tmp_path / "body/code.tcm").read_bytes()
            assert stats["standalone_value_functions"] == []
            assert stats["value_function_emissions"] == 0
        published_files = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
        ti.init(arch=ti.cpu, enable_fallback=False, offline_cache=True, offline_cache_file_path=str(tmp_path / "device-cache"))
        try:
            with ti.aot.borrow_runtime() as rt, load_package(rt, output) as pkg:
                assert (pkg.host.a(value), pkg.host.b(value)) == expected
        finally:
            ti.reset()
        assert not sys.dont_write_bytecode
        assert not list(output.rglob("__pycache__"))
        assert {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()} == published_files


def test_unified_bound_result_keeps_distinct_caller_precisions(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "shared_bound.py"
    source = textwrap.dedent("""\
        import taichi_forge as ti

        @ti.func
        def weight(x):
            return ti.min(ti.max(x, 0.0), 1.0)

        @ti.kernel
        def single(x: ti.f32) -> ti.f32:
            return weight(x)

        @ti.kernel
        def twice(x: ti.f32) -> ti.f32:
            return 2.0 * weight(x)

        @ti.kernel
        def precise(x: ti.f64) -> ti.f64:
            return weight(x)
        """)
    for label, limit in (("seed", 1.0), ("edit", 0.25), ("restore", 1.0)):
        path.write_text(source.replace("1.0)", f"{limit})"), encoding="utf8")
        cache = FrozenBuildCache(tmp_path / "receipt", inputs=[src], toolchain=[], settings="bound-result",
                                 unified_library=(src, tmp_path / "cache"))
        out = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(path.stem), out, arch=[ti.cpu],
                                  artifact_format="unified-bc-library", source_root=src, build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        if label != "seed":
            stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
            assert stats["standalone_value_functions"] == ["shared_bound.weight"]
            assert stats["value_function_emissions"] == 2
            assert stats["unified_root_emissions"] == stats["helper_caller_relinks"] == 0
        ti.init(arch=ti.cpu, enable_fallback=False)
        try:
            with ti.aot.borrow_runtime() as runtime, load_package(runtime, out) as package:
                host = package.host
                assert (host.single(2.0), host.twice(2.0), host.precise(2.0)) == (limit, 2 * limit, limit)
                assert host.single(-1.0) == 0.0
                exact = 0.125 + 2.0 ** -40
                assert host.precise(exact) == exact
        finally:
            ti.reset()


def test_unified_serial_and_parallel_calls_share_an_editable_value_function(tmp_path, monkeypatch):
    from taichi_forge_build import FrozenBuildCache
    from taichi_forge_runtime.aot import load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "shared_transform.py"
    source = textwrap.dedent("""\
        import taichi_forge as ti

        @ti.func
        def transform(q):
            x = q[0] + q[1]
            return ti.Vector([x, q[1]])

        @ti.kernel
        def serial(q: ti.types.vector(2, ti.f32)) -> ti.f32:
            return transform(q)[0]

        @ti.kernel
        def both(q: ti.types.vector(2, ti.f32), n: ti.i32) -> ti.f32:
            value = transform(q)[0]
            for i in range(n):
                value += transform(q)[0]
            return value
        """)
    formula = "q[0] + q[1]"
    for label, expression, value in (
        ("base", formula, 7),
        ("multiply", "q[0] * q[1]", 12),
        ("divide", "q[0] / q[1]", 0.75),
        ("select", "q[1] % q[0] if q[0] < q[1] else q[0]", 1),
        ("intrinsic", "ti.sqrt(q[1]) + ti.abs(q[0])", 5),
    ):
        text = source.replace(formula, expression)
        path.write_text(text, encoding="utf8")
        cache = FrozenBuildCache(tmp_path / "receipt", inputs=[src], toolchain=[], settings="serial-formula",
                                 unified_library=(src, tmp_path / "cache"))
        output = tmp_path / label
        try:
            ti.aot.export_package(importlib.import_module(path.stem), output, arch=[ti.cpu],
                                  artifact_format="unified-bc-library", source_root=src, build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        with zipfile.ZipFile(output / "code.tcm") as archive:
            raw = archive.read("value_routes.json")
            if label == "base":
                original = raw
                abis = json.loads(raw)["shared_transform.transform"]
                (units,) = abis.values()
                (symbols,) = units.values()
                assert len(symbols) == 2
            else:
                assert raw == original
                stats = json.loads((tmp_path / "cache/unified/latest.json").read_bytes())["produce"]
                assert stats["rebuilt_helpers"] == ["shared_transform.transform"]
                assert stats["helper_caller_relinks"] == stats["unified_root_emissions"] == 0
        ti.init(arch=ti.cpu, enable_fallback=False)
        try:
            with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
                q = [3.0, 4.0]
                assert package.host.serial(q) == value
                assert package.host.both(q, 2) == 3 * value
        finally:
            ti.reset()


def _logical_units(archive, index):
    from taichi_forge.aot._unified_unit_blocks import block_name, index_blocks, unpack_units, verify_unit

    names = [name for name in archive.namelist() if name.startswith("code_units/")]
    units = {name[11:-3]: archive.read(name) for name in names}
    assert len(units) == len(names)
    if "unit_blocks" in index:
        locations = index_blocks(archive, index)
        assert not units.keys() & locations.keys()
        for group in index["unit_blocks"]:
            units.update(unpack_units(group, archive.read(block_name(group))))
    assert set(index["entries"].values()) <= units.keys()
    for digest, raw in units.items():
        verify_unit(digest, raw)
    return units


def test_unified_inline_mask_tracks_each_call_site(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import load_package

    source = tmp_path / "src"
    source.mkdir()
    monkeypatch.syspath_prepend(str(source))
    path = source / "masked_queries.py"
    original = """import taichi_forge as ti
@ti.func
def score(x, policy: ti.template()):
    result = x
    if ti.static(policy & 2):
        result = 5 * x
    else:
        result = 3 * x
    if ti.static(not (policy & 2)):
        result += ti.cast(0 < x < 2, ti.i32)
    return result

@ti.kernel
def low(x: ti.i32) -> ti.i32:
    return score(x, 1)

@ti.kernel
def high(x: ti.i32) -> ti.i32:
    return score(x, 6)

@ti.kernel
def combined(x: ti.i32) -> ti.i32:
    return score(x, 1) + score(x, 3)
"""
    low_edit = original.replace("3 * x", "7 * x")
    high_edit = low_edit.replace("5 * x", "11 * x")
    threshold = high_edit.replace("0 < x < 2", "0 < x < 1")
    changed_mask = threshold.replace("policy & 2", "policy & 1")
    cache = tmp_path / "cache"
    for label, text, expected, restored in (
        ("initial", original, (4, 5, 9), 0),
        ("low", low_edit, (8, 5, 13), 1),
        ("high", high_edit, (8, 11, 19), 1),
        ("threshold", threshold, (7, 11, 18), 1),
        ("mask", changed_mask, (11, 7, 22), 0),
    ):
        ti.reset()
        path.write_text(text, encoding="utf8")
        module = importlib.import_module(path.stem)
        output = tmp_path / label
        try:
            ti.aot.export_package(module, output, arch=[ti.cpu], artifact_format="unified-bc-library",
                                  build_cache=cache, source_root=source)
        finally:
            sys.modules.pop(path.stem, None)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["unified_capture_restores"] == restored
        assert "rebuilt_public_root" not in stats
        ti.init(arch=ti.cpu, enable_fallback=False)
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as pkg:
            assert (pkg.host.low(1), pkg.host.high(1), pkg.host.combined(1)) == expected


def test_unified_inline_coefficients_follow_all_static_calls(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import load_package

    source = tmp_path / "src"
    source.mkdir()
    monkeypatch.syspath_prepend(str(source))
    path = source / "inline_choices.py"
    original = """import taichi_forge as ti
@ti.func
def scale(x, mode: ti.template()):
    value = x
    if ti.static(mode == "wide"):
        if x > 0:
            value = x * 2
    else:
        value = x * 3
    return value

@ti.real_func
def wrapped(x: ti.i32) -> ti.i32:
    return scale(x, "wide")

@ti.kernel
def ordinary(x: ti.i32) -> ti.i32:
    return scale(x, "other")

@ti.kernel
def wide(x: ti.i32) -> ti.i32:
    return scale(x, "wide")

@ti.kernel
def indirect(x: ti.i32) -> ti.i32:
    return wrapped(x)

@ti.kernel
def both(x: ti.i32) -> ti.i32:
    return wrapped(x) + scale(x, "other")

@ti.kernel
def direct(x: ti.i32) -> ti.i32:
    return scale(x, "wide") + scale(x, "other")
"""
    first = original.replace("x * 2", "x * 11")
    second = first.replace("x * 3", "x * 17")
    bare = second.replace("x * 11", "x")
    scaled = bare.replace("value = x\n    else", "value = x * 4 * 5\n    else")
    guard = second.replace('mode == "wide"', 'mode == "other"')
    cache = tmp_path / "cache"
    for name, text, expected, restored in (
        ("cold", original, (3, 2), 0),
        ("first", first, (3, 11), 1),
        ("second", second, (17, 11), 1),
        ("bare", bare, (17, 1), 1),
        ("scaled", scaled, (17, 20), 1),
        ("restored", second, (17, 11), 1),
        ("nested_guard", second.replace("if x > 0:", "if x < 0:"), (17, 1), 0),
        ("guard", guard, (11, 17), 0),
        ("clean", second, (17, 11), 0),
    ):
        ti.reset()
        if name == "clean":
            cache = tmp_path / "clean-cache"
        path.write_text(text, encoding="utf8")
        module = importlib.import_module(path.stem)
        try:
            output = tmp_path / name
            ti.aot.export_package(module, output, arch=[ti.cpu], artifact_format="unified-bc-library",
                                  build_cache=cache, source_root=source)
        finally:
            sys.modules.pop(path.stem, None)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["unified_capture_restores"] == restored
        assert "rebuilt_public_root" not in stats
        ti.init(arch=ti.cpu, enable_fallback=False)
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as pkg:
            assert pkg.host.ordinary(5) == 5 * expected[0]
            assert pkg.host.wide(5) == 5 * expected[1]
            assert pkg.host.indirect(5) == 5 * expected[1]
            # indirect materializes wrapped first. Its cached call in both
            # must contribute the opposite arm from the direct invocation.
            assert pkg.host.both(5) == 5 * sum(expected)
            assert pkg.host.direct(5) == 5 * sum(expected)
    for member in ("code.tcm", "package.json"):
        assert (tmp_path / "second" / member).read_bytes() == (tmp_path / "clean" / member).read_bytes()


def test_unified_reuses_nested_code_without_aliasing_editable_imports(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "nested_slots.py"
    initial = textwrap.dedent("""\
        import taichi_forge as ti
        @ti.real_func
        def left(x: ti.i32) -> ti.i32:
            return x + 1
        @ti.real_func
        def right(x: ti.i32) -> ti.i32:
            return x + 1
        @ti.real_func
        def first(x: ti.i32) -> ti.i32:
            return left(x) * 2
        @ti.real_func
        def second(x: ti.i32) -> ti.i32:
            return right(x) * 2
        @ti.kernel
        def a(x: ti.i32) -> ti.i32:
            return first(x)
        @ti.kernel
        def b(x: ti.i32) -> ti.i32:
            return second(x) + 3
        @ti.kernel
        def c(x: ti.i32) -> ti.i32:
            return first(x) - second(x)
        """)
    left = initial.replace("x + 1", "x + 7", 1)
    both = left.replace("x + 1", "x + 9")
    for label, text, expected in (("seed", initial, (10, 13, 0)), ("left", left, (22, 13, 12)),
                                  ("both", both, (22, 29, -4)), ("clean", both, (22, 29, -4))):
        cache = tmp_path / ("fresh" if label == "clean" else "cache")
        output = tmp_path / label
        path.write_text(text, encoding="utf8")
        try:
            ti.aot.export_package(importlib.import_module(path.stem), output, arch=[ti.cpu],
                                  source_root=src, build_cache=cache, artifact_format="unified-bc-library")
        finally:
            sys.modules.pop(path.stem, None)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        if label == "seed":
            assert stats["unified_root_emissions"] == 3
            assert stats["unified_helper_emissions"] == 2
            assert stats["unified_branch_reuses"] == 3
        if label in ("left", "both"):
            # The second edit can relink a caller after the first split.
            assert stats["unified_root_emissions"] + stats.get("sealed_caller_relinks", 0) == 2
        if label == "clean":
            assert stats["unified_helper_emissions"] == 4
            assert (output / "code.tcm").read_bytes() == (tmp_path / "both/code.tcm").read_bytes()
        with Runtime("cpu") as runtime, load_package(runtime, output) as package:
            assert (package.host.a(4), package.host.b(4), package.host.c(4)) == expected


def test_unified_incremental_capture_preserves_helper_closures(tmp_path, monkeypatch):
    import pytest
    from taichi_forge_runtime.aot import load_package

    targets = [arch for arch in (ti.cpu, ti.cuda, ti.vulkan) if arch in test_utils.expected_archs()]
    if not targets:
        pytest.skip("No unified LLVM frontend selected")
    folder = tmp_path / "source"
    folder.mkdir()
    monkeypatch.syspath_prepend(str(folder))
    path = folder / "unified_cache_inputs.py"
    original = """import taichi_forge as ti
@ti.real_func
def scale(value: ti.i32) -> ti.i32:
    return 2 * value
@ti.real_func
def forward(value: ti.i32) -> ti.i32:
    return scale(value)
@ti.kernel
def apply(x: ti.i32) -> ti.i32:
    return forward(x)
@ti.kernel
def vector(x: ti.types.vector(2, ti.i32)) -> ti.i32:
    return x[0] - x[1]
"""
    cache = tmp_path / "cache"
    # A source-level edit rechecks capture but leaves this call DAG intact.
    recapture = original.replace("    return forward(x)", '    "Apply the shared transform."\n    return forward(x)')
    caller_edit = original.replace("return forward(x)", "return forward(x) + 3")
    helper_edit = caller_edit.replace("2 * value", "11 * value")
    for name, text, expected in (("cold", original, 14), ("warm", original, 14),
                                 ("recapture", recapture, 14),
                                 ("caller", caller_edit, 17), ("edited", helper_edit, 80),
                                 ("repaired", helper_edit, 80), ("fresh", helper_edit, 80)):
        ti.reset()
        if name == "fresh":
            cache = tmp_path / "fresh-cache"
        if name == "repaired":
            baseline = tmp_path / "edited/code.tcm"
            with zipfile.ZipFile(baseline) as source, zipfile.ZipFile(tmp_path / "incomplete.tcm", "w") as target:
                roots = set(json.loads(source.read("unified_llvm.json"))["entries"].values())
                for item in source.infolist():
                    if not item.filename.startswith("code_units/") or item.filename[11:-3] in roots:
                        target.writestr(item, source.read(item))
            (tmp_path / "incomplete.tcm").replace(baseline)
        path.write_text(text, encoding="utf8")
        module = importlib.import_module(path.stem)
        try:
            output = tmp_path / name
            ti.aot.export_package(module, output, arch=targets, artifact_format="unified-bc-library",
                                  build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        record = json.loads((cache / "unified/latest.json").read_bytes())
        assert (cache / "unified" / (record["helpers"] + ".tcb")).is_file()
        assert record["produce"]["unified_capture_restores"] == (
            0 if name in ("cold", "fresh") else 2 if name == "warm" else 1)
        assert record["produce"]["unified_archive_reuses"] == int(name == "warm")
        with zipfile.ZipFile(output / "code.tcm") as archive:
            # Capture statistics count logical units even when several roots
            # share a compressed record. Each root must have exactly one home.
            index = json.loads(archive.read("unified_llvm.json"))
            unit_count = len(_logical_units(archive, index))
        referenced = record["produce"]["unified_referenced_units"]
        if name in ("warm", "recapture"):
            assert referenced == unit_count
            if name == "recapture":
                assert record["produce"]["unified_root_reuses"] == 1
                assert record["produce"]["unified_root_emissions"] == 0
        elif name in ("caller", "edited"):
            assert 0 < referenced < unit_count
        else:
            assert referenced == 0
        for target in targets:
            ti.init(arch=target, enable_fallback=False)
            try:
                with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as pkg:
                    assert pkg.host.apply(7) == expected
                    assert pkg.host.vector([9, 4]) == 5
            finally:
                # A live runtime contributes compile options to the next export.
                ti.reset()
        if name == "warm":
            assert (tmp_path / "cold/code.tcm").read_bytes() == (output / "code.tcm").read_bytes()
            assert (tmp_path / "cold/package.json").read_bytes() == (output / "package.json").read_bytes()
        if name == "fresh":
            assert (tmp_path / "repaired/code.tcm").read_bytes() == (output / "code.tcm").read_bytes()
            # The partially relinked archive has since been deliberately damaged.
            assert record["tcm_sha256"] == edited_digest
            assert (tmp_path / "repaired/package.json").read_bytes() == (output / "package.json").read_bytes()
        if name == "edited":
            edited_digest = record["tcm_sha256"]


def test_declarations_stream_identical_json_into_cache_and_retry_archive(tmp_path):
    from io import BytesIO
    from taichi_forge.aot import _unified_package as producer
    from taichi_forge_build._declaration_history import write_declarations

    rows = {"scope": {str(i): {"object": "x" * 32768, "variant": ("字段", i, None)} for i in range(48)}}
    records = dict(captures=rows, layouts={}, call_offsets={"a": {"b": 3}})
    expected = producer._bytes(records)

    class Sink(BytesIO):
        def write(self, chunk):
            assert len(chunk) < len(expected)
            return super().write(chunk)

    output = Sink()
    write_declarations(output, records)
    assert output.getvalue() == expected
    path = tmp_path / "retry.zip"
    with zipfile.ZipFile(path, "w") as archive:
        producer._write_retry_captures(archive, records)
    with zipfile.ZipFile(path) as archive:
        assert archive.read("captures.json") == expected
        assert archive.getinfo("captures.json").compress_type == zipfile.ZIP_DEFLATED


def test_periodic_retry_keeps_later_candidates_during_recovery(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from taichi_forge.aot import _unified_package as producer

    cache = SimpleNamespace(previous={"captures": {"a": {"x": {}, "y": {}}}}, captures={"a": {"x": {}}})
    compilation = SimpleNamespace(module=SimpleNamespace(_aot_builder=None))
    writes = []
    monkeypatch.setattr(producer, "_save_retry", lambda *args: writes.append(tuple(cache.captures)))
    save = producer._retry_writer(tmp_path, tmp_path, cache, compilation, None, interval=0)
    save()
    cache.captures["a"]["y"] = {}
    save()
    assert not writes
    cache.captures["b"] = {"z": {}}
    save()
    assert writes == [("a", "b")]
    save(force=True)
    assert len(writes) == 2


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_interrupted_cold_export_only_recovers_completed_captures(tmp_path, monkeypatch):
    from taichi_forge.aot import _unified_package as producer

    source = tmp_path / "src/interrupted_engine.py"
    source.parent.mkdir()
    source.write_text("""import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.cells = scope.field(ti.i32, shape=1, initialization='zero')
    @ti.kernel
    def first(self, x: ti.i32):
        self.cells[0] += x
    @ti.kernel
    def second(self, x: ti.i32):
        self.cells[0] += x + 1
    @ti.kernel
    def third(self) -> ti.i32:
        return self.cells[0]
""", encoding="utf8")
    cache = tmp_path / "cache"

    def export(name, index):
        return ti.aot.export_package([source.stem], tmp_path / name, source_root=source.parent, arch=[ti.cpu],
                                     distribution=dict(name="demo", default="model", exports={"model": source.stem}),
                                     artifact_format="unified-bc-library", build_cache=index)

    def interrupt_worker(request):
        # Control only the worker's retry clock. Stop after its second write,
        # without giving the PackageExportError handler a chance to save.
        worker = textwrap.dedent("""
            import sys, time
            from functools import partial
            from types import SimpleNamespace
            from pathlib import Path
            from taichi_forge.aot import _unified_package as producer
            producer.time = SimpleNamespace(perf_counter=time.perf_counter, monotonic=lambda: 0)
            producer._retry_writer = partial(producer._retry_writer, interval=0)
            original = producer._save_retry
            def save(directory, *args):
                previous = (directory / 'retry.json').exists()
                original(directory, *args)
                if previous:
                    raise SystemExit(7)
            producer._save_retry = save
            producer._run_worker(Path(sys.argv[1]))
        """)
        request_path = Path(request["directory"]) / "request.json"
        request_path.write_text(json.dumps(request), encoding="utf8")
        subprocess.run([sys.executable, "-c", worker, str(request_path)], check=True)

    with monkeypatch.context() as patch:
        patch.setattr(producer, "_spawn_worker", interrupt_worker)
        with pytest.raises(subprocess.CalledProcessError) as stopped:
            export("interrupted", cache)
        assert stopped.value.returncode == 7
    assert not (tmp_path / "interrupted").exists()
    assert not (cache / "unified/latest.json").exists()
    assert (cache / "unified/retry.json").exists()
    source.write_text(source.read_text(encoding="utf8").replace("x + 1", "x + 3"), encoding="utf8")
    export("resumed", cache)
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["unified_capture_restores"] == 1 and stats["unified_root_emissions"] == 2
    assert not (cache / "unified/retry.zip").exists()
    export("fresh", tmp_path / "fresh-cache")
    for name in ("code.tcm", "package.json"):
        assert (tmp_path / "fresh" / name).read_bytes() == (tmp_path / "resumed" / name).read_bytes()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_retry_rechecks_completed_captures(tmp_path, monkeypatch):
    from taichi_forge.aot._package import PackageExportError
    from taichi_forge_runtime.aot import load_package

    source = tmp_path / "retry_model.py"
    original = """import taichi_forge as ti
from typing import Final
SCALE = 2
@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.cells = scope.field(ti.i32, shape=1, initialization='zero')
    @ti.kernel
    def advance(self, x: ti.i32):
        self.cells[0] += x
    @ti.kernel
    def solve(self, x: ti.i32):
        self.cells[0] += x + 1
    @ti.kernel
    def report(self) -> ti.i32:
        return self.cells[0] * SCALE
"""
    monkeypatch.syspath_prepend(str(tmp_path))
    source.write_text(original, encoding="utf8")
    model = importlib.import_module(source.stem)
    cache = tmp_path / "cache"

    def produce(output, index=cache):
        ti.aot.export_package(model, tmp_path / output, arch=[ti.cpu],
                              artifact_format="unified-bc-library", build_cache=index)

    try:
        with pytest.raises(PackageExportError, match="SCALE"):
            produce("failed")
        assert not (tmp_path / "failed").exists()
        assert not (cache / "unified/latest.json").exists()
        assert not (cache / "portable/declarations/latest.json").exists()
        assert (cache / "unified/retry.zip").exists()
        # A second diagnostic may follow restored entries. The next attempt
        # still needs the signatures and units of those entries.
        with pytest.raises(PackageExportError, match="SCALE"):
            produce("failed-again")
        assert not (cache / "unified/latest.json").exists()
        repaired = original.replace("SCALE =", "SCALE: Final =").replace("x + 1", "x + 3")
        source.write_text(repaired, encoding="utf8")
        importlib.reload(model)
        produce("repaired")
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["unified_capture_restores"] == 1
        assert stats["unified_root_emissions"] == 2
        assert not (cache / "unified/retry.zip").exists()
        produce("cold", tmp_path / "clean")
        for name in ("code.tcm", "package.json"):
            assert (tmp_path / "cold" / name).read_bytes() == (tmp_path / "repaired" / name).read_bytes()
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / "repaired") as package:
            owner = package.host.Model()
            owner.advance(5)
            owner.solve(4)
            assert owner.report() == 24
    finally:
        sys.modules.pop(source.stem, None)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_incremental_restores_model_workspaces(tmp_path, monkeypatch):
    import numpy as np
    from taichi_forge_runtime.aot import load_package
    from tests.python.aot_package.support.resources import MODEL_LOCAL_TENSOR_SOURCE

    path = tmp_path / "workspace_model.py"
    path.write_text(MODEL_LOCAL_TENSOR_SOURCE, encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    model = importlib.import_module(path.stem)
    cache = tmp_path / "cache"
    try:
        for label in ("cold", "warm"):
            output = tmp_path / label
            ti.aot.export_package(model, output, arch=[ti.cpu], artifact_format="unified-bc-library", build_cache=cache)
            with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
                for n, dof in ((7, 3), (9, 11)):
                    instance = package.host.Model(n, dof)
                    instance.step(2.0)
                    expected = np.where(np.arange(n) % 2 == 1, (np.arange(n) + 1) * 5 * (dof + 1), 0)
                    np.testing.assert_array_equal(instance.result.to_numpy(), expected)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        with zipfile.ZipFile(tmp_path / "warm/code.tcm") as archive:
            assert stats["unified_capture_restores"] == len(json.loads(archive.read("unified_llvm.json"))["entries"])
        assert stats["unified_root_emissions"] == 0
        assert (tmp_path / "cold/code.tcm").read_bytes() == (tmp_path / "warm/code.tcm").read_bytes()
        assert (tmp_path / "cold/package.json").read_bytes() == (tmp_path / "warm/package.json").read_bytes()
    finally:
        sys.modules.pop(path.stem, None)


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_incremental_capture_tracks_owner_fields_per_entry(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import load_package

    source = tmp_path / "direct_fields.py"
    monkeypatch.syspath_prepend(str(tmp_path))
    original = """import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self):
        scope = ti.experimental.ResourceScope(self)
        scope.cells = scope.field(ti.i32, shape=1, initialization='zero')
    @ti.func
    def write_cell(self, x):
        self.cells[0] = x
        return ti.cast(self.cells[0], ti.i32)
    @ti.kernel
    def write(self, x: ti.i32) -> ti.i32:
        return self.write_cell(x)
    @ti.kernel
    def scalar(self, x: ti.i32) -> ti.i32:
        return x + 1
"""
    added = original.replace("    @ti.func", """        builder = ti.FieldsBuilder()
        scratch = ti.experimental.ResourceScope(self, builder=builder)
        scratch.temp = scratch.field(ti.f32, shape=1)
        builder.finalize()
    @ti.func""")
    colocated = original.replace("    @ti.func", "        scope.temp = scope.field(ti.f32, shape=1)\n    @ti.func")
    edited = colocated.replace("scope.field(ti.i32", "scope.field(ti.i16")
    reader = """
@ti.data_oriented
class Reader:
    def __init__(self, model: Model):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('model', model)
    @ti.kernel
    def nested_write(self, x: ti.i32) -> ti.i32:
        return self.model.write_cell(x)
    @ti.kernel
    def double(self, x: ti.i32) -> ti.i32:
        return x * 2
"""
    helper_edit = edited.replace("self.cells[0] = x", "self.cells[0] = x - 3")
    unused_dtype = added.replace("scratch.field(ti.f32", "scratch.field(ti.i64")
    for label, text, hits, expected in (("seed", original, 0, 65535), ("host", original, 4, 65535),
                                       ("receipts", original, 4, 65535), ("recovered", original, None, 65535),
                                       ("added", added, 4, 65535),
                                       ("unused-dtype", unused_dtype, 4, 65535),
                                       ("colocated", colocated, 4, 65535),
                                       ("cold-colocated", colocated, 0, 65535),
                                       ("edited", edited, 2, -1), ("helper", helper_edit, 2, -4),
                                       ("cold-helper", helper_edit, 0, -4), ("cold", edited, 0, -1)):
        host_edit = "\ndef host_revision():\n    return 17\n" if label == "host" else ""
        source.write_text(text + reader + host_edit, encoding="utf8")
        module = importlib.import_module(source.stem)
        output = tmp_path / label
        cache = tmp_path / (label + "-cache" if label.startswith("cold") else "cache")
        if label == "receipts":
            history = cache / "portable/declarations/latest.json"
            previous = json.loads(history.read_bytes())
            for record in previous["entry_families"].values():
                record["digest"] = "broken"
            for record in previous["entry_projections"].values():
                record["digest"] = "broken"
            history.write_text(json.dumps(previous), encoding="utf8")
        if label == "recovered":
            history = cache / "portable/declarations/latest.json"
            previous = json.loads(history.read_bytes())
            assert previous["layouts"]
            previous["layouts"] = dict.fromkeys(previous["layouts"], "damaged recipe")
            history.write_text(json.dumps(previous), encoding="utf8")
        try:
            ti.aot.export_package(module, output, arch=[ti.cpu], artifact_format="unified-bc-library",
                                  build_cache=cache)
        finally:
            sys.modules.pop(source.stem)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        if label == "recovered":
            assert 2 <= stats["unified_capture_restores"] < 4
            assert "damaged recipe" not in json.loads(history.read_bytes())["layouts"].values()
        else:
            assert stats["unified_capture_restores"] == hits
        if label == "unused-dtype":
            assert stats["entry_projection_reuses"] == 4
        if label in ("host", "receipts", "helper"):
            reused = {"host": 4, "receipts": 0, "helper": 2}[label]
            assert stats["entry_projection_reuses"] == stats["single_entry_reuses"] == reused
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            if label == "host":
                assert package.host.host_revision() == 17
                assert (output / "code.tcm").read_bytes() == (tmp_path / "seed/code.tcm").read_bytes()
            model = package.host.Model()
            assert model.write(65535) == expected
            assert model.scalar(3) == 4
            view = package.host.Reader(model)
            assert view.nested_write(65535) == expected
            assert view.double(3) == 6
    for incremental, clean in (("seed", "recovered"), ("seed", "receipts"), ("colocated", "cold-colocated"),
                               ("edited", "cold"), ("helper", "cold-helper")):
        for name in ("code.tcm", "package.json"):
            assert (tmp_path / incremental / name).read_bytes() == (tmp_path / clean / name).read_bytes()


def test_incremental_entry_projection_compares_derived_dimensions():
    from taichi_forge.aot._package import _same_entry_contract

    def capture(expression):
        return {"dimension_relations": {"capacity": {"path": ["solver", "capacity"], "expression": expression}}}

    fresh = capture(("max", ("mul", "n", 2), 1))
    cached = json.loads(json.dumps(fresh))
    assert _same_entry_contract(cached, fresh)
    assert not _same_entry_contract(cached, capture(("max", ("mul", "n", 3), 1)))
    assert not _same_entry_contract(cached, capture(("max", 1, ("mul", "n", 2))))
    assert not _same_entry_contract(cached, {**fresh, "owner": None})


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_incremental_reuses_complete_static_family(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import load_package

    source = tmp_path / "family_inputs.py"
    monkeypatch.syspath_prepend(str(tmp_path))
    program = """import taichi_forge as ti
@ti.func
def scale(x):
    return x * FACTOR
@ti.data_oriented
class Model:
    def __init__(self, lanes: int):
        self.lanes = lanes
        scope = ti.experimental.ResourceScope(self)
        scope.static("lanes", choices=(1, 3))
    @ti.kernel
    def sample(self, x: ti.i32) -> ti.i32:
        value = x
        for lane in ti.static(range(self.lanes)):
            if ti.static(lane > 0):
                value = scale(value)
        return value
"""
    for label, factor in (("seed", 2), ("warm", 2), ("edit", 11), ("clean", 11)):
        source.write_text(program.replace("FACTOR", str(factor)), encoding="utf8")
        module = importlib.import_module(source.stem)
        cache = tmp_path / ("clean-cache" if label == "clean" else "cache")
        output = tmp_path / label
        try:
            ti.aot.export_package(module, output, arch=[ti.cpu], artifact_format="unified-bc-library", build_cache=cache)
        finally:
            sys.modules.pop(source.stem)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["entry_family_reuses"] == int(label == "warm")
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            assert package.host.Model(1).sample(3) == 3
            assert package.host.Model(3).sample(3) == 3 * factor**2
    for first, second in (("seed", "warm"), ("edit", "clean")):
        for filename in ("package.json", "code.tcm"):
            assert (tmp_path / first / filename).read_bytes() == (tmp_path / second / filename).read_bytes()


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_incremental_recompiles_after_cell_stride_changes(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import load_package

    source = tmp_path / "cell_stride.py"
    monkeypatch.syspath_prepend(str(tmp_path))
    original = """import taichi_forge as ti
@ti.data_oriented
class Grid:
    def __init__(self):
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        cell = scope.dense(ti.i, 3)
        scope.value = scope.field(ti.i32, shape=3, placement=cell, initialization='zero')
        self.tree = builder.finalize()
    @ti.kernel
    def write(self, x: ti.i32):
        self.value[2] = x
"""
    sibling = "        scope.pad = scope.field(ti.i32, shape=3, placement=cell, initialization='zero')\n"
    interleaved = original.replace("        self.tree", sibling + "        self.tree")
    cache = tmp_path / "cache"
    for label, body, hits in (("packed", original, 0), ("strided", interleaved, 0), ("again", interleaved, 1)):
        source.write_text(body, encoding="utf8")
        module = importlib.import_module(source.stem)
        try:
            ti.aot.export_package(module, tmp_path / label, arch=[ti.cpu], artifact_format="unified-bc-library",
                                  build_cache=cache)
        finally:
            sys.modules.pop(source.stem)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["unified_capture_restores"] == hits
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, tmp_path / label) as package:
            grid = package.host.Grid()
            grid.write(73)
            assert grid.value.to_numpy().tolist() == [0, 0, 73]
            if label != "packed":
                assert grid.pad.to_numpy().tolist() == [0, 0, 0]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_incremental_capture_survives_moving_host_declarations(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot import load_package

    src = tmp_path / "source"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    path = src / "moved_declaration.py"
    original = """import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, bias):
        self.bias = bias
        self.host_value = 2
        scope = ti.experimental.ResourceScope(self)
        scope.static('bias', choices=(3,), kernel_only=True)
    @ti.kernel
    def apply(self, x: ti.i32) -> ti.i32:
        return x + ti.static(self.bias)
"""
    moved = original.replace("self.host_value = 2", "# Updated Host default\n        self.host_value = 17")
    expanded = moved.replace("choices=(3,)", "choices=(3, 9)")
    cache = tmp_path / "cache"
    for label, source in (("initial", original), ("moved", moved), ("repaired", moved), ("expanded", expanded)):
        if label == "repaired":
            # The individual numerical objects still restore. An invalid
            # previous archive must nevertheless be linked again.
            with zipfile.ZipFile(tmp_path / "moved/code.tcm", "a") as archive:
                archive.writestr("unexpected", b"corrupt link output")
        path.write_text(source, encoding="utf8")
        module = importlib.import_module(path.stem)
        output = tmp_path / label
        try:
            ti.aot.export_package(module, output, arch=[ti.cpu], artifact_format="unified-bc-library",
                                  build_cache=cache)
        finally:
            sys.modules.pop(path.stem, None)
        stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
        assert stats["unified_capture_restores"] == int(label in ("moved", "repaired"))
        assert stats["unified_archive_reuses"] == int(label == "moved")
        if label == "repaired":
            assert (output / "code.tcm").read_bytes() == (tmp_path / "initial/code.tcm").read_bytes()
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            for bias in ((3, 9) if label == "expanded" else (3,)):
                model = package.host.Model(bias)
                assert model.apply(7) == 7 + bias
                assert model.host_value == (2 if label == "initial" else 17)


@test_utils.test(arch=[ti.cpu, ti.vulkan], offline_cache=False)
def test_unified_lookup_rejects_changed_helper(tmp_path):
    import pytest
    from taichi_forge_runtime.aot import AotError, Scalar

    @ti.real_func
    def advance(x: ti.i32) -> ti.i32:
        return x + 1

    @ti.kernel
    def step(x: ti.i32) -> ti.i32:
        return advance(x)

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(step)
    path = tmp_path / "source.tcm"
    producer.archive(str(path))
    damaged = tmp_path / "changed-helper.tcm"
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(damaged, "w") as dest:
        root, = json.loads(source.read("unified_llvm.json"))
        root_path = f'code_units/{root["value"]}.bc'
        helper, = (p for p in source.namelist() if p.startswith("code_units/") and p != root_path)
        for member in source.namelist():
            # Valid bitcode and ZIP CRC, but the caller names the original digest.
            data = source.read(root_path if member == helper else member)
            dest.writestr(member, data)

    with ti.aot.borrow_runtime() as runtime:
        # A warm compiler entry must never vouch for another archive.
        with runtime.load_module(path) as good:
            with good.kernel("step").bind(Scalar("i32", 5)).prepare(specialize=True, constant_args=(0,)) as call:
                call.submit().wait()
        with runtime.load_module(damaged) as module:
            with pytest.raises(AotError, match="Changed unified LLVM helper") as error:
                module.kernel("step")
            assert error.value.code == -2  # TI_ERROR_CORRUPTED_DATA


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_reopen_verifies_calls_before_reusing_cpu_code(tmp_path):
    from contextlib import closing
    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.real_func
    def advance(x: ti.i32, delta: ti.i32) -> ti.i32:
        return x + delta

    @ti.kernel
    def step(data: ti.types.ndarray(ti.i32, 1), delta: ti.i32):
        data[0] = advance(data[0], delta)

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(step)
    path = tmp_path / "step.tcm"
    producer.archive(str(path))
    arch = ti.cfg.arch.name
    ti.reset()

    def count(profile, stage):
        return sum(int(r["calls"]) for r in profile.records(include_python=False) if r["path"].endswith(stage))

    with Runtime("cpu") as runtime:
        # A new module and allocation each time. Direct launches keep delta
        # dynamic and must not select either of the two bound variants.
        for initial, delta, fixed, miss in (
            (10, 2, True, True),
            (20, 2, True, False),
            (30, 3, True, True),
            (40, 2, False, True),
            (50, 4, False, False),
            (60, 2, True, False),
        ):
            with runtime.load_module(path) as loaded, closing(runtime.ndarray("i32", (1,))) as data:
                data.from_numpy(np.array([initial], dtype=np.int32))
                with ti.compile_profile() as lookup:
                    kernel = loaded.kernel("step")
                assert count(lookup, "cpp.unified.prepare.inspect_arguments") == 1
                bound = kernel.bind(data, Scalar("i32", delta))
                with ti.compile_profile() as prepare:
                    with bound.prepare(specialize=fixed, constant_args=(1,) if fixed else ()) as call:
                        call.submit().wait()
                assert data.to_numpy()[0] == initial + delta
                assert count(prepare, "cpp.unified.prepare.read_kernel") == int(miss)
                assert count(prepare, "cpp.compile.kernel") == int(miss)

        # The same code and ABI cannot override resource availability.
        missing = tmp_path / "unavailable.tcm"
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(missing, "w") as dest:
            for member in source.namelist():
                dest.writestr(member, source.read(member))
            dest.writestr("unified_absent_inputs.json", json.dumps({arch: {"step": [0]}}))
        with runtime.load_module(missing) as loaded, pytest.raises(RuntimeError, match="unavailable resource slot"):
            loaded.kernel("step")


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_prepare_forwards_runtime_arrays_through_helpers(tmp_path):
    import numpy as np
    from taichi_forge_runtime.aot import Scalar

    @ti.real_func
    def advance(x: ti.f32, bias: ti.types.ndarray(ti.f32, 1)) -> ti.f32:
        result = x
        for j in range(2):
            result = result * 0.5 + bias[j]
        return result

    @ti.kernel
    def step(count: ti.i32, data: ti.types.ndarray(ti.f32, 1), bias: ti.types.ndarray(ti.f32, 1)):
        for i in range(count):
            data[i] = advance(advance(data[i], bias), bias)

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    producer.add_kernel(step)
    path = tmp_path / "source.tcm"
    producer.archive(str(path))
    with zipfile.ZipFile(path) as archive:
        unit, = json.loads(archive.read("unified_llvm.json"))
        signature, = json.loads(archive.read("unified_abi.json"))
        assert unit["key"] == signature["key"] == "step"

        def read(digest):
            return archive.read(f"code_units/{digest}.bc")

        for count in (12, 5):
            consumer = ti.aot.Module()
            consumer._aot_builder._add_unified_kernel(
                ti.lang.impl.get_runtime().prog, "step", read(unit["value"]),
                archive.read(f'signatures/{signature["value"]}.json').decode(), {(0,): count}, read)
            consumer.archive(str(tmp_path / f"ready-{count}.tcm"))
    with ti.aot.borrow_runtime() as runtime:
        data, bias = runtime.ndarray("f32", (16,)), runtime.ndarray("f32", (2,))
        for count in (12, 5):
            with runtime.load_module(str(tmp_path / f"ready-{count}.tcm")) as module:
                for offset in (0, 7):
                    expected = np.arange(16, dtype=np.float32)
                    values = np.array([0.5, offset + 1], dtype=np.float32)
                    data.write(expected.tobytes())
                    bias.write(values.tobytes())
                    for _ in range(2):
                        for value in values:
                            expected[:count] = expected[:count] * np.float32(0.5) + value
                    with module.kernel("step").bind(Scalar("i32", count), data, bias).prepare() as prepared:
                        prepared.submit().wait()
                    np.testing.assert_array_equal(np.frombuffer(data.read(), np.float32), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_library_retains_independent_dense_bindings(tmp_path):
    left = ti.field(ti.i32)
    right = ti.field(ti.i32)
    for field in (left, right):
        fields = ti.FieldsBuilder()
        fields.dense(ti.i, 8).place(field)
        fields.finalize()

    @ti.kernel
    def update(dst: ti.template()):
        for i in range(8):
            dst[i] = i + 7

    module = ti.aot.Module(ti.lang.impl.current_cfg().arch, artifact_format="unified-bc-library")
    for name, field in (("left", left), ("right", right)):
        module.add_kernel(update, template_args={"dst": field}, name=name)
    path = tmp_path / "fields.tcm"
    module.archive(str(path))
    with zipfile.ZipFile(path) as package:
        entries = {row["key"]: row["value"] for row in json.loads(package.read("unified_llvm.json"))}
        assert entries["left"] == entries["right"]
        code = package.read("code_units/" + entries["left"] + ".bc")
        assert code.startswith(b"BC\xc0\xde")
        assert hashlib.sha256(code).hexdigest() == entries["left"]
        storage = json.loads(package.read("unified_storage.json"))
        left_tree, = storage["entries"]["left"]
        right_tree, = storage["entries"]["right"]
        assert left_tree != right_tree
        layout = storage["trees"][left_tree]
        assert layout == storage["trees"][right_tree]
        assert len(storage["schemas"]) == 1
        assert storage["schemas"][layout]["nodes"][1]["extents"][0]["constant"] == 8


def test_unified_device_resource_extents_use_one_kernel(tmp_path, monkeypatch):
    import struct
    import pytest
    from taichi_forge_runtime.aot import load_package

    targets = [arch for arch in (ti.cpu, ti.cuda, ti.vulkan) if arch in test_utils.expected_archs()]
    if not targets:
        pytest.skip("No portable consumer selected")
    path = tmp_path / "unified_device_fields.py"
    path.write_text(
        """import taichi_forge as ti
from typing import Final, NoReturn
HAS_OFFSET: Final[bool] = True

@ti.data_oriented
class Work:
    def __init__(self, cooperative):
        self.cooperative = cooperative
        scope = ti.experimental.ResourceScope(self)
        scope.static("cooperative", choices=(False, True), kernel_only=True)
    @ti.kernel
    def publish(self, data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        for i in range(32):
            data[i] = i
        if ti.static(self.cooperative):
            ti.loop_config(block_dim=32)
            for i in range(32):
                ti.simt.block.sync()
                data[i] = ti.simt.warp.shfl_sync_i32(ti.u32(0xffffffff), i + 1, 0)

def unavailable(message: str) -> NoReturn:
    raise RuntimeError(message)

@ti.kernel
def exchange(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    if ti.static(ti.lang.impl.current_cfg().arch in (ti.cuda, ti.vulkan)):
        ti.loop_config(block_dim=8)
        for i in range(8):
            slots = ti.simt.block.SharedArray((8,), ti.i32)
            slots[i] = i + 1
            ti.simt.block.sync()
            data[i] = slots[(i + 1) % 8]
    else:
        unavailable("exchange requires shared workgroup memory")

@ti.real_func
def device_offset(i: ti.i32) -> ti.i32:
    value = i
    if ti.static(HAS_OFFSET and ti.lang.impl.current_cfg().arch == ti.vulkan):
        value += 19
    else:
        value += 4
    return value
@ti.data_oriented
class Buffer:
    FIRST = 1
    SECOND = 2
    def __init__(self, n, unsigned=False):
        self.n = n
        self.unsigned = unsigned
        scope = ti.experimental.ResourceScope(self)
        for name in ('FIRST', 'SECOND'):
            scope.constant(name)
        scope.static('unsigned', choices=(False, True))
        scope.keys = scope.ndarray(ti.u32 if self.unsigned else ti.f32, shape=scope.dim('n'), initialization='zero')
        if ti.lang.impl.current_cfg().arch == ti.cuda:
            scope.data = scope.field(ti.i32, shape=scope.dim('n'))
            scope.scratch = scope.field(ti.i32, shape=scope.dim('n'))
        else:
            scope.data = scope.field(ti.i32, shape=1)
        scope.backup = scope.field_like(self.data, initialization="zero")
    @ti.kernel
    def update(self, i: ti.i32) -> ti.i32:
        self.data[i] = device_offset(i)
        if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda):
            self.scratch[i] = self.data[i] + 2
            self.data[i] = self.scratch[i]
        for _ in range(1 if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda) else 0):
            self.scratch[i] += 1
        return self.data[i]
    @ti.kernel
    def read_scratch(self, i: ti.i32) -> ti.i32:
        return self.scratch[i]
    @ti.kernel
    def exchange_tail(self, data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        if ti.static(ti.lang.impl.current_cfg().arch in (ti.cuda, ti.vulkan)):
            ti.loop_config(block_dim=8)
            for i in range(8):
                slots = ti.simt.block.SharedArray(
                    (16 if ti.static(ti.lang.impl.current_cfg().arch == ti.vulkan) else self.n,), ti.i32)
                width = 16 if ti.static(ti.lang.impl.current_cfg().arch == ti.vulkan) else self.n
                slots[width - 8 + i] = width + i
                ti.simt.block.sync()
                data[i] = slots[width - 8 + (i + 1) % 8]
        else:
            unavailable("exchange requires shared workgroup memory")
    @ti.kernel
    def lanes(self, data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        if ti.static(ti.lang.impl.current_cfg().arch == ti.vulkan):
            ti.loop_config(block_dim=self.n)
            for i in range(32):
                data[i] = ti.simt.block.thread_idx()
        else:
            for i in range(32):
                data[i] = i + 32
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    root = importlib.import_module(path.stem)
    output = tmp_path / "package"
    try:
        ti.aot.export_package(root, output, arch=targets, artifact_format="unified-bc-library")
    finally:
        sys.modules.pop(path.stem, None)
    with zipfile.ZipFile(output / "code.tcm") as archive:
        index = json.loads(archive.read("unified_llvm.json"))
        assert len(index["entries"]) == 6
        content = archive.read(index["members"]["__content__"]).decode().splitlines()
        assert content == sorted(content)
        absent = json.loads(archive.read(index["members"]["unified_absent_inputs.json"]))
        assert list(absent) == sorted(absent)
        assert all(list(entries) == sorted(entries) for entries in absent.values())
    for target in targets:
        ti.init(arch=target, enable_fallback=False)
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            model = package.module(path.stem)
            for n in (3, 8):
                owner = model.Buffer(n, n == 8)
                assert owner.keys.to_numpy().dtype.name == ("uint32" if n == 8 else "float32")
                width = n if target == ti.cuda else 1
                assert tuple(owner.data.shape) == (width,)
                assert tuple(owner.backup.shape) == (width,)
                assert owner.backup._group_owner is not owner.data._group_owner
                assert hasattr(owner, "scratch") == (target == ti.cuda)
                assert owner.update(width - 1) == width - 1 + {ti.cpu: 4, ti.cuda: 6, ti.vulkan: 19}[target]
                if target == ti.cuda:
                    assert owner.read_scratch(width - 1) == width - 1 + 7
                else:
                    with pytest.raises(RuntimeError, match="unavailable resource slot"):
                        owner.read_scratch(0)
            data = runtime.ndarray("i32", (8,))
            lane_data = runtime.ndarray("i32", (32,))
            model.Work(False).publish(lane_data)
            assert struct.unpack("32i", lane_data.read()) == tuple(range(32))
            if target == ti.cuda:
                model.Work(True).publish(lane_data)
                assert struct.unpack("32i", lane_data.read()) == (1,) * 32
            else:
                with pytest.raises(RuntimeError, match="cuda_shfl_sync_i32 requires CUDA"):
                    model.Work(True).publish(lane_data)
            for width in (8, 16):
                model.Buffer(width).lanes(lane_data)
                expected = tuple(i % width if target == ti.vulkan else i + 32 for i in range(32))
                assert struct.unpack("32i", lane_data.read()) == expected
            if target == ti.cpu:
                with pytest.raises(RuntimeError, match="(another device|shared workgroup memory)"):
                    model.exchange(data)
            else:
                model.exchange(data)
                assert struct.unpack("8i", data.read()) == (2, 3, 4, 5, 6, 7, 8, 1)
                for n in (8, 12):
                    model.Buffer(n).exchange_tail(data)
                    width = 16 if target == ti.vulkan else n
                    assert struct.unpack("8i", data.read()) == tuple(width + (i + 1) % 8 for i in range(8))


def test_unified_workgroup_width_and_exchange_bind_at_prepare(tmp_path, monkeypatch):
    import numpy as np
    import pytest
    from taichi_forge_runtime.aot import load_package

    targets = [arch for arch in (ti.cpu, ti.cuda, ti.vulkan) if arch in test_utils.expected_archs()]
    if not targets:
        pytest.skip("No portable consumer selected")
    src = tmp_path / "source"
    src.mkdir()
    path = src / "group_exchange.py"
    path.write_text("""import taichi_forge as ti
@ti.data_oriented
class Exchange:
    def __init__(self, width):
        self.width = width
        scope = ti.experimental.ResourceScope(self)
        scope.dim("width")

    @ti.kernel
    def run(self, data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
        ti.loop_config(block_dim=self.width)
        for i in range(data.shape[0]):
            lane = ti.simt.block.thread_idx()
            slots = ti.simt.block.SharedArray((self.width,), ti.i32)
            old = data[i]
            if lane % 2:
                slots[lane] = old + 1
            else:
                slots[lane] = old
            ti.simt.block.sync()
            live = ti.min(self.width, data.shape[0] - (i - lane))
            neighbor = (lane + 1) % live
            other = slots[neighbor]
            ti.simt.block.sync()
            slots[lane] = old + 2 * other
            ti.simt.block.sync()
            data[i] = slots[neighbor] + old + ti.simt.block.global_thread_idx()
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(src))
    root = importlib.import_module(path.stem)
    output = tmp_path / "library"
    cache = tmp_path / "build-cache"
    try:
        ti.aot.export_package(root, tmp_path / "cold", arch=targets, source_root=src,
                              artifact_format="unified-bc-library", build_cache=cache)
        # Exercise lower-level capture reuse after the source receipt misses.
        # A byte-identical request now skips the producer entirely.
        (src / "revision.txt").write_text("second", encoding="utf8")
        ti.aot.export_package(root, output, arch=targets, source_root=src,
                              artifact_format="unified-bc-library", build_cache=cache)
    finally:
        sys.modules.pop(path.stem, None)
    stats = json.loads((cache / "unified/latest.json").read_bytes())["produce"]
    assert stats["unified_capture_restores"] == 1
    assert (output / "code.tcm").read_bytes() == (tmp_path / "cold/code.tcm").read_bytes()
    with zipfile.ZipFile(output / "code.tcm") as archive:
        assert len(json.loads(archive.read("unified_llvm.json"))["entries"]) == 1
    for arch in targets:
        ti.init(arch=arch, enable_fallback=False)
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as pkg:
            for width in (1, 8, 16, 32, 8):
                size = 99 if arch == ti.cpu else 96
                data = runtime.ndarray("i32", (size,))
                model = pkg.host.Exchange(width)
                for salt in (7, 23):
                    before = (np.arange(size, dtype=np.int32) + salt) ** 2
                    expected = before.copy()
                    for start in range(0, size, width):
                        part = before[start:start + width]
                        initial = part + np.arange(len(part), dtype=np.int32) % 2
                        expected[start:start + width] = part + np.roll(part + 2 * np.roll(initial, -1), -1)
                    expected += np.arange(size, dtype=np.int32)
                    data.write(before.tobytes())
                    model.run(data)
                    np.testing.assert_array_equal(np.frombuffer(data.read(), np.int32), expected)
                    if arch == ti.cpu or (arch == ti.cuda and width == 16 and salt == 7):
                        jit_data = before.copy()
                        root.Exchange(width).run(jit_data)
                        np.testing.assert_array_equal(jit_data, expected)
            if arch == ti.vulkan:
                from taichi_forge.tools.vulkan_diagnostics import vulkan_runtime_diagnostics

                device = vulkan_runtime_diagnostics()["device"]
                limit = min(device["max_workgroup_invocations"], device["max_workgroup_size_x"])
                for invalid_width in (3, 1 << limit.bit_length()):
                    with pytest.raises(RuntimeError, match="(workgroup size|device limit)"):
                        pkg.host.Exchange(invalid_width).run(data)


def test_unified_cpu_uses_consumer_default_workgroup_width(tmp_path, monkeypatch):
    import numpy as np
    import pytest
    from taichi_forge_runtime.aot import load_package

    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("No CPU consumer selected")
    path = tmp_path / "default_group_width.py"
    path.write_text("""import taichi_forge as ti
@ti.kernel
def lanes(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for i in range(data.shape[0]):
        data[i] = ti.simt.block.thread_idx()
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    output = tmp_path / "library"
    try:
        ti.aot.export_package(importlib.import_module(path.stem), output, arch=[ti.cpu],
                              artifact_format="unified-bc-library")
    finally:
        sys.modules.pop(path.stem, None)
    for width in (4, 16):
        ti.init(arch=ti.cpu, default_cpu_block_dim=width, enable_fallback=False)
        with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as package:
            data = runtime.ndarray("i32", (35,))
            package.host.lanes(data)
            np.testing.assert_array_equal(np.frombuffer(data.read(), np.int32), np.arange(35) % width)


def test_unified_cpu_requires_convergent_group_barriers(tmp_path, monkeypatch):
    import pytest
    from taichi_forge_runtime.aot import load_package

    if ti.cpu not in test_utils.expected_archs():
        pytest.skip("No CPU consumer selected")
    path = tmp_path / "conditional_group.py"
    path.write_text("""import taichi_forge as ti
@ti.kernel
def incompatible(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    ti.loop_config(block_dim=8)
    for i in range(data.shape[0]):
        if data[i] > 0:
            ti.simt.block.sync()
        data[i] = 5

@ti.kernel
def device_vote(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    ti.loop_config(block_dim=8)
    for i in range(data.shape[0]):
        data[i] = ti.simt.block.sync_count_nonzero(i % 2)

@ti.kernel
def warp_mask(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for i in range(data.shape[0]):
        data[i] = ti.simt.warp.active_mask()
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    root = importlib.import_module(path.stem)
    output = tmp_path / "library"
    try:
        ti.aot.export_package(root, output, arch=[ti.cpu], artifact_format="unified-bc-library")
    finally:
        sys.modules.pop(path.stem, None)
    ti.init(arch=ti.cpu)
    with ti.aot.borrow_runtime() as runtime, load_package(runtime, output) as pkg:
        data = runtime.ndarray("i32", (16,))
        with pytest.raises(RuntimeError, match="convergent top-level phases"):
            pkg.host.incompatible(data)
        with pytest.raises(RuntimeError, match="requires CUDA"):
            pkg.host.device_vote(data)
        with pytest.raises(RuntimeError, match="cuda_active_mask requires CUDA"):
            pkg.host.warp_mask(data)


def test_unified_prepare_specializes_device_branches_and_auto_loops(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot._unified_library import select_manifest

    targets = [arch for arch in (ti.cpu, ti.cuda, ti.vulkan) if arch in test_utils.expected_archs()]
    if not targets:
        import pytest

        pytest.skip("No unified LLVM frontend selected")
    source = tmp_path / "unified_source.py"
    source.write_text(
        """import taichi_forge as ti

@ti.kernel
def common(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for i in range(data.shape[0]):
        data[i] += 1

@ti.kernel
def explicit_threads(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    ti.loop_config(parallelize=8)
    for i in range(data.shape[0]):
        data[i] += 1

@ti.kernel
def update_second_row(data: ti.types.ndarray(dtype=ti.i32, ndim=2)):
    data[1, 0] += 7

@ti.kernel
def upload_pair(data: ti.types.ndarray(dtype=ti.i32, ndim=1), pair: ti.types.vector(2, ti.i32)):
    data[0] = pair[0]
    data[1] = pair[1]

@ti.kernel
def transpose(src: ti.types.ndarray(dtype=ti.types.matrix(2, 3, ti.f32), ndim=1),
              dst: ti.types.ndarray(dtype=ti.types.matrix(3, 2, ti.f32), ndim=1)):
    for i in range(src.shape[0]):
        dst[i] = src[i].transpose()
        old = ti.atomic_add(dst[i], src[i].transpose())
        dst[i] += old

@ti.kernel
def control(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    for i in range(data.shape[0]):
        total = 0
        for j in range(data[i]):
            if j % 2:
                if j == 3:
                    continue
                total += j
            else:
                total -= 2
            total += 5
        k = 0
        while k < data[i]:
            k += 1
            if k == 2:
                total += 7
                break
            total -= 1
        k = 0
        while k < data[i]:
            k += 1
            if k % 2:
                total += 10
            else:
                total += 20
                if k >= 4:
                    break
            total += 1
        data[i] = total

@ti.func
def feature_pair(x):
    if ti.static(ti.lang.impl.current_cfg().arch == ti.vulkan
                 and ti.lang.impl.get_runtime().prog.get_device_caps().get(ti.DeviceCapability.spirv_has_float64)):
        return x + 2, x + 3
    else:
        return x - 2, x - 3

@ti.kernel
def routed(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    data[1], data[2] = feature_pair(data[1])
    if ti.static(ti.lang.misc.is_extension_supported(ti.lang.impl.current_cfg().arch, ti.extension.data64)):
        data[3] += 4
    if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda):
        data[0] = 17
    else:
        data[0] = 23

@ti.kernel
def scheduled(data: ti.types.ndarray(dtype=ti.i32, ndim=1)):
    ti.loop_config(block_dim=8)
    if ti.static(ti.lang.impl.current_cfg().arch == ti.cuda):
        ti.loop_config(block_dim=1)
    if ti.static(ti.lang.impl.current_cfg().arch == ti.cpu):
        ti.loop_config(serialize=True)
    for i in range(8):
        if ti.static(ti.lang.impl.current_cfg().arch == ti.vulkan):
            data[i] = ti.simt.block.thread_idx()
        else:
            data[i] = i + 8
""", encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    root = importlib.import_module("unified_source")
    try:
        output = tmp_path / "package"
        document = ti.aot.export_package(root, output, artifact_format="unified-bc-library")
        restricted = tmp_path / "restricted"
        restricted_document = ti.aot.export_package(
            root, restricted, arch=targets[0], artifact_format="unified-bc-library")
        assert set(document["targets"]) == {"x64", "cuda", "vulkan"}
        assert restricted_document["targets"] == [targets[0].name]
    finally:
        import sys

        sys.modules.pop(root.__name__, None)
    with zipfile.ZipFile(output / "code.tcm") as archive:
        table = json.loads(archive.read("unified_llvm.json"))
        assert table["version"] == (3 if "unit_blocks" in table else 2)
        assert table["entry_catalog_sha256"] == hashlib.sha256(archive.read("entry_catalog.json")).hexdigest()
        units = _logical_units(archive, table)
        with zipfile.ZipFile(restricted / "code.tcm") as subset:
            selected = json.loads(subset.read("unified_llvm.json"))
            assert selected["entries"] == table["entries"]
            assert selected.get("unit_blocks") == table.get("unit_blocks")
            assert units == _logical_units(subset, selected)
        functions = {}
        for target in targets:
            manifest = select_manifest(document, target.name)
            functions[target] = {manifest["entries"][name]["definition"].split(".")[-1]: unit
                                 for name, unit in table["entries"].items()}
            assert "unified_abi.json" in table["members"]
        assert len({row["common"] for row in functions.values()}) == 1
        assert len({row["explicit_threads"] for row in functions.values()}) == 1
        assert all(row["common"] != row["explicit_threads"] for row in functions.values())
        assert len({row["routed"] for row in functions.values()}) == 1
        assert len({row["transpose"] for row in functions.values()}) == 1
        assert len(units) == 8
    import numpy as np
    from unittest.mock import patch
    from taichi_forge_runtime.execution import ExecutionSession
    from taichi_forge_runtime.aot import _unified_library

    for target in targets:
        ti.init(arch=target, enable_fallback=False)
        with (
            ti.aot.borrow_runtime() as runtime,
            patch.object(_unified_library, "select_manifest", wraps=select_manifest) as select,
            ExecutionSession(mode="aot", arch=target.name, runtime=runtime, package_paths=[output]) as session,
        ):
            model = importlib.import_module("unified_source")
            pair = runtime.ndarray("i32", (2,))
            for values in ([9, -2], [-5, 11]):
                model.upload_pair(pair, values)
                runtime.wait()
                np.testing.assert_array_equal(np.frombuffer(pair.read(), np.int32), values)
            lanes = runtime.ndarray("i32", (8,))
            model.scheduled(lanes)
            expected_lanes = np.arange(8) + (0 if target == ti.vulkan else 8)
            np.testing.assert_array_equal(np.frombuffer(lanes.read(), np.int32), expected_lanes)
            assert session.loaded_packages == (output,)
            assert sum(call.args[0].get("tcm_sha256") == document["tcm_sha256"]
                       for call in select.call_args_list) == 1
            values = runtime.ndarray("i32", (4,))
            src = runtime.ndarray("f32", (4,), element_shape=(2, 3))
            dst = runtime.ndarray("f32", (4,), element_shape=(3, 2))
            for start in (3, 11):
                expected = np.full(4, start, np.int32)
                values.write(expected.tobytes())
                model.routed(values)
                model.common(values)
                runtime.wait()
                expected[0] = 17 if target == ti.cuda else 23
                has_fp64 = ti.lang.impl.get_runtime().prog.get_device_caps().get(ti.DeviceCapability.spirv_has_float64)
                sign = 1 if target == ti.vulkan and has_fp64 else -1
                expected[1:3] += sign * np.array([2, 3], np.int32)
                if ti.lang.misc.is_extension_supported(target, ti.extension.data64):
                    expected[3] += 4
                np.testing.assert_array_equal(np.frombuffer(values.read(), np.int32), expected + 1)
                matrices = np.arange(24, dtype=np.float32).reshape(4, 2, 3) + start
                src.write(matrices.tobytes())
                model.transpose(src, dst)
                runtime.wait()
                actual = np.frombuffer(dst.read(), np.float32).reshape(4, 3, 2)
                np.testing.assert_array_equal(actual, 3 * matrices.transpose(0, 2, 1))
                counts = np.array([0, 1, 3, 7], dtype=np.int32)
                values.write(counts.tobytes())
                model.control(values)
                runtime.wait()
                expected = [sum(5 + (j if j % 2 else -2) for j in range(n) if j != 3)
                            + (6 if n >= 2 else -n)
                            + sum(11 if k % 2 else 20 + (k < 4)
                                  for k in range(1, min(n, 4) + 1)) for n in counts]
                np.testing.assert_array_equal(np.frombuffer(values.read(), np.int32), expected)
            # A specialized first use can leave the generic executable
            # unmaterialized. Direct callers can still request it later.
            view = select_manifest(document, target.name)
            symbol, = (name for name, header in view["entries"].items()
                       if header["definition"].endswith(".common"))
            module = session._packages[output]._module
            values.write(np.zeros(4, np.int32).tobytes())
            with module.kernel(symbol).bind(values).prepare(specialize=False) as generic:
                generic.submit().wait()
            np.testing.assert_array_equal(np.frombuffer(values.read(), np.int32),
                                          np.ones(4, np.int32))
            if target == ti.vulkan:
                # Equal-shaped slices of one allocation can have different
                # displacements inside an aligned Vulkan descriptor binding.
                from contextlib import ExitStack, closing

                backing = ti.ndarray(ti.i32, 8)
                backing.fill(0)
                with ExitStack() as stack:
                    prepared = []
                    for start in (1, 3):
                        sliced = ti.experimental.ndarray_view(backing, slices=slice(start, start + 3))
                        array = stack.enter_context(closing(runtime.import_dense_view(sliced)))
                        call = module.kernel(symbol).bind(array).prepare(specialize=True)
                        prepared.append(stack.enter_context(call))
                    for call in (prepared[0], prepared[1], prepared[0]):
                        call.submit().wait()
                np.testing.assert_array_equal(backing.to_numpy(), [0, 2, 2, 3, 1, 1, 0, 0])
            if target in (ti.cpu, ti.cuda):
                # The same callable can later receive one member of an
                # interleaved field. Writes must skip the adjacent member.
                from contextlib import closing
                fields = ti.FieldsBuilder()
                member, adjacent = ti.field(ti.i32), ti.field(ti.i32)
                fields.dense(ti.i, 4).place(member, adjacent)
                tree = fields.finalize()
                try:
                    initial = np.arange(4, dtype=np.int32)
                    member.from_numpy(initial)
                    adjacent.fill(71)
                    with closing(runtime.import_dense_view(ti.experimental.ndarray_view(member))) as sliced:
                        with module.kernel(symbol).bind(sliced).prepare(specialize=True) as ready:
                            ready.submit().wait()
                    np.testing.assert_array_equal(member.to_numpy(), initial + 1)
                    np.testing.assert_array_equal(adjacent.to_numpy(), np.full(4, 71))
                finally:
                    tree.destroy()
            # This kernel reads no explicit shape. Only physical addressing
            # depends on the row stride, which differs between these bindings.
            update, = (name for name, header in view["entries"].items()
                       if header["definition"].endswith(".update_second_row"))
            wide = runtime.ndarray("i32", (2, 3))
            narrow = runtime.ndarray("i32", (3, 2))
            zeros = np.zeros(6, np.int32)
            wide.write(zeros.tobytes())
            narrow.write(zeros.tobytes())
            with (module.kernel(update).bind(wide).prepare(specialize=True) as first,
                  module.kernel(update).bind(narrow).prepare(specialize=True) as second):
                first.submit().wait()
                second.submit().wait()
                first.submit().wait()
            np.testing.assert_array_equal(np.frombuffer(wide.read(), np.int32), [0, 0, 0, 14, 0, 0])
            np.testing.assert_array_equal(np.frombuffer(narrow.read(), np.int32), [0, 0, 7, 0, 0, 0])

    if ti.vulkan in targets:
        # A standalone Runtime can expose fewer capabilities than the
        # compiler's default Vulkan device. The helper must see that Runtime.
        import ctypes
        from taichi_forge_runtime.aot import Runtime, load_package
        from taichi_forge_runtime.aot import _c_api as abi

        ti.reset()
        with Runtime("vulkan") as runtime:
            api = runtime._api
            count = abi.UInt()
            api.call(api.ti_get_runtime_capabilities, runtime._handle, ctypes.byref(count), None)
            entries = (abi.CapabilityLevelInfo * count.value)()
            api.call(api.ti_get_runtime_capabilities, runtime._handle, ctypes.byref(count), entries)
            for item in entries:
                if abi.CAPABILITY_NAMES.get(item.capability) == "spirv_has_float64":
                    item.level = 0
            setter = api.library.ti_set_runtime_capabilities_ext
            setter.argtypes = [abi.Handle, abi.UInt, ctypes.POINTER(abi.CapabilityLevelInfo)]
            setter.restype = None
            api.call(setter, runtime._handle, count, entries)
            with load_package(runtime, output) as package:
                data = runtime.ndarray("i32", (4,))
                data.write(np.array([0, 10, 0, 0], np.int32).tobytes())
                package.module("unified_source").routed(data)
                runtime.wait()
                np.testing.assert_array_equal(np.frombuffer(data.read(), np.int32)[:3], [23, 8, 7])


def test_unified_shared_modules_relink_consumers_across_roots(tmp_path, monkeypatch):
    """An imported Final has no device-call edge. Keep its reader and skip Host-only imports."""
    from taichi_forge_runtime.aot import Runtime, load_package

    src, cache = tmp_path / "src", tmp_path / "cache"
    src.mkdir()
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    head = "import taichi_forge as ti\nfrom typing import Final\n"
    kernel = "@ti.kernel\ndef run(x: ti.i32) -> ti.i32:\n    return x + 2\n"
    shared = src / "scope_lib.py"
    other = src / "scope_host.py"
    original = head + "OFFSET: Final[int] = 5\n" + kernel
    shared.write_text(original, encoding="utf8")
    other.write_text("def read(): return 1\n", encoding="utf8")
    (src / "scope_bridge.py").write_text("from scope_lib import OFFSET as BIAS\n", encoding="utf8")
    (src / "scope_reader.py").write_text(
        head + "from scope_bridge import BIAS\nBIAS: Final[int]\n" + kernel.replace("+ 2", "+ BIAS"),
        encoding="utf8",
    )
    (src / "scope_first.py").write_text(
        "import scope_lib, scope_reader\n" + head + kernel.replace("+ 2", "+ 9"), encoding="utf8"
    )
    (src / "scope_second.py").write_text(
        "import scope_host\n" + head + kernel.replace("+ 2", "+ 4"), encoding="utf8"
    )
    ti.init(arch=ti.cpu, enable_fallback=False, offline_cache=False)

    def export(tag, directory=cache):
        monkeypatch.setenv("CODEX_TOOL_CALL_ID", tag)
        roots = [importlib.import_module(name) for name in ("scope_first", "scope_second")]
        try:
            ti.aot.export_package(
                roots, tmp_path / tag, source_root=src, arch=["x64"], files_only=True,
                build_cache=directory, artifact_format="unified-bc-library",
            )
        finally:
            for path in src.glob("*.py"):
                sys.modules.pop(path.stem, None)
        return json.loads((directory / "unified/latest.json").read_bytes())["produce"]

    try:
        export("baseline")
        other.write_text("def read(): return 4\n", encoding="utf8")
        host = export("host_only")
        assert host["rebuilt_modules"] == ["scope_host"]
        assert host["unified_root_emissions"] == 0
        assert (tmp_path / "host_only/code.tcm").read_bytes() == (tmp_path / "baseline/code.tcm").read_bytes()
        shared.write_text(
            head + "OFFSET: Final[int] = 7\n@ti.func\ndef triple(x: ti.i32) -> ti.i32:\n    return 3*x\n"
            + kernel.replace("x + 2", "triple(x)"), encoding="utf8",
        )
        other.write_text("def read(): return 7\n", encoding="utf8")
        selected = ["scope_host", "scope_lib", "scope_reader"]
        assert export("changed")["rebuilt_modules"] == selected
        export("reference", tmp_path / "clean")
        shared.write_text(original, encoding="utf8")
        other.write_text("def read(): return 1\n", encoding="utf8")
        assert export("reverted")["rebuilt_modules"] == selected
        for left, right in (("changed", "reference"), ("reverted", "baseline")):
            for name in ("package.json", "code.tcm"):
                assert (tmp_path / left / name).read_bytes() == (tmp_path / right / name).read_bytes()
    finally:
        ti.reset()

    with Runtime("cpu") as runtime, load_package(runtime, tmp_path / "host_only") as package:
        assert package.module("scope_host").read() == 4
        assert package.module("scope_reader").run(3) == 8

    with Runtime("cpu") as runtime, load_package(runtime, tmp_path / "changed") as package:
        assert package.module("scope_lib").run(3) == 9
        assert package.module("scope_reader").run(3) == 10
        assert package.module("scope_host").read() == 7
        assert package.module("scope_first").run(3) == 12
        assert package.module("scope_second").run(3) == 7


def test_unified_source_cache_selects_new_sibling_and_reuses_result(tmp_path, monkeypatch):
    """A directory cache and the implicit cache should both reach the local linker."""
    from taichi_forge_runtime.aot import Runtime, load_package

    src = tmp_path / "src"
    package = src / "model_scope"
    part = package / "coupon"
    part.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf8")
    (part / "__init__.py").write_text("", encoding="utf8")
    head = "import taichi_forge as ti\n"
    body = "@ti.kernel\ndef run(x: ti.i32) -> ti.i32:\n    return x + 1\n"
    (package / "other.py").write_text(head + body, encoding="utf8")
    model = part / "step.py"
    model.write_text(head + body, encoding="utf8")
    monkeypatch.syspath_prepend(str(src))
    monkeypatch.setenv("TI_AOT_BUILD_LOG", "1")
    from taichi_forge.aot._package_export.compilation import build_cache as _package_build_cache

    ti.init(arch=ti.cpu, offline_cache=True, offline_cache_file_path=str(tmp_path / "index"))
    root = importlib.import_module(package.name)
    cache = _package_build_cache.default_cache_directory(root, src, ["x64"], "unified-bc-library")
    assert cache.is_relative_to(tmp_path)

    def build(label, **options):
        output = tmp_path / label
        ti.aot.export_package(root, output, source_root=src, arch=["x64"], files_only=True,
                              artifact_format="unified-bitcode-library", **options)
        return output

    def stats():
        return json.loads((cache / "unified/latest.json").read_bytes())["produce"]

    try:
        initial = build("initial")
        assert (cache / "source-export/last-build").is_file()
        helper = part / "direction.py"
        helper.write_text(head + "@ti.func\ndef value(x: ti.i32) -> ti.i32:\n    return 4 * x\n", encoding="utf8")
        model.write_text(head + "from .direction import value\n" + body.replace("x + 1", "value(x)"), encoding="utf8")
        changed = build("changed", build_cache=cache)
        assert stats()["rebuilt_public_root"] == "model_scope.coupon"
        assert (changed / "host/model_scope/coupon/direction.py").exists()
        with monkeypatch.context() as scope:
            scope.setattr(subprocess, "run", lambda *_a, **_kw: pytest.fail("unchanged export started a worker"))
            same = build("identical")
        assert (same / "code.tcm").read_bytes() == (changed / "code.tcm").read_bytes()
        model.write_text(head + body, encoding="utf8")
        helper.unlink()
        reverted = build("reverted")
        assert stats()["rebuilt_public_root"] == "model_scope.coupon"
        assert not (reverted / "host/model_scope/coupon/direction.py").exists()
        assert json.loads((initial / "package.json").read_bytes()) == json.loads((reverted / "package.json").read_bytes())
    finally:
        sys.modules.pop(package.name, None)
        ti.reset()

    with Runtime("cpu") as rt, load_package(rt, changed) as deployed:
        assert deployed.module("model_scope.coupon.step").run(5) == 20
        assert deployed.module("model_scope.other").run(5) == 6


def test_relink_skips_decoding_unrelated_entry_projections(monkeypatch):
    import zlib
    from taichi_forge.aot._package_export.compilation.build_cache import PackageBuildCache
    from taichi_forge_build._kernel_update import _commit_declarations

    cache = object.__new__(PackageBuildCache)
    cache.entry_projections = {}
    for name in ("retired", "live"):
        cache.remember_projection(name, {"symbol": name}, {}, 1)
    empty = {key: {} for key in ("captures", "entry_families", "method_inputs", "layouts", "module_syntax",
                                 "toolchain_files", "call_offsets", "objects", "rejections", "entry_projections")}
    before = dict(empty, entry_projections=cache.entry_projections)
    monkeypatch.setattr(zlib, "decompress", lambda *_: pytest.fail("unrelated projection was decoded"))
    updated = _commit_declarations(before, empty, {"retired": None}, (), ())
    assert list(updated["entry_projections"]) == ["live"]


def test_unified_link_groups_units_without_opening_contracts(tmp_path):
    from taichi_forge.aot import _unified_package as linker
    from taichi_forge_runtime.aot._package_manifest import _EntryRecords

    # Immutable units are grouped by definition, regardless of admission data.
    entries = _EntryRecords({"step": {"definition": "scope.step", "admission": 0}},
                            {"recipes": [[0]], "fragments": ["{}"]})
    digest = hashlib.sha256(b"BC\xc0\xde").hexdigest()
    (tmp_path / "units.bin").write_bytes(b"BC\xc0\xde")
    (tmp_path / "units.index").write_text(f"{digest} 0 4\n", encoding="ascii")
    with zipfile.ZipFile(tmp_path / "part.zip", "w") as target:
        linker._write_units(target, tmp_path, linker._CompressedMembers(None),
                            {"step": digest}, {"entries": entries})
    assert not entries._cache


def test_import_only_preflight_uses_cached_requests_and_refreshes_edits(tmp_path, monkeypatch):
    import ast
    from taichi_forge.aot._package_export.compilation.preflight_cache import PreflightIndex
    from taichi_forge.tools import _host_inventory as inventory

    src = tmp_path / "src"
    src.mkdir()
    (src / "model.py").write_text("import params\n", encoding="utf8")
    helper = src / "params.py"
    helper.write_text("rate = 2\n", encoding="utf8")
    available = inventory.source_inventory(src)
    visited = []
    original = ast.parse

    def record(data, filename, **kwargs):
        visited.append(Path(filename).name)
        return original(data, filename=filename, **kwargs)

    def discover(snapshots=None):
        with PreflightIndex(tmp_path / "cache", inventory.__file__) as index:
            return inventory.audit_source_imports(available, roots=["model"], source_snapshots=snapshots,
                                                  import_index=index, include_type_checking=False)

    before = discover()
    with monkeypatch.context() as watched:
        watched.setattr(ast, "parse", record)
        repeated = discover()
        unchanged = visited.copy()
        helper.write_text("rate = 3\n", encoding="utf8")
        edited = discover()
        changed = visited.copy()
        snapshots = {}
        discover(snapshots)
    assert repeated == before and not unchanged
    assert changed == ["params.py"] and edited != before
    assert sorted(visited) == ["model.py", "params.py", "params.py"]
    assert snapshots["params"][1].body[0].value.value == 3


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_strides_are_proven_per_argument(tmp_path):
    """A compact sibling must not force a second lowering for an affine view."""
    from contextlib import closing
    import numpy as np
    from taichi_forge._lib import core
    from taichi_forge_runtime.aot import AotError, Runtime

    arch = ti.cfg.arch
    ti.init(arch=ti.cpu, offline_cache=False)

    @ti.kernel
    def increment(x: ti.types.ndarray(ti.i32, 1), other: ti.types.ndarray(ti.i32, 1)):
        for i in range(x.shape[0]):
            x[i] += other[i]

    producer = ti.aot.Module(artifact_format="unified-bc-library")
    prototype = ti.ndarray(ti.i32, 16)
    producer.add_kernel(increment, template_args={
        "x": ti.experimental.ndarray_view(prototype, slices=(slice(0, 16, 2),)),
        "other": ti.ndarray(ti.i32, 8),
    })
    path = tmp_path / "mixed.tcm"
    producer.archive(str(path))
    builder = ti.FieldsBuilder()
    builder.dense(ti.i, 8).place(ti.field(ti.i32), ti.field(ti.i32))
    schema = core.DenseSNodeSchema.capture(builder.ptr, []).to_json()
    builder.finalize()
    ti.reset()
    with Runtime(arch.name) as runtime, runtime.load_module(path) as library:
        kernel = library.kernel("increment")
        with runtime.dense_snode_group(schema, {}) as group, closing(runtime.ndarray("i32", (8,))) as right:
            left = group.member([[0, 0]], "i32")
            pad = group.member([[0, 1]], "i32")
            pad.fill(77)
            left.from_numpy(np.arange(8, dtype=np.int32))
            right.from_numpy(np.arange(8, dtype=np.int32) + 1)
            with ti.compile_profile() as profile:
                with kernel.bind(left, right).prepare(specialize=True) as call:
                    call.submit().wait()
            expected = np.arange(8, dtype=np.int32) * 2 + 1
            np.testing.assert_array_equal(pad.to_numpy(), np.full(8, 77))
            np.testing.assert_array_equal(left.to_numpy(), expected)
            stages = [row["path"].split("/")[-1] for row in profile.records(include_python=False)]
            assert "cpp.unified.prepare.lower_array_layouts" not in stages
            with ti.compile_profile() as fallback:
                for _ in range(2):
                    with pytest.raises(AotError, match="compiler-proven runtime stride"):
                        kernel.bind(right, left).prepare(specialize=True)
            assert sum(int(row["calls"]) for row in fallback.records(include_python=False)
                       if row["path"].endswith("cpp.unified.prepare.lower_array_layouts")) == 1
            np.testing.assert_array_equal(left.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_reads_only_selected_scalars_and_used_extents(tmp_path):
    from contextlib import closing
    from taichi_forge_runtime.aot import AotError, Runtime, Scalar

    @ti.kernel
    def write(data: ti.types.ndarray(ti.i32, 1), bias: ti.i32, delta: ti.i32, unused: ti.f32):
        data[0] = data.shape[0] + bias + delta

    arch = ti.cfg.arch.name
    archive = tmp_path / "projected.tcm"
    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(write)
    module.archive(str(archive))
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(archive) as loaded:
        kernel = loaded.kernel("write")
        for size, bias, delta, miss in ((3, 1, 3, True), (3, 1, 7, False),
                                        (4, 1, 7, True), (4, 2, 7, True)):
            with closing(runtime.ndarray("i32", (size,))) as data:
                bound = kernel.bind(data, Scalar("i32", bias), Scalar("i32", delta), Scalar("f32", 1.0))
                with ti.compile_profile() as profile, bound.prepare(specialize=True, constant_args=(1,)) as call:
                    call.submit().wait()
                assert data.to_numpy()[0] == size + bias + delta
                actual = any(row["path"].endswith("cpp.unified.prepare.compile")
                             for row in profile.records(include_python=False))
                assert actual == miss
                if not miss:
                    with pytest.raises(AotError, match="integer scalar"):
                        bound.prepare(specialize=True, constant_args=(3,))


@test_utils.test(arch=ti.vulkan, offline_cache=False)
def test_unified_vulkan_projects_layout_per_control_flow(tmp_path):
    from contextlib import closing
    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.kernel
    def choose(x: ti.types.ndarray(ti.i32, 2), y: ti.types.ndarray(ti.i32, 2), branch: ti.i32):
        for j in range(2):
            if branch != 0:
                x[1, j] += 1
            else:
                y[1, j] += 2

    archive = tmp_path / "choose.tcm"
    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(choose)
    module.archive(str(archive))
    ti.reset()
    with Runtime("vulkan") as runtime, runtime.load_module(archive) as loaded:
        kernel = loaded.kernel("choose")
        # The prepared branch fixes which row pitch is embedded in the shader.
        for branch, a, b, miss in ((1, 3, 2, True), (1, 3, 5, False), (1, 5, 5, True),
                                   (0, 3, 5, True), (0, 5, 5, False), (0, 5, 2, True),
                                   (1, 3, 2, False)):
            with closing(runtime.ndarray("i32", (2, a))) as x, closing(runtime.ndarray("i32", (2, b))) as y:
                x.fill(0)
                y.fill(0)
                bound = kernel.bind(x, y, Scalar("i32", branch))
                with ti.compile_profile() as profile, bound.prepare(specialize=True, constant_args=(2,)) as call:
                    call.submit().wait()
                actual = any(row["path"].endswith("cpp.unified.prepare.compile")
                             for row in profile.records(include_python=False))
                assert actual == miss, (branch, a, b)
                for data, width, delta in ((x, a, branch), (y, b, (1 - branch) * 2)):
                    expected = np.zeros((2, width), np.int32)
                    expected[1, :2] = delta
                    np.testing.assert_array_equal(data.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_inspects_nested_descriptor_forwarding(tmp_path):
    from contextlib import closing
    import numpy as np
    from taichi_forge_runtime.aot import Runtime

    @ti.real_func
    def fetch(values: ti.types.ndarray(ti.i32, 2)) -> ti.i32:
        return values[1, 0] + values.shape[1]

    @ti.real_func
    def pair(second: ti.types.ndarray(ti.i32, 2), first: ti.types.ndarray(ti.i32, 2)) -> ti.i32:
        return fetch(first) * 100 + fetch(second)

    @ti.kernel
    def step(x: ti.types.ndarray(ti.i32, 2), y: ti.types.ndarray(ti.i32, 2), out: ti.types.ndarray(ti.i32, 1)):
        out[0] = pair(y, x)
        out[1] = pair(x, x)

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(step)
    archive = tmp_path / "forwarded.tcm"
    module.archive(str(archive))
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(archive) as loaded:
        with ti.compile_profile() as profile:
            kernel = loaded.kernel("step")
        stages = {row["path"].split("/")[-1] for row in profile.records(include_python=False)}
        assert "cpp.unified.prepare.inspect_arguments" in stages
        assert "cpp.unified.prepare.read_kernel" not in stages
        for a, b, miss in ((3, 2, True), (3, 5, True), (2, 3, True), (3, 2, False)):
            with closing(runtime.ndarray("i32", (2, a))) as x, closing(runtime.ndarray("i32", (2, b))) as y:
                with closing(runtime.ndarray("i32", (2,))) as out:
                    x.from_numpy(np.arange(2 * a, dtype=np.int32).reshape(2, a))
                    y.from_numpy(np.arange(2 * b, dtype=np.int32).reshape(2, b) + 7)
                    with ti.compile_profile() as prepare, kernel.bind(x, y, out).prepare(specialize=True) as ready:
                        ready.submit().wait()
                    reads = sum(int(row["calls"]) for row in prepare.records(include_python=False)
                                if row["path"].endswith("cpp.unified.prepare.read_kernel"))
                    assert reads == int(miss)
                    np.testing.assert_array_equal(out.to_numpy(), [200 * a + 2 * b + 7, 202 * a])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_private_vector_lanes_preserve_snapshots(tmp_path):
    from contextlib import closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    vec = ti.types.vector(3, ti.i32)

    @ti.real_func
    def project(v: vec, scale: ti.i32) -> ti.i32:
        a = v * scale
        b = v + ti.Vector([3, 5, 7])
        return a[2] - a[0] + b[1] * 2 + a[2]

    @ti.kernel
    def step(values: ti.types.ndarray(vec, 1), out: ti.types.ndarray(ti.i32, 1), mode: ti.i32):
        for i in out:
            original = values[i]
            values[i] = ti.Vector([0, 0, 0])
            if mode:
                out[i] = project(original, 3) + original[0]
            else:
                out[i] = original[1] - project(original, 2)

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(step)
    archive = tmp_path / "lanes.tcm"
    module.archive(str(archive))
    arch = ti.cfg.arch.name
    ti.reset()

    with Runtime(arch) as runtime, runtime.load_module(archive) as loaded:
        kernel = loaded.kernel("step")
        with closing(runtime.ndarray("i32", (19,), element_shape=(3,))) as values, closing(
            runtime.ndarray("i32", (19,))
        ) as out:
            for batch, mode in enumerate((1, 0, 1)):
                inputs = np.arange(57, dtype=np.int32).reshape(19, 3) - batch * 11
                values.from_numpy(inputs)
                bound = kernel.bind(values, out, Scalar("i32", mode))
                with bound.prepare(specialize=True, constant_args=(2,)) as call:
                    call.submit().wait()
                x, y, z = inputs.T
                p = (2 * z - x) * (3 if mode else 2) + (y + 5) * 2
                np.testing.assert_array_equal(out.to_numpy(), p + x if mode else y - p)
                np.testing.assert_array_equal(values.to_numpy(), np.zeros_like(inputs))


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_private_joins_keep_guarded_reads_and_loop_state(tmp_path):
    from contextlib import closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.real_func
    def choose(x: ti.i32, y: ti.i32, enable: ti.i32) -> ti.i32:
        u = x
        v = y
        if enable != 0:
            u = y
            v = x
        if u < v:
            v = 7
        k = 0
        while k < 3:
            if k == 1 and enable != 0:
                u = u + k
            else:
                u = u - v
            k += 1
        return 3 * u + v

    @ti.kernel
    def probe(src: ti.types.ndarray(ti.i32, 1), dst: ti.types.ndarray(ti.i32, 1), mode: ti.i32):
        for i in dst:
            x = src[i]
            y = src[i] + 9
            a = ti.Vector([x, y, x + y]) * 2
            u = choose(a[0], a[1], mode ^ (i & 1))
            if i > 0:
                u += src[i-1]
            for j in range(3):
                if j < mode:
                    u += a[2]
            dst[i] = u

    inputs = np.arange(-60, 61, dtype=np.int32)
    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(probe)
    archive = tmp_path / "joins.tcm"
    module.archive(str(archive))
    arch = ti.cfg.arch.name
    ti.reset()

    def reference(i, mode):
        x = int(inputs[i])
        u, v = 2 * x, 2 * (x + 9)
        enable = mode ^ (i & 1)
        if enable:
            u, v = v, u
        if u < v:
            v = 7
        for k in range(3):
            u = u + k if k == 1 and enable else u - v
        return 3 * u + v + (int(inputs[i - 1]) if i else 0) + mode * (4 * x + 18)

    with Runtime(arch) as runtime, runtime.load_module(archive) as loaded:
        kernel = loaded.kernel("probe")
        with closing(runtime.ndarray("i32", inputs.shape)) as src, closing(
            runtime.ndarray("i32", inputs.shape)
        ) as dst:
            src.from_numpy(inputs)
            for mode in (0, 1, 2, 3, 0):
                bound = kernel.bind(src, dst, Scalar("i32", mode))
                with bound.prepare(specialize=True, constant_args=(2,)) as call:
                    call.submit().wait()
                np.testing.assert_array_equal(dst.to_numpy(), [reference(i, mode) for i in range(len(inputs))])


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_private_values_across_helper_branches_and_iterations(tmp_path):
    from contextlib import closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.real_func
    def accumulate(x: ti.i32, n: ti.i32) -> ti.i32:
        total = x
        for j in range(n):
            v = x + j
            if (j + x) % 2 == 0:
                v = v * 3
            else:
                v = v + 5
            total = total * 2 + v
        return total

    @ti.kernel
    def step(values: ti.types.ndarray(ti.i32, 1), n: ti.i32):
        for i in values:
            x = values[i]
            values[i] = accumulate(x, n) + accumulate(x + 1, n)

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(step)
    archive = tmp_path / "locals.tcm"
    module.archive(str(archive))
    arch = ti.cfg.arch.name
    ti.reset()

    def reference(x, n):
        total = x
        for j in range(n):
            v = x + j
            total = total * 2 + (3 * v if v % 2 == 0 else v + 5)
        return total

    with Runtime(arch) as runtime, runtime.load_module(archive) as loaded:
        kernel = loaded.kernel("step")
        with closing(runtime.ndarray("i32", (19,))) as values:
            for batch, n in enumerate((4, 0, 1, 4)):
                inputs = np.arange(19, dtype=np.int32) + batch
                values.from_numpy(inputs)
                bound = kernel.bind(values, Scalar("i32", n))
                with bound.prepare(specialize=True, constant_args=(1,)) as call:
                    call.submit().wait()
                expected = [reference(x, n) + reference(x + 1, n) for x in inputs]
                np.testing.assert_array_equal(values.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=True)
def test_unified_prunes_inactive_calls_when_probing_forwarded_scalar(tmp_path):
    _check_guarded_helper_expansion(tmp_path, defer=True)


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_unified_strict_gpu_keeps_helper_expansion_order(tmp_path):
    _check_guarded_helper_expansion(tmp_path, defer=False)


def _check_guarded_helper_expansion(tmp_path, *, defer):
    from contextlib import closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.real_func
    def tile(x: ti.types.ndarray(ti.i32, 1), base: ti.i32) -> ti.i32:
        value = base
        for i in ti.static(range(24)):
            value += x[i]
        return value

    @ti.real_func
    def large(x: ti.types.ndarray(ti.i32, 1), gain: ti.i32) -> ti.i32:
        value = gain
        for j in ti.static(range(40)):
            value = tile(x, value)
        x[0] = value
        return value

    @ti.real_func
    def guarded(x: ti.types.ndarray(ti.i32, 1), active: ti.i32, gain: ti.i32) -> ti.i32:
        result = 7
        if active:
            result = large(x, gain)
        return result

    @ti.kernel
    def step(x: ti.types.ndarray(ti.i32, 1), active: ti.i32, gain: ti.i32):
        x[1] = guarded(x, active, gain)

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(step)
    archive = tmp_path / "guarded.tcm"
    module.archive(str(archive))
    cpu = ti.cfg.arch == ti.cpu
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(archive) as loaded:
        kernel = loaded.kernel("step")
        with closing(runtime.ndarray("i32", (24,))) as x:
            def run(epoch, active, gain, constants):
                values = np.arange(24, dtype=np.int32) + epoch
                x.from_numpy(values)
                bound = kernel.bind(x, Scalar("i32", active), Scalar("i32", gain))
                with ti.compile_profile() as profile, bound.prepare(specialize=True, constant_args=constants) as call:
                    call.submit().wait()
                if active:
                    values[0] = gain + 40 * values.sum()
                values[1] = values[0] if active else 7
                np.testing.assert_array_equal(x.to_numpy(), values)
                return profile.records(include_python=False)

            inlines = []
            for epoch, (active, gain) in enumerate(((0, 2), (0, 3), (0, 4), (1, 5), (1, 6))):
                records = run(epoch, active, gain, (1, 2))

                def calls(name):
                    return sum(int(row["calls"]) for row in records if row["path"].endswith(name))

                if cpu:
                    assert calls("cpp.unified.prepare.compile") == int(epoch in (0, 3, 4))
                    assert calls("check_forwarded_scalar") == int(epoch in (1, 4))
                inlines.append(calls("cpp.unified.prepare.inline_helper"))
            if defer:
                # Only the active path should inline the large effectful callee.
                assert 0 < inlines[0] < inlines[3]
            else:
                # Strict GPU calls expand the same helpers before folding either branch.
                assert 0 < inlines[0] == inlines[3]
            if cpu:
                # The CPU reuse proof observes the same disabled branch.
                assert inlines[0] == inlines[1]
                assert inlines[2] == 0

            # Fix only gain. The same specialization must still respect a live flag
            # and perform the write to x[0] exactly when the caller requests it.
            for epoch, active in enumerate((0, 1, 0), start=5):
                run(epoch, active, 7, (2,))


@test_utils.test(arch=[ti.cuda, ti.vulkan], offline_cache=False, fast_math=True)
def test_unified_guarded_gpu_updates_keep_shared_atomics(tmp_path):
    from contextlib import closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.real_func
    def update(rows: ti.types.ndarray(ti.i32, 2), lane: ti.i32):
        # Unroll enough loads for the nested call to reach the deferral threshold.
        value = rows[lane, 0]
        for j in ti.static(range(1, 25)):
            value += rows[lane, j]
        rows[lane, 0] = value

    @ti.real_func
    def accumulate(rows: ti.types.ndarray(ti.i32, 2), counts: ti.types.ndarray(ti.i32, 1), lane: ti.i32):
        for j in ti.static(range(40)):
            update(rows, lane)
        # Each lane owns its row, but all lanes contend for the same counter.
        ticket = ti.atomic_add(counts[0], 1)
        rows[lane, 0] += ticket

    @ti.real_func
    def guarded(rows: ti.types.ndarray(ti.i32, 2), counts: ti.types.ndarray(ti.i32, 1), lane: ti.i32, active: ti.i32):
        if active:
            accumulate(rows, counts, lane)

    @ti.kernel
    def step(rows: ti.types.ndarray(ti.i32, 2), counts: ti.types.ndarray(ti.i32, 1), active: ti.i32):
        for lane in range(rows.shape[0]):
            guarded(rows, counts, lane, active)

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(step)
    archive = tmp_path / "atomic.tcm"
    module.archive(str(archive))
    arch = ti.cfg.arch.name
    ti.reset()

    n = 1024
    with Runtime(arch) as runtime, runtime.load_module(archive) as loaded:
        kernel = loaded.kernel("step")
        with closing(runtime.ndarray("i32", (n, 25))) as rows, closing(runtime.ndarray("i32", (1,))) as counts:
            initial = np.arange(n * 25, dtype=np.int32).reshape(n, 25)
            inlines = []
            for active in (0, 1, 0):
                rows.from_numpy(initial)
                counts.from_numpy(np.array([5], dtype=np.int32))
                bound = kernel.bind(rows, counts, Scalar("i32", active))
                with ti.compile_profile() as profile, bound.prepare(specialize=True, constant_args=(2,)) as call:
                    call.submit().wait()
                inlines.append(sum(int(row["calls"]) for row in profile.records(include_python=False)
                                   if row["path"].endswith("cpp.unified.prepare.inline_helper")))
                assert counts.to_numpy()[0] == 5 + n * active
                if active:
                    result = rows.to_numpy()
                    np.testing.assert_array_equal(result[:, 1:], initial[:, 1:])
                    tickets = result[:, 0] - initial[:, 0] - 40 * initial[:, 1:].sum(axis=1)
                    np.testing.assert_array_equal(np.sort(tickets), np.arange(n) + 5)
                else:
                    np.testing.assert_array_equal(rows.to_numpy(), initial)
            assert 0 < inlines[0] < inlines[1]


@pytest.mark.parametrize("writes", [False, True])
@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_shares_repeated_cpu_helper_after_binding(tmp_path, writes):
    from contextlib import closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.real_func
    def tile(values: ti.types.ndarray(ti.f32, 2), row: ti.i32, scale: ti.f32) -> ti.f32:
        v = scale
        for j in ti.static(range(24)):
            v = v + values[row, j]
        return v

    @ti.real_func
    def reduce_tiles(values: ti.types.ndarray(ti.f32, 2), row: ti.i32) -> ti.f32:
        v = 0.0
        # The repeated leaf becomes large only after expanding its nested calls.
        for j in ti.static(range(32)):
            v = tile(values, row, v)
        if ti.static(writes):
            values[row, 0] = v
        return v

    @ti.real_func
    def guarded(values: ti.types.ndarray(ti.f32, 2), row: ti.i32, enabled: ti.i32) -> ti.f32:
        result = 0.0
        if enabled:
            result = reduce_tiles(values, row)
        return result

    @ti.kernel
    def step(x: ti.types.ndarray(ti.f32, 2), y: ti.types.ndarray(ti.f32, 2),
             out: ti.types.ndarray(ti.f32, 1), paired: ti.i32):
        for i in range(4):
            v = reduce_tiles(x, i)
            if ti.static(writes):
                # The guard only becomes constant after binding the wrapper.
                v += guarded(y, i, paired)
            else:
                if paired:
                    v += reduce_tiles(y, i)
            out[i] = v

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(step)
    archive = tmp_path / "tiles.tcm"
    module.archive(str(archive))
    ti.reset()
    with Runtime("cpu") as runtime, runtime.load_module(archive) as loaded:
        kernel = loaded.kernel("step")
        with closing(runtime.ndarray("f32", (4, 24))) as x, closing(runtime.ndarray("f32", (4, 27))) as y:
            with closing(runtime.ndarray("f32", (4,))) as out:
                # Both calls, one live call, then a cached pair with new data.
                inlines = []
                for epoch, mode in enumerate((1, 0, 1)):
                    a = np.arange(96, dtype=np.float32).reshape(4, 24) + epoch
                    b = np.arange(108, dtype=np.float32).reshape(4, 27) + 31 + epoch
                    x.from_numpy(a)
                    y.from_numpy(b)
                    bound = kernel.bind(x, y, out, Scalar("i32", mode))
                    with ti.compile_profile() as profile, bound.prepare(specialize=True, constant_args=(3,)) as call:
                        call.submit().wait()
                    first, second = 32 * a.sum(1), 32 * b[:, :24].sum(1)
                    np.testing.assert_array_equal(out.to_numpy(), first + mode * second)
                    np.testing.assert_array_equal(x.to_numpy()[:, 0], first if writes else a[:, 0])
                    np.testing.assert_array_equal(y.to_numpy()[:, 0], second if writes and mode else b[:, 0])
                    stages = profile.records(include_python=False)

                    def calls(stage):
                        return sum(int(row["calls"]) for row in stages if row["path"].endswith(stage))

                    shared = int(epoch == 0 and not writes)
                    assert calls("cpp.unified.prepare.shared_cpu_function") == shared
                    assert calls("cpp.compile.llvm.function_body_emit") == shared
                    assert calls("cpp.unified.prepare.compile") == int(epoch != 2)
                    inlines.append(calls("cpp.unified.prepare.inline_helper"))
                if writes:
                    # The second effectful body is copied only for the live call.
                    assert inlines[0] == inlines[1] + 1
                    assert inlines[2] == 0


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_unified_inlined_frame_keeps_values_and_descriptor_identity(tmp_path):
    from contextlib import closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    pair = ti.types.vector(2, ti.i32)

    @ti.real_func
    def update(v: pair, data: ti.types.ndarray(ti.i32, 1), i: ti.i32, shift: ti.i32) -> pair:
        data[i] += v[0] + shift
        return ti.Vector([data[i], v[1] - v[0]])

    @ti.real_func
    def combine(v: pair, a: ti.types.ndarray(ti.i32, 1), b: ti.types.ndarray(ti.i32, 1),
                i: ti.i32, shift: ti.i32) -> ti.i32:
        first = update(v, a, i, shift)
        second = update(first, b, i, -shift)
        return first[0] + second[0] * 3 + second[1] * 5 + a[i]

    @ti.kernel
    def step(x: ti.types.ndarray(ti.i32, 1), y: ti.types.ndarray(ti.i32, 1),
             out: ti.types.ndarray(ti.i32, 1), shift: ti.i32, alias: ti.i32):
        for i in out:
            v = ti.Vector([x[i], y[i]])
            if alias:
                out[i] = combine(v, x, x, i, shift)
            else:
                out[i] = combine(v, y, x, i, shift)

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(step)
    archive = tmp_path / "frames.tcm"
    module.archive(str(archive))
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(archive) as loaded:
        kernel = loaded.kernel("step")
        with closing(runtime.ndarray("i32", (17,))) as x, closing(runtime.ndarray("i32", (17,))) as y, closing(
            runtime.ndarray("i32", (17,))
        ) as out:
            for alias, shift in ((0, 2), (1, 4), (0, -7), (1, -3)):
                a = np.arange(17, dtype=np.int32) - shift
                b = 3 * a + 9
                x.from_numpy(a)
                y.from_numpy(b)
                bound = kernel.bind(x, y, out, Scalar("i32", shift), Scalar("i32", alias))
                with bound.prepare(specialize=True, constant_args=(4,)) as call:
                    call.submit().wait()
                first = (a if alias else b) + a + shift
                second = (first if alias else a) + first - shift
                expected = first + second * 3 + (b - a - first) * 5 + (second if alias else first)
                np.testing.assert_array_equal(out.to_numpy(), expected)
                np.testing.assert_array_equal(x.to_numpy(), second)
                np.testing.assert_array_equal(y.to_numpy(), b if alias else first)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_bound_predicates_keep_runtime_inputs_and_loop_state(tmp_path):
    from contextlib import closing

    import numpy as np
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.real_func
    def update(x: ti.i32, mode: ti.i32, live: ti.i32) -> ti.i32:
        value = x
        if ((mode & 3) ^ 2) == 0:
            for j in range(3):
                if (live & 1) == (j & 1):
                    value = value * 2 + j
        elif mode < 0:
            value += live
        else:
            value -= live
        return value

    @ti.kernel
    def step(values: ti.types.ndarray(ti.i32, 1), mode: ti.i32, live: ti.i32):
        for i in values:
            values[i] = update(values[i], mode, live) + update(i, live, mode)

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(step)
    archive = tmp_path / "guarded_integer.tcm"
    module.archive(str(archive))
    arch = ti.cfg.arch.name
    ti.reset()

    def reference(x, mode, live):
        if ((mode & 3) ^ 2) == 0:
            for j in range(3):
                if (live & 1) == (j & 1):
                    x = x * 2 + j
            return x
        return x + live if mode < 0 else x - live

    with Runtime(arch) as runtime, runtime.load_module(archive) as loaded:
        kernel = loaded.kernel("step")
        with closing(runtime.ndarray("i32", (17,))) as values:
            # The same helper is called with the fixed and live slots reversed.
            for mode, live in ((2, 0), (2, 1), (-3, 2), (0, -2), (-2, -1), (2, 3)):
                inputs = np.arange(17, dtype=np.int32) - live
                values.from_numpy(inputs)
                bound = kernel.bind(values, Scalar("i32", mode), Scalar("i32", live))
                with bound.prepare(specialize=True, constant_args=(1,)) as call:
                    call.submit().wait()
                expected = [reference(x, mode, live) + reference(i, live, mode) for i, x in enumerate(inputs)]
                np.testing.assert_array_equal(values.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_unified_only_specializes_scalars_in_selected_helper_calls(tmp_path):
    from contextlib import closing
    from taichi_forge_runtime.aot import Runtime, Scalar

    @ti.real_func
    def combine(value: ti.i32, shared: ti.i32) -> ti.i32:
        return 10 * value + shared

    @ti.kernel
    def choose(out: ti.types.ndarray(ti.i32, 1), mode: ti.i32, x: ti.i32, y: ti.i32, common: ti.i32):
        if mode == 0:
            out[0] = combine(x, common)
        else:
            out[0] = combine(y, common + 1)

    module = ti.aot.Module(artifact_format="unified-bc-library")
    module.add_kernel(choose)
    archive = tmp_path / "guarded.tcm"
    module.archive(str(archive))
    arch = ti.cfg.arch.name
    ti.reset()
    with Runtime(arch) as runtime, runtime.load_module(archive) as loaded, closing(runtime.ndarray("i32", (1,))) as out:
        kernel = loaded.kernel("choose")

        def run(mode, x, y, common, miss, *, fixed=True):
            args = (1, 2, 3, 4) if fixed else (2, 3, 4)
            bound = kernel.bind(out, *(Scalar("i32", v) for v in (mode, x, y, common)))
            with ti.compile_profile() as profile, bound.prepare(specialize=True, constant_args=args) as call:
                call.submit().wait()
            assert out.to_numpy()[0] == (10 * x + common if mode == 0 else 10 * y + common + 1)
            compiled = any(row["path"].endswith("cpp.unified.prepare.compile")
                           for row in profile.records(include_python=False))
            assert compiled == miss, (mode, x, y, common, fixed)

        run(0, 2, 3, 4, True)
        run(0, 2, 9, 4, False)  # y is only read in the inactive arm
        run(0, 2, 9, 6, True)   # common is read in both arms
        run(-3, 2, 9, 6, True)
        run(-3, 7, 9, 6, False)
        run(-3, 7, 8, 6, True)
        run(0, 2, 8, 4, False)
        # A live predicate cannot justify dropping either selected scalar.
        run(0, 2, 9, 4, True, fixed=False)
        run(0, 2, 8, 4, True, fixed=False)
        run(1, 2, 8, 4, False, fixed=False)
