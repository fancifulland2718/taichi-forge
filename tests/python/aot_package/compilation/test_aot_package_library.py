"""Prepared library entries, transfers and local value proofs."""

import ast
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import taichi_forge as ti
from taichi_forge._lib import utils
from tests import test_utils
from taichi_forge_runtime.aot import Runtime, load_package

from tests.python.aot_package.support.fixtures import _source_package


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_library_prepares_parallel_range_schedules(tmp_path, monkeypatch):
    from itertools import product
    from taichi_forge.aot._component import _ComponentCode

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, reset: bool, add: bool):
        self.n, self.reset, self.add = n, reset, add
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('reset', choices=(False, True))
        scope.static('add', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
        scope.gain = scope.field(ti.i32, shape=())
    @ti.func
    def add_and_scale(self, offset, factor: ti.i32):
        for i in range(self.n):
            self.out[i] += offset
        self.gain[None] = 0
        for i in range(self.n):
            self.out[i] *= factor
    @ti.func
    def fill_from_reference(self, gain: ti.template()):
        self.gain[None] = 12
        for i in range(self.n):
            self.out[i] = gain
    @ti.kernel
    def reference_step(self):
        if ti.static(self.add):
            self.fill_from_reference(self.gain[None])
    @ti.kernel
    def step(self, value: ti.i32):
        if ti.static(self.reset):
            ti.loop_config(block_dim=64)
            for i in range(self.n):
                self.out[i] = value + i
            for i in range(self.n):
                self.out[i] *= 2
        else:
            ti.loop_config(block_dim=128)
            for i in range(self.n):
                self.out[i] = value - i
        if ti.static(self.add):
            self.add_and_scale(self.gain[None], factor=self.gain[None])
'''
    tasks = []
    original = _ComponentCode.export

    def observe(code, module, name):
        result = original(code, module, name)
        if code.entry_definition[1] == 'Model.step':
            tasks.extend(code.runtime.prog._kernel_task_manifest(code.kernel.compiled_kernels[code.key]))
        return result

    monkeypatch.setattr(_ComponentCode, 'export', observe)
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [v for v in manifest['entries'].values() if v['definition'].endswith('.Model.step')]
    assert len(entries) == 1  # both independent schedule axes share one caller
    assert {v['name'] for v in entries[0]['captures'] if 'prepare_static' in v} == {'reset', 'add'}
    parallel = [task for task in tasks if task['task_type'] == 'range_for']
    assert len(parallel) == 5, tasks
    assert parallel[0]['selected_block_size'] == 64
    assert parallel[2]['selected_block_size'] == 128
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for flags in product((False, True), repeat=2):
            for n in (1, 3, 513):
                aot, jit = code.host.Model(n, *flags), package.model.Model(n, *flags)
                for value in (2, 11):
                    gain = np.asarray(value + 1, dtype=np.int32)
                    aot.gain.from_numpy(gain)
                    jit.gain.from_numpy(gain)
                    aot.step(value)
                    jit.step(value)
                    np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
                    assert aot.gain.to_numpy().item() == (0 if flags[1] else gain.item())
                aot.reference_step()
                jit.reference_step()
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
                if flags[1]:
                    np.testing.assert_array_equal(aot.out.to_numpy(), np.full(n, 12))


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_specialization_preserves_live_ranges(tmp_path, monkeypatch):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, int(enabled)
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.value('enabled', ti.i32, affects_plan=True)
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.kernel
    def step(self, live_count: ti.i32):
        if ti.static(self.enabled):
            for i in range(self.n):
                self.out[i] = i + 7
        else:
            for i in range(self.n):
                self.out[i] = i - 5
        for i in range(live_count):
            self.out[i] += 11
'''
    cuda = ti.lang.impl.current_cfg().arch == ti.cuda
    if cuda:
        source = source.replace("scope.value('enabled', ti.i32, affects_plan=True)",
                                "scope.static('enabled', choices=(0, 1))")
    package = _source_package(tmp_path, monkeypatch, source)
    ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library' if cuda else 'bc')
    with Runtime('cuda' if cuda else 'cpu') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for enabled in (False, True):
            aot, jit = code.host.Model(13, enabled), package.model.Model(13, enabled)
            for live_count in (0, 0, 13, 13, 2, 2):
                aot.step(live_count)
                jit.step(live_count)
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
            ready = next(iter(aot._forge_package_calls.values()))
            assert ready.prepared is not None and ready.specialize


@pytest.mark.parametrize('helper_decorator', ['real_func', 'func'])
@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_prepared_library_range_refines_linked_helpers(tmp_path, monkeypatch, helper_decorator):
    from taichi_forge._lib import core

    source = '''import taichi_forge as ti
@ti.real_func
def helper(value: ti.i32) -> ti.i32:
    return value * 3 + 1
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.kernel
    def step(self, live_count: ti.i32):
        if ti.static(self.n):
            if ti.static(self.enabled):
                for i in range(self.n):
                    self.out[i] = helper(i)
            else:
                for i in range(self.n):
                    self.out[i] = helper(i) + 10
        for i in range(live_count):
            self.out[i] += 11
'''
    source = source.replace('@ti.real_func', '@ti.' + helper_decorator)
    package = _source_package(tmp_path, monkeypatch, source)
    ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        owners = []
        for n, enabled in ((7, False), (257, True), (7, True)):
            owner = code.host.Model(n, enabled)
            before = core.query_int64('cuda_artifact_entry_points_loaded')
            owner.step(0)  # Library first use automatically prepares its fixed facts.
            assert core.query_int64('cuda_artifact_entry_points_loaded') - before == 2
            before = core.query_int64('cuda_artifact_entry_points_loaded')
            owner.step(0)
            assert core.query_int64('cuda_artifact_entry_points_loaded') == before
            ready = next(iter(owner._forge_package_calls.values()))
            assert ready.prepared is not None and ready.specialize
            for count in (n, n, 2, 2):
                owner.step(count)
                expected = np.arange(n, dtype=np.int32) * 3 + 1 + (0 if enabled else 10)
                expected[:count] += 11
                np.testing.assert_array_equal(owner.out.to_numpy(), expected)
            owners.append((owner, expected))
        for owner, expected in owners:
            np.testing.assert_array_equal(owner.out.to_numpy(), expected)


@test_utils.test(arch=ti.cuda, offline_cache=False, saturating_grid_dim=2)
def test_package_prepared_library_block_helpers_keep_cooperation(tmp_path, monkeypatch):
    source = '''import taichi_forge as ti
@ti.real_func
def helper(value: ti.i32) -> ti.i32:
    return value * 3
@ti.data_oriented
class Model:
    def __init__(self, n: int, block: int):
        self.n, self.block = n, block
        scope = ti.experimental.ResourceScope(self)
        scope.dim('block')
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.kernel
    def step(self, gain: ti.i32):
        ti.loop_config(block_dim=self.block)
        for work in range(self.n * self.block):
            values = ti.simt.block.SharedArray((64,), ti.i32)
            lane, group = work % self.block, work // self.block
            values[lane] = helper(work) + gain
            ti.simt.block.sync()
            if lane == 0:
                self.out[group] = values[1]
            ti.simt.block.sync()
'''
    package = _source_package(tmp_path, monkeypatch, source)
    ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        models = [code.host.Model(n, block) for n, block in ((1, 32), (7, 64), (257, 32))]
        for gain in (2, 9):
            for owner in reversed(models):
                owner.step(gain)
            for owner in models:
                np.testing.assert_array_equal(
                    owner.out.to_numpy(), (np.arange(owner.n) * owner.block + 1) * 3 + gain)


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize('target_guard', (
    'ti.lang.impl.current_cfg().arch in (ti.cuda, ti.vulkan)',
    'not ti.cfg.arch != ti.cuda',
))
def test_package_target_guard_keeps_prepared_schedule_parallel(tmp_path, monkeypatch, target_guard):
    from time import perf_counter
    from taichi_forge._lib import core
    from taichi_forge.aot._component import _ComponentCode

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, block: int, enabled: bool):
        self.n, self.block, self.enabled = n, block, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.dim('block')
        scope.static('enabled', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.kernel
    def step(self, gain: ti.i32):
        if ti.static(self.enabled):
            for i in range(self.n):
                self.out[i] = -2
            if ti.static(TARGET_GUARD):
                ti.loop_config(block_dim=self.block)
            for work in range(self.n * self.block):
                values = ti.simt.block.SharedArray((64,), ti.i32)
                lane, group = work % self.block, work // self.block
                values[lane] = work * 3 + gain
                ti.simt.block.sync()
                if lane == 0:
                    self.out[group] = values[1]
                ti.simt.block.sync()
        else:
            for i in range(self.n):
                self.out[i] = -1
'''.replace('TARGET_GUARD', target_guard)
    package = _source_package(tmp_path, monkeypatch, source)
    cases = ((7, 32, False), (7, 32, True), (257, 64, True))
    references = []
    for n, block, enabled in cases:
        owner = package.model.Model(n, block, enabled)
        owner.step(9)
        result = owner.out.to_numpy()
        np.testing.assert_array_equal(result, (np.arange(n) * block + 1) * 3 + 9
                                      if enabled else np.full(n, -1))
        for _ in range(10):
            owner.step(9)
        ti.sync()
        started = perf_counter()
        for _ in range(200):
            owner.step(9)
        ti.sync()
        print('target_guard_jit_seconds', (n, block, enabled), (perf_counter() - started) / 200)
        references.append(result)

    tasks = []
    original = _ComponentCode.export
    def observe(code, module, name):
        result = original(code, module, name)
        if code.entry_definition[1] == 'Model.step':
            tasks.extend(code.runtime.prog._kernel_task_manifest(code.kernel.compiled_kernels[code.key]))
        return result
    monkeypatch.setattr(_ComponentCode, 'export', observe)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('.Model.step')]
    assert len(entries) == 1
    assert {v['name'] for v in entries[0]['captures'] if 'prepare_static' in v} == {'enabled'}
    ranges = [task['range_bounds'] for task in tasks if task['task_type'] == 'range_for']
    assert len(ranges) == 3, tasks
    assert any(r['empty_group_elision'] == 'cuda_block_collective' for r in ranges)
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        owners = [code.host.Model(*case) for case in cases]
        # The disabled instance keeps only its else branch at first preparation.
        before = core.query_int64('cuda_artifact_entry_points_loaded')
        owners[0].step(9)
        assert core.query_int64('cuda_artifact_entry_points_loaded') - before == 1
        for gain in (9, 2, 9):
            for owner in reversed(owners):
                owner.step(gain)
            for owner, reference in zip(owners, references):
                np.testing.assert_array_equal(owner.out.to_numpy(),
                                              reference + (gain - 9 if owner.enabled else 0))


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
def test_package_library_guards_live_device_range_bounds(tmp_path, monkeypatch):
    from itertools import product
    from taichi_forge.aot._component import _ComponentCode

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool, add: bool):
        self.n, self.enabled, self.add = n, enabled, add
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('enabled', choices=(False, True))
        scope.static('add', choices=(False, True))
        scope.count = scope.field(ti.i32, shape=())
        scope.start = scope.field(ti.i32, shape=())
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.func
    def emit(self):
        ti.loop_config(block_dim=64)
        for i in range(self.count[None]):
            self.out[i] = i + 7
    @ti.kernel
    def step(self, live_count: ti.i32):
        self.count[None] = live_count
        self.start[None] = 2
        for i in range(self.n):
            self.out[i] = -1
        if ti.static(self.enabled):
            self.emit()
            for i in range(self.out.shape[0]):
                self.out[i] += 1
        if ti.static(self.add):
            ti.loop_config(block_dim=128)
            for i in range(self.start[None], ti.min(self.count[None], self.n) + 2):
                self.out[i - 2] += 11
'''
    tasks = []
    original = _ComponentCode.export

    def observe(code, module, name):
        result = original(code, module, name)
        if code.entry_definition[1] == 'Model.step':
            tasks.extend(code.runtime.prog._kernel_task_manifest(code.kernel.compiled_kernels[code.key]))
        return result

    monkeypatch.setattr(_ComponentCode, 'export', observe)
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('.Model.step')]
    assert len(entries) == 1
    assert {v['name'] for v in entries[0]['captures'] if 'prepare_static' in v} == {'enabled', 'add'}
    parallel = [task for task in tasks if task['task_type'] == 'range_for']
    assert len(parallel) == 4, tasks
    arch = ti.lang.impl.current_cfg().arch
    if arch == ti.cuda:
        # CPU adds the chunk-count contract to the archived kernel after this
        # frontend task manifest is collected.
        assert parallel[1]['range_bounds']['host_launch'] is None
        assert parallel[2]['range_bounds']['host_launch'] is not None
        assert [parallel[i]['selected_block_size'] for i in (1, 3)] == [64, 128]
    with Runtime(arch.name) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for flags in product((False, True), repeat=2):
            aot, jit = code.host.Model(17, *flags), package.model.Model(17, *flags)
            for count in (0, 7, 17, 2, 0):
                aot.step(count)
                jit.step(count)
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_library_preserves_guarded_reset_snapshots(tmp_path, monkeypatch):
    from taichi_forge.aot._component import _ComponentCode

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('enabled', choices=(False, True))
        scope.count = scope.field(ti.i32, shape=())
        scope.reuse = scope.field(ti.i32, shape=())
        scope.summary = scope.field(ti.i32, shape=())
        scope.state = scope.struct_field({'count': ti.i32, 'offset': ti.types.vector(2, ti.i32)}, shape=())
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.func
    def may_reuse(self):
        ready = 0
        if self.reuse[None] != 0:
            ready = ti.cast(self.count[None] >= 0, ti.i32)
        return ready
    @ti.func
    def clear_summary(self):
        self.summary[None] = 0
    @ti.func
    def reset(self):
        previous = ti.min(self.count[None], self.n)
        snapshot = self.state[None]
        keep = 0
        if self.may_reuse():
            keep = previous + 0
        self.count[None] = 0
        self.state.count[None] = 0
        self.state.offset[None] *= 0
        self.clear_summary()
        ti.loop_config(block_dim=64)
        for i in range(previous):
            self.out[i] = i + 7 + snapshot.count + snapshot.offset[1]
        self.count[None] = keep
        self.summary[None] = previous
        for i in range(self.count[None]):
            self.out[i] += 3
    @ti.kernel
    def step(self, count: ti.i32, reuse: ti.i32):
        self.count[None] = count
        self.reuse[None] = reuse
        self.summary[None] = 91
        self.state.count[None] = count + 2
        self.state.offset[None] = ti.Vector([reuse, 3])
        for i in range(self.n):
            self.out[i] = -1
        if ti.static(self.enabled):
            self.reset()
        else:
            self.summary[None] += 1
'''
    tasks = []
    original = _ComponentCode.export

    def observe(code, module, name):
        result = original(code, module, name)
        if code.entry_definition[1] == 'Model.step':
            tasks.extend(code.runtime.prog._kernel_task_manifest(code.kernel.compiled_kernels[code.key]))
        return result

    monkeypatch.setattr(_ComponentCode, 'export', observe)
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('.Model.step')]
    assert len(entries) == 1
    parallel = [task for task in tasks if task['task_type'] == 'range_for']
    assert len(parallel) == 3, tasks
    assert parallel[1]['selected_block_size'] == 64
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for enabled in (False, True):
            aot, jit = code.host.Model(17, enabled), package.model.Model(17, enabled)
            for count, reuse in ((0, 0), (7, 1), (17, 0), (2, 1), (0, 1)):
                aot.step(count, reuse)
                jit.step(count, reuse)
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
                assert aot.count[None] == jit.count[None]
                assert aot.summary[None] == jit.summary[None]


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, vk_api_version="1.3")
def test_package_library_prepares_independent_static_conditions(tmp_path, monkeypatch):
    from itertools import product

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, first: bool, second: bool, third: bool):
        self.n, self.first, self.second, self.third = n, first, second, third
        self.disabled, self.always_on = False, True
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('first', choices=(False, True))
        scope.static('second', choices=(False, True))
        scope.static('third', choices=(False, True))
        scope.static('disabled', choices=(False,))
        scope.static('always_on', choices=(True,))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.func
    def shared(self, i: ti.i32):
        if ti.static(self.disabled):
            self.out[i] += self.unsupported_gain
        if ti.static(self.always_on):
            self.out[i] += 1
        else:
            self.out[i] += self.unsupported_gain
        if ti.static(self.first):
            self.out[i] += 3
        if ti.static(self.second):
            self.out[i] *= 2
        if ti.static(self.third):
            self.out[i] -= 7
    @ti.kernel
    def step(self, value: ti.i32):
        for i in range(self.n):
            self.out[i] = value + i
            self.shared(i)
'''
    package = _source_package(tmp_path, monkeypatch, source)
    # Run the original JIT path before the production transformation.
    references = []
    for index, flags in enumerate(product((False, True), repeat=3)):
        owner = package.model.Model(index + 2, *flags)
        owner.step(5)
        references.append(owner.out.to_numpy())
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format=('bc-library' if ti.cfg.arch == ti.cuda else 'bc' if ti.cfg.arch == ti.cpu else None))
    entries = [v for v in manifest['entries'].values() if v['definition'].endswith('.Model.step')]
    assert len(entries) == 1  # three independent booleans must not create eight callers
    prepared = [v for v in entries[0]['captures'] if 'prepare_static' in v]
    assert {v['name'] for v in prepared} == {'first', 'second', 'third'}
    with Runtime(ti.cfg.arch.name) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        assert entries[0]['symbol'] in code._specialization_entries
        for index, flags in enumerate(product((False, True), repeat=3)):
            jit = package.model.Model(index + 2, *flags)
            jit.step(5)
            aot = code.host.Model(index + 2, *flags)
            aot.step(5)
            np.testing.assert_array_equal(aot.out.to_numpy(), references[index])
            ready = next(iter(aot._forge_package_calls.values()))
            if ti.cfg.arch != ti.vulkan:
                assert ready.prepared is not None  # LLVM specializes on first use.
            aot.step(5)
            assert ready.prepared is not None  # Vulkan prepares on stable reuse.
            assert next(iter(aot._forge_package_calls.values())) is ready
        aot.first = False
        aot.step(5)
        jit = package.model.Model(index + 2, False, flags[1], flags[2])
        jit.step(5)
        np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
        aot.first = 'invalid'
        with pytest.raises(ValueError, match='declared package domain'):
            aot.step(5)


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize("artifact_format", ["bc", "bc-library"])
def test_package_library_prepares_host_arrays_and_preserves_live_arguments(tmp_path, monkeypatch, artifact_format):
    from taichi_forge_runtime.aot import _runtime

    if artifact_format == "bc-library" and ti.cfg.arch not in (ti.x64, ti.cuda):
        pytest.skip("bc-library requires x64 or CUDA")
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, mode: int):
        self.mode = mode
        ti.experimental.ResourceScope(self).static('mode', choices=(0, 1, 2))
    @ti.kernel
    def update(self, out: ti.types.ndarray(dtype=ti.i32, ndim=1), gain: ti.i32) -> ti.i32:
        for i in range(out.shape[0]):
            out[i] += gain
            if ti.static(self.mode == 1):
                out[i] *= 2
            elif ti.static(self.mode == 2):
                out[i] -= 3
        return out[0]
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format=artifact_format)
    entries = [v for v in manifest['entries'].values() if v['definition'].endswith('.Model.update')]
    # Both bitcode formats defer numeric policy to consumer specialization.
    assert len(entries) == 1
    prepares = []
    prepare = _runtime.BoundCall.prepare

    def prepared(call, **kwargs):
        assert kwargs["specialize"] is True
        prepares.append(kwargs)
        return prepare(call, **kwargs)

    monkeypatch.setattr(_runtime.BoundCall, "prepare", prepared)
    with Runtime('cuda' if ti.cfg.arch == ti.cuda else 'cpu') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for mode in range(3):
            jit, aot = package.model.Model(mode), code.host.Model(mode)
            expected, actual = np.arange(7, dtype=np.int32), np.arange(7, dtype=np.int32)
            for gain in (5, -2):
                assert aot.update(actual, gain) == jit.update(expected, gain)
                np.testing.assert_array_equal(actual, expected)
        assert len(prepares) == 0  # Host transfers use specialized ordinary launches, not disposable Graphs.


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize('call_style', ('member', 'child_argument', 'receiver_parameter'))
def test_package_library_prepares_scalar_conditions_inside_optional_children(tmp_path, monkeypatch, call_style):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Child:
    def __init__(self, boost: bool):
        self.boost = boost
        ti.experimental.ResourceScope(self).static('boost', choices=(False, True))
    @ti.func
    def value(self, i):
        value = i
        if ti.static(self.boost):
            value += 7
        return value
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool, boost: bool):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('enabled', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
        if self.enabled:
            scope.child = Child(boost)
    @ti.kernel
    def step(self):
        for i in range(self.n):
            value = -1
            if ti.static(self.enabled):
                value = self.child.value(i)
            self.out[i] = value
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
'''
    if call_style != 'member':
        source = source.replace('def value(self, i):', 'def value(self, i, boost: ti.template()):')
        source = source.replace('ti.static(self.boost)', 'ti.static(boost)')
        source = source.replace('self.child.value(i)', 'self.child.value(i, self.child.boost)')
    if call_style == 'receiver_parameter':
        source = source.replace('    @ti.kernel\n    def step(self):', '''    @ti.func
    def forward(self, other: ti.template(), i):
        return other.value(i, self.child.boost)
    @ti.kernel
    def step(self):''')
        source = source.replace('value = self.child.value(i, self.child.boost)', 'value = self.forward(self.child, i)')
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [v for v in manifest['entries'].values() if v['definition'].endswith('.Model.step')]
    assert len(entries) == 2  # Parent presence stays static; its child's scalar does not multiply code.
    assert sum('prepare_static' in c for e in entries for c in e['captures']) == 1
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n, enabled, boost in ((3, False, False), (7, True, False), (11, True, True)):
            normal, loaded = package.Model(n, enabled, boost), code.host.Model(n, enabled, boost)
            normal.step()
            loaded.step()
            np.testing.assert_array_equal(loaded.out.to_numpy(), normal.out.to_numpy())
            assert hasattr(loaded, 'child') == enabled
            if enabled:
                assert next(iter(loaded._forge_package_calls.values())).prepared is not None
                loaded.child.boost = 'invalid'
                with pytest.raises(ValueError, match='declared package domain'):
                    loaded.step()
    probe = tmp_path / 'consume_conditional_scalar.py'
    probe.write_text(textwrap.dedent('''
        import importlib.abc, sys, numpy as np
        class NoSource(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in ('taichi', 'taichi_forge', 'definition_fixture'):
                    raise AssertionError(fullname)
        sys.meta_path.insert(0, NoSource())
        from taichi_forge_runtime.aot import Runtime, load_package
        with Runtime('cuda') as runtime, load_package(runtime, sys.argv[1]) as code:
            a, b = code.host.Model(13, True, False), code.host.Model(23, False, True)
            a.step(); b.step()
            with a.graph().bind({}) as call:
                a.child.boost = True
                call.run()
                np.testing.assert_array_equal(a.out.to_numpy(), np.arange(13))
            a.step()
            np.testing.assert_array_equal(a.out.to_numpy(), np.arange(13) + 7)
            np.testing.assert_array_equal(b.out.to_numpy(), -1)
            assert not hasattr(b, 'child')
        print('CONDITIONAL_SCALAR_SOURCE_FREE_OK')
    '''), encoding='utf8')
    result = subprocess.run([sys.executable, '-B', str(probe), str(tmp_path / 'sdk')], cwd=tmp_path,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                 PYTHONPATH=str(Path(__file__).resolve().parents[4] / 'packaging/runtime/src'),
                 TAICHI_NATIVE_RUNTIME_DIR=str(Path(utils._loaded_native_runtime_path).parent)),
        text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'CONDITIONAL_SCALAR_SOURCE_FREE_OK' in result.stdout


@pytest.mark.parametrize('setup,receiver,helper', [
    ('other = self.child', 'other', ''),
    ('other = self.child', 'other.child', ''),
    ('', 'foreign', ''),
    ('', 'other', 'class Host:\n    def value(self, i, boost):\n        return i'),
    ('', 'other', '@ti.func\ndef value(i, boost):\n    return i'),
    ('other.value = self.callback', 'other', ''),
])
def test_package_prepare_method_arguments_keep_unproven_receivers(setup, receiver, helper):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
@ti.data_oriented
class Child:
    @ti.func
    def value(self, i, boost: ti.template()):
        result = i
        if ti.static(boost):
            result += 7
        return result
HELPER
@ti.kernel
def step(self, other: ti.template()):
    SETUP
    for i in range(3):
        self.out[i] = RECEIVER.value(i, self.flag)
'''.replace('HELPER', helper).replace('SETUP', setup or 'pass').replace('RECEIVER', receiver)
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    assert proof.entry_uses('model.step')['flag'] != {'prepare_condition'}


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, vk_api_version="1.3")
def test_package_library_classifies_static_use_per_entry(tmp_path, monkeypatch):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('enabled', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.func
    def fill(self):
        for i in range(self.n):
            self.out[i] = i + 5
    @ti.kernel
    def parallel(self):
        if ti.static(self.enabled):
            self.fill()
    @ti.kernel
    def numerical(self):
        for i in range(self.n):
            self.out[i] = i
            if ti.static(self.enabled):
                self.out[i] += 5
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format=('bc-library' if ti.cfg.arch == ti.cuda else 'bc' if ti.cfg.arch == ti.cpu else None))
    for name, count in (('parallel', 1), ('numerical', 1)):
        entries = [v for v in manifest['entries'].values() if v['definition'].endswith('.Model.' + name)]
        assert len(entries) == count
    with Runtime(ti.cfg.arch.name) as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for enabled in (False, True):
            owner = code.host.Model(37, enabled)
            owner.parallel()
            np.testing.assert_array_equal(owner.out.to_numpy(), np.arange(37) + 5 if enabled else np.zeros(37))
            owner.numerical()
            np.testing.assert_array_equal(owner.out.to_numpy(), np.arange(37) + 5 * enabled)


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize('value_kind', ['scalar', 'cast', 'cast_keyword', 'vector', 'matrix'])
def test_package_library_prepares_copies_into_numeric_locals(tmp_path, monkeypatch, value_kind):
    initial, field, reduction = {
        'scalar': ('0.0', 'field(ti.f32', 'result'),
        'cast': ('ti.cast(0, ti.f32)', 'field(ti.f32', 'result'),
        'cast_keyword': ('ti.cast(0, dtype=ti.f32)', 'field(ti.f32', 'result'),
        'vector': ('ti.Vector.zero(ti.f32, 3)', 'vector_field(3, ti.f32', 'result.sum()'),
        'matrix': ('ti.Matrix.zero(ti.f32, 2, 2)', 'matrix_field(2, 2, ti.f32', 'result.sum()'),
    }[value_kind]
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.values = scope.FIELD, shape=scope.dim('n'))
        scope.out = scope.field(ti.f32, shape=scope.dim('n'))
    @ti.func
    def selected(self, i):
        result = INITIAL
        if i > 0:
            result += 1
        if ti.static(self.enabled):
            point = self.values[i]
            result = point
            point += 7
        return REDUCTION
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] = self.selected(i)
'''.replace('FIELD', field).replace('INITIAL', initial).replace('REDUCTION', reduction)
    package = _source_package(tmp_path, monkeypatch, source)

    def no_development_inspection(*args, **kwargs):
        raise AssertionError('Normal export must not invoke optional check_package')

    monkeypatch.setattr(ti.aot, 'check_package', no_development_inspection)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [v for v in manifest['entries'].values() if v['definition'].endswith('.Model.step')]
    assert len(entries) == 1
    assert {v['name'] for v in entries[0]['captures'] if 'prepare_static' in v} == {'enabled'}
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        owners = [(code.host.Model(n, enabled), package.model.Model(n, enabled))
                  for n, enabled in ((3, False), (9, True))]
        for aot, jit in owners:
            for value in (2, -3):
                shape = (aot.n, *{'scalar': (), 'cast': (), 'cast_keyword': (), 'vector': (3,), 'matrix': (2, 2)}[value_kind])
                data = np.full(shape, value, dtype=np.float32)
                aot.values.from_numpy(data)
                jit.values.from_numpy(data)
                aot.step()
                jit.step()
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
                factor = {'scalar': 1, 'cast': 1, 'cast_keyword': 1, 'vector': 3, 'matrix': 4}[value_kind]
                expected = np.full(aot.n, value * factor) if aot.enabled else (np.arange(aot.n) > 0) * factor
                np.testing.assert_array_equal(aot.out.to_numpy(), expected)


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_package_prepares_dense_loop_value_copies(tmp_path, monkeypatch):
    from taichi_forge_runtime.aot._package_manifest import decode_manifest, entry_headers

    package = _source_package(tmp_path, monkeypatch, """import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, freeze: bool, advance: bool):
        self.n, self.freeze, self.advance = n, freeze, advance
        scope = ti.experimental.ResourceScope(self)
        scope.static("freeze", choices=(False, True))
        scope.static("advance", choices=(False, True))
        scope.x = scope.vector_field(2, ti.f32, shape=scope.dim("n"))
        scope.y = scope.vector_field(2, ti.f32, shape=scope.dim("n"))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            base = self.x[i]
            delta = self.x[i] * 2.0
            if ti.static(self.freeze):
                delta = ti.Vector.zero(ti.f32, 2)
            result = base + delta
            if ti.static(self.advance):
                copy = base
                result = copy
                copy += 1
            self.y[i] = result + base
""")
    out = tmp_path / "sdk"
    ti.aot.export_package(package, out, arch=[ti.cfg.arch], artifact_format="unified-bc-library")
    from taichi_forge_runtime.aot import open_indexed_library

    manifest = decode_manifest(open_indexed_library(out).unified_document()["base"])
    entries = [manifest["entries"][key] for key, h in entry_headers(manifest).items()
               if any(name.endswith(".Model.step") for name in h["definitions"])]
    assert len(entries) == 1
    assert {c["name"] for c in entries[0]["captures"] if c.get("prepare_static")} == {"freeze", "advance"}
    data = np.arange(14, dtype=np.float32).reshape(7, 2)
    arch = ti.cfg.arch.name
    cases = [(False, False), (True, False), (False, True), (True, True), (False, False)]
    expected = []
    for freeze, advance in cases:
        jit = package.Model(7, freeze, advance)
        jit.x.from_numpy(data)
        jit.step()
        expected.append(jit.y.to_numpy())
        np.testing.assert_array_equal(expected[-1], data * (2 if freeze or advance else 4))
    ti.reset()  # Standalone consumption creates its own Program.
    with Runtime(arch) as runtime, load_package(runtime, out) as code:
        owner = code.host.Model(7, False, False)
        owner.x.from_numpy(data)
        for (freeze, advance), reference in zip(cases, expected):
            owner.freeze, owner.advance = freeze, advance
            owner.step()
            np.testing.assert_array_equal(owner.y.to_numpy(), reference)


@pytest.mark.parametrize("read", ["unrelated", "direct", "helper", "reflective"])
def test_package_dense_copy_checks_optional_storage_in_callees(read):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    expression = {"unrelated": "self.x[i]", "direct": "self.history[i]",
                  "helper": "self.sample(i)", "reflective": "getattr(self, 'history')[i]"}[read]
    source = f"""import taichi_forge as ti
class Model:
    @ti.kernel
    def step(self):
        for i in range(self.n):
            point = self.x[i]
            result = point + 1
            if ti.static(self.flag):
                result = point
                result += {expression}
            self.x[i] = result
    @ti.func
    def sample(self, i):
        return self.history[i]
"""
    tree = ast.parse(source)
    fields = {"x": {"kind": "dense_field"}, "history": {"kind": "dense_field", "conditions": {"present": True}}}
    methods = {name: "model.Model." + name for name in ("step", "sample")}
    proof = StaticPreparation([("model", None, None, source, tree, decorator_resolver(tree), {"Model": fields}, None)],
                              method_implementations={"model.Model": methods}, portable=True)
    assert (proof.entry_uses("model.Model.step")["flag"] == {"prepare_condition"}) == (read == "unrelated")


@pytest.mark.parametrize("obstacle", ["static", "loop", "escape", "optional", "derived", "alias", "unproven"])
def test_package_dense_copy_needs_value_and_storage_proof(obstacle):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    prefix = {
        "static": "result = ti.static(self.x)",
        "loop": "for result in ti.static(range(2)):\n                point += result",
        "alias": "result = self.x",
    }.get(obstacle, "result = self.x[i]")
    source = f"""import taichi_forge as ti
class Model:
    @ti.kernel
    def step(self):
        for i in range(self.n):
            point = self.x[i]
            {prefix}
            if ti.static(self.flag):
                result = point
                result += self.history[i]
            self.x[i] = result
"""
    if obstacle == "escape":
        source += "        self.x[0] = result\n"
    tree = ast.parse(source)
    fields = {"x": {"kind": "dense_field"}, "history": {"kind": "dense_field"}}
    if obstacle == "optional":
        fields["history"]["conditions"] = {"present": True}
    methods = {"step": "model.Model.step"}
    receivers = {"model.Model": methods}
    if obstacle == "derived":
        receivers["model.Other"] = methods
    schemas = {"Model": fields, "Other": {"history": fields["history"]}}
    proof = StaticPreparation([("model", None, None, source, tree, decorator_resolver(tree), schemas, None)],
                              method_implementations=receivers, portable=obstacle != "unproven")
    assert proof.entry_uses("model.Model.step")["flag"] != {"prepare_condition"}


@pytest.mark.parametrize('initial,body', [
    ('self.values', 'result = self.other'),
    ('ti.static(self.values)', 'result = point'),
    ('ti.Vector.zero(ti.f32, 3)', 'result = ti.static(self.values)\n        result = point'),
    ('0', 'for result in ti.static(range(3)):\n            point += result\n        result = point'),
    ('0', 'result: ti.i32 = 1\n        result = point'),
    ('self.values; result = 0', 'result = point'),
    ('custom.cast(0, ti.f32)', 'result = point'),
    ('ti.cast(0, self.dtype)', 'result = point'),
    ('ti.cast(0, ti.f64 if self.wide else ti.f32)', 'result = point'),
])
def test_package_static_copy_proof_keeps_python_rebindings(initial, body):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
@ti.func
def selected(self, point):
    result = INITIAL
    if ti.static(self.flag):
        BODY
    return result
'''.replace('INITIAL', initial).replace('BODY', body)
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    assert proof.entry_uses('model.selected')['flag'] != {'prepare_condition'}


@pytest.mark.parametrize('name', ['name', "'has_' + name + '_table'", "f'has_{name}_table'"])
def test_package_query_projection_keeps_computed_member_dependencies(name):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
@ti.func
def selected(self, name: ti.template()):
    return getattr(self, NAME)[None]
'''.replace('NAME', name)
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    uses = proof.schema_uses({'table': ('has_color_table',), 'other': ('unrelated_layout',)}, 'model.selected')
    if name == 'name':
        assert uses['*'] == {'reflective_use'}
    else:
        assert uses['has_color_table'] == {'non_condition_use'}
        assert 'unrelated_layout' not in uses and '*' not in uses


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_query_computed_members_share_presence_with_unused_layout(tmp_path, monkeypatch):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Query:
    def __init__(self, enabled: bool, wide: bool, extra=None):
        self.has_color_table, self.wide = enabled, wide
        scope = ti.experimental.ResourceScope(self)
        scope.static('has_color_table', choices=(False, True))
        scope.static('wide', choices=(False, True))
        scope.borrow('extra', extra, external=True, dtype=ti.f32, shape=(), optional=True)
        scope.scratch = scope.field(ti.f64 if self.wide else ti.f32, shape=(), initialization='zero')
        if self.has_color_table:
            scope.color_values = scope.field(ti.f32, shape=(), initialization='zero')
    @ti.func
    def read(self, channel: ti.template()):
        value = ti.cast(2, ti.f32)
        if ti.static(getattr(self, 'has_' + channel + '_table')):
            value += getattr(self, channel + '_values')[None]
        if ti.static(self.extra is not None):
            value += self.extra[None]
        return value
@ti.data_oriented
class Model:
    def __init__(self, query: Query = None):
        self.enabled = query is not None
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        if self.enabled:
            scope.owner_reference('query', query)
        else:
            scope.owner_reference('query', None, optional=True)
    @ti.kernel
    def read(self) -> ti.f32:
        value = 1.0
        if ti.static(self.enabled):
            value += self.query.read('color')
        return value
'''
    package = _source_package(tmp_path, monkeypatch, source)
    references = []
    for wide, enabled in ((False, False), (False, True), (True, False), (True, True)):
        query = package.model.Query(enabled, wide)
        if enabled:
            query.color_values[None] = 5
        references.append(package.Model(query).read())
    extra = ti.field(ti.f32, shape=())
    extra.from_numpy(np.array(11, np.float32))
    extra_reference = package.Model(package.model.Query(False, False, extra)).read()
    output = tmp_path / 'sdk'
    manifest = ti.aot.export_package(package, output, artifact_format='bc-library')
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('Model.read')]
    assert len(entries) == 1
    with Runtime(manifest['target']) as runtime, load_package(runtime, output) as code:
        assert code.host.Model().read() == 1
        for expected, (wide, enabled) in zip(references, ((False, False), (False, True), (True, False), (True, True))):
            query = code.host.model.Query(enabled, wide)
            if enabled:
                query.color_values.from_numpy(np.array(5, np.float32))
            model = code.host.Model(query)
            assert model.read() == expected
            if enabled:
                query.color_values.from_numpy(np.array(7, np.float32))
                assert model.read() == expected + 2
        extra = runtime.ndarray('f32', shape=())
        extra.from_numpy(np.array(11, np.float32))
        model = code.host.Model(code.host.model.Query(False, False, extra))
        assert model.read() == extra_reference
        extra.from_numpy(np.array(13, np.float32))
        assert model.read() == extra_reference + 2


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_library_prepares_inline_helper_schedules(tmp_path, monkeypatch):
    from itertools import product
    from taichi_forge.aot._component import _ComponentCode

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool, extra: bool):
        self.n, self.enabled, self.extra = n, enabled, extra
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('enabled', choices=(False, True))
        scope.static('extra', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.real_func
    def value(self, i: ti.i32) -> ti.i32:
        result = i + 3
        if ti.static(self.extra):
            for j in range(2):
                result += j
        return result
    @ti.func
    def fill(self, serialized: ti.template()):
        ti.loop_config(serialize=serialized, block_dim=64)
        for i in range(self.n):
            self.out[i] = self.value(i)
    @ti.func
    def add(self):
        if ti.static(self.extra):
            ti.loop_config(block_dim=128)
            for i in range(self.n):
                self.out[i] += 7
    @ti.func
    def schedule(self):
        self.fill(False)
        self.add()
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] = -1
        if ti.static(self.enabled):
            self.schedule()
'''
    tasks = []
    original = _ComponentCode.export

    def observe(code, module, name):
        result = original(code, module, name)
        if code.entry_definition[1] == 'Model.step':
            tasks.extend(code.runtime.prog._kernel_task_manifest(code.kernel.compiled_kernels[code.key]))
        return result

    monkeypatch.setattr(_ComponentCode, 'export', observe)
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [v for v in manifest['entries'].values() if v['definition'].endswith('.Model.step')]
    assert len(entries) == 1
    assert {v['name'] for v in entries[0]['captures'] if 'prepare_static' in v} == {'enabled', 'extra'}
    parallel = [task for task in tasks if task['task_type'] == 'range_for']
    assert len(parallel) == 3, tasks
    assert [task['selected_block_size'] for task in parallel[1:]] == [64, 128]
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (3, 513):
            for flags in product((False, True), repeat=2):
                aot, jit = code.host.Model(n, *flags), package.model.Model(n, *flags)
                aot.step()
                jit.step()
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize('helper', ['func', 'real_func'])
def test_package_library_follows_static_alias_and_argument_roles(tmp_path, monkeypatch, helper):
    from itertools import product

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, first: bool, second: bool, serial: bool):
        self.n, self.first, self.second, self.serial = n, first, second, serial
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('first', choices=(False, True))
        scope.static('second', choices=(False, True))
        scope.static('serial', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.HELPER
    def numerical(self, i: ti.i32, flag: ti.template()):
        use = ti.static(not flag)
        if ti.static(use):
            self.out[i] += 3
        else:
            self.out[i] += 7
    @ti.func
    def policy(self, serial: ti.template()):
        ti.loop_config(serialize=serial, block_dim=64)
        for i in range(self.n):
            self.out[i] *= 2
    @ti.kernel
    def step(self):
        selected = ti.static(self.first and self.second)
        alias = ti.static(selected)
        serialized = ti.static(self.serial)
        for i in range(self.n):
            self.out[i] = i
            self.numerical(i, flag=alias)
        if ti.static(alias):
            self.policy(False)
        self.policy(serialized)
'''.replace('ti.HELPER', 'ti.' + helper)
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [v for v in manifest['entries'].values() if v['definition'].endswith('.Model.step')]
    # Only the real execution policy remains a producer choice. Boolean alias
    # and forwarded numerical predicate do not multiply the two callers by 4.
    assert len(entries) == 2
    assert all({c['name'] for c in e['captures'] if 'prepare_static' in c} == {'first', 'second'}
               for e in entries)
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for flags in product((False, True), repeat=3):
            for n in (3, 129):
                aot, jit = code.host.Model(n, *flags), package.model.Model(n, *flags)
                aot.step()
                jit.step()
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())


@pytest.mark.parametrize('body', [
    'alias = ti.static(self.flag)\n    alias = False\n    if ti.static(alias):\n        x = 1',
    'if ti.static(self.other):\n        alias = ti.static(self.flag)\n    if ti.static(alias):\n        x = 1',
    'alias = ti.static(self.flag)\n    self.policy(alias)',
    'alias = ti.static(self.flag)\n    self.unresolved(alias)',
    'alias = ti.static(self.flag)\n    self.recursive(alias)',
    'alias = ti.static(self.flag)\n    numerical = self.unresolved\n    numerical(alias)',
    'alias = ti.static(self.flag)\n    self.host_method(alias)',
])
def test_package_static_alias_proof_keeps_unproven_uses(body):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
@ti.func
def policy(self, value: ti.template()):
    ti.loop_config(serialize=value)
    for i in range(3):
        self.out[i] = i
@ti.func
def recursive(self, value: ti.template()):
    self.recursive(value)
@ti.func
def numerical(value: ti.template()):
    if ti.static(value):
        x = 1
@ti.func
def host_method(self, value: ti.template()):
    if ti.static(value):
        x = 1
class Other:
    def host_method(self, value):
        return value
@ti.kernel
def step(self):
    BODY
'''.replace('BODY', body)
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    assert proof.entry_uses('model.step')['flag'] != {'prepare_condition'}


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize('keyword_dtype', (False, True))
def test_package_library_prepares_fixed_numeric_casts(tmp_path, monkeypatch, keyword_dtype):
    from itertools import product

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    FORM_FUSED = 1
    FORM_DEFERRED = 2
    def __init__(self, n: int, deferred: bool, extra: bool):
        self.n, self.deferred, self.extra = n, deferred, extra
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('deferred', choices=(False, True))
        scope.static('extra', choices=(False, True))
        scope.constant('FORM_FUSED')
        scope.constant('FORM_DEFERRED')
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.func
    def value(self, i: ti.i32) -> ti.i32:
        result = i
        form = ti.cast(self.FORM_FUSED, ti.i32)
        if ti.static(self.deferred):
            form = ti.cast(self.FORM_DEFERRED, ti.i32)
            j = 0
            while j < 3:
                result += ti.cast(1.75, ti.i32)
                j += 1
        if ti.static(self.extra):
            j = 0
            while j < 2:
                result += ti.cast(ti.cast(i, ti.f32) + 0.5, ti.i32)
                j += 1
        return result + form
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] = self.value(i)
'''
    if keyword_dtype:
        source = source.replace(', ti.i32)', ', dtype=ti.i32)').replace(', ti.f32)', ', dtype=ti.f32)')
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('.Model.step')]
    assert len(entries) == 1
    assert {c['name'] for c in entries[0]['captures'] if 'prepare_static' in c} == {'deferred', 'extra'}
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (3, 17):
            for flags in product((False, True), repeat=2):
                aot, jit = code.host.Model(n, *flags), package.model.Model(n, *flags)
                aot.step()
                jit.step()
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize('expression', ('ti.Vector([i, 2])', 'ti.Matrix([[i, 2], [0, 0]])',
                                      'ti.Vector.zero(ti.i32, 2)', 'ti.Matrix.zero(ti.i32, 2, 2)'))
@pytest.mark.parametrize('materialized', (False, True))
def test_package_library_prepares_branch_local_tensor_values(tmp_path, monkeypatch, expression, materialized):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, enabled: bool):
        self.n, self.enabled = n, enabled
        scope = ti.experimental.ResourceScope(self)
        scope.static('enabled', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            total = i
            if ti.static(self.enabled):
                point = EXPRESSION
                total += point.sum() + 3
            self.out[i] = total
'''.replace('EXPRESSION', expression)
    if materialized:
        initial = 'ti.Matrix.zero(ti.i32, 2, 2)' if 'Matrix' in expression else 'ti.Vector.zero(ti.i32, 2)'
        source = source[:source.index('    @ti.kernel')] + f'''    @ti.func
    def element(self, i):
        point = {initial}
        if ti.static(self.enabled):
            point = {expression}
        return point.sum()
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] = self.element(i)
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entry, = (e for e in manifest['entries'].values() if e['definition'].endswith('.Model.step'))
    assert {c['name'] for c in entry['captures'] if 'prepare_static' in c} == {'enabled'}
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        instances = []
        for n, enabled in ((3, False), (17, True)):
            jit, aot = package.model.Model(n, enabled), code.host.Model(n, enabled)
            jit.step()
            aot.step()
            expected = jit.out.to_numpy()
            np.testing.assert_array_equal(aot.out.to_numpy(), expected)
            instances.append((aot, expected))
        for aot, expected in instances:
            aot.step()
            np.testing.assert_array_equal(aot.out.to_numpy(), expected)


@pytest.mark.parametrize('expression,tail', (
    ('ti.Vector.zero(ti.i32, self.width)', ''),
    ('ti.Vector.zero(ti.f64 if self.wide else ti.f32, 2)', ''),
    ('ti.Vector([1, 2])', '    return point\n'),
))
def test_package_static_tensor_proof_keeps_shape_type_and_escaping_values(expression, tail):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
@ti.func
def selected(self):
    if ti.static(self.flag):
        point = EXPRESSION
        self.out[0] = point.sum()
'''.replace('EXPRESSION', expression) + tail
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    assert proof.entry_uses('model.selected')['flag'] != {'prepare_condition'}


@test_utils.test(arch=[ti.cpu, ti.cuda], offline_cache=False)
@pytest.mark.parametrize('attribute_access', ('direct', 'getattr'))
def test_package_library_prepares_device_loop_transfers(tmp_path, monkeypatch, attribute_access):
    from itertools import product

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, skip: bool, stop: bool):
        self.n, self.skip, self.stop = n, skip, stop
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('skip', choices=(False, True))
        scope.static('stop', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
        scope.hits = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] = -99
            self.hits[i] = 0
            if ti.static(self.skip):
                if i % 2 == 0:
                    self.hits[i] += 1
                    continue
            value = 0
            for j in range(5):
                if ti.static(self.stop):
                    if j == 2:
                        break
                value += i + j
            j = 0
            while j < 4:
                j += 1
                if ti.static(self.skip):
                    if j == 2:
                        continue
                if ti.static(self.stop):
                    if j == 3:
                        break
                value += j
            self.out[i] = value
        for i in range(self.n):
            self.hits[i] += 7
'''
    if attribute_access == 'getattr':
        source = source.replace('ti.static(self.skip)', "ti.static(getattr(self, 'skip', False))")
        source = source.replace('ti.static(self.stop)', "ti.static(getattr(self, 'stop'))")
    cuda = ti.lang.impl.current_cfg().arch == ti.cuda
    if not cuda:
        # Automatic library projection is CUDA-only. Exercise the same DSL
        # control flow on CPU through the existing explicit prepare values.
        source = source.replace('= n, skip, stop', '= n, int(skip), int(stop)')
        for flag in ('skip', 'stop'):
            source = source.replace(f"scope.static('{flag}', choices=(False, True))",
                                    f"scope.value('{flag}', ti.i32, affects_plan=True)")
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library' if cuda else 'bc')
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('.Model.step')]
    assert len(entries) == 1
    if cuda:
        assert {c['name'] for c in entries[0]['captures'] if 'prepare_static' in c} == {'skip', 'stop'}
    with Runtime('cuda' if cuda else 'cpu') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (1, 17):
            instances = []
            for skip, stop in product((False, True), repeat=2):
                aot, jit = code.host.Model(n, skip, stop), package.model.Model(n, skip, stop)
                expected = np.array([-99 if skip and i % 2 == 0 else
                    sum(i+j for j in range(2 if stop else 5)) +
                    sum(j for j in range(1, 3 if stop else 5) if not (skip and j == 2))
                    for i in range(n)], dtype=np.int32)
                hits = np.array([7 + int(skip and i % 2 == 0) for i in range(n)], dtype=np.int32)
                aot.step()
                jit.step()
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
                np.testing.assert_array_equal(aot.out.to_numpy(), expected)
                np.testing.assert_array_equal(aot.hits.to_numpy(), hits)
                instances.append((aot, expected))
            for aot, expected in reversed(instances):
                aot.step()
                np.testing.assert_array_equal(aot.out.to_numpy(), expected)


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize('transfer', ('break', 'continue'))
def test_package_library_keeps_static_loop_transfers(tmp_path, monkeypatch, transfer):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, skip: bool):
        self.n, self.skip = n, skip
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('skip', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=scope.dim('n'))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            value = 0
            for j in ti.static(range(4)):
                if ti.static(self.skip):
                    if ti.static(j == 1):
                        TRANSFER
                value += i + j
            self.out[i] = value
'''.replace('TRANSFER', transfer)
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('.Model.step')]
    assert len(entries) == 2
    assert all(not any(c['name'] == 'skip' and 'prepare_static' in c for c in e['captures']) for e in entries)
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for skip in (False, True):
            aot, jit = code.host.Model(7, skip), package.model.Model(7, skip)
            aot.step()
            jit.step()
            np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
            terms = range(4) if not skip else ((0,) if transfer == 'break' else (0, 2, 3))
            np.testing.assert_array_equal(aot.out.to_numpy(), [sum(i+j for j in terms) for i in range(7)])


@pytest.mark.parametrize('body', [
    'for i in range(3):\n    for j in ti.static(range(2)):\n        if ti.static(self.flag):\n            continue',
    'for i in range(3):\n    for j in ti.static(range(2)):\n        if ti.static(self.flag):\n            break',
    'for i in range(3):\n    if ti.static(self.flag):\n        return',
    'if ti.static(self.flag):\n    continue',
])
def test_package_loop_transfer_proof_keeps_static_and_escaping_control(body):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = 'import taichi_forge as ti\n@ti.kernel\ndef step(self):\n' + textwrap.indent(body, '    ')
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    assert proof.entry_uses('model.step')['flag'] != {'prepare_condition'}


@pytest.mark.parametrize('shadow', [
    'from custom import *',
    'from custom import getattr',
    'from custom import read as getattr',
    'getattr = custom_read',
    'class getattr:\n    pass',
    'def getattr(owner, name, default):\n    return default',
])
def test_package_literal_getattr_proof_keeps_shadowed_builtins(shadow):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
SHADOW
@ti.kernel
def step(self):
    for i in range(3):
        if ti.static(getattr(self, 'flag', False)):
            continue
'''.replace('SHADOW', shadow)
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    assert proof.entry_uses('model.step')['flag'] != {'prepare_condition'}


@pytest.mark.parametrize('case,projected', [
    ('final', True), ('ordinary', False), ('non_numeric', False),
    ('parameter', False), ('rebound', False), ('static_rebind', False), ('closure', False),
])
def test_package_numeric_final_local_condition(case, projected):
    from types import ModuleType
    from typing import Final

    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    module = ModuleType('model')
    module.START = 'state' if case == 'non_numeric' else 0
    module.Final = Final
    module.__annotations__ = {} if case == 'ordinary' else {'START': 'Final[int]'}
    source = '''@ti.func
def evaluate(self):
    state = START
    if ti.static(self.enabled):
        state = OTHER
    return state
'''
    if case == 'parameter':
        source = source.replace('evaluate(self)', 'evaluate(self, START)')
    if case == 'rebound':
        source = source.replace('    state = START', '    START = self.source\n    state = START')
    if case == 'static_rebind':
        source = source.replace('    return state', '    state = ti.static(OTHER)\n    return state')
    if case == 'closure':
        source = 'def factory(START):\n' + textwrap.indent(source, '    ')
    source = 'import taichi_forge as ti\nOTHER = 1\n' + source
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)],
                              imported_modules={'model': module})
    assert (proof.entry_uses('model.evaluate')['enabled'] == {'prepare_condition'}) == projected


@pytest.mark.parametrize('body', [
    'dtype = ti.f32 if self.flag else ti.i32\n    out = ti.cast(1, dtype)',
    'if ti.static(self.flag):\n        dtype = ti.f32\n        out = ti.cast(1, dtype)',
    'if ti.static(self.flag):\n        out = custom.cast(1, ti.f32)',
    'if ti.static(self.flag):\n        field = self.out',
])
def test_package_fixed_cast_proof_keeps_type_and_resource_uses(body):
    from taichi_forge.aot._package_export.compilation.static import StaticPreparation
    from taichi_forge.tools._compiled_host import decorator_resolver

    source = '''import taichi_forge as ti
@ti.kernel
def step(self):
    for i in range(3):
        BODY
'''.replace('BODY', body.replace('\n', '\n    '))
    tree = ast.parse(source)
    proof = StaticPreparation([('model', None, None, source, tree, decorator_resolver(tree), None, None)])
    assert proof.entry_uses('model.step')['flag'] != {'prepare_condition'}


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_library_prepares_packed_matrix_addressing(tmp_path, monkeypatch):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, packed: bool):
        self.n, self.packed = n, packed
        self.rows = n * n if packed else n
        self.cols = 1 if packed else n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('packed', choices=(False, True))
        scope.matrix = scope.field(ti.f32, shape=(scope.dim('rows'), scope.dim('cols')))
        scope.out = scope.field(ti.f32, shape=scope.dim('n'))
    @ti.func
    def read(self, row: ti.i32, col: ti.i32) -> ti.f32:
        value = 0.0
        if ti.static(self.packed):
            value = self.matrix[row * self.n + col, 0]
        else:
            value = self.matrix[row, col]
        return value
    @ti.kernel
    def step(self):
        for row in range(self.n):
            value = 0.0
            for col in range(self.n):
                value += self.read(row, col)
            self.out[row] = value
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    producer = ti.lang.impl.get_runtime()
    assert producer._pending_aot_snode_trees
    assert producer.prog._debug_snode_runtime_directory_stats()["active_tree_count"] == 0
    entries = [e for e in manifest['entries'].values() if e['definition'].endswith('.Model.step')]
    assert len(entries) == 1
    assert {c['name'] for c in entries[0]['captures'] if 'prepare_static' in c} == {'packed'}
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for n in (3, 7):
            instances = []
            for packed in (False, True):
                aot, jit = code.host.Model(n, packed), package.model.Model(n, packed)
                values = np.arange(n * n, dtype=np.float32).reshape(n, n) + int(packed)
                for model in (aot, jit):
                    model.matrix.from_numpy(values.reshape(model.rows, model.cols))
                    model.step()
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())
                np.testing.assert_array_equal(aot.out.to_numpy(), values.sum(axis=1))
                instances.append((aot, values.sum(axis=1)))
            # Opposite layouts in one loaded library keep independent bindings.
            for aot, expected in instances:
                aot.step()
                np.testing.assert_array_equal(aot.out.to_numpy(), expected)


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_library_keeps_type_choices_out_of_prepare_conditions(tmp_path, monkeypatch):
    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int, wide: bool, add: bool):
        self.n, self.wide, self.add = n, wide, add
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.static('wide', choices=(False, True))
        scope.static('add', choices=(False, True))
        scope.out = scope.field(ti.f64 if self.wide else ti.f32, shape=scope.dim('n'))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            self.out[i] = i + 0.25
            if ti.static(self.add):
                self.out[i] += 3
'''
    package = _source_package(tmp_path, monkeypatch, source)
    manifest = ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    entries = [v for v in manifest['entries'].values() if v['definition'].endswith('.Model.step')]
    assert len(entries) == 2  # two real storage ABIs, not four (ABI x numerical flag)
    assert all({c['name'] for c in e['captures'] if 'prepare_static' in c} == {'add'} for e in entries)
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        for wide in (False, True):
            for add in (False, True):
                jit = package.model.Model(5, wide, add)
                jit.step()
                aot = code.host.Model(5, wide, add)
                aot.step()
                np.testing.assert_array_equal(aot.out.to_numpy(), jit.out.to_numpy())


@test_utils.test(arch=ti.cuda, offline_cache=False)
@pytest.mark.parametrize('wide', [False, True])
def test_package_library_captures_untyped_value_projection_once(tmp_path, monkeypatch, wide):
    from collections import Counter
    from taichi_forge.lang.kernel_impl import Func
    from taichi_forge.aot._package_export.compilation.compiler import PackageCompilation

    source = '''import taichi_forge as ti
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.dim('n')
        s.out = s.field(ti.f64 if WIDE else ti.f32, shape=s.dim('n'))
    @ti.func
    def axis(self, i, depth, normal, separated):
        for j in range(3):
            depth = ti.max(depth, i + j + 0.25)
            normal[j] += depth
        separated += i
        return depth, normal, separated
    @ti.kernel
    def step(self):
        for i in range(self.n):
            depth = ti.cast(0, ti.f64 if WIDE else ti.f32)
            normal = ti.Vector.zero(ti.f64 if WIDE else ti.f32, 3)
            separated = 0
            for axis in ti.static(range(3)):
                depth, normal, separated = self.axis(i + axis, depth, normal, separated)
            self.out[i] = depth + normal.sum() + separated
'''.replace('ti.f64 if WIDE else ti.f32', 'ti.f64' if wide else 'ti.f32')
    package = _source_package(tmp_path, monkeypatch, source)
    jit = package.model.Model(7)
    jit.step()
    expected = jit.out.to_numpy()
    captures = Counter()
    original = Func.do_compile
    seal = PackageCompilation.compile
    at_seal = []

    def compile_function(function, *args, **kwargs):
        if function.func.__name__ == 'axis':
            captures['axis'] += 1
        return original(function, *args, **kwargs)

    def observe(transaction, code):
        if code.entry_definition[1].endswith('.step'):
            at_seal.append(captures['axis'])
        seal(transaction, code)

    monkeypatch.setattr(Func, 'do_compile', compile_function)
    monkeypatch.setattr(PackageCompilation, 'compile', observe)
    ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    assert at_seal == [1]  # three static call sites, one capture before LLVM export
    assert not package.model.Model.axis.func.is_real_function
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        a, b = code.host.Model(7), code.host.Model(2)
        a.step()
        b.step()
        np.testing.assert_array_equal(a.out.to_numpy(), expected)
        np.testing.assert_array_equal(b.out.to_numpy(), expected[:2])


@test_utils.test(arch=ti.cuda, offline_cache=False)
def test_package_library_keeps_value_signatures_and_static_returns(tmp_path, monkeypatch):
    from collections import Counter
    from taichi_forge.lang.kernel_impl import Func

    source = '''import taichi_forge as ti
@ti.func
def updated(value):
    value += 0.75
    return value
@ti.func
def copied_pair(a, b):
    left = a
    right = b
    left += 0.75
    right -= 1
    return left, right
@ti.func
def existing_local(value):
    result = ti.cast(0, ti.i32)
    result = value
    return result
@ti.func
def static_result(value):
    value = ti.static(7)
    return value
@ti.func
def template_result(value: ti.template()):
    return value
@ti.func
def singleton_result(value):
    return value,
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        self.n = n
        s = ti.experimental.ResourceScope(self)
        s.dim('n')
        s.out = s.field(ti.f64, shape=s.dim('n'))
    @ti.kernel
    def step(self):
        for i in range(self.n):
            total = ti.cast(0, ti.f64)
            for axis in ti.static(range(3)):
                total += updated(ti.cast(i + axis, ti.i32))
                total += updated(ti.cast(i + axis, ti.f64))
                total += updated(ti.Vector([i + axis, i + axis + 1])).sum()
                total += updated(ti.Matrix([[i, i + 1], [i + 2, i + 3]])).sum()
            total += updated(self.n)
            x, y = copied_pair(ti.cast(i, ti.f64) + 1.0e-10, i)
            total += x + y + existing_local(x)
            offset = ti.static(static_result(1) + template_result(2))
            single, = singleton_result(i)
            self.out[i] = total + offset + single
'''
    package = _source_package(tmp_path, monkeypatch, source)
    normal = package.model.Model(4)
    normal.step()
    expected = normal.out.to_numpy()
    captures = Counter()
    original = Func.do_compile

    def observe(function, *args, **kwargs):
        captures[function.func.__name__] += 1
        return original(function, *args, **kwargs)

    monkeypatch.setattr(Func, 'do_compile', observe)
    ti.aot.export_package(package, tmp_path / 'sdk', artifact_format='bc-library')
    assert captures['updated'] == 4  # i32, f64, vec2(i32), mat2(i32); model extent stays inline
    assert captures['copied_pair'] == 1 and captures['existing_local'] == 0
    assert captures['static_result'] == captures['template_result'] == captures['singleton_result'] == 0
    with Runtime('cuda') as runtime, load_package(runtime, tmp_path / 'sdk') as code:
        aot = code.host.Model(4)
        aot.step()
        np.testing.assert_array_equal(aot.out.to_numpy(), expected)
