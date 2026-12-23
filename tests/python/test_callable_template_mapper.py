import gc
import weakref

import numpy as np
import pytest

from taichi_forge.lang.kernel_arguments import KernelArgument
from taichi_forge.lang.kernel_impl import TaichiCallableTemplateMapper

import taichi_forge as ti
from tests import test_utils


@test_utils.test()
def test_callable_template_mapper():
    x = ti.field(ti.i32)
    y = ti.field(ti.f32)

    ti.root.place(x, y)

    mapper = TaichiCallableTemplateMapper(
        (
            KernelArgument(ti.template(), ti.template()),
            KernelArgument(ti.template(), ti.template()),
            KernelArgument(ti.template(), ti.template()),
        ),
        template_slot_locations=(0, 1, 2),
    )
    assert mapper.lookup((0, 0, 0))[0] == 0
    assert mapper.lookup((0, 1, 0))[0] == 1
    assert mapper.lookup((0, 0, 0))[0] == 0
    assert mapper.lookup((0, 0, 1))[0] == 2
    assert mapper.lookup((0, 1, 0))[0] == 1

    mapper = TaichiCallableTemplateMapper(
        (
            KernelArgument(ti.i32, ti.i32),
            KernelArgument(ti.i32, ti.i32),
            KernelArgument(ti.i32, ti.i32),
        ),
        (),
    )
    assert mapper.lookup((0, 0, 0))[0] == 0
    assert mapper.lookup((0, 1, 0))[0] == 0
    assert mapper.lookup((0, 0, 0))[0] == 0
    assert mapper.lookup((0, 0, 1))[0] == 0
    assert mapper.lookup((0, 1, 0))[0] == 0

    mapper = TaichiCallableTemplateMapper(
        (
            KernelArgument(ti.i32, ti.i32),
            KernelArgument(ti.template(), ti.template()),
            KernelArgument(ti.i32, ti.i32),
        ),
        (1,),
    )
    assert mapper.lookup((0, x, 0))[0] == 0
    assert mapper.lookup((0, y, 0))[0] == 1
    assert mapper.lookup((0, x, 1))[0] == 0


@test_utils.test()
def test_callable_template_mapper_numpy():
    x = ti.field(ti.i32)
    y = ti.field(ti.f32)

    ti.root.place(x, y)

    annotations = (
        KernelArgument(ti.template(), ti.template()),
        KernelArgument(ti.template(), ti.template()),
        KernelArgument(ti.types.ndarray(), ti.types.ndarray()),
    )

    mapper = TaichiCallableTemplateMapper(annotations, (0, 1, 2))
    assert mapper.lookup((0, 0, np.ones(shape=(1, 2, 3), dtype=np.float32)))[0] == 0
    assert mapper.lookup((0, 0, np.ones(shape=(1, 2, 4), dtype=np.float32)))[0] == 0
    assert mapper.lookup((0, 0, np.ones(shape=(1, 2, 1), dtype=np.int32)))[0] == 1


@test_utils.test()
def test_callable_template_mapper_ndarray_cache_tracks_grad_state():
    arr = ti.ndarray(ti.f32, shape=4)
    grad = ti.ndarray(ti.f32, shape=4)
    mapper = TaichiCallableTemplateMapper(
        (KernelArgument(ti.types.ndarray(), "arr"),),
        (),
    )

    instance_id, features = mapper.lookup((arr,))
    assert instance_id == 0
    assert features[0][2] is False

    arr._set_grad(grad)
    instance_id, features = mapper.lookup((arr,))
    assert instance_id == 1
    assert features[0][2] is True


@test_utils.test()
def test_callable_template_mapper_ndarray_lookup_skips_dead_template_scan():
    arr = ti.ndarray(ti.f32, shape=4)
    mapper = TaichiCallableTemplateMapper(
        (KernelArgument(ti.types.ndarray(), "arr"),),
        (),
    )
    mapper.lookup((arr,))

    def unexpected_scan(_):
        raise AssertionError("ndarray specialization lookup scanned template keys")

    mapper._cache_key_is_dead = unexpected_scan
    assert mapper.lookup((arr,))[0] == 0


@test_utils.test()
def test_callable_template_mapper_template_hit_skips_dead_key_scan():
    field = ti.field(ti.i32, shape=4)
    mapper = TaichiCallableTemplateMapper(
        (KernelArgument(ti.template(), "field"),),
        (0,),
    )
    mapper.lookup((field,))

    def unexpected_scan(_):
        raise AssertionError("template specialization hit scanned every key")

    mapper._cache_key_is_dead = unexpected_scan
    assert mapper.lookup((field,))[0] == 0


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan])
def test_callable_template_mapper_separates_canonical_and_affine_ndarrays():
    arr = ti.ndarray(ti.f32, shape=(4, 4))
    affine = ti.experimental.ndarray_view(arr, slices=(slice(0, 4, 2), slice(1, 4, 2)))
    mapper = TaichiCallableTemplateMapper(
        (KernelArgument(ti.types.ndarray(dtype=ti.f32, ndim=2), "arr"),),
        (),
    )

    canonical_id, canonical_features = mapper.lookup((arr,))
    affine_id, affine_features = mapper.lookup((affine,))
    assert canonical_id != affine_id
    assert canonical_features[0][4] == "canonical_ndarray"
    assert affine_features[0][4] == "runtime_affine_ndarray"

    # Graph compilation uses a canonical temporary only as an exemplar. Its
    # specialization must remain runtime-affine because an execution may bind
    # a qualified dense Field/view with non-canonical strides.
    graph_exemplar = ti.ndarray(ti.f32, shape=(4, 4))
    graph_exemplar._graph_runtime_affine_exemplar = True
    graph_id, graph_features = mapper.lookup((graph_exemplar,))
    assert graph_id == affine_id
    assert graph_features[0][4] == "runtime_affine_ndarray"

    operator_exemplar = ti.ndarray(ti.f32, shape=(4, 4))
    operator_exemplar._runtime_affine_exemplar = True
    operator_id, operator_features = mapper.lookup((operator_exemplar,))
    assert operator_id == affine_id
    assert operator_features[0][4] == "runtime_affine_ndarray"


@test_utils.test()
def test_callable_template_mapper_invalidates_ndarray_layout_feature_cache():
    arr = ti.ndarray(ti.f32, shape=(4, 4))
    mapper = TaichiCallableTemplateMapper(
        (KernelArgument(ti.types.ndarray(dtype=ti.f32, ndim=2), "arr"),),
        (),
    )

    canonical_id, canonical_features = mapper.lookup((arr,))
    assert canonical_features[0][4] == "canonical_ndarray"

    # Operator and Graph preparation attach these markers after constructing
    # otherwise canonical ndarrays. A prior weak-cache hit must not preserve
    # the canonical pointer/shape ABI for the now runtime-affine exemplar.
    arr._runtime_affine_exemplar = True
    affine_id, affine_features = mapper.lookup((arr,))
    assert affine_id != canonical_id
    assert affine_features[0][4] == "runtime_affine_ndarray"

    arr._runtime_affine_exemplar = False
    restored_id, restored_features = mapper.lookup((arr,))
    assert restored_id == canonical_id
    assert restored_features[0][4] == "canonical_ndarray"

    arr._graph_runtime_affine_exemplar = True
    graph_id, graph_features = mapper.lookup((arr,))
    assert graph_id == affine_id
    assert graph_features[0][4] == "runtime_affine_ndarray"


@test_utils.test()
def test_callable_template_mapper_prunes_dead_field_identities():
    mapper = TaichiCallableTemplateMapper(
        (KernelArgument(ti.template(), "field"),),
        (0,),
    )
    first = ti.field(ti.i32, shape=4)
    assert mapper.lookup((first,))[0] == 0
    first_ref = weakref.ref(first)
    del first
    gc.collect()
    assert first_ref() is None

    second = ti.field(ti.i32, shape=4)
    assert mapper.lookup((second,))[0] == 1
    assert len(mapper.mapping) == 1


@test_utils.test(arch=ti.cpu)
def test_template_numeric_keys_keep_features_and_nested_weak_references():
    mapper = TaichiCallableTemplateMapper((KernelArgument(ti.template(), "arg"),), (0,))
    field = ti.field(ti.i32, shape=1)
    values = (True, 1, 1.0, np.bool_(True), np.int32(1), np.float32(1), np.float64(1),
              0.0, -0.0, np.float32(0.0), np.float32(-0.0))
    for index, value in enumerate(values):
        identity, features = mapper.lookup(((field, (value,)),))
        assert identity == index
        assert features[0][1][0] is value
        assert mapper.lookup(((field, (type(value)(value),)),))[0] == identity

    ref = weakref.ref(field)
    del field
    gc.collect()
    assert ref() is None
    mapper.lookup(((ti.field(ti.i32, shape=1), (1,)),))
    assert len(mapper.mapping) == 1


@pytest.mark.parametrize("reverse", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], fast_math=False, offline_cache=True)
def test_template_scalar_identity_and_reuse(reverse):
    @ti.kernel
    def add(value: ti.template(), inc: ti.i32) -> ti.i32:
        return ti.cast(value + inc, ti.i32)

    @ti.kernel
    def classify(value: ti.template()) -> ti.i32:
        if ti.static(type(value[0][0]) == bool):
            return 1
        elif ti.static(type(value[0][0]) == int):
            return 2
        else:
            return 3

    @ti.kernel
    def signed(value: ti.template()) -> ti.f32:
        return value

    # Adjacent integers cannot all be represented by f32 beyond 2**24.
    step = -1 if reverse else 1
    for _ in range(2):
        for value in [16777216, 16777216.0, 16777218.0, 16777218][::step]:
            expected = value + 1 if type(value) is int else int(np.float32(value) + np.float32(1))
            assert add(value, 1) == expected
        for value in [True, 1, 1.0][::step]:
            assert classify(((value,),)) == {bool: 1, int: 2, float: 3}[type(value)]
        for value in [0.0, -0.0][::step]:
            assert np.signbit(signed(value)) == np.signbit(value)
        assert [len(k._primal.mapper.mapping) for k in (add, classify, signed)] == [4, 3, 2]


@pytest.mark.parametrize("reverse", [False, True])
@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False, fast_math=False)
def test_static_arm_only_specializes_live_scalar_templates(reverse):
    @ti.kernel
    def pick(x: ti.i32, use_a: ti.template(), a: ti.template(), b: ti.template()) -> ti.i32:
        if ti.static(use_a):
            return x + a
        else:
            return x - b

    rows = [(True, 2, 3), (False, 2, 3), (True, 2, 9), (False, 4, 3), (True, 4, 9), (False, 2, 9)]
    if reverse:
        rows.reverse()
    for x in (1, 10):
        for use_a, a, b in rows:
            assert pick(x, use_a, a, b) == (x + a if use_a else x - b)
    kernel = pick._primal
    assert len(kernel.compiled_kernels) == len(kernel.mapper.mapping) == 4
    before, features = kernel.mapper.lookup((1, False, 100, 3))
    assert features[2] == 100
    assert kernel.mapper.lookup((1, False, 200, 3))[0] == before
    assert kernel.mapper.retire_instance_ids({before}) == 1
    assert kernel.mapper.lookup((1, False, 100, 3))[0] != before


@test_utils.test(arch=ti.cpu, offline_cache=False, kernel_specialization_limit=2)
def test_skipped_scalar_does_not_exhaust_specialization_budget():
    @ti.kernel
    def scale(enabled: ti.template(), factor: ti.template()) -> ti.i32:
        value = 1
        if ti.static(enabled):
            value *= factor
        return value

    for factor in range(12):
        assert scale(False, factor) == 1
    assert scale(True, 7) == 7
    with pytest.raises(ti.TaichiRuntimeError, match="kernel_specialization_limit"):
        scale(True, 8)


@test_utils.test(arch=ti.cpu, offline_cache=False, fast_math=False)
def test_scalar_projection_preserves_other_reads_and_unknown_guards():
    @ti.kernel
    def shared(enabled: ti.template(), factor: ti.template()) -> ti.i32:
        value = factor
        if ti.static(enabled):
            value *= factor
        return value

    @ti.kernel
    def runtime(enabled: ti.i32, factor: ti.template()) -> ti.i32:
        value = 1
        if enabled:
            value = factor
        return value

    @ti.kernel
    def signed(enabled: ti.template(), x: ti.template()) -> ti.f32:
        if ti.static(enabled):
            return x
        else:
            return 1.0

    for factor in (2, 3):
        assert shared(False, factor) == factor
        assert runtime(0, factor) == 1
        assert runtime(1, factor) == factor
    for x in (0.0, -0.0):
        assert signed(False, x) == 1.0
        assert np.signbit(signed(True, x)) == np.signbit(x)
    assert len(signed._primal.mapper.mapping) == 3
    # An integer guard must not use the direct boolean proof.
    for x in (2, 3):
        assert signed(0, x) == 1.0
    assert len(signed._primal.mapper.mapping) == 5


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_nested_static_arms_keep_every_reachable_read():
    @ti.kernel
    def choose(outer: ti.template(), inner: ti.template(), x: ti.template()) -> ti.i32:
        result = 1
        if ti.static(outer):
            if ti.static(inner):
                result = x
        else:
            result = x + 1
        return result

    for x in (2, 3):
        assert choose(True, False, x) == 1
        assert choose(True, True, x) == x
        assert choose(False, False, x) == x + 1
        assert choose(False, True, x) == x + 1
    # A read in the outer else must survive even if inner is false.
    assert choose._primal.mapper.lookup((False, False, 2))[0] != choose._primal.mapper.lookup((False, False, 3))[0]


@test_utils.test(arch=ti.cpu, offline_cache=False)
def test_guarded_field_templates_keep_resource_identity():
    @ti.kernel
    def read(enabled: ti.template(), field: ti.template()) -> ti.i32:
        if ti.static(enabled):
            return field[None]
        else:
            return 0

    a = ti.field(ti.i32, shape=())
    b = ti.field(ti.i32, shape=())
    a[None], b[None] = 2, 3
    assert read(False, a) == read(False, b) == 0
    assert read(True, a) == 2
    assert read(True, b) == 3
    assert len(read._primal.mapper.mapping) == 4


@test_utils.test(arch=[ti.cpu, ti.cuda, ti.vulkan], offline_cache=False)
def test_negated_and_direct_guards_agree_on_live_template_reads():
    @ti.kernel
    def select(skip: ti.template(), delta: ti.template()) -> ti.i32:
        value = 10
        if ti.static(not skip):
            value += delta
        if ti.static(skip):
            value += 1
        else:
            value += delta
        return value

    for delta in (2, 8):
        assert select(True, delta) == 11
        assert select(False, delta) == 10 + 2 * delta
    assert len(select._primal.compiled_kernels) == 3
