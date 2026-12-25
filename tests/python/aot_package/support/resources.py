"""Shared layouts and resource contexts for package tests."""

from pathlib import Path
import sys
import textwrap

import numpy as np

from tests.python.aot_package.support.fixtures import _source_package


def _shader_bytes(archive, name):
    data = archive.read(name)
    if name.endswith('.spv.b4'):
        return np.frombuffer(data, dtype=np.uint8).reshape(4, -1).T.tobytes()
    return data


STRUCT_FIELDS_SOURCE = """
import taichi_forge as ti
constructors = 0
Particle = ti.types.struct(mass=ti.f32, position=ti.types.vector(3, ti.f32), tag=ti.i32)
@ti.data_oriented
class Model:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        count = scope.dim('n')
        scope.particles = scope.struct_field(Particle.members, shape=count, layout=ti.Layout.LAYOUT)
        scope.total = scope.field(ti.f32, shape=())

    @ti.kernel
    def initialize(self, gain: ti.f32):
        for i in self.particles:
            self.particles[i] = Particle(gain * (i + 1), ti.Vector([i, i+1, i+2]), i)

    @ti.kernel
    def step(self, delta: ti.f32):
        for i in self.particles:
            self.particles.mass[i] += delta
            self.particles.position[i] += ti.Vector([delta, 0.0, 0.0])
        self.total[None] = self.particles.mass[0]

    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'delta', ti.f32))
        return builder.compile()
"""


MODEL_TENSOR_SOURCE = """
import taichi_forge as ti
from types import SimpleNamespace
constructors = 0

@ti.data_oriented
class Model:
    def __init__(self, n: int, dof: int):
        global constructors
        constructors += 1
        self.dof = dof
        self.v = ti.Vector.field(self.dof, ti.f32, shape=n)
        self.matrix = ti.Matrix.field(dof, 2, ti.f32, shape=n)
        self.fixed = ti.Vector.field(3, ti.f32, shape=n)

    @ti.func
    def touch(self, i, j, gain):
        self.v[i][j] += gain * (i + j)
        self.matrix[i][j, 1] = self.v[i][j] + 2

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.v:
            for j in range(self.v.n):
                self.touch(i, j, gain)
            self.fixed[i] = ti.Vector([gain, i, 3])

@ti.data_oriented
class Rows:
    def __init__(self, n: int, dof: int):
        global constructors
        constructors += 1
        self.n = n
        self.layout = SimpleNamespace(dof=dof)
        scope = ti.experimental.ResourceScope(self)
        layout = scope.record('layout', self.layout)
        layout.static('dof', choices=(self.layout.dof,))
        scope.rows = scope.struct_field({
            'J': ti.types.vector(self.layout.dof, ti.f32),
            'fixed': ti.types.vector(3, ti.f32),
            'result': ti.f32,
        }, shape=scope.dim('n'))

    @ti.func
    def touch(self, i, j, gain):
        self.rows.J[i][j] += gain * (i + j)

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.rows.J:
            total = 0.0
            for j in range(self.layout.dof):
                self.touch(i, j, gain)
                total += self.rows.J[i][j]
            self.rows.result[i] = total
            self.rows.fixed[i] = ti.Vector([gain, i, 3])

    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return builder.compile()

@ti.data_oriented
class Reader:
    def __init__(self, n: int, dof: int):
        scope = ti.experimental.ResourceScope(self)
        scope.source = Model(n, dof)
        scope.borrow('alias', self.source.v, source_scope=True)

    @ti.func
    def touch(self, i, j, gain):
        self.alias[i][j] = gain * (i + j)

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.alias:
            for j in range(self.alias.n):
                self.touch(i, j, gain)
"""


MODEL_LOCAL_TENSOR_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, dof: int):
        global constructors
        constructors += 1
        self.n = n
        self.dof = dof
        self.vector = ti.Vector.field(self.dof, ti.f32, shape=self.n)
        self.result = ti.field(ti.f32, shape=self.n)

    @ti.func
    def solve(self, i, gain):
        forward = ti.Vector.zero(ti.f32, self.dof)
        matrix = ti.Matrix.zero(ti.f32, self.dof, 2)
        for j in range(self.dof):
            value = gain * (i + 1)
            if j > 0:
                value += forward[j - 1]
            forward[j] = value
            matrix[j, 1] = forward[j] + matrix[j, 0]
        copied = forward
        copied[0] = 123.0
        return matrix[self.dof - 1, 1] + forward[0]

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in range(1, self.n):
            total = 0.0
            for repeat in range(2):
                if i % 2 == 1:
                    total += self.solve(i, gain + repeat)
            self.result[i] = total

    @ti.kernel
    def accumulate(self, gain: ti.f32):
        for i in range(1, self.n):
            values = ti.Vector.zero(ti.f32, self.dof + 1)
            for j in range(self.dof + 1):
                values[j] = gain * (i + 1)
                self.result[i] += values[j]

    def graph(self, mixed=False):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        if mixed:
            builder.dispatch(self.accumulate, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return builder.compile()
"""


SCOPE_FIELDS_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int):
        global constructors
        constructors += 1
        self.n, self.m = n, m
        unrelated_host_value = 2**48
        unrelated_host_value = 0
        scope = ti.experimental.ResourceScope(self)
        rows, cols = scope.dim('n'), scope.dim('m')
        count = (rows + 1) * 2
        scope.a = scope.field(ti.f32, shape=count, initialization='zero')
        self.total = ti.field(ti.f32, shape=())
        scope.v = scope.vector_field(2, ti.f32, shape=(rows.maximum(1), cols))
        scope.mat = scope.matrix_field(2, 2, ti.f32, shape=())

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.a:
            self.a[i] = gain * (i + self.n)
        for i, j in self.v:
            self.v[i, j] = ti.Vector([gain * i, gain * j])
        self.mat[None] = ti.Matrix([[gain, 2.0], [3.0, gain + 4.0]])
        self.total[None] = gain * (self.n + self.m)
"""


EXPLICIT_GROUP_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int):
        global constructors
        constructors += 1
        self.n, self.m = n, m
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields, initialization='zero')
        other = scope.dense(ti.i, scope.dim('m'))
        cells = scope.dense(ti.i, scope.dim('n'))
        scope.a = scope.field(ti.f32, shape=scope.dim('n'), placement=cells)
        scope.v = scope.vector_field(2, ti.f64, shape=scope.dim('n'), placement=cells)
        scope.extra = scope.field(ti.i32, shape=scope.dim('m'), placement=other)
        self.tree = fields.finalize()
        separate = ti.FieldsBuilder()
        scalar = ti.experimental.ResourceScope(self, builder=separate)
        scalar.total = scalar.field(ti.f32, shape=())
        scalar.independent = scalar.field(ti.f32, shape=scalar.dim('n'))
        self.scalar_tree = separate.finalize()
        self.ordinary = ti.field(ti.i32, shape=1)

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.a:
            self.a[i] = gain * i
            self.v[i] = ti.Vector([i, gain])
        for i in self.extra:
            self.extra[i] = i + 9
        self.total[None] = gain
        self.ordinary[0] = 7

    @ti.kernel
    def summary(self, gain: ti.f32):
        self.total[None] += gain

    def destroy_fields(self):
        self.tree.destroy()
"""


CONTEXT_FIELDS_SOURCE = """
import taichi_forge as ti
from resource_contexts import resource_group, read_events
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, fail=0):
        global constructors
        constructors += 1
        self.n = n
        with resource_group(self, 'state', initialization='zero') as scope:
            if fail == 1:
                raise ValueError('before allocation')
            cells = scope.dense(ti.i, scope.dim('n'))
            scope.values = scope.field(ti.i32, shape=scope.dim('n'), placement=cells)
            if fail == 2:
                raise ValueError('after allocation')
            scope.weights = scope.field(ti.f32, shape=scope.dim('n'), placement=cells)
    @ti.kernel
    def step(self):
        for i in self.values:
            self.values[i] += 1
"""


RESOURCE_CONTEXT_SOURCE = """
from contextlib import contextmanager
import taichi_forge as ti
events = []
def read_events():
    return list(events)
@contextmanager
def resource_group(owner, name, *, initialization='consumer_explicit'):
    events.append(('enter', name))
    builder = ti.FieldsBuilder()
    scope = ti.experimental.ResourceScope(owner, builder=builder, initialization=initialization)
    try:
        yield scope
    except BaseException:
        events.append(('failure', name))
        owner.failed_tree = builder.finalize()
        raise
    owner.tree = builder.finalize()
    events.append(('exit', name))
"""


def _resource_context_fixture(
    tmp_path, monkeypatch, *, helper=RESOURCE_CONTEXT_SOURCE, model=CONTEXT_FIELDS_SOURCE, extra_modules=None
):
    (tmp_path / "resource_contexts.py").write_text(textwrap.dedent(helper), encoding="utf8")
    monkeypatch.delitem(sys.modules, "resource_contexts", raising=False)
    package = _source_package(tmp_path, monkeypatch, model, extra_modules=extra_modules)
    source = Path(sys.modules["definition_fixture.model"].__file__)
    return package, source


RESOURCE_FACTORY_SOURCE = """
import taichi_forge as ti
effects = []
def resource_scope(owner, *, builder=None, requires=(), initialization='consumer_explicit'):
    if initialization not in ('consumer_explicit', 'zero'):
        raise ValueError('Unknown resource initialization')
    factory = getattr(getattr(ti, 'experimental', None), 'ResourceScope', None)
    qualified = factory is not None and all(hasattr(factory, name) for name in requires)
    if qualified and initialization != 'consumer_explicit':
        import inspect
        qualified = 'initialization' in inspect.signature(factory).parameters
        if qualified:
            return factory(owner, builder=builder, initialization=initialization)
    return factory(owner, builder=builder) if qualified else object()
"""


CONDITIONAL_LAYOUT_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int, first: bool, second: bool):
        global constructors
        constructors += 1
        self.n, self.m = n, m
        self.first, self.second = first, second
        self.extra = self.other = None
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        scope.static('first', choices=(False, True))
        scope.static('second', choices=(False, True))
        cells = scope.dense(ti.i, scope.dim('n'))
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), placement=cells)
        if self.first:
            scope.extra = scope.vector_field(3, ti.f32, shape=scope.dim('n'), placement=cells)
        if self.second:
            scope.other = scope.field(ti.f32, shape=scope.dim('m'))
        self.tree = fields.finalize()

    @ti.kernel
    def common(self, gain: ti.f32):
        for i in self.values:
            self.values[i] = gain * (i + 1)

    @ti.kernel
    def first_step(self):
        if ti.static(self.first):
            for i in self.extra:
                self.extra[i] = ti.Vector([i, i + 1, i + 2])
        else:
            for i in self.values:
                self.values[i] = 10.0

    @ti.kernel
    def second_step(self):
        if ti.static(self.second):
            for i in self.other:
                self.other[i] = i * 3.0
        else:
            for i in self.values:
                self.values[i] = 20.0
"""
