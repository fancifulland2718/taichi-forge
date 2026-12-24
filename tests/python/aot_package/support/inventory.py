"""Host records and callable inventories used across package tests."""

import sys
import textwrap

from tests.python.aot_package.support.owners import TYPED_FIELD_INPUT_SOURCE

INVENTORY_FIELD_INPUT_SOURCE = (
    TYPED_FIELD_INPUT_SOURCE[: TYPED_FIELD_INPUT_SOURCE.index("@ti.data_oriented\nclass Model:")] + """
from operator import attrgetter
def source_names(mode):
    names = ['scalar']
    if mode > 0:
        names.append('record')
    return tuple(names)
def source_fields(storage, mode):
    return tuple((name, attrgetter(name)(storage)) for name in source_names(mode))
@ti.data_oriented
class Model:
    def __init__(self, n: int, width: int, mode: int):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = Storage(n, width)
        self.names, sources = zip(*source_fields(self.storage, mode))
        self.groups = tuple(Checkpoint(value) for value in sources)
        scope.owner_sequence('groups', self.groups)
    def save(self):
        for group in self.groups:
            group.save()
    def restore(self):
        for group in self.groups:
            group.restore()
"""
)


CYCLIC_WRITE_INVENTORY_SOURCE = '''
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Copy:
    def __init__(self, source):
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('source', source, source_scope=True)
        scope.backup = scope.field_like(self.source, initialization='zero')
    @ti.kernel
    def save(self):
        for i in ti.grouped(self.source):
            self.backup[i] = self.source[i]
    @ti.kernel
    def restore(self):
        for i in ti.grouped(self.source):
            self.source[i] = self.backup[i]
@ti.data_oriented
class Checkpoint:
    def __init__(self, solver):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('solver', solver)
        sources = ti.aot.written_resources(solver, solver.record)
        self.copies = tuple(Copy(source) for source in sources)
        scope.owner_sequence('copies', self.copies)
def append_step(solver, builder):
    builder.dispatch(solver.step)
@ti.data_oriented
class Model:
    def __init__(self, n):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.dim('n')
        scope.values = scope.field(ti.f32, shape=self.n)
        scope.unused = scope.field(ti.i32, shape=self.n)
        scope.checkpoint = Checkpoint(self)
    @ti.func
    def update(self, i):
        self.values[i] += 1
    @ti.kernel
    def step(self):
        for i in self.values:
            self.update(i)
    def record(self, builder):
        append_step(self, builder)
    @ti.kernel
    def unrelated(self):
        for i in self.unused:
            self.unused[i] += 3
    def record_unrelated(self, builder):
        builder.dispatch(self.unrelated)
'''


RECORD_INVENTORY_RECIPE = '''from dataclasses import dataclass
@dataclass(frozen=True, slots=True)
class Operation:
    execute: object
    append_graph: object
    prewarm: object

@dataclass(frozen=True, slots=True)
class Directed:
    kernel: object

    def record(self, builder):
        builder.dispatch(self.kernel)

def named(solver, *names):
    return tuple((name, getattr(solver, name)) for name in names)

def left(solver, enabled=True):
    if solver.n < 0:
        raise ValueError('negative size')
    steps: list = list(named(solver, 'step'))
    if enabled:
        steps.append(('composite', Operation(solver.step, Directed(solver.step).record, solver.unrelated)))
    return tuple(steps)

def right(solver, enabled=True):
    return (('composite', Operation(solver.unrelated, solver.record_unrelated, solver.step)),)

def optional(solver):
    if solver.n < 10:
        return None
    return ('step', solver.step)

def operations(solver):
    factory = left if solver.n > 8 else right
    steps = list(factory(solver))
    item = optional(solver)
    if item is not None:
        steps.append(item)
    return tuple(steps)

def append_step(solver, builder):
    recipe = operations(solver)
    for name, operation in recipe:
        if isinstance(operation, Operation):
            operation.append_graph(builder)
        else:
            builder.dispatch(operation)
'''


_CACHED_INVENTORY_METHOD = '''    @cached_property
    def operations(self):
        if self.n > 16:
            return (self.step,)
        if self.n in (5, 6):
            return (self.unrelated,)
        sequence = []
        for sweep in range(self.n * 2):
            reverse = ((sweep + 1) // 2) % 2
            sequence.append(self.step if reverse else self.unrelated)
        return tuple(sequence)
'''


RECORD_RESOURCES_SOURCE = """
from dataclasses import dataclass
import taichi_forge as ti
constructors = 0
@dataclass(frozen=True)
class Layout:
    n: int
    gain: float
    mode: bool = False
    ignored: bool = False
@ti.data_oriented
class Model:
    def __init__(self, capacity: int, layout):
        global constructors
        constructors += 1
        self.capacity = capacity
        scope = ti.experimental.ResourceScope(self)
        parent = scope.dim('capacity')
        record = scope.record('layout', layout)
        count = record.dim('n')
        outer = record.parent_dim('capacity')
        record.require_le('fits', count, outer, when='n')
        record.value('gain', ti.f32)
        record.static('mode', choices=(False, True))
        record.static('ignored', choices=(False, True))
        scope.values = scope.field(ti.f32, shape=parent)

    @ti.kernel
    def step(self):
        for i in range(self.layout.n):
            gain = self.layout.gain
            if ti.static(self.layout.mode):
                gain *= 2
            self.values[i] = i + gain

    @ti.kernel
    def clear(self):
        for i in self.values:
            self.values[i] = -1

    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.step)
        return builder.compile()
"""


RECORD_HELPER_SOURCE = """
effects = []
def declare_layout(scope, layout, capacity, dtype, *, bounded=True):
    scope.capacity = capacity
    count = scope.dim('capacity')
    record = scope.record('layout', layout)
    for member, parent_name in (('n', 'capacity'),):
        active = record.dim(member)
        parent = record.parent_dim(parent_name)
        if bounded:
            record.require_le(member + '_fits', active, parent, when=member)
    record.value('gain', dtype)
    for flag in ('mode', 'ignored'):
        record.static(flag, choices=(False, True))
    return count
"""


def _record_helper_fixture(tmp_path, monkeypatch, helper=RECORD_HELPER_SOURCE):
    (tmp_path / "declaration_helpers.py").write_text(textwrap.dedent(helper), encoding="utf8")
    monkeypatch.delitem(sys.modules, "declaration_helpers", raising=False)
    source = RECORD_RESOURCES_SOURCE.replace(
        "import taichi_forge as ti\n",
        "import taichi_forge as ti\nfrom declaration_helpers import declare_layout\nScalar = ti.f32\n",
    )
    start, end = source.index("        parent = scope.dim("), source.index("        scope.values =")
    return source[:start] + "        parent = declare_layout(scope, layout, capacity, Scalar)\n" + source[end:]


TEMPLATE_FACTORY_SOURCE = """
import taichi_forge as ti
from functools import lru_cache

@lru_cache(maxsize=8)
def make_update(stage, tier):
    if stage == 'positive':
        @ti.kernel(opt_level=tier)
        def positive(self: ti.template(), gain: ti.f32):
            self._write(gain)
        return positive
    @ti.kernel(opt_level=tier)
    def negative(self: ti.template(), gain: ti.f32):
        self._write(-gain)
    return negative

@ti.data_oriented
class Model:
    def __init__(self, n: int, offset: float):
        self.n, self.offset = n, offset
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        scope.value('offset', ti.f32)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
        self.tree = builder.finalize()
        self.fast = make_update('positive', 'fast')
        self.full = make_update('positive', 'full')
        self.negative = make_update('negative', 'fast')
    @ti.func
    def _write(self, gain):
        for i in self.values:
            self.values[i] = gain + i + self.offset
    def graph(self):
        graph = ti.graph.GraphBuilder()
        graph.dispatch(self.fast, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32), template_args={'self': self})
        return graph.compile()
"""
