"""Owner declarations, type guards and borrowed child fixtures."""

OWNER_INPUT_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Storage:
    def __init__(self, n: int, first: bool):
        global constructors
        constructors += 1
        self.n, self.first = n, first
        fields = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=fields)
        scope.static('first', choices=(False, True))
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
        self.tree = fields.finalize()
        scope.reader = Reader(self)
    @ti.kernel
    def clear(self):
        for i in self.values:
            self.values[i] = 0
    @ti.func
    def bias(self):
        result = 2
        if ti.static(self.first):
            result = 7
        return result

@ti.data_oriented
class Reader:
    def __init__(self, source):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
        scope.borrow('alias', self.source.values, source_scope=True)
    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.alias:
            self.alias[i] = gain * i + self.source.bias()
    def graph(self):
        graph = ti.graph.GraphBuilder()
        graph.dispatch(self.step, ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32))
        return graph.compile()

class Forward:
    def __init__(self, source):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
        scope.reader = Reader(source)
    def step(self, gain):
        self.reader.step(gain)

class Model:
    def __init__(self, n: int, first: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = Storage(n, first)
        scope.reader = Forward(self.storage)
    def step(self, gain):
        self.reader.step(gain)
"""


FIELD_HELPER_SOURCE = """
def declare_source(scope, name, field, *, dimensions=None):
    import inspect
    borrow = getattr(type(scope), 'borrow', None)
    if field is None:
        scope.record(name, None, optional=True)
        return
    if isinstance(field, ti.StructField):
        raise ValueError('member required')
    if (borrow is not None and 'source_scope' in inspect.signature(borrow).parameters
            and getattr(field, '_logical_resource_declaration', None) is not None):
        borrow(scope, name, field, dimensions=dimensions, source_scope=True)
"""


DECLARED_CHILD_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Storage:
    def __init__(self, n: int, first: bool):
        global constructors
        constructors += 1
        self.n, self.first = n, first
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        scope.static('first', choices=(False, True))
        rows = scope.dim('n')
        scope.values = scope.field(ti.f32, shape=rows)
        self.tree = builder.finalize()

    @ti.kernel
    def fill(self, gain: ti.f32):
        for i in self.values:
            self.values[i] = gain * i

    @ti.func
    def bias(self):
        result = 2
        if ti.static(self.first):
            result = 7
        return result

class Group:
    def __init__(self, n: int, m: int, first: bool, second: bool, fail=False):
        scope = ti.experimental.ResourceScope(self)
        scope.left = Storage(n, first)
        scope.right = Storage(m, second)
        if fail:
            raise ValueError('requested constructor failure')

    def fill(self, gain):
        self.left.fill(gain)
        self.right.fill(-gain)

@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int, first: bool, second: bool, fail=False):
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        rows = scope.dim('n')
        scope.child = Group(n, m, first, second, fail)
        scope.borrow('alias', self.child.left.values, source_scope=True, dimensions={'n': rows})

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.alias:
            self.alias[i] = gain * i + self.child.left.bias()

    def graph(self):
        builder = ti.graph.GraphBuilder()
        gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
        builder.dispatch(self.step, gain)
        return builder.compile()
"""


TYPED_FIELD_INPUT_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Storage:
    def __init__(self, n: int, width: int):
        global constructors
        constructors += 1
        self.n, self.width = n, width
        scope = ti.experimental.ResourceScope(self)
        columns = scope.dim('width')
        scope.scalar = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
        scope.record = scope.struct_field({'x': ti.f32, 'v': ti.types.vector(self.width, ti.f32), 'id': ti.i32}, shape=scope.dim('n'), initialization='zero')
@ti.data_oriented
class Checkpoint:
    def __init__(self, values):
        scope = ti.experimental.ResourceScope(self)
        scope.borrow('source', values, source_scope=True)
        scope.backup = scope.field_like(self.source, layout=ti.Layout.SOA, initialization='zero')
    @ti.kernel
    def save(self):
        for i in ti.grouped(self.source):
            self.backup[i] = self.source[i]
    @ti.kernel
    def restore(self):
        for i in ti.grouped(self.source):
            self.source[i] = self.backup[i]
    @ti.kernel
    def common(self) -> ti.i32:
        return 7
@ti.data_oriented
class Model:
    def __init__(self, n: int, width: int):
        scope = ti.experimental.ResourceScope(self)
        scope.storage = Storage(n, width)
        scope.first = Checkpoint(self.storage.scalar)
        scope.second = Checkpoint(self.storage.record)
    def graph(self):
        builder = ti.graph.GraphBuilder()
        builder.dispatch(self.first.save)
        builder.dispatch(self.second.save)
        return builder.compile()
"""


TYPED_OWNER_INPUT_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class ScalarStorage:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
    @ti.func
    def read(self, index):
        return self.values[index] + 3.0
@ti.data_oriented
class VectorStorage:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.vector_field(3, ti.f32, shape=scope.dim('n'), initialization='zero')
    @ti.func
    def read(self, index):
        return self.values[index].sum() - 5.0
@ti.data_oriented
class Reader:
    def __init__(self, source):
        scope = ti.experimental.ResourceScope(self)
        scope.owner_reference('source', source)
        self.n = source.n
        scope.derived_dim('n', scope.owner_dim('source', 'n'))
        scope.output = scope.field(ti.f32, shape=scope.dim('n'), initialization='zero')
    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.output:
            self.output[i] = gain * self.source.read(i)
    @ti.kernel
    def common(self) -> ti.i32:
        return 7
@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int):
        scope = ti.experimental.ResourceScope(self)
        scope.scalar = ScalarStorage(n)
        scope.vector = VectorStorage(m)
        scope.first = Reader(self.scalar)
        scope.second = Reader(self.vector)
    def graph(self):
        builder = ti.graph.GraphBuilder()
        gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
        builder.dispatch(self.first.step, gain)
        builder.dispatch(self.second.step, gain)
        return builder.compile()
"""


def _assert_present_only_entry(manifest, method, flag):
    # An unguarded read is valid only for the configuration owning this resource.
    (symbol,) = [s for s, entry in manifest["entries"].items() if entry["definition"].endswith(f".Model.{method}")]
    (family,) = [
        f for f in manifest["entry_families"].values() if any(v["symbol"] == symbol for v in f["variants"])
    ]
    (variant,) = family["variants"]
    assert set(family["domain"]) == set(variant["selection"]) == {flag}
    assert tuple(variant["selection"][flag]) == ("bool", True)


BORROWED_FIELDS_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, m: int):
        global constructors
        constructors += 1
        self.n, self.m = n, m
        builder = ti.FieldsBuilder()
        scope = ti.experimental.ResourceScope(self, builder=builder)
        rows, cols = scope.dim('n'), scope.dim('m')
        scope.values = scope.field(ti.f32, shape=rows)
        scope.sibling = scope.vector_field(3, ti.f32, shape=cols + 1)
        self.tree = builder.finalize()
        scope.borrow('alias', self.values, source_scope=True, dimensions={'n': cols})

    @ti.kernel
    def step(self, gain: ti.f32):
        for i in self.values:
            self.values[i] = gain * i
            self.alias[i] += 2

    @ti.kernel
    def clear(self):
        for i in self.values:
            self.values[i] = 0

    def graph(self):
        builder = ti.graph.GraphBuilder()
        gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
        builder.dispatch(self.step, gain)
        return builder.compile()
"""


def _borrowed_alias_source(source, struct_member, alias_form):
    path = "('values', 'x')" if struct_member else "('values',)"
    source = source.replace(
        "constructors = 0",
        f"from types import MappingProxyType\nALIASES = MappingProxyType({{'alias': {path}}})\nconstructors = 0",
    )
    original_borrow = next(line.strip() for line in source.splitlines() if "scope.borrow(" in line)
    access = "getattr(getattr(self, group), member)" if struct_member else "getattr(self, member)"
    target = "name, (group, member)" if struct_member else "name, (member,)"
    relation = ", dimensions={'n': scope.dim('m')}" if alias_form == "mapping" else ""
    loop = f"for {target} in ALIASES.items():\n            scope.borrow(name, {access}, source_scope=True{relation})"
    source = source.replace(original_borrow, loop if alias_form == "mapping" else "self._bind_aliases()")
    if alias_form == "method":
        start = source.index("        builder = ti.FieldsBuilder()")
        end = source.index("        self._bind_aliases()", start)
        allocation = source[start:end]
        source = source[:start] + "        self._allocate()\n" + source[end:]
        source = source.replace(
            "    @ti.kernel\n    def step",
            "    def _bind_aliases(self):\n        scope = ti.experimental.ResourceScope(self)\n        "
            + loop
            + "\n\n    def _allocate(self):\n" + allocation + "\n    @ti.kernel\n    def step",
        )
    return source


BORROW_CHOICES_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class Model:
    def __init__(self, n: int, second: bool):
        global constructors
        constructors += 1
        self.n, self.second = n, second
        scope = ti.experimental.ResourceScope(self)
        n = scope.dim('n')
        scope.static('second', choices=(False, True))
        scope.a = scope.field(ti.i32, shape=n, initialization='zero')
        if self.second:
            scope.b = scope.field(ti.i32, shape=n * 2, initialization='zero')
        scope.out = scope.field(ti.i32, shape=n, initialization='zero')
        scope.borrow('selected', self.b if self.second else self.a, source_scope=True)
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.selected:
            self.selected[i] += i + bias
    @ti.kernel
    def independent(self):
        for i in self.out:
            self.out[i] += 1
@ti.data_oriented
class Parent:
    def __init__(self, n: int, second: bool):
        scope = ti.experimental.ResourceScope(self)
        scope.child = Model(n, second)
    @ti.kernel
    def step(self, bias: ti.i32):
        for i in self.child.selected:
            self.child.selected[i] += bias
"""


CHILD_CHOICES_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.data_oriented
class First:
    def __init__(self, parent):
        global constructors
        constructors += 1
        scope = ti.experimental.ResourceScope(parent).child('child', self)
        scope.owner_reference('parent', parent)
        n = scope.owner_dim('parent', 'n')
        scope.a = scope.field(ti.i32, shape=n, initialization='zero')
    @ti.func
    def evaluate(self, i):
        self.a[i] = i + 3
        return self.a[i]
@ti.data_oriented
class Second:
    def __init__(self, parent):
        global constructors
        constructors += 1
        scope = ti.experimental.ResourceScope(parent).child('child', self)
        scope.owner_reference('parent', parent)
        n = scope.owner_dim('parent', 'n')
        scope.b = scope.field(ti.i32, shape=(n, 2), initialization='zero')
    @ti.func
    def evaluate(self, i):
        self.b[i, 1] = 2 * i - 5
        return self.b[i, 1]
@ti.data_oriented
class Model:
    def __init__(self, n: int, second: bool):
        self.n, self.second = n, second
        scope = ti.experimental.ResourceScope(self)
        n = scope.dim('n')
        scope.static('second', choices=(False, True))
        scope.out = scope.field(ti.i32, shape=n, initialization='zero')
        if self.second:
            scope.child = Second(self)
        else:
            scope.child = First(self)
    @ti.kernel
    def step(self):
        for i in self.out:
            self.out[i] = self.child.evaluate(i)
    @ti.kernel
    def independent(self, bias: ti.i32):
        for i in self.out:
            self.out[i] = i + bias
    @ti.kernel
    def parent_flag(self):
        for i in self.out:
            if ti.static(self.second):
                self.out[i] = 12
            else:
                self.out[i] = -12
"""


FREE_RECEIVER_SOURCE = """
import taichi_forge as ti
constructors = 0
@ti.kernel
def publish(gain: ti.f32, solver: ti.template()):
    for i in solver.values:
        solver.values[i] = gain * (i + solver.n)

def forward(receiver, gain):
    publish(gain, solver=receiver)

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
    def update(self, gain):
        alias = self
        forward(alias, gain)
    def graph(self):
        builder = ti.graph.GraphBuilder()
        self.record(builder)
        return builder.compile()
    def record(self, builder):
        gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
        builder.dispatch(publish, gain, template_args={'solver': self})
    def writes(self):
        return ti.aot.written_resources(self, self.record)

class Derived(Model):
    pass
"""


INDEPENDENT_OWNER_INPUTS_SOURCE = '''
import taichi_forge as ti
constructors = 0
@ti.kernel
def combine(output: ti.template(), source: ti.template(), field: ti.template(), gain: ti.f32):
    for i in output.values:
        output.values[i] = source.values[i % source.n] * gain + field[0]

@ti.data_oriented
class Model:
    def __init__(self, n: int):
        global constructors
        constructors += 1
        self.n = n
        scope = ti.experimental.ResourceScope(self)
        scope.values = scope.field(ti.f32, shape=scope.dim('n'))
    @ti.kernel
    def add(self, source: ti.template(), gain: ti.f32):
        for i in self.values:
            self.values[i] += source.values[i % source.n] * gain
    def update(self, source: 'Model', gain):
        combine(self, source, source.values, gain)
    def update_method(self, source: 'Model', gain):
        self.add(source, gain)
    def graph(self, source: 'Model'):
        builder = ti.graph.GraphBuilder()
        gain = ti.graph.Arg(ti.graph.ArgKind.SCALAR, 'gain', ti.f32)
        builder.dispatch(combine, gain, template_args={'output': self, 'source': source, 'field': source.values})
        return builder.compile()
'''
