"""Host tensor values and namespaces over native Field members.

Tensor values own CPU data only; Struct Field namespaces delegate transfers to
native members. Neither interprets numerical definitions or computes layouts.
"""

from collections.abc import Sequence
import numbers
import operator

from .._dimensions import evaluate_extent, check_constraints, validate_constraints
from .._static_values import read_static_key, static_key


def path_value(owner, path):
    for index, part in enumerate(path):
        try:
            owner = getattr(owner, part)
        except AttributeError:
            # A conditional owned namespace need not have an explicit ``else``
            # assignment in ordinary Host construction. Its declared false
            # allocation guard proves absence just as an explicit None does.
            # Never synthesize a missing numeric member or traverse an absent
            # namespace, and still reject a missing child when its guard is on.
            package = getattr(owner, "_forge_package_owner", None)
            if index != len(path) - 1 or package is None:
                raise
            item = package._manifest["owners"].get(owner_type(owner), {}).get(part, {})
            conditions = item.get("conditions", {})
            if item.get("kind") != "owner" or not conditions:
                raise
            values = {flag: getattr(owner, flag) for flag in conditions}
            if (any(type(value) is not bool for value in values.values())
                    or all(values[flag] is expected for flag, expected in conditions.items())):
                raise
            owner = None
    return owner


def dimension_value(owner, name):
    return path_value(owner, getattr(owner, "_forge_package_dimension_paths", {}).get(name, (name,)))


def check_sequence_dimensions(owner):
    for name, (relation, originals) in owner._forge_package_sequence_dimensions.items():
        values = getattr(owner, relation["sequence"])
        if len(values) != len(originals) or any(value is not original for value, original in zip(values, originals)):
            raise ValueError("Owner sequence membership changed after layout binding")
        sizes = [operator.index(getattr(value, relation["member"])) for value in values]
        if any(not 0 <= size <= 2**31 - 1 for size in sizes):
            raise ValueError("Sequence member dimension is outside the i32 count range")
        if relation["reduction"] == "uniform":
            if not sizes or any(size != sizes[0] for size in sizes):
                raise ValueError("A uniform sequence dimension requires equal counts in a nonempty sequence")
            dimension = sizes[0]
        else:
            dimension = sum(sizes)
        if not 0 <= dimension <= 2**31 - 1 or dimension != operator.index(getattr(owner, name)):
            raise ValueError(f"Sequence dimension {name!r} differs from its declared members")


def owner_type(owner):
    return getattr(owner, "_forge_package_contract", getattr(type(owner), "_forge_package_type", None))


def selected_owner_declaration(owner, item):
    alternatives = item.get("owner_alternatives")
    if not alternatives:
        return item
    matches = [
        choice
        for choice in alternatives
        if all(getattr(owner, flag) is expected for flag, expected in choice.get("conditions", {}).items())
    ]
    if len(matches) != 1:
        raise ValueError("Child construction has missing or ambiguous declared guards")
    return {**item, **matches[0]}


def check_admission(owner, contract, *, arch=None):
    admission = contract.get("admission")
    if admission:
        for binding in admission.get("constants", {}).values():
            if presence_active(owner, binding):
                check_constant(owner, binding["path"], binding["value"])
        for binding in admission.get("input_presence", {}).values():
            if (path_value(owner, binding["path"]) is not None) is not binding["present"]:
                raise ValueError("Optional Field input presence changed after construction")
        presence = {}
        for name, binding in admission.get("dynamic_input_presence", {}).items():
            if not presence_active(owner, binding):
                presence[name] = 0
                continue
            value = path_value(owner, binding["path"])
            if binding.get("boolean") and type(value) is not bool:
                raise ValueError("Conditional workspace presence requires a boolean")
            actual = value if binding.get("boolean") else value is not None
            if path_value(owner, binding["flag_path"]) is not actual:
                raise ValueError("Optional input presence changed outside its preparation binding")
            presence[name] = int(actual)

        def guard_value(name):
            if name not in presence:
                # Branch paths are ordered: a preceding presence predicate can
                # make a later record-member guard unreachable. Read that value
                # only when its branch is reached, without inventing a value for
                # absent records or masking invalid reachable scalar inputs.
                binding = admission["input_guard_values"][name]
                # Nested scalar captures use the existing inactive-zero ABI.
                # Apply the same declared parent predicates to Host admission;
                # scalar select may evaluate both operands even when one record
                # is absent. Reachable values still undergo the ordinary checks.
                presence[name] = (operator.index(path_value(owner, binding["path"]))
                                  if not capture_is_absent(owner, binding) else 0)
            return presence[name]

        def required(paths):
            return any(
                all(
                    bool(evaluate_extent(expression, guard_value, min_value=-(2**31), max_value=2**31 - 1, arch=arch))
                    is truth
                    for expression, truth in path
                )
                for path in paths
            )

        # Reuse the selected branch paths, including outer guards from
        # callers of outlined functions. No device read is needed.
        for message, paths in admission.get("static_assertions", {}).items():
            if required(paths):
                raise ValueError(message)
        records = {}
        for name, record in admission.get("input_records", {}).items():
            active = presence_active(owner, record)
            value = path_value(owner, record["path"]) if active else None
            records[name] = bool(value) if record.get("boolean") else value is not None
            if not records[name] and required(record["required_when"]):
                raise ValueError("Optional record presence is required by the selected execution branch")
        check_owner_bindings(owner, admission.get("owner_bindings", {}).values())
        for resource in admission.get("external_resources", {}).values():
            if not presence_active(owner, resource):
                continue
            if resource.get("input_record") and not records[resource["input_record"]]:
                continue
            value = path_value(owner, resource["path"])
            if value is None and "required_when" in resource:
                if required(resource["required_when"]):
                    raise ValueError("Optional input presence is required by the selected execution branch")
                continue
            check_external_resource(owner, resource, value)
        for name, resource in admission.get("conditional_resources", {}).items():
            if not all(records[key] for key in resource.get("input_conditions", (resource["input_record"],))):
                continue
            value = path_value(owner, resource["path"])
            if value is None and "required_when" in resource:
                if required(resource["required_when"]):
                    raise ValueError("Conditional workspace is required by the selected execution branch")
                continue
            allocated_owner = path_value(owner, resource.get("layout_owner_path", ()))
            # Whole optional StructFields bind their ordinary Dense members.
            # The allocation namespace and member path remain authoritative;
            # the encoded layout member id need not be a top-level owner key.
            prefix = resource.get("layout_owner_path", ())
            source = (allocated_owner, tuple(resource["path"])[len(prefix):])
            if getattr(value, "_forge_package_field_source", None) != source:
                raise ValueError("Conditional workspace no longer refers to its owned Field")
            check_external_resource(owner, resource, value)
        for binding in admission.get("source_bindings", {}).values():
            if not presence_active(owner, binding):
                continue
            for predicate in binding.get("presence", ()):
                actual = path_value(owner, predicate["path"])
                if predicate.get("record"):
                    actual = actual is not None
                if actual is not predicate["expected"]:
                    raise ValueError("Borrowed input source allocation presence changed")
            if path_value(owner, binding["path"]) is not path_value(owner, binding["source_path"]):
                raise ValueError("Borrowed Field no longer refers to its declared allocation")
        constraints, dimensions = admission["constraints"], admission["dimensions"]
        validate_constraints(constraints, dimensions.keys(), {spec["when"] for spec in constraints.values()})
        check_constraints(
            {
                key: spec
                for key, spec in constraints.items()
                if (all(records[name] for name in admission['constraint_conditions'][key])
                    if key in admission.get('constraint_conditions', {}) else
                    key not in admission.get("constraint_records", {}) or records[admission["constraint_records"][key]])
            },
            lambda name: capture_value(owner, dict(name=name, dimension_relations=dimensions)),
        )


def check_external_resource(owner, contract, value):
    """Check the caller's storage contract, without requiring allocation provenance."""
    from ._runtime import NdArray

    value = owner._forge_package_owner.runtime._adapt_package_array(value)
    if not isinstance(value, NdArray):
        raise ValueError("External resource requires an explicitly imported device array or Field view")
    value._descriptor(owner._forge_package_owner.runtime)
    element = contract["element"]

    def dimension(key):
        if "dimensions" in contract:
            return capture_value(owner, dict(name=key, dimension_relations=contract["dimensions"]))
        return dimension_value(owner, key)

    expected = tuple(evaluate_extent(axis, dimension) for axis in contract["shape_expressions"])
    if (
        value.dtype != element["dtype"]
        or value.element_shape != tuple(element.get("element_shape", ()))
        or value.shape != expected
    ):
        raise ValueError("External resource dtype, element shape or logical shape differs from its declaration")


def check_constant(owner, path, value):
    if static_key(path_value(owner, path)) != static_key(read_static_key(value)):
        raise ValueError(f"Definition constant {'.'.join(path)!r} changed; rebuild the package")


def check_owner_bindings(owner, bindings):
    for binding in bindings:
        if not presence_active(owner, binding):
            continue
        child = path_value(owner, binding["path"])
        if child is None and binding.get("optional"):
            continue
        if "reference_path" in binding and child is not path_value(owner, binding["reference_path"]):
            raise ValueError("Owner reference no longer refers to its declared source")
        if (
            getattr(child, "_forge_package_owner", None) is not owner._forge_package_owner
            or owner_type(child) != binding["owner_type"]
        ):
            raise ValueError("Declared child owner differs from its package definition")


def presence_active(owner, spec):
    # Producer order is outer to inner; do not read a flag below an absent
    # namespace. This runs only when constructing/checking a binding snapshot.
    return all(path_value(owner, predicate['path']) for predicate in spec.get('presence_conditions', ()))


def check_prepare_guards(captures, version):
    """A guard can read only another scalar predicate of this entry."""
    direct = None
    for item in captures:
        if "prepare_when" not in item:
            continue
        if direct is None:
            direct = {spec["name"] for spec in captures if spec.get("prepare_static")
                      and spec.get("kind") == "value" and spec.get("dtype") == "i32"
                      and not spec.get("element_shape") and not spec.get("path")}
        terms = item["prepare_when"]
        if (version < 107 or item["name"] not in direct or not isinstance(terms, (list, tuple)) or not terms
                or any(not isinstance(t, (list, tuple)) or len(t) != 3 or type(t[0]) is not str
                       or t[0] not in direct or t[0] == item["name"] or type(t[1]) is not bool
                       or type(t[2]) is not int or not -(2**31) <= t[2] < 2**31 for t in terms)):
            raise ValueError("Invalid prepared static guard or definition package format")


def prepare_active(owner, conditions, watch=None):
    # Lexical order matters. A disabled outer arm may own neither the
    # next predicate nor the captured value. Watch only the visited prefix.
    for name, equal, expected in conditions:
        if watch is not None:
            watch((name,))
        value = getattr(owner, name)
        if type(value) not in (bool, int):
            raise ValueError("Prepared static configuration is outside its declared package domain")
        if (value == expected) != equal:
            return False
    return True


def capture_is_absent(owner, spec):
    return bool(
        spec.get("absent_devices") and owner._forge_package_owner._manifest["frontend_target"] in spec["absent_devices"]
        or any(not path_value(owner, predicate["path"]) for predicate in spec.get("nullable_booleans", ()))
        or spec.get("nullable_record") and path_value(owner, spec["nullable_record"]) is None
        or spec.get("nullable_boolean") and not path_value(owner, spec["nullable_boolean"])
        or "prepare_when" in spec and not prepare_active(owner, spec["prepare_when"])
    )


def capture_value(owner, spec):
    root = owner
    if capture_is_absent(owner, spec):
        if "optional_array" in spec:
            return root._forge_package_owner._empty_input(spec["optional_array"])
        # The record access is unreachable according to admission. This scalar
        # only completes the immutable ABI snapshot; it is not a model value.
        value = 0
        for axis in reversed(spec.get("element_shape", ())):
            value = (value,) * axis
        return value
    relations = spec.get("dimension_relations")
    if relations:

        def resolve(name, visiting=()):
            if name in visiting or name not in relations:
                raise ValueError("Invalid or cyclic package dimension relation")
            declaration = relations[name]
            actual = owner
            for part in declaration["path"]:
                actual = getattr(actual, part)
            actual = operator.index(actual)
            expression = declaration["expression"]
            value = (
                evaluate_extent(expression, lambda child: resolve(child, (*visiting, name))) if expression else actual
            )
            if not (1 if declaration["kind"] == "extent" else 0) <= value <= 2**31 - 1:
                raise ValueError(f"Dimension {name!r} is outside its declared i32 range")
            if value != actual:
                raise ValueError(f"Derived dimension {name!r} does not match its normal attribute")
            return value

        return resolve(spec["name"])
    for name in spec.get("path", (spec["name"],)):
        owner = getattr(owner, name)
    if "prepare_static" in spec and static_key(owner) not in tuple(map(tuple, spec["prepare_static"])):
        raise ValueError("Prepared static configuration is outside its declared package domain")
    if owner is None and "optional_array" in spec:
        # A valid zero-work descriptor is an ABI token, not fabricated model
        # storage. Admission has already ruled out every active read/write.
        return root._forge_package_owner._empty_input(spec["optional_array"])
    if spec.get("kind") == "model_tensor_field":
        expected = tuple(
            (
                capture_value(root, dict(name=axis, dimension_relations=spec["model_dimension_relations"]))
                if isinstance(axis, str)
                else axis
            )
            for axis in spec["model_element_shape"]
        )
        if owner.element_shape != expected:
            raise ValueError("Model tensor shape differs from its allocated Field")
        view = getattr(owner, "_forge_package_model_scalar_view", None)
        if view is None:
            raise ValueError("Model tensor capture requires its native scalar-axis Field view")
        return view
    return owner


class StructField:
    """Host namespace over native Field members; no independent storage ABI."""

    def __init__(self, members):
        self.field_dict = dict(members)

    def __getattr__(self, name):
        try:
            return self.field_dict[name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def shape(self):
        return next(iter(self.field_dict.values())).shape

    def to_numpy(self):
        return {name: field.to_numpy() for name, field in self.field_dict.items()}

    def from_numpy(self, arrays):
        if not isinstance(arrays, dict) or arrays.keys() != self.field_dict.keys():
            raise ValueError("Struct Field upload requires its complete member mapping")
        for name, field in self.field_dict.items():
            if getattr(arrays[name], "shape", None) != field.shape + field.element_shape:
                raise ValueError("Struct Field upload shape differs from its declared member")
        for name, field in self.field_dict.items():
            field.from_numpy(arrays[name])


def _numpy_dtype(dtype):
    if dtype is None:
        return None
    if dtype not in ("f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"):
        raise TypeError("Host tensor dtype must be a supported scalar type")
    return {"f": "float", "i": "int", "u": "uint"}[dtype[0]] + dtype[1:]


class HostTensor(Sequence):
    def __init__(self, values, dt=None):
        import numpy as np

        if not isinstance(values, (list, tuple, np.ndarray)):
            raise TypeError("Host tensor construction requires a list, tuple or NumPy array")
        self.entries = np.array(values, dtype=_numpy_dtype(dt), copy=True)
        if self.entries.ndim not in (1, 2) or self.entries.dtype.kind not in "bfiu" or not self.entries.size:
            raise TypeError("Host tensor values require a nonempty rank-one or rank-two numeric array")
        self.ndim = self.entries.ndim
        self.n = self.entries.shape[0]
        self.m = self.entries.shape[1] if self.ndim == 2 else 1

    def __len__(self):
        return self.n

    def __iter__(self):
        if self.ndim == 1:
            return iter(self.entries)
        return (row.tolist() for row in self.entries)

    def _indices(self, indices):
        indices = tuple(indices) if isinstance(indices, (tuple, list)) else (indices,)
        if len(indices) != self.ndim:
            raise IndexError(f"Expected {self.ndim} Host tensor indices, got {len(indices)}")
        if any(not isinstance(index, numbers.Integral) for index in indices):
            raise TypeError("Host tensor indexing requires integer indices")
        return indices

    def __getitem__(self, indices):
        return self.entries[self._indices(indices)]

    def __setitem__(self, indices, value):
        self.entries[self._indices(indices)] = value

    def get_shape(self):
        return self.entries.shape

    def to_numpy(self):
        return self.entries

    def to_list(self):
        return self.entries.tolist()

    def __bool__(self):
        raise TypeError("Host tensor truth evaluation is not supported by package projection")

    def __eq__(self, other):
        raise TypeError("Host tensor comparison is not supported by package projection")

    def __ne__(self, other):
        return self.__eq__(other)


def _component(index):
    def get(self):
        if self.ndim != 1 or index >= self.n:
            raise AttributeError("Host vector component is outside its shape")
        return self[index]

    def set(self, value):
        get(self)
        self[index] = value

    return property(get, set)


for _index, _name in enumerate("xyzw"):
    setattr(HostTensor, _name, _component(_index))


def typed_tensor(shape, dtype, args):
    import numpy as np

    if not args:
        raise TypeError("Typed Host tensor construction requires an initial value")
    if len(args) == 1 and isinstance(args[0], numbers.Number):
        values = np.full(shape, args[0], dtype=_numpy_dtype(dtype))
    else:
        values = args[0] if len(args) == 1 else args
        if isinstance(values, HostTensor):
            values = values.to_list()
        flattened = []
        for value in values:
            if isinstance(value, HostTensor):
                flattened.extend(value.entries.ravel())
            elif isinstance(value, (list, tuple, np.ndarray)):
                flattened.extend(np.asarray(value).ravel())
            else:
                flattened.append(value)
        values = np.asarray(flattened, dtype=_numpy_dtype(dtype)).reshape(shape)
    return HostTensor(values)
