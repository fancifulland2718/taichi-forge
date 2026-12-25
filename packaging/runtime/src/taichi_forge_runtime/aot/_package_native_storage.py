"""Instance-owned SNode storage for projected Host objects."""

from contextlib import closing
from math import prod

from .._dimensions import evaluate_extent
from ._package_values import StructField, dimension_value, owner_type, path_value


class NativeStorage:
    def __init__(self, package, owner):
        self.package = package
        self.groups = {}
        self.module = None
        self.kernels = {}
        self.layouts = {}
        self.extents = {}
        self.owner = owner

    def group(self, name):
        if name not in self.groups:
            key = f"{owner_type(self.owner)}:{name}"
            spec = self.package._manifest["native_storage_groups"][key]
            self.groups[name] = spec
        return self.groups[name]

    def _extents(self, spec):
        return {
            symbol: evaluate_extent(fact["expression"], lambda key: path_value(self.owner, fact["paths"][key]))
            for symbol, fact in spec["dimensions"].items()
        }

    def freeze_layouts(self):
        self.layouts = {name: self.layout(name) for name in self.groups}
        self.extents = {name: self._extents(spec) for name, spec in self.groups.items()}

    def layout(self, name):
        if name in self.layouts:
            return self.layouts[name]
        variants = self.group(name)["slots"]

        def selected(key, expected):
            value = dimension_value(self.owner, key)
            return type(value) is type(expected) and value == expected

        matches = [item for item in variants if all(
            selected(key, value) for key, value in item["conditions"].items())]
        if len(matches) != 1:
            raise ValueError(f"Native storage group {name!r} has an ambiguous or missing layout")
        return matches[0]

    def bind(self):
        if self.module is None:
            dimensions = {}
            layouts = {}
            for group, spec in self.groups.items():
                layouts[group] = self.layout(group)
                slot = layouts[group]["slot"]
                dimensions[slot] = self._extents(spec)
                if dimensions[slot] != self.extents[group]:
                    raise ValueError("Native storage dimensions changed after field construction")
            unified = self.package._manifest.get("artifact_format") == "unified-bc-library"
            if self.package.runtime.arch == "vulkan" and not unified:
                # A read accessor identifies exactly one tree in SPIR-V kernel
                # metadata. The native module resolves the actual tree IDs.
                bindings = []
                for group, layout in layouts.items():
                    field = next(iter(layout["members"].values()), None)
                    if not field or not field.get("read"):
                        raise ValueError("Missing SPIR-V storage field accessor")
                    axes = dimensions[layout["slot"]]
                    if not axes:
                        bindings.append(field["read"])
                        continue
                    nodes = self.groups[group]["nodes"]
                    # Match the shader's physical axis bits, including gaps.
                    # Missing and fixed axes both have null bindings.
                    depth = len(nodes) if any(not key.startswith("n0_axis") for key in axes) else 1
                    rank = 1 + max("ijkl".index(axis) for node in nodes[:depth] for axis in node["axes"])
                    shape = [axes.get(f"n{level}_axis{i}") for level in range(depth) for i in range(rank)]
                    if sum(size is not None for size in shape) != len(axes):
                        raise ValueError("Unknown SPIR-V storage axis")
                    bindings.append({"accessor": field["read"], "shape": shape})
            else:
                bindings = dimensions
            view = self.package._module._bind_native_storage(bindings)
            self.package._native_views.add(view)
            self.layouts = layouts
            self.module = view
        return self.module

    def close(self):
        if self.module is not None:
            self.module.close()
            self.package._native_views.discard(self.module)
            self.module = None
        self.kernels.clear()
        self.layouts.clear()
        self.extents.clear()

    def kernel(self, name):
        if name not in self.kernels:
            self.kernels[name] = self.bind().kernel(name)
        return self.kernels[name]


def entry_storage(owner, contract):
    storage = None
    for binding in contract.get("native_storage", ()):
        allocated = path_value(owner, binding["owner_path"])
        state = allocated._forge_package_native_storage
        if state.layout(binding["group"])["slot"] != binding["slot"]:
            raise ValueError("Native storage layout differs from the selected numerical entry")
        if storage is not None and state is not storage:
            raise ValueError("Numerical entry uses independently owned native storage modules")
        storage = state
    return storage


class StorageNode:
    def __init__(self, state, group, attribute):
        self.state, self.group, self.attribute = state, group, attribute

    def deactivate_all(self, *, builder=None):
        state = self.state
        layout = state.layout(self.group)
        for name in layout["deactivate"][self.attribute]:
            if builder is None:
                state.kernel(name)()
            else:
                builder._dispatch_native_storage(state.owner, self.group, layout["slot"], name)


class StorageField:
    def __init__(self, state, group, path, element, shape):
        self.state, self.group, self.path = state, group, path
        self.dtype, self.element_shape = element["dtype"], tuple(element["element_shape"])
        self.shape = shape

    def _transfer(self, direction, values=None):
        state = self.state
        symbol = state.layout(self.group)["members"][".".join(self.path)][direction]
        with closing(state.package.runtime.ndarray(self.dtype, self.shape + self.element_shape)) as buffer:
            if direction == "read":
                # The transfer visits active cells only. NumPy returns zero
                # for every absent cell, including after deactivation.
                buffer.fill(0)
                state.kernel(symbol)(buffer)
                return buffer.to_numpy()
            buffer.from_numpy(values)
            state.kernel(symbol)(buffer)

    def to_numpy(self):
        return self._transfer("read")

    def from_numpy(self, values):
        self._transfer("write", values)


def field(state, group, name):
    spec = state.group(group)["members"][name]
    shape = tuple(evaluate_extent(expr, lambda key: dimension_value(state.owner, key))
                  for expr in spec["shape_expressions"])
    # The traversal list stores a logical coordinate in one u32. A hash
    # domain can exceed this limit even when its physical pool is small.
    if any(node["op"] == "hash" for node in state.group(group)["nodes"]) and prod(shape) > 2**32:
        raise ValueError("Sparse hash coordinates exceed 32-bit list addressing")

    # As with dense groups, a numerical shape capture reads the immutable
    # extent fixed at field construction, including derived axes.
    declaration = state.package._manifest["owners"][owner_type(state.owner)][name]
    for axis, size in zip(declaration["shape"], shape):
        if isinstance(axis, str) and axis.startswith("_forge_package_extent_"):
            if getattr(state.owner, axis, size) != size:
                raise ValueError("Shared dimension changed between resource groups")
            setattr(state.owner, axis, size)

    def member(path, element):
        if element["kind"] == "struct":
            return StructField({key: member((*path, key), child) for key, child in element["members"].items()})
        return StorageField(state, group, path, element, shape)

    return member((name,), spec["element"])
