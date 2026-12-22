"""Cold component resource binding onto existing native ExecutionPlans."""

import hashlib
import json
import operator
import threading
from copy import deepcopy
from types import MappingProxyType
import weakref

from .._dimensions import (
    check_constraints, check_model_static_ranges, evaluate_extent, extent_dependencies,
    local_workspace_shape, validate_constraints, validate_extent,
)
from ._component_info import _ContractSections, _read_contract, _configuration, _check_configuration, _valid_source_path


def _control_identity(contract):
    """Canonical compiler-fact projection; no layout or execution interpretation."""
    ignored = {
        "semantic_key", "compilation", "configuration", "name", "execution",
        "execution_entries", "execution_fingerprint", "target", "fixed_bindings", "field_io_bindings", "setup_bindings", "operation_bindings",
    }
    facts = {key: value for key, value in contract.items() if key not in ignored}
    facts["required_capabilities"] = [
        value for value in facts["required_capabilities"] if value != "component_static_choices_v1"
    ]
    return hashlib.sha256(json.dumps(facts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _dimensions(declarations, supplied):
    base = {name for name, schema in declarations.items() if len(schema) == 4}
    if set(supplied) != base:
        raise ValueError(
            f"Component dimension inputs differ: missing={sorted(base-set(supplied))}, extra={sorted(set(supplied)-base)}"
        )
    result = {}

    def resolve(name, stack=()):
        if name in stack or name not in declarations:
            raise ValueError(f"Unknown or cyclic component dimension {name!r}")
        if name in result:
            return result[name]
        schema = declarations[name]
        value = (
            evaluate_extent(schema[4], lambda dependency: resolve(dependency, (*stack, name)))
            if len(schema) == 5
            else supplied[name]
        )
        if type(value) is not int or not (1 if schema[2] == "extent" else 0) <= value <= 2**31 - 1:
            raise ValueError(f"Component dimension {name!r} violates its i32 {schema[2]} range")
        if schema[3] and value > resolve(schema[3], (*stack, name)):
            raise ValueError(f"Active dimension {name!r} exceeds capacity {schema[3]!r}")
        result[name] = value
        return value

    try:
        for name in declarations:
            resolve(name)
        return result
    finally:
        # Do not keep the input and resolved maps in a recursive closure.
        del resolve


def _phase_range_checks(contract, phases):
    """Match live loop expressions to the already split Plan's scalar slots."""
    ranges = contract["model_static_ranges"]
    if not isinstance(ranges, list) or len(ranges) != len(phases) or not any(ranges):
        raise ValueError("Component static ranges differ from the execution phases")
    result = {}
    for phase, expressions in zip(phases, ranges):
        if not isinstance(expressions, list):
            raise ValueError("Invalid component static ranges")
        if not expressions:
            continue
        inputs = {}
        for symbol in phase.argument_names:
            binding = contract["bindings"].get(symbol)
            if not binding or binding["kind"] == "resource":
                continue
            name = binding["name"]
            if binding["kind"] == "dimension" or contract["values"][name] == ["value", "i32", []]:
                inputs[name] = symbol
        if any(not extent_dependencies(expr) <= inputs.keys() for expr in expressions):
            raise ValueError("Component static ranges require integer inputs from their phase")
        result[phase] = expressions, inputs
    return result


def _validate_input_sources(contract):
    sources = contract["compilation"]["input_sources"]
    expected = dict(
        dimensions={name for name, schema in contract["dimensions"].items() if len(schema) == 4},
        values=set(contract["values"]), resources=set(contract["resources"]),
    )
    if not isinstance(sources, dict) or set(sources) != set(expected):
        raise ValueError("Invalid component input source roles")
    for role, names in expected.items():
        if not isinstance(sources[role], dict) or set(sources[role]) != names:
            raise ValueError(f"Component input sources must cover {role}")

    def validate(source, *, resource=False):
        if not isinstance(source, dict):
            raise ValueError("Invalid component input source path")
        kind = source.get("kind")
        keys = {"kind", "path"}
        if resource and kind == "borrowed_group_member":
            keys.add("member")
            if not isinstance(source.get("member"), str) or not source["member"]:
                raise ValueError("Invalid component borrowed input member")
        elif kind != "attribute":
            raise ValueError("Invalid component input source kind")
        if (set(source) != keys or not _valid_source_path(source.get("path"), indexed=(
                "component_owner_sequence_sources_v1" in contract["required_capabilities"]))):
            raise ValueError("Invalid component input source path")

    for role in ("dimensions", "values"):
        for source in sources[role].values():
            validate(source)
    for name, aliases in sources["resources"].items():
        if not isinstance(aliases, dict) or set(aliases) != set(contract["resources"][name]["aliases"]):
            raise ValueError("Component input sources must cover resource aliases")
        for source in aliases.values():
            validate(source, resource=True)
    _resource_source_index(sources)


def _resource_source_index(sources):
    result = {}
    for name, aliases in sources["resources"].items():
        for source in aliases.values():
            key = (tuple(source["path"]), source.get("member"))
            previous = result.setdefault(key, name)
            if previous != name:
                raise ValueError("Component input source refers to different resources")
    return result


class _PhaseBindings:
    """Project declarations once. Instance values, owners and extents stay live."""

    def __init__(self, contract, plan):
        names = set(plan.argument_names)
        self.bindings = {symbol: binding for symbol, binding in contract["bindings"].items()
                         if symbol in names}
        self.values = {binding["name"]: contract["values"][binding["name"]]
                       for binding in self.bindings.values() if binding["kind"] == "value"}
        self.arguments = {name: spec for name, spec in contract["explicit"].items() if name in names}
        self.resources = frozenset(binding["name"] for binding in self.bindings.values()
                                   if binding["kind"] == "resource")
        # Explicit arrays and native resources can alias a borrowed Field.
        self.read_only_inputs = all(spec[0] not in ("ndarray", "acceleration_structure")
                                    for spec in self.arguments.values())


class Component:
    """Loaded component code and immutable compiler-produced resource facts.

    Native SNode construction/layout and existing plan preparation remain the
    authority. This object never interprets the component's computation.
    """

    def __init__(self, module, name):
        with module._runtime._lock:
            module._check()
            contract = _read_contract(module._source_path, name, module=module)
            host_resource_capability = "component_host_resources_v1" in contract["required_capabilities"]
            private_shape_capability = "component_private_array_extents_v1" in contract["required_capabilities"]
            capabilities = {"dense_snode_group_v1", "component_root_v1"}
            if any("schema_nodes" in resource for resource in contract["resources"].values()):
                capabilities.add("component_model_tensor_members_v1")
            if "component_owner_sequence_sources_v1" in contract["required_capabilities"]:
                capabilities.add("component_owner_sequence_sources_v1")
            if private_shape_capability:
                capabilities.add("component_private_array_extents_v1")
            private_scalar_capability = "component_private_scalar_values_v1" in contract["required_capabilities"]
            if private_scalar_capability:
                capabilities.add("component_private_scalar_values_v1")
            workspace_capability = "component_local_tensor_workspaces_v1" in contract["required_capabilities"]
            if workspace_capability:
                capabilities.add("component_local_tensor_workspaces_v1")
            if "model_static_ranges" in contract:
                capabilities.add("component_model_static_ranges_v1")
            optix_scenes = set()
            pending = [contract.get("control", {})]
            from ._component_native import operation_bindings
            while pending:
                region = pending.pop()
                pending.extend(region.get("children", ()))
                region_kind = region.get("kind")
                if region_kind not in ("native_sort", "native_primitives", "native_ray"):
                    continue
                operations = region.get("operations")
                if set(region) != {"kind", "operations"} or not isinstance(operations, list) or not operations:
                    raise ValueError("Invalid component native definition")
                if region_kind == "native_ray":
                    for operation in operations:
                        ports = dict(operation_bindings(operation))
                        provider = operation.get("provider")
                        if provider not in ("vulkan_ray", "optix"):
                            raise ValueError("Component native ray requires qualified ray operations")
                        if module._runtime.arch != ("vulkan" if provider == "vulkan_ray" else "cuda"):
                            raise ValueError("Component native ray provider and backend differ")
                        capabilities.add("component_native_ray_v1" if provider == "vulkan_ray" else "component_native_optix_v1")
                        if contract["explicit"].get(ports["scene"]) != ["acceleration_structure", None, None, None, None, None]:
                            raise ValueError("Component ray operation requires an explicit typed scene")
                        if provider == "optix":
                            optix_scenes.add(ports["scene"])
                        for port, name in ports.items():
                            if port == "scene":
                                continue
                            descriptor = contract["explicit"].get(name) or contract.get("internal_arguments", {}).get(name)
                            if not descriptor or descriptor[0] != "ndarray":
                                raise ValueError("Component ray operation requires typed arrays")
                    continue
                capabilities.add("component_native_sort_v1" if region_kind == "native_sort"
                                 else "component_native_primitives_v1")
                for operation in operations:
                    if isinstance(operation, dict) and operation.get("provider") in ("vulkan_ray", "optix"):
                        raise ValueError("Ray operation requires its native ray component contract")
                    if region_kind == "native_sort" and (not isinstance(operation, dict) or operation.get("kind") != "sort"):
                        raise ValueError("Invalid component native sort operation")
                    for port, symbol in operation_bindings(operation):
                        binding = contract["bindings"].get(symbol, {})
                        resource = contract["resources"].get(binding.get("name"), {})
                        private = contract.get("internal_arguments", {}).get(symbol)
                        if not binding and private and private[0] == "ndarray":
                            if (len(private) != 6 or not isinstance(private[1], list) or len(private[1]) != 4
                                    or type(private[2]) is not int or private[2] not in (0, 1)):
                                raise ValueError("Invalid component native private array descriptor")
                            resource = dict(kind="ndarray", dtype=private[1][1], element_shape=private[1][2],
                                            shape=[None] * private[2])
                            binding = dict(kind="resource")
                            capabilities.add("component_native_private_arrays_v1")
                        if (binding.get("kind") != "resource" or resource.get("kind") not in (None, "ndarray")
                                or len(resource.get("shape", ())) not in ((0, 1) if port == "count" else (1,))
                                or port in ("keys", "flags", "count") and resource.get("element_shape")
                                or port in ("flags", "count") and resource.get("dtype") != "i32"):
                            raise ValueError("Component native operations require qualified declared arrays/counts")
                        if region_kind == "native_sort" and resource.get("kind") is None:
                            # The ordinary group/member checks below remain
                            # authoritative; this is not a new storage layout.
                            capabilities.add("component_native_dense_sort_v1")
            host_resources = contract.get("host_resources", [])
            host_array_capability = "component_host_array_resources_v1" in contract["required_capabilities"]
            if host_resource_capability:
                if (not isinstance(host_resources, list) or not host_resources
                        or any(not isinstance(name, str) for name in host_resources)
                        or len(host_resources) != len(set(host_resources))
                        or any(name not in contract["resources"] or contract["resources"][name].get("kind") not in
                               ((None, "ndarray") if host_array_capability else (None,))
                               for name in host_resources)):
                    raise ValueError("Invalid component Host-visible resources")
                capabilities.add("component_host_resources_v1")
                if host_array_capability:
                    capabilities.add("component_host_array_resources_v1")
            if "component_host_resource_sets_v1" in contract["required_capabilities"]:
                resource_sets = contract.get("host_resource_sets")
                if (not isinstance(resource_sets, dict) or not resource_sets
                        or any(not isinstance(name, str) or not name or name.strip() != name
                               for name in resource_sets)):
                    raise ValueError("Invalid component Host resource sets")
                for members in resource_sets.values():
                    if (not isinstance(members, list)
                            or any(not isinstance(member, str) for member in members)
                            or len(members) != len(set(members))
                            or not set(members) <= set(host_resources)):
                        raise ValueError("Component Host resource sets must reference retained resources")
                capabilities.add("component_host_resource_sets_v1")
            if contract["version"] >= 7 and contract["field_io"]:
                capabilities.add("component_field_coordinates_v1")
            fixed_groups = contract.get("fixed_groups", {})
            if contract["version"] in (6, 7) or fixed_groups:
                if not fixed_groups or set(fixed_groups) & set(contract["groups"]):
                    raise ValueError("Fixed SNode component groups must have distinct declared identities")
                capabilities.add("component_fixed_snode_groups_v1")
            if contract["version"] in (8, 9, 10, 11):
                lifecycle = contract["lifecycle"]
                lifecycle_keys = {"initialization_nodes", "initialization", "reprepare"}
                if contract["version"] in (9, 10, 11):
                    lifecycle_keys.add("setup_nodes")
                    nodes, start, names = lifecycle.get("setup_nodes"), 0, set()
                    if not isinstance(nodes, list) or (not nodes and contract["version"] == 9):
                        raise ValueError("Invalid component setup nodes")
                    for item in nodes:
                        if not isinstance(item, list) or len(item) != 2:
                            raise ValueError("Invalid component setup nodes")
                        label, end = item
                        if (not isinstance(label, str) or not label.isidentifier() or label in names
                                or type(end) is not int or not start < end < lifecycle.get("initialization_nodes", 0)):
                            raise ValueError("Invalid component setup nodes")
                        names.add(label)
                        start = end
                    if nodes:
                        capabilities.add("component_cold_setup_v1")
                if contract["version"] in (10, 11):
                    lifecycle_keys.add("operation_nodes")
                    nodes = lifecycle.get("operation_nodes")
                    start, names = lifecycle.get("initialization_nodes", 0), set()
                    if not isinstance(nodes, list) or not nodes:
                        raise ValueError("Invalid component operation nodes")
                    for item in nodes:
                        if not isinstance(item, list) or len(item) != 2:
                            raise ValueError("Invalid component operation nodes")
                        label, end = item
                        if (not isinstance(label, str) or not label.isidentifier() or label in names
                                or type(end) is not int or not start < end):
                            raise ValueError("Invalid component operation nodes")
                        names.add(label)
                        start = end
                    capabilities.add("component_named_operations_v1")
                host_initialized = contract["version"] == 11
                initialization_nodes = lifecycle.get("initialization_nodes")
                valid_initialization = type(initialization_nodes) is int and (
                    initialization_nodes == 0 if host_initialized else initialization_nodes > 0)
                if (set(lifecycle) != lifecycle_keys
                        or not valid_initialization
                        or lifecycle.get("initialization") != ("host_data" if host_initialized else "explicit_instance")
                        or host_initialized and lifecycle.get("setup_nodes")
                        or lifecycle["reprepare"] != "preserve_state"):
                    raise ValueError("Invalid component instance lifecycle")
                if not fixed_groups and contract["fixed_bindings"]:
                    raise ValueError("Component without fixed groups cannot contain fixed bindings")
                capabilities.add("component_host_initialized_operations_v1" if host_initialized
                                 else "component_instance_initializer_v1")
            if any(resource.get("kind") == "ndarray" for resource in contract["resources"].values()):
                capabilities.add("component_array_storage_v1")
            if any(resource.get("ownership") == "external" for resource in contract["resources"].values()):
                capabilities.add("component_external_field_inputs_v1")
            if any(resource.get("initialization") == "zero" for resource in contract["resources"].values()):
                capabilities.add("component_zero_initial_state_v1")
            if any(descriptor[0] == "ndarray" for descriptor in contract["explicit"].values()):
                capabilities.add("component_explicit_ndarray_v1")
            for symbol, descriptor in contract["explicit"].items():
                if descriptor[0] == "acceleration_structure":
                    if descriptor != ["acceleration_structure", None, None, None, None, None] or not (module._runtime.arch == "vulkan" or module._runtime.arch == "cuda" and symbol in optix_scenes):
                        raise ValueError("Component acceleration structure has no qualified backend binding")
                    capabilities.add("component_explicit_acceleration_structure_v1")
            if contract["version"] >= 2:
                capabilities.add("component_compiler_facts_v1")
                compilation = contract["compilation"]
                if (
                    compilation.get("version") != 1
                    or len(compilation.get("entries", ())) != len(contract["entries"])
                    or compilation.get("task_scope") != "compiled_not_observed_replay"
                ):
                    raise ValueError("Invalid component compiler facts")
            self._configuration = {}
            if contract["version"] >= 4:
                capabilities.add("component_control_v1")
                if not isinstance(contract["configuration"], dict):
                    raise ValueError("Invalid component configuration domain")
                if _control_identity(contract) != contract["semantic_key"]:
                    raise ValueError("Component control facts differ from their semantic identity")
            self._configuration = _configuration(contract)
            if self._configuration:
                capabilities.add("component_static_choices_v1")
            if contract["version"] == 5 or contract["version"] >= 6 and contract["constraints"]:
                capabilities.add("component_dimension_constraints_v1")
                if not contract["constraints"]:
                    raise ValueError("Constrained component requires nonempty dimension constraints")
                triggers = set(contract["dimensions"]) | set(contract["values"]) | set(contract["resources"])
                triggers.update(name for entry in contract["entries"] for name, _ in entry["static"])
                triggers.update(alias for resource in contract["resources"].values() for alias in resource["aliases"])
                validate_constraints(contract["constraints"], contract["dimensions"].keys(), triggers)
                sources = contract["compilation"].get("constraint_sources")
                if (
                    not isinstance(sources, dict) or set(sources) != set(contract["constraints"])
                    or any(
                        not isinstance(source, list) or len(source) != 2 or not isinstance(source[0], str)
                        or type(source[1]) is not int or source[1] <= 0 for source in sources.values()
                    )
                ):
                    raise ValueError("Invalid component constraint declaration sources")
            if set(contract["required_capabilities"]) != capabilities:
                raise ValueError("Unsupported required component capability")
            if contract["target"] not in ("x64", "cuda", "vulkan") or contract["target"] != module._runtime.arch:
                raise ValueError("Component target does not match this Runtime")
            declarations = contract["dimensions"]
            for key, schema in declarations.items():
                if (
                    not key.isidentifier()
                    or not isinstance(schema, list)
                    or len(schema) not in (4, 5)
                    or schema[:2] != ["dimension", "i32"]
                    or schema[2] not in ("extent", "active")
                    or not isinstance(schema[3], str)
                    or (schema[2] == "extent" and schema[3])
                ):
                    raise ValueError("Invalid component dimension declaration")
                if schema[3] and (schema[3] not in declarations or declarations[schema[3]][2] != "extent"):
                    raise ValueError("Component active count requires a declared extent")
                if len(schema) == 5:
                    validate_extent(schema[4])
            self._layout_dimensions = set()

            def depend(name, stack=()):
                if name not in declarations or name in stack:
                    raise ValueError("Invalid component layout dimension dependency")
                schema = declarations[name]
                if len(schema) == 4:
                    self._layout_dimensions.add(name)
                else:
                    for dependency in extent_dependencies(schema[4]):
                        depend(dependency, (*stack, name))

            self._group_parameters = {}
            for name, schema in contract["groups"].items():
                parameters = {
                    extent["parameter"]
                    for node in json.loads(schema)["nodes"]
                    for extent in node["extents"] + node.get("tensor_extents", [])
                    if extent["parameter"]
                }
                self._group_parameters[name] = tuple(sorted(parameters))
                for parameter in self._group_parameters[name]:
                    depend(parameter)
            aliases = {}
            self._array_layouts = {}
            for key, resource in contract["resources"].items():
                array = resource.get("kind") == "ndarray"
                external = resource.get("ownership") == "external"
                fixed = resource.get("kind") == "fixed_snode"
                if "schema_nodes" in resource or "model_element_shape" in resource:
                    nodes = resource.get("schema_nodes")
                    if (array or fixed or "paths" in resource or not isinstance(nodes, list) or not nodes
                            or any(type(index) is not int or index < 0 for index in nodes)
                            or len(set(nodes)) != len(nodes) or resource.get("group") not in contract["groups"]):
                        raise ValueError("Invalid component model tensor member selector")
                    schema = json.loads(contract["groups"][resource["group"]])
                    if schema["version"] not in (2, 3):
                        raise ValueError("Model tensor members require a symbolic tensor layout recipe")
                    model_shape = resource.get("model_element_shape", [])
                    if "model_element_shape" in resource and (
                            not isinstance(model_shape, list) or not 1 <= len(model_shape) <= 2
                            or resource["element_shape"] or resource["shape"][-len(model_shape):] != model_shape):
                        raise ValueError("Invalid component model tensor scalar-axis ABI")
                    for extent in resource["shape"]:
                        if isinstance(extent, str):
                            depend(extent)
                        elif type(extent) is not int or extent <= 0:
                            raise ValueError("Invalid component model tensor extent")
                    from ._runtime import _dtype, _shape
                    _dtype(resource["dtype"])
                    _shape(resource["element_shape"])
                if fixed:
                    if (set(resource) != {"kind", "group", "paths", "dtype", "element_shape", "shape", "aliases",
                                          "access", "effects_precision", "initialization"}
                            or resource["group"] not in fixed_groups
                            or any(type(extent) is not int or extent <= 0 for extent in resource["shape"])):
                        raise ValueError("Invalid fixed SNode component resource")
                if array:
                    keys = {"kind", "shape", "dtype", "element_shape", "layout", "aliases",
                            "access", "effects_precision", "initialization"}
                    if external:
                        keys.add("ownership")
                    if set(resource) != keys:
                        raise ValueError("Invalid component array contract")
                    if external and (resource["layout"] or resource["effects_precision"] != "compiler_proven"
                                     or resource["access"] not in ("none", "read")):
                        raise ValueError("External Field inputs require compiler-proven read-only effects")
                    for extent in resource["shape"]:
                        if isinstance(extent, str):
                            depend(extent)
                        elif type(extent) is not int or extent < 0:
                            raise ValueError("Invalid component array extent")
                    if resource["layout"]:
                        if resource["dtype"] != "struct" or resource["element_shape"]:
                            raise ValueError("Invalid component structure array contract")
                        self._array_layouts[key] = module.ndarray_layout(resource["layout"])
                    else:
                        from ._runtime import _dtype, _shape
                        _dtype(resource["dtype"])
                        _shape(resource["element_shape"])
                if (
                    (not array and not fixed and (resource.get("kind") is not None or resource.get("group") not in contract["groups"]))
                    or not (
                        resource.get("access") == "read_write"
                        and resource.get("effects_precision") == "conservative"
                        or contract["version"] >= 2
                        and resource.get("effects_precision") == "compiler_proven"
                        and resource.get("access") in ("none", "read", "write", "read_write", "atomic")
                    )
                    or resource.get("initialization") not in (
                        ("empty_activation_and_zero_values",) if fixed else
                        ("external",) if external else ("consumer_explicit", "zero"))
                ):
                    raise ValueError("Invalid component resource contract")
                for alias in (key, *resource["aliases"]):
                    if alias in aliases and aliases[alias] != key:
                        raise ValueError("Component resource aliases conflict")
                    aliases[alias] = key
            if "input_sources" in contract.get("compilation", {}):
                _validate_input_sources(contract)
            plan = module.execution_plan(contract["execution"])
            self._fixed_layouts = {}
            if fixed_groups:
                native_layouts = module._fixed_snode_plan_layouts(plan)
                fixed_bindings = contract["fixed_bindings"]
                if (set(fixed_bindings) != set(fixed_groups)
                        or any(type(tree) is not int for tree in fixed_bindings.values())
                        or len(set(fixed_bindings.values())) != len(fixed_bindings)
                        or set(fixed_bindings.values()) != set(native_layouts)):
                    raise ValueError("Fixed SNode component bindings differ from the compiled Plan closure")
                for group, schema in fixed_groups.items():
                    if (set(schema) != {"kind", "version", "allocation", "access_fingerprint"}
                            or schema["kind"] != "fixed_snode" or schema["version"] != 1
                            or schema["allocation"] != native_layouts[fixed_bindings[group]]):
                        raise ValueError("Fixed SNode component layout differs from its native compiled layout")
                    self._fixed_layouts[group] = schema["allocation"]
                effect_groups = {
                    effect["group"] for entry in contract["compilation"]["entries"]
                    for effect in entry["effects"] if "group" in effect
                }
                if effect_groups != set(fixed_groups):
                    raise ValueError("Fixed SNode component effects do not cover its group closure")
            document = json.loads(plan.to_json())
            if workspace_capability:
                workspaces = contract["local_tensor_workspaces"]
                if not isinstance(workspaces, dict) or not workspaces:
                    raise ValueError("Invalid component local tensor workspaces")
                for symbol, spec in workspaces.items():
                    descriptor = contract.get("internal_arguments", {}).get(symbol)
                    if (not isinstance(spec, dict) or set(spec) != {"dtype", "shape", "inputs"}
                            or not isinstance(spec["shape"], list) or not spec["shape"]
                            or not isinstance(spec["inputs"], dict)
                            or not descriptor or descriptor[0] != "ndarray"
                            or descriptor[1][1] != spec["dtype"] or descriptor[1][2]
                            or descriptor[2] != len(spec["shape"])
                            or symbol not in plan.argument_names
                            or symbol in contract["explicit"] or symbol in contract["bindings"]):
                        raise ValueError("Component local tensor workspace differs from its argument contract")
                    dependencies = set().union(*(extent_dependencies(expr) for expr in spec["shape"]))
                    if set(spec["inputs"]) != dependencies:
                        raise ValueError("Component local tensor workspace inputs differ from its extents")
                    for source in spec["inputs"].values():
                        binding = contract["bindings"].get(source, {})
                        schema = contract["values"].get(binding.get("name"))
                        if (source not in plan.argument_names or binding.get("kind") not in ("dimension", "value")
                                or binding["kind"] == "value" and schema != ["value", "i32", []]):
                            raise ValueError("Component local tensor workspace requires bound integer inputs")
            if private_scalar_capability:
                scalars = contract["private_scalars"]
                scalar_symbols = {name: descriptor for name, descriptor in
                                  contract.get("internal_arguments", {}).items() if descriptor[0] == "scalar"}
                encoded = {(item["dtype"], item["bits"]) for item in document.get("resources", ())
                           if item.get("kind") == "scalar"}
                if not isinstance(scalars, dict) or not scalars or set(scalars) != set(scalar_symbols):
                    raise ValueError("Component private scalar facts must cover internal scalar arguments")
                for symbol, value in scalars.items():
                    if (not isinstance(value, dict) or set(value) != {"dtype", "bits"}
                            or value["dtype"] != scalar_symbols[symbol][1][1]
                            or not isinstance(value["bits"], str)
                            or (value["dtype"], value["bits"]) not in encoded):
                        raise ValueError("Component private scalar differs from its execution plan")
            if private_shape_capability:
                shapes = contract["private_shapes"]
                private = {item["name"]: item for item in document.get("resources", ())}
                if not isinstance(shapes, dict) or not shapes:
                    raise ValueError("Invalid component private array shapes")
                for symbol, shape in shapes.items():
                    descriptor = contract.get("internal_arguments", {}).get(symbol)
                    resource = private.get(symbol, {})
                    if (not descriptor or descriptor[0] != "ndarray"
                            or resource.get("kind") != "ndarray" or resource.get("shape") != shape
                            or not isinstance(shape, list)
                            or not any(isinstance(extent, dict) for extent in shape)):
                        raise ValueError("Component private array shape differs from its execution plan")
                    for extent in shape:
                        if not isinstance(extent, dict):
                            continue  # The existing Plan parser validates fixed extents.
                        binding = contract["bindings"].get(extent.get("array"), {})
                        source = contract["resources"].get(binding.get("name"), {})
                        if (set(extent) != {"array", "axis"} or binding.get("kind") != "resource"
                                or source.get("kind") not in (None, "ndarray")
                                or type(extent["axis"]) is not int
                                or not 0 <= extent["axis"] < len(source.get("shape", ()))):
                            raise ValueError("Component private array has an invalid extent source")
            operations = document["operations"]
            if contract["version"] >= 4:
                execution_facts = dict(plan=document, semantic_key=contract["semantic_key"])
                if contract["version"] in (9, 10, 11):
                    execution_facts["setup_bindings"] = contract["setup_bindings"]
                if contract["version"] in (10, 11):
                    execution_facts["operation_bindings"] = contract["operation_bindings"]
                fingerprint = hashlib.sha256(
                    json.dumps(
                        execution_facts,
                        sort_keys=True, separators=(",", ":"),
                    ).encode()
                ).hexdigest()
                if (
                    fingerprint != contract["execution_fingerprint"]
                    or list(plan.kernel_entries) != contract["execution_entries"]
                ):
                    raise ValueError("Component control contract differs from its actual execution plan")
                if plan.data_entries:
                    raise ValueError("Generic component Plan contains producer data")
            elif (
                document.get("initialization")
                or document.get("resources")
                or len(operations) != len(contract["entries"])
                or len(operations) != len(contract["execution_entries"])
                or any(
                    operation["kind"] != "kernel"
                    or operation["entry"] != entry_name
                    or operation["arguments"] != entry["arguments"]
                    for operation, entry, entry_name in zip(
                        operations, contract["entries"], contract["execution_entries"]
                    )
                )
            ):
                raise ValueError("Component contract differs from its actual execution plan")
            if set(plan.argument_names) != set(contract["bindings"]) | set(contract["explicit"]) | set(contract.get("local_tensor_workspaces", {})):
                raise ValueError("Component contract does not cover its execution plan bindings")
            self._workspaces = contract.get("local_tensor_workspaces", {})
            self._workspace_plans = {}
            used = {"resource": set(), "value": set(), "dimension": set()}
            for binding in contract["bindings"].values():
                kind, key = binding["kind"], binding["name"]
                table = {"resource": contract["resources"], "value": contract["values"], "dimension": declarations}.get(
                    kind
                )
                if table is None or key not in table:
                    raise ValueError("Invalid component symbolic binding")
                used[kind].add(key)
            bound_resources = {name for name, resource in contract["resources"].items() if resource.get("kind") != "fixed_snode"}
            if used["resource"] | set(host_resources) != bound_resources or used["value"] != set(contract["values"]):
                raise ValueError("Component contains unreferenced resource/value requirements")
            self._field_io = {}
            if contract["version"] >= 7:
                from ._field_coordinates import load_transfers
                self._field_io = load_transfers(module, contract)
            self._instance_plan = plan
            if self._field_io:
                from ._plan import ExecutionPlan

                # Allocation/binding closure only; this projection is never
                # executed. Cold Field I/O needs its own private Kernel views,
                # in addition to the numerical and initializer entries. Every
                # transfer above already passed native tree/contract checks.
                closure = json.loads(plan.to_json())
                closure.pop("version")
                selected = set(plan.kernel_entries)
                for _, transfers in self._field_io.values():
                    for transfer in transfers.values():
                        for operation in json.loads(transfer.to_json())["operations"]:
                            if operation["entry"] not in selected:
                                closure["operations"].append(operation)
                                selected.add(operation["entry"])
                self._instance_plan = ExecutionPlan(**closure)
            self._operation_plans = {}
            self._setup_plans = {}
            self._initializer_plan = None
            self._replay_plan = plan
            if contract["version"] in (8, 9, 10):
                from ._component_lifecycle import split_component_lifecycle

                # Both phases are projections of the validated native Plan.
                # Keep the full Plan for native tree-closure instantiation.
                # A fresh replay preparation never reruns the model initializer.
                self._initializer_plan, self._replay_plan = split_component_lifecycle(plan)
                if contract["version"] in (9, 10, 11):
                    from ._component_lifecycle import split_component_setup
                    self._setup_plans, self._initializer_plan = split_component_setup(
                        self._initializer_plan, contract["setup_bindings"])
                    if list(self._setup_plans) != [name for name, _ in contract["lifecycle"]["setup_nodes"]]:
                        raise ValueError("Component setup bindings differ from the declared entries")
            if contract["version"] in (10, 11):
                from ._component_lifecycle import split_component_operations
                self._operation_plans, self._replay_plan = split_component_operations(
                    self._replay_plan, contract["operation_bindings"])
                if list(self._operation_plans) != [name for name, _ in contract["lifecycle"]["operation_nodes"]]:
                    raise ValueError("Component operation bindings differ from the declared entries")
            self._range_checks = {}
            if "model_static_ranges" in contract:
                phases = list(self._setup_plans.values())
                if self._initializer_plan is not None:
                    phases.append(self._initializer_plan)
                phases.extend(self._operation_plans.values())
                phases.append(self._replay_plan)
                self._range_checks = _phase_range_checks(contract, phases)
            self._module, self._plan = module, plan
            self._sections = _ContractSections(contract)
            # Share validated allocation and binding facts, never an instance's
            # resolved extents or memory. Public queries still return copies.
            self._binding_contract = {
                key: contract[key] for key in
                ("name", "dimensions", "bindings", "values", "explicit", "groups", "resources")
            }
            self._binding_contract["fixed_groups"] = contract.get("fixed_groups")
            self._binding_contract["constraints"] = contract.get("constraints", {})
            self._binding_contract["compilation"] = {
                "constraint_sources": contract.get("compilation", {}).get("constraint_sources")
            }
            self._aliases = aliases
            self._member_requests = None
            self._copy_recipe = None
            self._phase_bindings = {}
            source_facts = contract.get("compilation", {}).get("input_sources")
            self._resource_sources = None if source_facts is None else MappingProxyType(
                _resource_source_index(source_facts))
            # Native resource kinds are immutable for this loaded code owner.
            # Cold uploads must not deserialize the entire component (including
            # all execution entries and layout schemas) once per supplied Field.
            self._dense_upload_resources = frozenset(
                name for name, resource in contract["resources"].items()
                if resource.get("kind") != "fixed_snode" and resource.get("ownership") != "external"
            )

    @property
    def runtime(self):
        """Borrow the owning Runtime for identity checks and cold allocations.

        Ownership remains with the caller that loaded the module. Matching
        backends or device UUIDs do not make different Runtime owners equal.
        """
        self._module._check()
        return self._module._runtime

    @property
    def contract(self):
        self._module._check()
        return self._sections.read()

    def contract_view(self):
        """Read a detached mapping, decoding sections on first access.

        Top-level keys and compilation keys are fixed. Their decoded values
        are local to this view. Use contract for a complete mutable dict.
        """
        self._module._check()
        return self._sections.view()

    def contract_sections(self, *names):
        """Copy only the requested top-level keys present in the artifact."""
        self._module._check()
        return self._sections.read(names)

    @property
    def setup_entries(self):
        """Names of original cold preparation recordings exported with this root."""
        self._module._check()
        return tuple(self._setup_plans)

    @property
    def operation_entries(self):
        """Named normal recordings sharing this component instance's state."""
        self._module._check()
        return tuple(self._operation_plans)

    def _operation_plan(self, name):
        self._module._check()
        if name is None:
            return self._replay_plan
        if not isinstance(name, str) or name not in self._operation_plans:
            raise ValueError(f"Unknown component operation {name!r}")
        return self._operation_plans[name]

    def inputs(self, *, initialization=False, setup=None, operation=None):
        """Query external values/arguments needed by one lifecycle phase."""
        self._module._check()
        if sum((setup is not None, bool(initialization), operation is not None)) > 1:
            raise ValueError("Choose setup, final initialization or operation, not both")
        plan = (self._setup_plan(setup) if setup is not None
                else self._initializer_plan if initialization else self._operation_plan(operation))
        if plan is None:
            raise ValueError("Component has no registered instance initializer")
        phase = self._phase(plan)
        return deepcopy(dict(values=phase.values, arguments=phase.arguments))

    def _phase(self, plan):
        # Only original component phases reach here, never a per-call
        # workspace snapshot. Concurrent queries can compute the same facts.
        phase = self._phase_bindings.get(plan)
        if phase is None:
            phase = self._phase_bindings.setdefault(plan, _PhaseBindings(self._binding_contract, plan))
        return phase

    def _setup_plan(self, name):
        self._module._check()
        if not isinstance(name, str) or name not in self._setup_plans:
            raise ValueError(f"Unknown component setup entry {name!r}")
        return self._setup_plans[name]

    def configuration_sources(self):
        """Query declared Host attribute paths and normal recording arguments.

        The consumer supplies its own model values under the returned input IDs.
        Paths describe provenance; this query does not traverse Python objects,
        execute getters, select variants or bypass instantiate's static checks.
        Older artifacts remain loadable but must be rebuilt for this query.
        """
        self._module._check()
        sources = self._sections.view().get("compilation", {}).get("configuration_sources")
        if sources is None:
            raise ValueError("Artifact has no configuration source paths; rebuild it to query model provenance")
        return sources

    def input_sources(self):
        """Query normal sources of base dimensions, dynamic values and resources.

        Resource entries retain every declared alias. Borrowed members identify
        the anchor path and the original member separately; the anchor is not
        necessarily the requested member. Derived dimensions remain expressions
        in ``contract``. This returns a copy and never evaluates Python objects.
        """
        self._module._check()
        sources = self._sections.view().get("compilation", {}).get("input_sources")
        if sources is None:
            raise ValueError("Artifact has no input source paths; rebuild it to query model provenance")
        return sources

    def resource_name(self, path, *, member=None):
        """Resolve a declared source to its canonical resource identifier.

        ``path`` is an explicit attribute/owner-sequence path, not a dotted
        expression. For a borrowed-group source, pass its queried ``member``;
        the anchor path alone is not the requested member. No Python object is
        traversed and no resource is allocated or rebound by this cold query.
        """
        self._module._check()
        if type(path) not in (list, tuple) or not _valid_source_path(list(path), indexed=True):
            raise ValueError("Resource source requires an explicit attribute/index path")
        if member is not None and (not isinstance(member, str) or not member):
            raise ValueError("Borrowed resource source member must be a nonempty string")
        if self._resource_sources is None:
            raise ValueError("Artifact has no input source paths; rebuild it to query model provenance")
        try:
            return self._resource_sources[(tuple(path), member)]
        except KeyError:
            raise KeyError(f"Unknown component resource source {path!r}, member={member!r}") from None

    def instantiate(self, dimensions, *, configuration=None, inputs=None):
        _check_configuration(self._configuration, configuration)
        return ComponentInstance(self, dimensions, inputs=inputs)


class _FieldGeneration:
    """One strong owner reference shared by the current generation's Field inputs."""

    def __init__(self, owner):
        self.owner = owner
        self.closed = False


class _FieldInputBinding:
    """Read-only member binding retaining the producer while the port is valid."""

    def __init__(self, owner, name):
        # The producer keeps only a weak back edge. Revoke all its ports
        # together without walking consumers or extending an old generation.
        pin = owner._field_pin() if owner._field_pin is not None else None
        if pin is None:
            pin = _FieldGeneration(owner)
            owner._field_pin = weakref.ref(pin)
        self._pin, self.name = pin, name
        self.generation = owner._state_generation
        self._check()

    @property
    def owner(self):
        owner = self._pin.owner
        if owner is None:
            if self._pin.closed:
                raise RuntimeError("Component instance is closed")
            raise RuntimeError("External Field input belongs to a stale component generation")
        return owner

    def _check(self):
        # This binding names storage owned by the direct producer. Its
        # upstream inputs are dependencies of the phases reading them,
        # not of an already materialized, separately allocated result.
        owner = self.owner
        owner._check_local()
        if self.generation != owner._state_generation:
            raise RuntimeError("External Field input belongs to a stale component generation")
        if owner._transfer_active or not owner._model_initialized or self.name not in owner._initialized:
            raise ValueError("External Field input requires initialized source state")

    @property
    def resource(self):
        # Close swaps out the table after revocation. Keep a consistent
        # lookup even if the owner retires immediately after the check.
        resources = self.owner._resources
        self._check()
        return resources[self.name]


class _CopyMembers:
    """Keep the original revocation boundary when replay binds a root."""

    def __init__(self, runtime, arrays):
        self._runtime = runtime
        self._memories = tuple(array._memory for array in arrays)

    def _check(self):
        # Both components belong to one loaded module. Under its submission
        # lock, check the runtime once, then each original member's current
        # handle. A live root does not imply that all its members are live.
        self._runtime._check()
        registered = self._runtime._resources
        for memory in self._memories:
            if (memory._kind, memory._handle) not in registered:
                memory._check()


def _copy_spans(pairs):
    if len(pairs) < 2 or not hasattr(pairs[0][1], "_group_owner"):
        return None
    source = pairs[0][1]._group_owner
    target = pairs[0][2]._group_owner
    # Siblings bind the same declared paths. Identical native layouts
    # prove the same offsets, but neither root nor member liveness.
    layout = source._memory.layout
    shared = layout is not None and layout is target._memory.layout
    if shared:
        target._memory._check()
    spans, separate = [], []
    for index, (paths, old, new) in enumerate(pairs):
        if not paths or getattr(new, "_group_owner", None) is not target:
            # Schema selectors have no direct root path to compare.
            return None
        before = source._flat_span(paths, old)
        if before and shared and old.shape == new.shape and old.nbytes == new.nbytes:
            # Dtype and element shape were checked by _copy_groups.
            new._memory._check()
            after = before
        else:
            after = target._flat_span(paths, new) if before else None
        if after is None:
            separate.append(index)
        else:
            spans.append((before, after, paths[0][0]))
    if len(spans) < 2:
        return None
    if separate:
        # A projection may select multiple descendants. Never reorder
        # across another selection of the same root child, even when
        # that selection could not itself be represented as a byte run.
        children = {child for _, _, child in spans}
        if any(not path or path[0] in children for i in separate for path in pairs[i][0]):
            return None
    # The two instances own distinct roots. Reorder only whole, disjoint
    # children. A gap on either side (including a grown tail) ends a run.
    runs = []
    for (src, size), (dst, capacity), _ in sorted(spans):
        if size > capacity:
            return None
        if runs:
            x, y, length = runs[-1]
            if src < x + length or dst < y + length:
                return None
            if src == x + length and dst == y + length:
                runs[-1] = (x, y, length + size)
                continue
        runs.append((src, dst, size))
    return runs, separate


def _project_copy(groups):
    """Record slot positions and offsets only. Never retain an array or call."""
    from ._plan import ExecutionPlan

    operations, constraints, slots = [], [], []

    def bind(group, member):
        index = len(slots)
        src, dst = f"src{index}", f"dst{index}"
        slots.append((src, dst, group, member))
        constraints.append(dict(kind="disjoint", left=src, right=dst))
        return src, dst

    for index, pairs in enumerate(groups):
        compact = _copy_spans(pairs)
        if compact is None:
            separate = range(len(pairs))
        else:
            runs, separate = compact
            src, dst = bind(index, None)
            for offset, destination, size in runs:
                operations.append(dict(kind="copy", source=src, destination=dst,
                                       source_offset=offset, destination_offset=destination,
                                       size_bytes=size))
        for member in separate:
            src, dst = bind(index, member)
            operations.append(dict(kind="copy", source=src, destination=dst))
    return ExecutionPlan(operations, constraints=constraints), tuple(slots)


class _BindingUse:
    """One lifetime edge retained by the call, or by its domain after release."""

    def __init__(self, call, owner, read_only, inputs):
        self.owner = owner
        self._inputs = inputs
        self.domain = call._execution_domain
        self.read_only = read_only and self.domain is not None and call._runtime.arch == "cuda"
        self._call = weakref.ref(call)
        self._domain_key = call._domain_owner_key
        self._handle = call._handle

    def live(self):
        # Exception tracebacks can retain a use past close. Conversely a
        # released Python handle can disappear before domain retirement.
        call = self._call()
        if call is not None and call._handle is not None:
            return True
        if self._domain_key is None:
            return False
        runtime = self.owner._component._module._runtime
        owners = runtime._domain_owners.get(self._domain_key, {}).get(self._handle, ())
        return any(owner is self for owner in owners)

    def _check(self):
        self.owner._check_local()
        for binding in self._inputs:
            binding._check()


class ComponentInstance:
    """Private resource groups with immutable per-prepare argument bindings.

    Each preparation owns its argument snapshot, including on an independent
    execution domain. Close revokes submission then retires accepted work;
    it is a blocking cold operation, never a module root-pointer swap.
    """

    def __init__(self, component, dimensions, *, inputs=None):
        self._component = component
        self._groups, self._resources = {}, {}
        self._fixed_state = None
        self._uses = weakref.WeakSet()
        self._domain_storage = False
        # Allocation zeroing alone publishes no use. Once bound or written,
        # even a failed transfer must not regain this proof.
        self._allocation_only = True
        self._storage_exposed = False
        self._transfer_active = False
        self._close_lock = threading.RLock()
        self._closed = self._retired = False
        self._retiring_bindings = False
        self._initialized = set()
        self._borrowed = {}
        self._state_generation = 0
        self._field_pin = None
        self._model_initialized = component._initializer_plan is None
        component._module._check()
        contract = component._binding_contract
        self._inputs = dict(dimensions)
        self._dimensions = _dimensions(contract["dimensions"], self._inputs)
        check_constraints(
            contract.get("constraints", {}), self._dimensions.__getitem__,
            contract.get("compilation", {}).get("constraint_sources"),
            entry=contract["name"],
        )
        runtime = component._module._runtime
        try:
            with runtime._lock:
                component._module._check()
                expected = {name for name, resource in contract["resources"].items()
                            if resource.get("ownership") == "external"}
                for name, binding in dict(inputs or {}).items():
                    key = component._aliases.get(name)
                    if key not in expected or key in self._borrowed or not isinstance(binding, _FieldInputBinding):
                        raise ValueError("Component inputs require distinct declared external Field bindings")
                    resource = contract["resources"][key]
                    view = binding.resource
                    shape = tuple(self._dimensions[dim] if isinstance(dim, str) else dim for dim in resource["shape"])
                    view._descriptor(runtime)
                    if view.dtype != resource["dtype"] or view.shape != shape or view.element_shape != tuple(resource["element_shape"]):
                        raise ValueError("External Field input dtype/shape differs from its contract")
                    self._borrowed[key] = binding
                if set(self._borrowed) != expected:
                    raise ValueError("Component inputs must cover its external Field ports exactly")
                if contract.get("fixed_groups"):
                    self._fixed_state = component._module.snode_instance(plan=component._instance_plan)
                groups = self._allocate_groups(component, contract, runtime)
                # Build once under the runtime lock. Equal requests share
                # only constant selector bytes, dtype and element shape.
                # Publish after every new handle and extent has checked out.
                requests = component._member_requests
                unique = None
                if requests is None:
                    requests, unique = {}, {}
                for name, resource in contract["resources"].items():
                    if name in self._borrowed:
                        self._resources[name] = self._borrowed[name].resource
                        self._initialized.add(name)
                        continue
                    if resource.get("kind") == "fixed_snode":
                        if name in component._field_io:
                            from ._field_coordinates import FieldCoordinates
                            self._resources[name] = FieldCoordinates(self, resource, component._field_io[name])
                            self._initialized.add(name)
                        continue
                    shape = tuple(
                        self._dimensions[item] if isinstance(item, str) else item for item in resource["shape"]
                    )
                    if resource.get("kind") == "ndarray":
                        view = runtime.ndarray(component._array_layouts.get(name, resource["dtype"]), shape,
                                               element_shape=resource["element_shape"])
                    else:
                        group = groups[resource["group"]]
                        if "model_element_shape" in resource:
                            # A model tensor can change its lane count across
                            # instances. Always resolve its current dimensions.
                            element_shape = tuple(self._dimensions[item] if isinstance(item, str) else item
                                                  for item in resource["model_element_shape"])
                            view = group.schema_member(resource["schema_nodes"], resource["dtype"],
                                                       element_shape=element_shape, scalar_axes=True)
                        else:
                            if unique is not None:
                                schema = "schema_nodes" in resource
                                request = group._member_request(
                                    resource["schema_nodes" if schema else "paths"], resource["dtype"],
                                    resource["element_shape"], False, schema=schema,
                                )
                                requests[name] = unique.setdefault(request, request)
                            view = group._bind_member(requests[name])
                    self._resources[name] = view
                    if view.shape != shape:
                        raise ValueError("Native SNode layout differs from the component extent declaration")
                # Native dense group creation guarantees zeroed storage.
                # Credit that only to declared zero members of our fresh
                # roots. Independent arrays and later resets still need writes.
                zero = []
                for name, resource in contract["resources"].items():
                    if resource["initialization"] != "zero":
                        continue
                    if resource.get("kind") is None and name not in self._borrowed:
                        self._initialized.add(name)
                    else:
                        zero.append(name)
                if not self._zero_private_arrays(zero):
                    self._initialize(None, zero=zero)
                if unique is not None:
                    component._member_requests = requests
        except BaseException:
            self.close()
            raise

    def _allocate_groups(self, component, contract, runtime):
        # Equal schema documents name exactly the same parameters. Their
        # values are fixed for this instance only. Never reuse a root handle.
        first = {}
        for name, schema in contract["groups"].items():
            if schema in first:
                self._groups[name] = first[schema]._new_root()
            else:
                required = component._group_parameters[name]
                self._groups[name] = runtime.dense_snode_group(
                    schema, {key: self._dimensions[key] for key in required}
                )
                first[schema] = self._groups[name]
        return self._groups

    def _zero_private_arrays(self, names):
        """Finish fresh zero defaults without a synchronous host transfer."""
        from contextlib import ExitStack

        from ._c_api import AotError
        from ._plan import ExecutionPlan

        module = self._component._module
        runtime = module._runtime
        if (not names or runtime.arch != "cuda" or runtime._borrower is not None
                or not runtime._domain_owners or self._groups or self._fixed_state is not None):
            return False
        self._allocation_only = False
        arrays = {f"dst{i}": self._resources[name] for i, name in enumerate(names)}
        if any(not isinstance(a.dtype, str) or not a.nbytes or a.nbytes % 4 for a in arrays.values()):
            return False

        # No alias to these allocations has been published. Use one bounded
        # fill batch, independent of caller domains and their queue budgets.
        # Older providers or insufficient optional capacity can still use the
        # ordinary upload. Once submitted, propagate every completion error.
        plan = ExecutionPlan([dict(kind="fill32", destination=key, value=0) for key in arrays])
        with ExitStack() as scope:
            try:
                lane = scope.enter_context(runtime.execution_domain(capacity=1, instance_capacity=1))
                call = scope.enter_context(module.prepare_execution(plan, arrays, execution_domain=lane))
                call.initialize()
            except AotError as error:
                if error.code in (-1, -11):  # TI_ERROR_NOT_SUPPORTED, TI_ERROR_OUT_OF_MEMORY
                    return False
                raise
            ticket = call.submit()
            if ticket is None:
                return False
            with ticket:
                ticket.wait()
        self._initialized.update(names)
        return True

    def _check_local(self):
        self._component._module._check()
        if self._closed:
            raise RuntimeError("Component instance is closed")
        if self._retiring_bindings:
            raise RuntimeError("Component instance bindings are retiring")

    def _check(self):
        self._check_local()
        for binding in self._borrowed.values():
            binding._check()

    @property
    def dimensions(self):
        return MappingProxyType(dict(self._dimensions))

    @property
    def layout(self):
        """Actual native SNode layout facts, including complete root storage."""
        groups = self._groups
        self._check()
        return {**{name: group.layout for name, group in groups.items()},
                **json.loads(json.dumps(self._component._fixed_layouts))}

    @property
    def nbytes(self):
        """Root and independent-array bytes; excludes code and driver overhead."""
        groups, resources, borrowed = self._groups, self._resources, self._borrowed
        fixed = self._fixed_state
        self._check()
        if fixed is not None:
            raise NotImplementedError("Sparse allocator usage is dynamic; fixed root bytes are not total storage usage")
        contract = self._component._binding_contract
        return sum(group.nbytes for group in groups.values()) + sum(
            resources[name].nbytes for name, resource in contract["resources"].items()
            if resource.get("kind") == "ndarray" and name not in borrowed)

    def resource(self, name):
        with self._component._module._runtime._lock:
            self._check_local()
            key = self._component._aliases[name]
            if key not in self._resources:
                raise NotImplementedError("Sparse resources retain SNode storage; use original component entries to initialize/read values")
            if key in self._borrowed:
                self._borrowed[key]._check()
            else:
                self._storage_exposed = True
            return self._resources[key]

    def resource_from_source(self, path, *, member=None):
        """Return this instance's existing resource for a declared source path."""
        return self.resource(self._component.resource_name(path, member=member))

    def _revoke_fields(self, *, closed=False):
        # Calls (including released domain handles) retain their own
        # _BindingUse until retirement. Only detach stale port ownership.
        if not closed:
            self._state_generation += 1
        if self._field_pin is not None:
            pin = self._field_pin()
            self._field_pin = None
            if pin is not None:
                pin.closed = closed
                pin.owner = None

    def borrow(self, name):
        """Expose a qualified Dense member without transferring group ownership.

        The source remains responsible for initialization, reset and close.
        Borrowing does not copy state or create a second group layout recipe.
        Separate CUDA domains may share compiler-proven readers without
        explicit resource arguments. Writers must be ordered with every
        live reader. Raw array aliases remain the application's responsibility.
        """
        with self._component._module._runtime._lock:
            self._check_local()
            key = self._component._aliases[name]
            if key in self._borrowed:
                self._borrowed[key]._check()
                raise ValueError("External Field inputs require an owned Dense SNode member")
            if self._component._binding_contract["resources"][key].get("kind") is not None:
                raise ValueError("External Field inputs require an owned Dense SNode member")
            binding = _FieldInputBinding(self, key)
            # A borrower can retrieve the underlying array independently of
            # our tracked calls, including through a consumer's resource().
            self._storage_exposed = True
            return binding

    def initialize(self, data=None, *, zero=()):
        with self._component._module._runtime._lock:
            self._initialize(data, zero=zero)

    def read_resources(self, names):
        """Synchronously download selected initialized owned arrays as bytes.

        Keys use the supplied names. Select each resource once, including
        aliases. Like resource(name).read(), this waits for preceding work
        and does not prevent later submissions from modifying the device.
        """
        from ._runtime import NdArray

        if isinstance(names, str):
            raise TypeError("Supply a sequence of component resource names")
        names = tuple(names)
        runtime = self._component._module._runtime
        with runtime._lock:
            self._check_local()
            if self._transfer_active:
                raise RuntimeError("Component Field transfer is in progress")
            keys = [self._component._aliases[name] for name in names]
            if len(set(keys)) != len(keys):
                raise ValueError("Download repeats an aliased component resource")
            if any(key not in self._initialized or key not in self._component._dense_upload_resources for key in keys):
                raise ValueError("Download requires initialized owned dense component resources")
            arrays = [self._resources[key] for key in keys]
            result = {name: bytearray(array.nbytes) for name, array in zip(names, arrays)}
            self._allocation_only = False
            if not NdArray._try_transfer_batch(runtime, arrays, result.values(), to_device=False):
                for array, buffer in zip(arrays, result.values()):
                    array.read_into(buffer)
            # Release each writable export as we freeze it, rather than
            # keeping a second complete checkpoint alongside the first.
            for name in names:
                result[name] = bytes(result[name])
            return result

    def _private_dense_allocation(self):
        runtime = self._component._module._runtime
        return (type(self) is ComponentInstance and self._allocation_only and bool(self._groups)
                and runtime.arch == "cuda" and runtime._borrower is None and not runtime._debug
                and not runtime._pending and bool(runtime._domain_owners) and not self._storage_exposed
                and self._fixed_state is None)

    def _fresh_dense_zero(self, selected):
        """Credit a first explicit zero request only on untouched private roots."""
        runtime = self._component._module._runtime
        if self._initialized or self._state_generation or not self._private_dense_allocation():
            return False
        # The allocation's zero fill has its own CUDA initialization event.
        # Domain bindings acquire it before first use. Require the same flat
        # packed layout proof as copies; never bypass strided IO validation.
        resources = self._component._binding_contract["resources"]
        for key in selected:
            array = self._resources[key]
            group = getattr(array, "_group_owner", None)
            if group is None or group._flat_span(resources[key].get("paths"), array) is None:
                return False
        try:
            return runtime.fault_snapshot().first_fault is None
        except NotImplementedError:
            return False

    def _initialize(self, data, *, zero):
        self._check()
        if self._transfer_active or self._has_live_bindings():
            raise RuntimeError("Component initialization requires closing prepared calls at a cold boundary")
        selected = {}
        for name, value in dict(data or {}).items():
            key = self._component._aliases[name]
            if key in self._borrowed:
                raise ValueError("External Field inputs must be initialized by their source owner")
            if key not in self._resources or key not in self._component._dense_upload_resources:
                raise ValueError("Sparse model data must use a declared numerical initializer, not a dense byte upload")
            if key in selected:
                raise ValueError("Initialization repeats an aliased component resource")
            selected[key] = value
        zero_only = not selected
        for name in zero:
            key = self._component._aliases[name]
            if key in self._borrowed:
                raise ValueError("External Field inputs must be reset by their source owner")
            if key not in self._resources or key not in self._component._dense_upload_resources:
                raise ValueError("Sparse reset requires the original component reset entry or a new empty instance")
            if key in selected:
                raise ValueError("Initialization repeats an aliased component resource")
            selected[key] = None if zero_only else bytes(self._resources[key].nbytes)
        if not selected:
            return
        pristine = zero_only and self._fresh_dense_zero(selected)
        if zero_only and not pristine:
            selected = {key: bytes(self._resources[key].nbytes) for key in selected}
        self._revoke_fields()
        self._component._module._runtime._binding_epoch += 1
        if pristine:
            self._initialized.update(selected)
            return
        from ._runtime import NdArray

        runtime = self._component._module._runtime
        self._allocation_only = False
        if NdArray._try_transfer_batch(runtime, [self._resources[key] for key in selected],
                                       selected.values(), to_device=True):
            self._initialized.update(selected)
            return
        for name, value in selected.items():
            self._resources[name].write(value)
            self._initialized.add(name)

    def _allows(self, domain, *, read_only=False):
        share = read_only and domain is not None and self._component._module._runtime.arch == "cuda"
        return all(use.domain is domain or (share and use.read_only) or not use.live()
                   for use in self._uses)

    def _phase_inputs(self, plan):
        if not self._borrowed:
            return (), False
        phase = self._component._phase(plan)
        if not phase.read_only_inputs:
            return tuple(self._borrowed.values()), False
        return tuple(value for key, value in self._borrowed.items() if key in phase.resources), True

    @staticmethod
    def _input_owners(inputs, execution_domain, read_only):
        for binding in inputs:
            binding._check()
        owners = tuple(dict.fromkeys(binding.owner for binding in inputs))
        for owner in owners:
            owner._check_local()
            if not owner._allows(execution_domain, read_only=read_only):
                raise ValueError("External Field input state requires the same ordered execution domain")
        return owners

    @staticmethod
    def _retain_owners(call, owners, *, read_only=False, inputs=()):
        # Recheck the captured generations on binding-epoch changes, without
        # making an unused input a dependency of every operation.
        by_owner = {}
        for binding in inputs:
            by_owner.setdefault(binding.owner, []).append(binding)
        for owner in owners:
            use = _BindingUse(call, owner, read_only, by_owner.get(owner, ()))
            call._retain_binding_owner(use)
            owner._uses.add(use)
            owner._allocation_only = False
            owner._domain_storage = use.domain is not None

    @property
    def _prepared(self):
        # Snapshot under the runtime lock. Tickets can outlive a closed
        # call, and a released domain use can outlive its Python handle.
        # Only an open handle needs close() from this owner.
        calls = []
        for use in self._uses:
            call = use._call()
            if call is not None and call._handle is not None:
                calls.append(call)
        return calls

    def _has_live_bindings(self):
        return any(use.live() for use in self._uses)

    def prepare(self, *, values=None, dimensions=None, arguments=None, execution_domain=None, operation=None,
                mutable_parameters=()):
        from ._parameters import SubmissionParameters

        mutable_parameters = SubmissionParameters(mutable_parameters).names
        if any(name not in (arguments or {}) for name in mutable_parameters):
            raise ValueError("Component submission parameters must be explicit operation arguments")
        runtime = self._component._module._runtime
        with runtime._lock:
            self._check_local()
            if self._transfer_active:
                raise RuntimeError("Component Field transfer is in progress")
            if not self._model_initialized:
                raise ValueError("Component requires initialize_state() before preparation")
            if not self._allows(execution_domain):
                raise ValueError("Component state requires one ordered execution domain until its bindings retire")
            if self._initialized != set(self._resources):
                raise ValueError("Component resources require explicit consumer initialization before preparation")
            plan = self._component._operation_plan(operation)
            inputs, read_only = self._phase_inputs(plan)
            input_owners = self._input_owners(inputs, execution_domain, read_only)
            bindings = self._bindings(plan, values, dimensions, arguments)
            plan = self._snapshot_plan(plan, bindings)
            call = self._component._module.prepare_execution(
                plan, bindings, execution_domain=execution_domain, snode_instance=self._fixed_state,
                mutable_parameters=mutable_parameters,
            )
            try:
                self._retain_owners(call, (self,))
                self._retain_owners(call, input_owners, read_only=read_only, inputs=inputs)
            except BaseException:
                call.close()
                raise
            return call

    def _copy_names(self, source, names):
        if not isinstance(source, ComponentInstance) or source is self or source._component is not self._component:
            raise ValueError("Copy requires distinct instances of the same loaded component")
        if isinstance(names, str):
            raise TypeError("Supply a sequence of component resource names")
        names = tuple(names)
        if not names:
            raise ValueError("Select at least one component resource")
        return names

    def _copy_groups(self, source, names, execution_domain):
        """Resolve one selection under the runtime lock for either copy path."""
        from ._runtime import NdArray

        component = self._component
        for instance in (source, self):
            instance._check_local()
            if instance._transfer_active or not instance._model_initialized:
                raise RuntimeError("Copy requires initialized instances without an active Field transfer")
            if not instance._allows(execution_domain):
                raise ValueError("Copy requires one ordered execution domain for both instances")

        selected = {}
        groups = {}
        for name in names:
            key = component._aliases[name]
            if key in selected:
                raise ValueError("Copy repeats an aliased component resource")
            selected[key] = None
            if key in self._borrowed or key in source._borrowed:
                raise ValueError("Copy requires owned component resources")
            if key not in source._initialized or key not in self._initialized:
                raise ValueError("Copy requires initialized component resources")
            old, new = source._resources[key], self._resources[key]
            if not isinstance(old, NdArray) or not isinstance(new, NdArray) or not isinstance(old.dtype, str):
                raise ValueError("Copy requires dense scalar or tensor storage")
            if (old.dtype != new.dtype or old.element_shape != new.element_shape
                    or old.shape[1:] != new.shape[1:] or len(old.shape) != len(new.shape)
                    or old.shape and old.shape[0] > new.shape[0]):
                raise ValueError(f"Copy only supports growth of the leading extent: {name}")
            resource = component._binding_contract["resources"][key]
            group = getattr(old, "_group_owner", old)
            groups.setdefault(group, []).append((resource.get("paths"), old, new))
        return tuple(groups.values()), tuple(selected)

    def _try_migrate_from(self, source, names):
        """Experimental one-shot prefix copy into a disposable candidate.

        False means no writes: use the normal ordered preparation path.
        On error discard the candidate, even if some prefixes were copied.
        The caller owns publication and must keep the old generation alive.
        """
        import ctypes as C
        from . import _c_api as abi

        names = self._copy_names(source, names)
        runtime = self._component._module._runtime
        with runtime._lock:
            # Never drain outstanding calls or other domains to qualify.
            if (runtime.arch not in ("x64", "arm64", "cuda") or runtime._borrower is not None
                    or runtime._domain_owners):
                return False
            groups, _ = self._copy_groups(source, names, None)
            # Initialization of the candidate can still be pending. Only
            # fence ordinary work belonging to these two instances.
            if runtime._pending and runtime._pending.difference(self._prepared, source._prepared):
                return False
            api = runtime._api
            copy = api.device_copy()
            if copy is None:
                return False
            slices = []
            for pairs in groups:
                for _, old, new in pairs:
                    old._memory._check()
                    new._memory._check()
                    if getattr(old, "_group_owner", old) is getattr(new, "_group_owner", new):
                        raise ValueError("Migration requires distinct owned storage")
                    src = abi.MemorySlice(old._memory._handle, 0, 0)
                    dst = abi.MemorySlice(new._memory._handle, 0, 0)
                    # Native slice resolution checks both live handles and
                    # rejects affine storage before the zero-size early exit.
                    api.call(copy, runtime._handle, C.byref(dst), C.byref(src))
                    src.size = dst.size = old.nbytes
                    slices.append((dst, src))

            if runtime._pending:
                runtime.wait()
            source._allocation_only = self._allocation_only = False
            try:
                for dst, src in slices:
                    api.call(copy, runtime._handle, C.byref(dst), C.byref(src))
            finally:
                # A later error cannot release an earlier accepted transfer.
                runtime.wait()
            return True

    def prepare_copy_from(self, source, names, *, execution_domain=None):
        """Prepare ordered device copies of selected state from a sibling.

        Both instances must use the same loaded Component and have initialized
        their models. Select each owned packed resource once, by name or alias.
        Only the leading extent may grow. The destination keeps its initialized
        tail and all unselected values. No shape conversion or host staging.

        The returned PreparedCall participates in both owners' normal submission
        order and retirement. Submit it after the last source update and before
        consuming the destination. Like an ordinary operation this writes live
        contents, does not snapshot results and does not roll back device errors.
        For transactional replacement, keep the old instance until the copy
        completes successfully and discard the candidate on failure.
        """
        names = self._copy_names(source, names)
        component = self._component
        runtime = component._module._runtime
        with runtime._lock:
            groups, selected = self._copy_groups(source, names, execution_domain)
            # A loaded component fixes grouping and selectors. Layout inputs
            # include the dependencies of derived extents. An active count
            # used only for dispatch cannot move a selected byte range.
            key = selected, tuple((name, source._dimensions[name], self._dimensions[name])
                                  for name in component._layout_dimensions)
            reusable = type(self) is ComponentInstance and type(source) is ComponentInstance
            recipe = component._copy_recipe if reusable else None
            if recipe is not None and recipe[0] == key:
                _, plan, slots = recipe
            else:
                plan, slots = _project_copy(groups)

            members, bindings = [], {}
            for src, dst, index, member in slots:
                pairs = groups[index]
                if member is None:
                    _, old, new = pairs[0]
                    bindings[src] = old._group_owner._byte_binding()
                    bindings[dst] = new._group_owner._byte_binding()
                    members.extend(array for _, x, y in pairs for array in (x, y))
                else:
                    _, bindings[src], bindings[dst] = pairs[member]
            guard = _CopyMembers(runtime, members) if members else None
            if guard is not None:
                guard._check()
            call = component._module.prepare_execution(plan, bindings, execution_domain=execution_domain)
            try:
                self._retain_owners(call, (source, self))
                if guard is not None:
                    call._retain_binding_owner(guard)
            except BaseException:
                call.close()
                raise
            # One successful recipe per component, independent of peak history.
            if reusable:
                component._copy_recipe = key, plan, slots
            return call

    def _bindings(self, plan, values, dimensions, arguments):
        from ._runtime import Scalar

        updates = dict(dimensions or {})
        if set(updates) & self._component._layout_dimensions:
            raise ValueError("Changing layout dimensions requires a new component instance")
        contract = self._component._binding_contract
        # The instance admitted its own integer inputs and derived extents
        # together. Overrides are local to one call, never a new default.
        resolved = self._dimensions
        if updates:
            resolved = _dimensions(contract["dimensions"], {**self._inputs, **updates})
            check_constraints(
                contract.get("constraints", {}), resolved.__getitem__,
                contract.get("compilation", {}).get("constraint_sources"),
                entry=contract["name"],
            )
        values, bindings = dict(values or {}), dict(arguments or {})
        phase = self._component._phase(plan)
        if values.keys() != phase.values.keys() or bindings.keys() != phase.arguments.keys():
            raise ValueError("Component value/explicit argument inputs differ from its contract")
        for symbol, value in tuple(bindings.items()):
            descriptor = phase.arguments[symbol]
            if descriptor[0] in ("ndarray", "acceleration_structure"):
                # Resource type, runtime, dimensions and lifetime remain
                # the existing native preparation contract's authority.
                continue
            bindings[symbol] = (
                Scalar(descriptor[1][1], value)
                if descriptor[0] == "scalar"
                else plan.value(self._component._module, symbol, value)
            )
        for symbol, binding in phase.bindings.items():
            kind, name = binding["kind"], binding["name"]
            if kind == "resource":
                bindings[symbol] = self._resources[name]
            elif kind == "dimension":
                bindings[symbol] = resolved[name]
            else:
                schema = phase.values[name]
                bindings[symbol] = (
                    plan.value(self._component._module, symbol, values[name])
                    if schema[2]
                    else Scalar(schema[1], values[name])
                )
        return bindings

    def _snapshot_plan(self, plan, bindings):
        """Check loop bounds and size private storage from the same submission snapshot."""
        checks = self._component._range_checks.get(plan)
        if not checks and not self._component._workspaces:
            return plan
        from ._runtime import Scalar

        def resolve(key):
            symbol = inputs[key]
            value = bindings[symbol]
            if isinstance(value, Scalar) and type(value.value) is not int:
                # Resolve integer-like inputs once, including for native packing.
                bindings[symbol] = value = Scalar(value.dtype, operator.index(value.value))
            return value.value if isinstance(value, Scalar) else value

        if checks:
            expressions, inputs = checks
            check_model_static_ranges(expressions, resolve, arch=self._component.runtime.arch)
        resources = []
        names = set(plan.argument_names)
        for name, spec in self._component._workspaces.items():
            if name not in names:
                continue  # Initialization/operation splitting owns its closure.
            inputs = spec["inputs"]
            resources.append(dict(kind="ndarray", name=name, dtype=spec["dtype"],
                                  shape=list(local_workspace_shape(spec["shape"], resolve))))
        if not resources:
            return plan
        # Bounds and extents were resolved for this invocation. Only the
        # immutable description is reusable, never the prepared scratch.
        # Retain one shape per compiler phase, even across repeated growth.
        recent = self._component._workspace_plans
        previous = recent.get(plan)
        if previous is not None and previous[0] == resources:
            return previous[1]
        snapshot = plan.with_argument_resources(resources)
        recent[plan] = (resources, snapshot)
        return snapshot

    def initialize_state(self, *, values=None, dimensions=None, arguments=None, reset=False):
        """Run the original model initializer at a cold instance boundary.

        Repeated initialization requires explicit reset=True. A failed accepted
        initializer may have written state; replay stays disabled until a
        successful retry. No numerical writes are transactionally rolled back.
        """
        return self._run_cold_plan(self._component._initializer_plan, values=values,
                                   dimensions=dimensions, arguments=arguments, reset=reset, finish=True)

    def run_setup(self, name, *, values=None, dimensions=None, arguments=None, reset=False):
        """Complete one original cold preparation entry on this instance.

        Host model preparation may read/adjust resources between calls. This
        never makes the model ready; initialize_state() remains the final gate.
        No interpreter, host callback or module-global pointer swap is involved.
        """
        return self._run_cold_plan(self._component._setup_plan(name), values=values,
                                   dimensions=dimensions, arguments=arguments, reset=reset, finish=False)

    def _run_cold_plan(self, plan, *, values, dimensions, arguments, reset, finish):
        from contextlib import ExitStack, closing

        component = self._component
        runtime = component._module._runtime
        with self._close_lock:
            with runtime._lock:
                self._check_local()
                if plan is None:
                    raise ValueError("Component has no registered instance initializer")
                if type(reset) is not bool:
                    raise TypeError("reset must be a bool")
                if self._transfer_active or self._has_live_bindings():
                    raise RuntimeError("State initialization requires closing prepared calls at a cold boundary")
                if self._model_initialized and not reset:
                    raise ValueError("Component state is already initialized; use reset=True explicitly")
                required = self._resources.keys() if finish else component._phase(plan).resources
                if not required <= self._initialized:
                    raise ValueError("Component resources require explicit consumer initialization before state initialization")
                inputs, read_only = self._phase_inputs(plan)
                for binding in inputs:
                    binding._check()
                bindings = self._bindings(plan, values, dimensions, arguments)
                plan = self._snapshot_plan(plan, bindings)
                self._allocation_only = False
                self._transfer_active = True
                runtime._binding_epoch += 1
            try:
                with ExitStack() as owners:
                    with runtime._lock:
                        uses = [(use.domain, use.read_only) for binding in inputs
                                for use in binding.owner._uses if use.live()]
                        domains = {lane for lane, shared in uses if not (read_only and shared)}
                        if len(domains) > 1:
                            raise ValueError("External Field inputs require one ordered execution domain")
                        # Follow any writer. Keep the original lane for a
                        # single reader domain. With several readers a new
                        # cold lane avoids choosing an arbitrary one.
                        readers = {lane for lane, _ in uses}
                        if not domains and len(readers) == 1:
                            domains = readers
                        domain = (next(iter(domains)) if domains else
                                  owners.enter_context(runtime.execution_domain(capacity=1, instance_capacity=1))
                                  if runtime.arch == "cuda" else None)
                    call = owners.enter_context(component._module.prepare_execution(
                        plan, bindings, execution_domain=domain, snode_instance=self._fixed_state))
                    with runtime._lock:
                        input_owners = self._input_owners(inputs, domain, read_only)
                        self._retain_owners(call, input_owners, read_only=read_only, inputs=inputs)
                        self._model_initialized = False
                        self._revoke_fields()
                    call.initialize()
                    if domain is None:
                        call.run()
                        if inputs and runtime.arch == "cuda":
                            runtime.wait()
                    else:
                        ticket = call.submit()
                        if ticket is None:
                            raise RuntimeError("Execution domain is full during component initialization")
                        with closing(ticket):
                            ticket.wait()
                with runtime._lock:
                    self._model_initialized = finish
            finally:
                with runtime._lock:
                    self._transfer_active = False

    def close(self):
        with self._close_lock:
            self._close()

    def retire_bindings(self, *, invalidate_borrows=False):
        """Revoke and close this instance's prepared readers/writers, keeping state.

        Cold model reset can use this before initialization. Released domain
        instances remain owned by their domain and still block reset until
        retired there; this method never closes a caller-owned execution domain.

        A cold state mutation implemented by an ordinary operation can request
        invalidate_borrows=True to revoke existing Field inputs as well. The
        source state remains intact; consumers must obtain fresh inputs before
        preparing again. Normal step submission does not use this boundary.
        """
        if type(invalidate_borrows) is not bool:
            raise TypeError("invalidate_borrows must be a bool")
        runtime = self._component._module._runtime
        with self._close_lock:
            with runtime._lock:
                self._check_local()
                if self._transfer_active:
                    raise RuntimeError("Component Field transfer is in progress")
                self._retiring_bindings = True
                runtime._binding_epoch += 1
                if invalidate_borrows:
                    self._revoke_fields()
                calls = self._prepared
            try:
                for call in calls:
                    call.close()
            finally:
                with runtime._lock:
                    self._retiring_bindings = False

    def _close(self):
        runtime = self._component._module._runtime
        with runtime._lock:
            if getattr(self, "_retired", True):
                return
            self._closed = True
            runtime._binding_epoch += 1
            calls = self._prepared
        # PreparedCall.close() releases the runtime submission lock while
        # retiring its accepted domain work. Do not enclose it in that lock.
        for call in calls:
            call.close()
        # Calls on independent domains must retire outside the submission
        # lock. Once revoked, drain ordinary users once for this owned set.
        # Keep member-before-root ordering and leave borrowed handles alone.
        from ._runtime import NdArray

        memories = []
        for name, resource in self._resources.items():
            if name in self._borrowed:
                continue
            if isinstance(resource, NdArray):
                memories.append(resource._memory)
            else:
                resource.close()
        memories.extend(group._memory for group in self._groups.values())
        if memories:
            with runtime._lock:
                if runtime._borrower is not None and runtime._borrower.closed:
                    runtime.close()
                # Domain call.close() above retired the tracked users. Raw
                # access, loans and host-only release need the full boundary.
                # Retire members before roots: native group teardown still
                # covers ordinary work and any remaining root dependencies.
                private = (self._domain_storage and runtime.arch == "cuda" and runtime._borrower is None
                           and not self._storage_exposed and self._fixed_state is None
                           and not self._has_live_bindings())
                # Rejected candidates have no submitted users at all. Only
                # private dense roots have the native initialization fence.
                if not private and self._private_dense_allocation() and not self._borrowed:
                    private = all(getattr(view, "_group_owner", None) is not None
                                  for view in self._resources.values())
                if not private and any((item._kind, item._handle) in runtime._resources for item in memories):
                    runtime.wait()
                for item in memories:
                    item._retire_idle()
        if self._fixed_state is not None:
            self._fixed_state.close()
        self._retired = True
        self._revoke_fields(closed=True)
        # Keep dimensions for diagnostics, but no retired array or root
        # wrappers. Swap tables only after successful teardown so failures
        # can retry and readers that passed validation keep their lookup.
        # Domain calls retain their actual inputs separately. Dropping a
        # final borrowed owner can run close(), outside the submission lock.
        self._resources = {}
        self._groups = {}
        self._fixed_state = None
        self._initialized.clear()
        self._borrowed = {}

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
