"""Persistent execution descriptions; no compiler, device or live callbacks."""

from __future__ import annotations

import ctypes as C
import json
import math
import weakref
from pathlib import Path

_MAX_EXECUTION_PLAN_VERSION = 30
_MAX_PLAN_BYTES = 256 << 20


def _decode_plan(document):
    if len(document) > _MAX_PLAN_BYTES:
        raise ValueError("Execution plan too large")
    if isinstance(document, str):
        document = document.encode("utf-8")
        if len(document) > _MAX_PLAN_BYTES:
            raise ValueError("Execution plan too large")

    # Use the standard JSON grammar, counting containers at parser entry.
    # A decoder is private to one load, including failed or nested calls.
    decoder = json.JSONDecoder(object_pairs_hook=_unique_fields)
    depth = 0

    def bounded(parse):
        def enter(*args, **kwargs):
            nonlocal depth
            if depth >= 128:
                raise ValueError("Execution plan nesting limit exceeded")
            depth += 1
            try:
                return parse(*args, **kwargs)
            finally:
                depth -= 1
        return enter

    decoder.parse_object = bounded(decoder.parse_object)
    decoder.parse_array = bounded(decoder.parse_array)
    decoder.scan_once = json.scanner.py_make_scanner(decoder)
    return decoder.decode(document.decode("utf-8-sig"))


def _resource_version(resources):
    if any(isinstance(r, dict) and isinstance(r.get("usage"), (tuple, list)) and "local_tensor" in r["usage"]
           for r in resources):
        return 29
    if any(isinstance(r, dict) and r.get("kind") == "ndarray_member" and "component" in r for r in resources):
        return 25
    if any(isinstance(r, dict) and (
        r.get("kind") == "ndarray_member" or
        (r.get("kind") == "ndarray" and "layout" in r)
    ) for r in resources):
        return 23
    if any(isinstance(r, dict) and r.get("kind") == "ndarray" and "allocator" in r for r in resources):
        return 19
    return 18 if any(isinstance(r, dict) and r.get("kind") == "ndarray" and "usage" in r for r in resources) else 1


def _constraint_version(constraints):
    if any(isinstance(c, dict) and c.get("kind") == "bounded_count" for c in constraints):
        return 30
    if any(isinstance(c, dict) and c.get("kind") == "struct_array_layout" for c in constraints):
        return 24
    return 17 if any(isinstance(c, dict) and c.get("kind") == "resource_alias" for c in constraints) else 1


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate execution plan field: {key}")
        result[key] = value
    return result


def _control_version(steps):
    version = 1
    for op in steps:
        if isinstance(op, dict) and op.get("kind") == "kernel" and "specialization" in op:
            version = max(version, 28)
        if isinstance(op, dict) and op.get("kind") == "branch":
            lowering = op.get("lowering")
            host = isinstance(lowering, dict) and lowering.get("kind") in ("cuda_host", "vulkan_host")
            masked = isinstance(lowering, dict) and lowering.get("kind") == "cuda_masked"
            version = max(version, 16 if masked else 12 if host else 11)
            regions = [op.get("condition")]
            if isinstance(op.get("bodies"), list):
                regions.extend(op["bodies"])
            for region in regions:
                if isinstance(region, list):
                    version = max(version, _control_version(region))
        if isinstance(op, dict) and op.get("kind") == "cuda_parallel":
            version = max(version, 9)
        if isinstance(op, dict) and op.get("kind") == "vulkan_parallel":
            version = max(version, 27)
        if isinstance(op, dict) and op.get("kind") in ("cuda_parallel", "vulkan_parallel"):
            if isinstance(op.get("branches"), list):
                for branch in op["branches"]:
                    if isinstance(branch, list):
                        version = max(version, _control_version(branch))
        if isinstance(op, dict) and op.get("kind") == "kernel" and "launch" in op:
            launch = op["launch"]
            bounded = isinstance(launch, dict) and launch.get("kind") in ("cpu_exact", "cuda_logical_exact")
            adaptive = isinstance(launch, dict) and launch.get("kind") == "cuda_adaptive"
            version = max(version, 8 if adaptive else 7 if bounded else 6)
        if isinstance(op, dict) and op.get("kind") == "while":
            lowering = op.get("lowering")
            selected = 5 if isinstance(lowering, dict) and lowering.get("kind") == "vulkan_nested" else 4
            if isinstance(lowering, dict) and lowering.get("kind") == "cuda_nested_device_update":
                selected = 13
            if isinstance(lowering, dict) and lowering.get("kind") == "cuda_nested_masked":
                selected = 14
            if isinstance(lowering, dict) and lowering.get("kind") == "cuda_masked":
                selected = 15
            if isinstance(lowering, dict) and lowering.get("kind") == "cuda_host":
                selected = 26
            version = max(version, selected if "lowering" in op else 3)
            for key in ("condition", "body"):
                if isinstance(op.get(key), list):
                    version = max(version, _control_version(op[key]))
    return version


def _vulkan_task_counts(payload):
    """Resolve the physical kernel rows, including exports sharing one row."""
    metadata = json.loads(payload)
    kernels = metadata["kernels"]
    counts = [len(kernel["tasks_attribs"]) for kernel in kernels]
    entries = {kernel["name"]: count for kernel, count in zip(kernels, counts)}
    for alias in metadata.get("kernel_aliases", ()):
        entries[alias["name"]] = counts[alias["kernel_index"]]
    return entries


class ExecutionPlan:
    """Persistent kernels, native operations and private resource reconstruction.

    Arguments are symbolic names bound to a loaded module and arrays/scalars/resources at
    prepare time. Preparation records native commands without executing kernels
    or modifying buffers. Rebind by preparing another independent instance.
    """

    def __init__(
        self,
        operations,
        *,
        resources=None,
        gradients=None,
        initialization=None,
        constraints=None,
        binding_strategy=None,
        submission_recipe=None,
        storage_recipe=None,
    ):
        document = {"version": 1 if initialization is None else 2, "operations": list(operations)}
        if initialization is not None:
            document["initialization"] = list(initialization)
        if resources is not None:
            document["resources"] = list(resources)
        if gradients is not None:
            document["gradients"] = gradients
        if constraints is not None:
            document["constraints"] = list(constraints)
        if binding_strategy is not None:
            if binding_strategy != "cuda_immutable_argument_frames":
                raise ValueError("Unsupported execution binding strategy")
            document["binding_strategy"] = binding_strategy
            document["version"] = 10
        if submission_recipe is not None:
            document["submission_recipe"] = submission_recipe
            document["version"] = 20
        if storage_recipe is not None:
            from ._storage_recipe import storage_recipe_version

            document["storage_recipe"] = storage_recipe
            document["version"] = storage_recipe_version(storage_recipe)
        document["version"] = max(
            document["version"], _control_version(document["operations"] + document.get("initialization", [])),
            _constraint_version(document.get("constraints", [])),
            _resource_version(document.get("resources", [])),
        )
        # Own a snapshot, including nested arrays; caller mutations cannot alter
        # a saved plan. This module remains usable without a native library.
        self._json = json.dumps(document, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(self._json) > _MAX_PLAN_BYTES:
            raise ValueError("Execution plan too large")
        self._validate(json.loads(self._json))

    @classmethod
    def from_json(cls, document):
        value = _decode_plan(document)
        if (
            not isinstance(value, dict)
            or not {"version", "operations"} <= set(value)
            or set(value)
            - {
                "version",
                "operations",
                "resources",
                "gradients",
                "initialization",
                "constraints",
                "binding_strategy",
                "submission_recipe",
                "storage_recipe",
            }
        ):
            raise ValueError("Execution plan requires version and operations")
        if type(value["version"]) is not int or not 1 <= value["version"] <= _MAX_EXECUTION_PLAN_VERSION:
            raise ValueError("Unsupported execution plan version")
        if not isinstance(value["operations"], list):
            raise ValueError("Execution operations must be an operation array")
        if value["version"] < 3 and ((value["version"] == 2) != ("initialization" in value)):
            raise ValueError("Initialization requires execution plan version 2")
        if "initialization" in value and not isinstance(value["initialization"], list):
            raise ValueError("Execution initialization must be an operation array")
        if "resources" in value and not isinstance(value["resources"], list):
            raise ValueError("Execution resources must be a list")
        if "gradients" in value and not isinstance(value["gradients"], dict):
            raise ValueError("Execution gradients must be a name mapping")
        if "constraints" in value and not isinstance(value["constraints"], list):
            raise ValueError("Execution constraints must be a list")
        required = max(_control_version(value["operations"] + value.get("initialization", [])),
                       _constraint_version(value.get("constraints", [])),
                       _resource_version(value.get("resources", [])))
        if "binding_strategy" in value:
            if value["binding_strategy"] != "cuda_immutable_argument_frames":
                raise ValueError("Unsupported execution binding strategy")
            required = max(required, 10)
        if "submission_recipe" in value:
            if value["submission_recipe"] is None:
                raise ValueError("Submission recipe must be an object")
            required = max(required, 20)
        if "storage_recipe" in value:
            from ._storage_recipe import storage_recipe_version

            if value["storage_recipe"] is None:
                raise ValueError("Storage recipe must be an object")
            required = max(required, storage_recipe_version(value["storage_recipe"]))
        if value["version"] < required:
            raise ValueError(f"Execution features require execution plan version {required}")
        # The decoder already owns every nested value. Canonicalize the
        # version just as the public constructor does, without decoding again.
        value["version"] = max(required, 2 if "initialization" in value else 1)
        result = cls.__new__(cls)
        result._json = json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(result._json) > _MAX_PLAN_BYTES:
            raise ValueError("Execution plan too large")
        result._validate(value)
        return result

    @classmethod
    def load(cls, path):
        from ._archive import read_bytes

        return cls.from_json(read_bytes(Path(path), _MAX_PLAN_BYTES))

    def save(self, path):
        Path(path).write_bytes(self._json)

    def to_json(self):
        return self._json.decode("utf-8")

    def _check_vulkan_packets(self, counts, single_limit, target):
        for predicate, single, entries in self._vulkan_regions:
            packets = sum(counts[entry] for entry in entries)
            limit = single_limit if single else 64
            if packets > limit:
                raise ValueError(
                    f"Vulkan while {predicate!r} needs {packets} task packets, "
                    f"{target} limit is {limit}. Use a smaller region or a fixed schedule."
                )

    def _validate(self, document):
        from ._runtime import _name
        from ._resources import external_arguments, retained_arguments
        from ._native import NATIVE_FIELDS, native_references

        self._vulkan_regions = []
        kernels = []
        uses = []
        arguments = set()
        operations = document["operations"]
        if not operations:
            raise ValueError("Execution plan requires a nonempty operation array")
        if "initialization" in document and not document["initialization"]:
            raise ValueError("Execution initialization must be a nonempty operation array")

        self.binding_strategy = document.get("binding_strategy")
        from ._submission_recipe import validate_submission_recipe

        validate_submission_recipe(document.get("submission_recipe"), operations, self.binding_strategy)
        if self.binding_strategy is not None:
            for operation in operations:
                if isinstance(operation, dict) and (
                    operation.get("kind") in ("branch", "while", "cuda_parallel", "vulkan_parallel") or "launch" in operation
                ):
                    raise ValueError("CUDA binding frames require a flat fixed replay sequence")

        def validate_flat_kernels(regions):
            if any(item["kind"] != "kernel" or "launch" in item for region in regions for item in region):
                raise ValueError("CUDA control requires flat kernels without launch overrides")

        def validate_cuda_control(op):
            lowering = op["lowering"]
            flat = lowering["kind"] == "cuda_masked"
            if (
                set(lowering) != ({"kind", "version"} if flat else {"kind", "version", "inners"})
                or type(lowering["version"]) is not int
                or lowering["version"] != 1
                or (not flat and not op.get("continue_while_nonzero", True))
            ):
                raise ValueError("Unsupported CUDA control recipe")
            validate_flat_kernels((op["condition"], op["body"]))
            if flat:
                return
            inners = lowering["inners"]
            cursor = len(op["condition"])
            count = cursor + len(op["body"])
            if not isinstance(inners, list) or not inners or not cursor:
                raise ValueError("Invalid selected CUDA nested control")
            required = {"predicate", "condition_begin", "body_begin", "end", "max_iterations"}
            for inner in inners:
                if not isinstance(inner, dict) or set(inner) != required:
                    raise ValueError("Invalid CUDA nested control descriptor")
                _name(inner["predicate"])
                arguments.add(inner["predicate"])
                for key in ("condition_begin", "body_begin", "end", "max_iterations"):
                    if type(inner[key]) is not int or not 0 <= inner[key] <= 0x7FFFFFFFFFFFFFFF:
                        raise ValueError("Invalid CUDA nested boundary or budget representation")
                if not cursor <= inner["condition_begin"] < inner["body_begin"] < inner["end"] < count:
                    raise ValueError("Invalid CUDA nested dispatch boundaries")
                cursor = inner["end"]

        def validate_lowering(op):
            lowering = op["lowering"]
            if isinstance(lowering, dict) and lowering.get("kind") == "cuda_host":
                if set(lowering) != {"kind", "version"} or type(lowering["version"]) is not int or lowering["version"] != 1:
                    raise ValueError("Unsupported host while lowering")
                return
            if isinstance(lowering, dict) and lowering.get("kind") in (
                "cuda_nested_device_update",
                "cuda_nested_masked",
                "cuda_masked",
            ):
                validate_cuda_control(op)
                return
            nested = isinstance(lowering, dict) and lowering.get("kind") == "vulkan_nested"
            required = {"kind", "version", "counter", "inners" if nested else "chunks"}
            if (
                not isinstance(lowering, dict)
                or not required <= set(lowering)
                or set(lowering) - required - {"status"}
                or lowering["kind"] not in ("vulkan_structured", "vulkan_nested")
                or type(lowering["version"]) is not int
                or lowering["version"] != 1
                or not op.get("continue_while_nonzero", True)
            ):
                raise ValueError("Unsupported selected control recipe")
            for key in ("counter", "status"):
                if key in lowering:
                    _name(lowering[key])
                    arguments.add(lowering[key])
            if any(item["kind"] != "kernel" for item in op["condition"] + op["body"]):
                raise ValueError("Vulkan structured control requires flat kernel regions")
            if nested:
                inners = lowering["inners"]
                cursor = len(op["condition"])
                count = cursor + len(op["body"])
                if not isinstance(inners, list) or not inners or not cursor or op["max_iterations"] > 0xFFFFFFFF:
                    raise ValueError("Invalid selected Vulkan nested control")
                required = {
                    "predicate",
                    "counter",
                    "condition_begin",
                    "body_begin",
                    "end",
                    "max_iterations",
                    "chunk_size",
                }
                for inner in inners:
                    if not isinstance(inner, dict) or not required <= set(inner) or set(inner) - required - {"status"}:
                        raise ValueError("Invalid Vulkan nested control descriptor")
                    for key in ("predicate", "counter", "status"):
                        if key in inner:
                            _name(inner[key])
                            arguments.add(inner[key])
                    for key in ("condition_begin", "body_begin", "end", "max_iterations", "chunk_size"):
                        maximum = 0xFFFFFFFF if key in ("max_iterations", "chunk_size") else 0x7FFFFFFFFFFFFFFF
                        if type(inner[key]) is not int or not 0 <= inner[key] <= maximum:
                            raise ValueError("Invalid Vulkan nested boundary or budget representation")
                    budget, chunk = inner["max_iterations"], inner["chunk_size"]
                    if not cursor <= inner["condition_begin"] < inner["body_begin"] < inner["end"] < count or (
                        chunk != 0 if budget == 0 else not 0 < chunk <= budget
                    ):
                        raise ValueError("Invalid Vulkan nested dispatch boundaries or budget")
                    cursor = inner["end"]
                return
            chunks = lowering["chunks"]
            if not isinstance(chunks, list):
                raise ValueError("Vulkan control chunks must be an array")
            remaining = op["max_iterations"]
            for chunk in chunks:
                if (
                    not isinstance(chunk, dict)
                    or set(chunk) != {"iterations", "strategy"}
                    or type(chunk["iterations"]) is not int
                    or not 0 < chunk["iterations"] <= min(remaining, 0xFFFFFFFF)
                    or not isinstance(chunk["strategy"], str)
                    or chunk["strategy"] not in ("compact", "chained", "conditional", "coarse_conditional")
                ):
                    raise ValueError("Invalid selected Vulkan control chunk")
                remaining -= chunk["iterations"]
            if remaining:
                raise ValueError("Vulkan control chunks must cover the loop budget")
            # FixedExecution records condition, body, condition. Only the
            # first condition is outside replay. Lowered Graphs can already
            # include the tail in the body and leave condition empty.
            single = all(c["iterations"] == 1 and c["strategy"] == "compact" for c in chunks)
            if chunks:
                entries = tuple(k["entry"] for k in op["body"] + op["condition"])
                self._vulkan_regions.append((op["predicate"], single, entries))

        def validate_steps(steps, *, allow_empty=False):
            if not isinstance(steps, list) or (not steps and not allow_empty):
                raise ValueError("Execution regions require operation arrays, with nonempty bodies")
            for op in steps:
                if not isinstance(op, dict):
                    raise ValueError("Execution operations must be objects")
                kind = op.get("kind")
                if kind == "branch":
                    if set(op) != {
                        "kind",
                        "selector",
                        "selection",
                        "has_default",
                        "condition",
                        "bodies",
                        "lowering",
                    }:
                        raise ValueError("Invalid branch operation fields")
                    _name(op["selector"])
                    arguments.add(op["selector"])
                    bodies, fallback = op["bodies"], op["has_default"]
                    if (
                        op["selection"] not in ("nonzero", "indexed")
                        or type(fallback) is not bool
                        or not isinstance(bodies, list)
                        or len(bodies) <= int(fallback)
                        or (op["selection"] == "nonzero" and len(bodies) != 1 + int(fallback))
                    ):
                        raise ValueError("Invalid branch selection or body layout")
                    lowering = op["lowering"]
                    if (
                        not isinstance(lowering, dict)
                        or set(lowering) != {"kind", "version"}
                        or lowering["kind"]
                        not in ("cpu", "cuda_conditional", "cuda_host", "vulkan_host", "cuda_masked")
                        or type(lowering["version"]) is not int
                        or lowering["version"] != 1
                    ):
                        raise ValueError("Unsupported branch lowering")
                    validate_steps(op["condition"], allow_empty=True)
                    for body in bodies:
                        validate_steps(body, allow_empty=True)
                    if lowering["kind"] == "cuda_masked":
                        validate_flat_kernels([op["condition"], *bodies])
                    continue
                if kind in ("cuda_parallel", "vulkan_parallel"):
                    if (
                        set(op) != {"kind", "branches"}
                        or not isinstance(op["branches"], list)
                        or len(op["branches"]) < 2
                    ):
                        raise ValueError("Parallel requires at least two nonempty kernel branches")
                    for branch in op["branches"]:
                        if not isinstance(branch, list) or not branch:
                            raise ValueError("Parallel requires nonempty branches")
                        if any(
                            not isinstance(item, dict) or item.get("kind") != "kernel" or "launch" in item
                            for item in branch
                        ):
                            raise ValueError("Parallel requires ordinary kernel branches")
                        validate_steps(branch)
                    continue
                if kind == "while":
                    required = {"kind", "predicate", "max_iterations", "condition", "body"}
                    optional, names = {"continue_while_nonzero", "lowering"}, ("predicate",)
                elif kind == "kernel":
                    required, optional = {"kind", "entry", "arguments"}, {"label", "launch", "specialization"}
                    names = ("entry",)
                elif kind == "copy":
                    required = {"kind", "source", "destination"}
                    optional = {"source_offset", "destination_offset", "size_bytes"}
                    names = ("source", "destination")
                elif kind == "fill32":
                    required, optional = {"kind", "destination", "value"}, {"offset", "size_bytes"}
                    names = ("destination",)
                elif kind == "compact":
                    if "columns" in op:
                        required, names = {"kind", "flags", "count", "columns"}, ("flags", "count")
                    else:
                        required = {"kind", "values", "flags", "output", "count"}
                        names = ("values", "flags", "output", "count")
                    optional = set()
                elif kind == "sort":
                    required, optional = {"kind", "keys"}, {"values"}
                    names = ("keys", "values") if "values" in op else ("keys",)
                elif kind == "fft_c2c_f32":
                    required = {"kind", "input", "output", "dimensions", "direction"}
                    optional, names = {"batch_count"}, ("input", "output")
                elif kind == "gemm_f32":
                    required = {"kind", "a", "b", "output", "rows", "columns", "inner"}
                    optional = {"alpha", "beta", "transpose_a", "transpose_b"}
                    names = ("a", "b", "output")
                elif kind == "native":
                    required = NATIVE_FIELDS
                    optional, names = set(), ()
                else:
                    raise ValueError(f"Unsupported execution operation: {kind}")
                if not required <= set(op) or set(op) - required - optional:
                    raise ValueError(f"Invalid {kind} operation fields")
                for name in names:
                    _name(op[name])
                    if name != "entry":
                        arguments.add(op[name])
                for key in (optional & set(op)) - set(names):
                    if kind == "kernel" and key == "specialization":
                        selected = op[key]
                        if ("launch" in op or not isinstance(selected, dict)
                                or set(selected) != {"constant_args"}
                                or not isinstance(selected["constant_args"], list)
                                or not isinstance(op["arguments"], list)):
                            raise ValueError("Specialization requires ordinary launches and constant_args")
                        indices = selected["constant_args"]
                        if (any(type(i) is not int or not 0 <= i < len(op["arguments"]) for i in indices)
                                or len(set(indices)) != len(indices)):
                            raise ValueError("Specialization constants must be unique kernel argument indices")
                        continue
                    if kind == "kernel" and key == "launch":
                        launch = op[key]
                        if not isinstance(launch, dict):
                            raise ValueError("Unsupported kernel launch recipe")
                        if launch.get("kind") == "vulkan_indirect" and set(launch) == {"kind", "packet"}:
                            binding = launch["packet"]
                        elif launch.get("kind") in ("cpu_exact", "cuda_logical_exact") and set(launch) == {
                            "kind",
                            "extent",
                            "capacity",
                        }:
                            if type(launch["capacity"]) is not int or not 0 < launch["capacity"] <= 2**31 - 1:
                                raise ValueError("Bounded capacity must fit a positive i32")
                            binding = launch["extent"]
                        elif launch.get("kind") == "cuda_adaptive" and set(launch) == {
                            "kind",
                            "extent",
                            "capacity",
                            "block_dim",
                            "update_policy",
                        }:
                            if type(launch["capacity"]) is not int or not 0 < launch["capacity"] <= 2**31 - 1:
                                raise ValueError("Bounded capacity must fit a positive i32")
                            if type(launch["block_dim"]) is not int or not 0 < launch["block_dim"] <= 2**32 - 1:
                                raise ValueError("Adaptive block dimension must fit a positive u32")
                            if launch["update_policy"] not in ("per_node", "grouped_stateful"):
                                raise ValueError("Unsupported adaptive update policy")
                            binding = launch["extent"]
                        else:
                            raise ValueError("Unsupported kernel launch recipe")
                        _name(binding)
                        arguments.add(binding)
                        continue
                    if kind == "kernel" and key == "label":
                        _name(op[key])
                        if "\n" in op[key] or "\r" in op[key]:
                            raise ValueError("Dispatch labels cannot contain line breaks")
                        continue
                    if kind == "while":
                        if key == "continue_while_nonzero" and type(op[key]) is not bool:
                            raise ValueError("Loop predicate polarity must be a boolean")
                        continue
                    if kind == "gemm_f32":
                        continue
                    if type(op[key]) is not int or not 0 <= op[key] <= 0x7FFFFFFFFFFFFFFF:
                        raise ValueError("Execution sizes and offsets require nonnegative int64 values")
                if kind == "while":
                    if type(op["max_iterations"]) is not int or not 0 <= op["max_iterations"] <= 0x7FFFFFFFFFFFFFFF:
                        raise ValueError("Loop budget requires a nonnegative int64 value")
                    validate_steps(op["condition"], allow_empty=True)
                    validate_steps(op["body"])
                    if "lowering" in op:
                        validate_lowering(op)
                elif kind == "native":
                    arguments.update(native_references(op))
                elif kind == "kernel":
                    if not isinstance(op["arguments"], list):
                        raise ValueError("Kernel arguments must be a list of names")
                    for name in op["arguments"]:
                        _name(name)
                        arguments.add(name)
                    kernels.append(op["entry"])
                    uses.append((op["entry"], tuple(op["arguments"])))
                elif kind == "fill32":
                    if type(op["value"]) is not int or not 0 <= op["value"] <= 0xFFFFFFFF:
                        raise ValueError("fill32 value must be a uint32 bit pattern")
                elif kind == "gemm_f32":
                    if any(
                        type(op[key]) is not int or not 0 < op[key] <= 0x7FFFFFFFFFFFFFFF
                        for key in ("rows", "columns", "inner")
                    ):
                        raise ValueError("GEMM requires positive int64 dimensions")
                    for key, default in (("alpha", 1.0), ("beta", 0.0)):
                        value = op.get(key, default)
                        if type(value) not in (int, float) or not math.isfinite(C.c_float(value).value):
                            raise ValueError("GEMM scalars must be finite f32 numbers")
                    if any(type(op.get(key, False)) is not bool for key in ("transpose_a", "transpose_b")):
                        raise ValueError("GEMM transpose flags must be booleans")
                elif kind == "fft_c2c_f32":
                    dimensions = op["dimensions"]
                    if (
                        not isinstance(dimensions, list)
                        or not dimensions
                        or any(type(axis) is not int or not 0 < axis <= 0x7FFFFFFFFFFFFFFF for axis in dimensions)
                        or op.get("batch_count", 1) == 0
                    ):
                        raise ValueError("FFT requires positive int64 dimensions and batch count")
                    if op["direction"] not in ("forward", "inverse"):
                        raise ValueError("FFT direction must be forward or inverse")
                elif kind == "compact" and "columns" in op:
                    if not isinstance(op["columns"], list) or not op["columns"]:
                        raise ValueError("Compact columns must be a nonempty array")
                    for column in op["columns"]:
                        if not isinstance(column, dict) or set(column) != {"values", "output"}:
                            raise ValueError("Each compact column requires values and output names")
                        _name(column["values"])
                        _name(column["output"])
                        arguments.update((column["values"], column["output"]))

        try:
            validate_steps(operations)
            replay = set(arguments)
            if "initialization" in document:
                validate_steps(document["initialization"])
        finally:
            # Recursive visitor captures the plan through validate_lowering.
            # Drop its self-reference even when a nested region is rejected.
            del validate_steps
        self.kernel_entries = tuple(dict.fromkeys(kernels))
        self._uses = tuple(uses)
        self.argument_names = external_arguments(
            document.get("resources", []), document.get("gradients", {}), arguments
        )
        from ._storage_recipe import validate_storage_recipe

        validate_storage_recipe(document, replay)

        resources, gradients = document.get("resources", []), document.get("gradients", {})
        self._retained_argument_names = retained_arguments(resources, gradients, arguments)
        host_data = {}
        for resource in resources:
            if resource["kind"] == "host_blob" and resource["name"] in self._retained_argument_names:
                key, size = resource["data"], resource["byte_size"]
                if host_data.setdefault(key, size) != size:
                    raise ValueError("Execution host blob size differs between declarations")
        # Declared reachable payload bytes, not device scratch or process RSS.
        # A prepared owner shares identical host payloads by content key.
        self.host_data_bytes = sum(host_data.values())
        self.data_entries = tuple(
            sorted(
                {
                    resource["data"] if resource["kind"] == "host_blob" else resource["initial_data"]
                    for resource in resources
                    if (
                        resource["kind"] == "host_blob"
                        or (resource["kind"] == "ndarray" and "initial_data" in resource)
                    )
                    and resource["name"] in self._retained_argument_names
                }
            )
        )
        from ._constraints import validate_constraints

        constraints = document.get("constraints", [])
        validate_constraints(constraints, self._retained_argument_names)
        self._disjoint_names = frozenset(
            name for rule in constraints if rule["kind"] == "disjoint" for name in (rule["left"], rule["right"])
        )
        self._bounded_counts = frozenset(c["count"] for c in constraints if c["kind"] == "bounded_count")
        if self._bounded_counts and (
            resources or gradients
            or {"initialization", "binding_strategy", "submission_recipe", "storage_recipe"} & document.keys()
            or any(op["kind"] != "kernel" or "launch" in op for op in operations)
        ):
            raise ValueError("Bounded host counts require a flat ordinary kernel plan with public replay bindings")
        self._replay_argument_names = retained_arguments(
            resources, gradients, replay if "initialization" in document else arguments
        )
        self._has_initialization = "initialization" in document
        native_roots = {
            resource["name"]
            for resource in resources
            if resource["kind"] == "native" and resource["name"] in self._replay_argument_names
        }
        self._persistent_argument_names = retained_arguments(resources, gradients, native_roots)

    def with_argument_resources(self, resources):
        """Return a plan whose selected arguments use persistent resources.

        Each ordinary resource description must name an existing public argument.
        Scalars can freeze explicit configuration, ndarrays provide persistent
        storage, and views can expose stable public array names without copying.
        Independent prepares isolate private arrays; selected CUDA binding
        families share them according to their existing state contract.
        This changes binding policy only: it does not compile, execute or mutate
        this plan. Existing resource, alias, gradient and retirement contracts
        still apply. The caller chooses which inputs may be fixed or made private.
        """
        additions = list(resources)
        public = set(self.argument_names)
        seen = set()
        for resource in additions:
            if not isinstance(resource, dict):
                raise TypeError("Argument resources must be named resource descriptions")
            name = resource.get("name")
            if not isinstance(name, str) or name not in public:
                raise ValueError(f"Argument resource does not name a public argument: {name!r}")
            if name in seen:
                raise ValueError(f"Duplicate argument resource: {name}")
            seen.add(name)
        document = json.loads(self._json)
        document.pop("version")
        document.setdefault("resources", []).extend(additions)
        # Recompute the required format version when new resource features are
        # introduced, preserving every existing execution and storage choice.
        return ExecutionPlan(**document)

    def _kernel_argument_uses(self, module):
        """Query actual entry uses in all regions; never execute plan control."""
        kernels = {}
        for name, arguments in self._uses:
            if name not in kernels:
                kernels[name] = module.kernel(name)
            yield kernels[name], arguments

    def argpack(self, module, name, values, *, gradients=None):
        """Create a public immutable pack without exposing generated kernel names.

        Values and resource members follow Kernel.argpack(). Preparation checks
        compatibility at every use, including other argument positions. This is
        a cold factory; submission performs no descriptor decoding or lookup.
        """
        if name not in self.argument_names:
            raise ValueError("ArgPack factory requires a public plan argument")
        first = None
        for kernel, arguments in self._kernel_argument_uses(module):
            if name in arguments:
                layout = kernel._argument_layout
                for index, argument in enumerate(arguments):
                    if argument == name:
                        if (layout is None or len(arguments) < layout.count
                                or index not in layout.pack_indices):
                            raise ValueError("Plan argument is not consistently a logical ArgPack")
                        first = kernel, index
        if first is None:
            raise ValueError("Plan argument has no ArgPack kernel use")
        kernel, index = first
        return kernel.argpack(index, values, gradients=gradients)

    def prepare(self, module, arguments, *, gradients=None, execution_domain=None, mutable_parameters=(),
                snode_instance=None):
        """Resolve a frozen plan to the same native executor as kernel.prepare().

        Declare replay-only scalar names in mutable_parameters. Ordinary
        CPU/CUDA/Vulkan kernel plans support i32/u32/i64/u64 and, on runtimes
        advertising ordinary_parameters_f32 or ordinary_parameters_f64, the
        corresponding floating type. Use Scalar("f64", value) for doubles.
        Supply all declared values together to each submit() call.
        """
        return self._prepare(module, arguments, gradients=gradients, execution_domain=execution_domain,
                             mutable_parameters=mutable_parameters, snode_instance=snode_instance)

    def value(self, module, name, value):
        """Encode a named aggregate value using every consuming entry's native ABI.

        Generated entry names and argument positions remain compiler details.
        Preparation reuses the existing native immutable value binding path.
        Primitive scalar arguments continue to use Scalar or Python numbers.
        """
        from ._value import _BoundValue

        if name not in self.argument_names:
            raise ValueError("Value factory requires a public plan argument")
        from ._runtime import Module

        if type(module) is Module and type(self) is ExecutionPlan and type(name) is str:
            # Only actual loaded code and a frozen plan establish this ABI.
            # Keep neither plan nor user buffers alive through the module.
            with module._runtime._lock:
                if not hasattr(module, "_plan_value_layouts"):
                    module._plan_value_layouts = weakref.WeakKeyDictionary()
                cache = module._plan_value_layouts
                spec = cache.get(self, {}).get(name)
                if spec is None:
                    spec = self._value_layout(module, name)
                    cache.setdefault(self, {})[name] = spec
                else:
                    module._check()
        else:
            spec = self._value_layout(module, name)
        # Encode and validate each caller's payload outside the lookup lock.
        return _BoundValue(*spec, value)

    def _value_layout(self, module, name):
        first = None
        signature = None
        for kernel, arguments in self._kernel_argument_uses(module):
            if name in arguments:
                layout = kernel._argument_layout
                for index, argument in enumerate(arguments):
                    if argument != name:
                        continue
                    if layout is None or index not in layout.value_types:
                        raise ValueError("Plan argument is not consistently a pure value")
                    current = (layout.encoders[index][0], layout.value_types[index])
                    if signature is not None and signature != current:
                        raise ValueError("Plan value has incompatible native ABI uses")
                    signature, first = current, (layout, index)
        if first is None:
            raise ValueError("Plan argument has no value kernel use")
        return first

    def _prepare(self, module, arguments, *, gradients=None, source=None, execution_domain=None,
                 mutable_parameters=(), snode_instance=None):
        from . import _c_api as abi
        from ._runtime import (
            NativeResource, NdArray, PreparedCall, _BindingFamily, _argument, _name,
            _gradient_binding, _layout_binding,
        )

        runtime = module._runtime
        if self._vulkan_regions and runtime.arch == "vulkan":
            # Older native libraries cannot diagnose oversized regions.
            # Only those libraries need a cold metadata read, once per module.
            with runtime._lock:
                if not hasattr(module, "_legacy_vulkan_tasks"):
                    counts = None
                    query = getattr(runtime._api.library, "ti_get_execution_control_capabilities_ext", None)
                    if query is None or "vulkan_single_compact_256" not in runtime.execution_control_capabilities():
                        from ._component_info import _document_reader

                        with _document_reader(module._source_path, module=module) as read:
                            counts = _vulkan_task_counts(read("metadata.json"))
                    module._legacy_vulkan_tasks = counts
                if module._legacy_vulkan_tasks is not None:
                    self._check_vulkan_packets(module._legacy_vulkan_tasks, 64, "loaded runtime")
        from ._parameters import SubmissionParameters, host_count_i32
        from ._runtime import Scalar

        if self._bounded_counts and (
            execution_domain is not None or snode_instance is not None or source is not None
            or runtime.arch not in ("cpu", "x64", "arm64", "cuda", "vulkan")
        ):
            raise ValueError("Bounded host counts require ordinary CPU/CUDA/Vulkan execution")
        submission_parameters = SubmissionParameters(mutable_parameters, bounded_counts=self._bounded_counts)
        if submission_parameters.names and execution_domain is None:
            ordinary_parameters = (
                runtime.arch in ("cpu", "x64", "arm64", "vulkan")
                and snode_instance is None
                and runtime._api.ordinary_parameter_launch(runtime.arch) is not None
            )
            if ((runtime.arch != "cuda" and not ordinary_parameters)
                    or source is not None or self.binding_strategy is not None):
                raise ValueError("mutable_parameters requires an ordinary CPU/CUDA/Vulkan kernel plan or an independent execution domain")
        with runtime._lock:
            module._check()
            if execution_domain is not None:
                from ._domain import ExecutionDomain

                if not isinstance(execution_domain, ExecutionDomain):
                    raise TypeError("execution_domain must be an ExecutionDomain")
                if execution_domain._api.library._handle != runtime._api.library._handle:
                    raise ValueError("Execution domain belongs to another native runtime library")
                if source is not None or self.binding_strategy is not None:
                    raise ValueError("Independent execution domains require independent bindings")
                if execution_domain.backend != runtime.arch:
                    raise ValueError("Execution domain backend differs from the runtime")
                runtime._api.load_execution_domains(runtime.arch)
            owners = [module]
            replay_owners = [module]
            persistent_owners = [module]
            if snode_instance is not None:
                from ._snode_instance import SNodeInstance

                if not isinstance(snode_instance, SNodeInstance):
                    raise TypeError("snode_instance must be an SNodeInstance")
                if runtime.arch == "cuda" and (execution_domain is None or execution_domain.backend != "cuda"):
                    raise ValueError("SNode instance binding requires an independent CUDA execution domain")
                snode_instance._for_module(module)
                runtime._api.load_snode_instances(runtime.arch)
                owners.append(snode_instance)
                replay_owners.append(snode_instance)
                persistent_owners.append(snode_instance)

            # Fill the final array directly. ctypes retains the encoded names
            # and pointer payloads on this array through the native call.
            native = (abi.NamedArgument * len(arguments))()
            for index, (name, value) in enumerate(arguments.items()):
                retained = []
                if name in self._bounded_counts:
                    if isinstance(value, Scalar):
                        if value.dtype != "i32":
                            raise TypeError("Bounded host count requires an i32 scalar")
                        value = value.value
                    value = host_count_i32(value)
                try:
                    argument = _argument(runtime, value, retained)
                except (ValueError, RuntimeError, TypeError) as exc:
                    # Closed owners fail before native range validation. Identify
                    # the affected port without changing native error codes.
                    if type(exc) in (ValueError, RuntimeError, TypeError):
                        # Only decode on failure. Layout rules otherwise stay
                        # native, including when a prepared plan is rebound.
                        for rule in json.loads(self._json).get("constraints", ()):
                            if rule["kind"] == "array_layout" and rule["array"] == name:
                                key = "exact_shape" if "exact_shape" in rule else "minimum_shape"
                                raise type(exc)(f"Array {name!r} requires {key}={rule[key]}: {exc}") from exc
                        if name in self._disjoint_names:
                            raise type(exc)(f"Invalid disjoint binding {name!r}: {exc}") from exc
                    raise
                if name in self._retained_argument_names:
                    owners.extend(retained)
                if name in self._replay_argument_names:
                    replay_owners.extend(retained)
                if name in self._persistent_argument_names or (
                    isinstance(value, NativeResource) and name in self._replay_argument_names
                ):
                    persistent_owners.extend(retained)
                slot = native[index]
                slot.name = _name(name)
                slot.argument = argument
            submission_parameters.configure(native)
            bindings = [
                binding for name, value in arguments.items()
                if (binding := _layout_binding(name, value, named=True)) is not None
            ]
            for name, gradient in (gradients or {}).items():
                if name not in arguments or not isinstance(arguments[name], NdArray):
                    raise ValueError("Gradient names must refer to ndarray arguments")
                bindings.append(_gradient_binding(runtime, name, arguments[name], gradient, owners, named=True))
                if name in self._replay_argument_names:
                    replay_owners.append(gradient._memory)
            function, prefix = (
                (
                    runtime._api.ti_prepare_execution_plan_ext,
                    (runtime._handle, module._handle, len(self._json), self._json),
                )
                if source is None
                else (runtime._api.ti_prepare_execution_binding_ext, (runtime._handle, source._handle))
            )
            if execution_domain is not None:
                function = (runtime._api.ti_prepare_execution_plan_on_domain_ext
                            if execution_domain.backend == "cuda" else
                            runtime._api.ti_prepare_execution_plan_on_vulkan_domain_ext)
                prefix = (runtime._handle, module._handle, execution_domain._native_handle(), len(self._json), self._json)
            suffix = ()
            vulkan_domain = execution_domain is not None and execution_domain.backend == "vulkan"
            if submission_parameters.names:
                if execution_domain is None:
                    runtime._api.load_ordinary_submission_parameters()
                else:
                    runtime._api.load_submission_parameters()
            if submission_parameters.names or vulkan_domain or (snode_instance is not None and runtime.arch == "cuda"):
                function = (runtime._api.ti_prepare_execution_plan_on_vulkan_domain_ext if vulkan_domain
                            else runtime._api.ti_prepare_execution_plan_parameters_on_domain_ext
                            if execution_domain is not None else runtime._api.ti_prepare_execution_plan_parameters_ext)
                names = (abi.C.c_char_p * len(submission_parameters.names))(
                    *(_name(name) for name in submission_parameters.names)
                )
                suffix = (len(names), names)
            if snode_instance is not None:
                function = (runtime._api.ti_prepare_execution_plan_snode_instance_on_domain_ext
                            if runtime.arch == "cuda" else
                            runtime._api.ti_prepare_execution_plan_snode_instance_on_vulkan_domain_ext
                            if vulkan_domain else runtime._api.ti_prepare_execution_plan_snode_instance_ext)
                suffix += (snode_instance._handle,)
            handle = runtime._api.call(
                function,
                *prefix,
                len(native),
                native,
                len(bindings),
                (abi.NamedBinding * len(bindings))(*bindings),
                *suffix,
            )
            family = source._family if source is not None else None
            if family is None and self.binding_strategy is not None:
                family = _BindingFamily(
                    module, self, tuple(dict.fromkeys(owners)), tuple(dict.fromkeys(persistent_owners))
                )
            return PreparedCall(
                runtime,
                handle,
                tuple(dict.fromkeys(replay_owners if family is not None else owners)),
                replay_owners=(
                    tuple(dict.fromkeys(replay_owners)) if self._has_initialization and family is None else None
                ),
                family=family,
                execution_domain=execution_domain,
                submission_parameters=submission_parameters,
            )
