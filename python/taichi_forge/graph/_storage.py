"""Internal Graph arrays, slot capacities and temporary arena leases."""

import os
import numpy as np
from taichi_forge._lib import core as _ti_core
from taichi_forge.lang._ndarray import ScalarNdarray
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.types.primitive_types import f32, i32
from taichi_forge.graph._native import GraphTemporaryBuffer
from taichi_forge.graph._ir import InternalNdarrayRequirement


def _align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment

_GraphInternalNdarraySpec = InternalNdarrayRequirement


class GraphOwnedNdarray(InternalNdarrayRequirement):
    """Declarative storage materialized separately by each Graph instance.

    Use this value in a recordable action's ``fixed_bindings``. The binding is
    private to the compiled Graph and therefore never appears in its public
    runtime argument schema. Mutable storage should retain the default
    exclusive-submission contract so completion fences or workspace lanes
    prevent overlapping replay from aliasing the same allocation.
    """

    def __init__(self, dtype, shape, *, exclusive_submission=True, shape_bindings=()):
        if isinstance(shape, int):
            shape = (shape,)
        super().__init__(
            dtype,
            tuple(shape),
            _ti_core.data_type_size(dtype),
            bool(exclusive_submission),
            shape_bindings,
        )


def _materialize_graph_internal_bindings(bindings, allocators=None):
    allocators = allocators or {}
    materialized = {}
    storage_by_spec = {}
    owned = []
    for name, value in bindings.items():
        if isinstance(value, _GraphInternalNdarraySpec):
            key = id(value)
            storage = storage_by_spec.get(key)
            if storage is None:
                storage = allocators.get(name, ScalarNdarray)(value.dtype, value.shape)
                storage_by_spec[key] = storage
                owned.append(storage)
            materialized[name] = storage
        else:
            materialized[name] = value
    return materialized, tuple(owned)


def _graph_internal_storage_bytes(bindings):
    seen = set()
    total = 0
    for value in bindings.values():
        if not isinstance(value, _GraphInternalNdarraySpec):
            continue
        identity = id(value)
        if identity in seen:
            continue
        seen.add(identity)
        total += value.storage_bytes
    return total


class _GraphTemporaryArenaLease:
    def __init__(self, arena, slot):
        self._arena = arena
        self._slot = slot
        self.bindings = slot["bindings"]

    def attach(self, completion):
        if self._slot is None:
            return
        self._slot["completion"] = completion if completion.has_backend_work else None
        self._slot = None

    def cancel(self):
        if self._slot is not None:
            self._slot["completion"] = None
            self._slot = None


class _GraphExclusiveInternalStorageLease:
    def __init__(self, instance):
        self._instance = instance

    def attach(self, completion):
        if self._instance is not None:
            self._instance._attach_exclusive_internal_storage(completion)
            self._instance = None

    def cancel(self):
        if self._instance is not None:
            self._instance._cancel_exclusive_internal_storage()
            self._instance = None


def _graph_slot_capacity(value, name):
    # These are host-owned dynamic collections, not fixed-width device masks.
    if isinstance(value, bool) or not isinstance(value, (int, np.integer, str)):
        raise TaichiRuntimeError(f"{name} must be a positive integer")
    try:
        value = int(value)
    except ValueError as error:
        raise TaichiRuntimeError(f"{name} must be a positive integer") from error
    if value < 1:
        raise TaichiRuntimeError(f"{name} must be a positive integer")
    return value


class _GraphTemporaryArena:
    """Runtime-owned byte arenas with a bounded async submission ring."""

    _BASE_ALIGNMENT = 16
    _WORD_BYTES = 4

    def __init__(self, plan, capacity=None):
        self.plan = plan
        self.capacity = _graph_slot_capacity(
            capacity
            if capacity is not None
            else os.environ.get("TI_GRAPH_TEMPORARY_ARENA_SLOTS", "4"),
            "TI_GRAPH_TEMPORARY_ARENA_SLOTS",
        )
        self._slots = []
        self._allocations = 0
        self._reuses = 0
        self._waits = 0
        self._typed_slot_bytes = {}
        for allocation in plan.allocations:
            if allocation.storage_kind == "f32":
                self._typed_slot_bytes[allocation.slot] = max(
                    self._typed_slot_bytes.get(allocation.slot, 0),
                    allocation.bytes,
                )
        self._raw_storage_bytes = max(
            (
                allocation.offset + allocation.bytes
                for allocation in plan.allocations
                if allocation.storage_kind == "raw_i32"
            ),
            default=0,
        )
        self._raw_storage_bytes = _align_up(self._raw_storage_bytes, self._WORD_BYTES)
        # Typed slots are separate allocations, not slices in the raw arena.
        # Report actual requested storage rather than padding in the logical
        # combined liveness plan. Driver pool backing pages are separate data.
        self._storage_bytes = self._raw_storage_bytes + sum(self._typed_slot_bytes.values())
        self._available = bool(plan.allocations) and not (
            plan.conflicting_requirements
            or any(
                allocation.alignment > self._BASE_ALIGNMENT
                for allocation in plan.allocations
            )
        )

    def _new_slot(self, allocator=ScalarNdarray):
        raw_storage = (
            None
            if self._raw_storage_bytes == 0
            else allocator(i32, (self._raw_storage_bytes // self._WORD_BYTES,))
        )
        typed_storage = {
            slot: allocator(f32, (byte_count // self._WORD_BYTES,))
            for slot, byte_count in self._typed_slot_bytes.items()
        }
        bindings = {
            allocation.name: GraphTemporaryBuffer(
                storage=(
                    typed_storage[allocation.slot]
                    if allocation.storage_kind == "f32"
                    else raw_storage
                ),
                offset=(0 if allocation.storage_kind == "f32" else allocation.offset),
                bytes=allocation.bytes,
                alignment=allocation.alignment,
                slot=allocation.slot,
            )
            for allocation in self.plan.allocations
        }
        slot = {
            "storage": (raw_storage, typed_storage),
            "bindings": bindings,
            "completion": None,
        }
        self._slots.append(slot)
        self._allocations += 1
        return slot

    def prepare_storage(self, allocator):
        """Materialize the bounded ring at a recipe's cold setup boundary."""
        if not self._available:
            raise TaichiRuntimeError("Graph temporary arena cannot materialize this storage plan")
        while len(self._slots) < self.capacity:
            self._new_slot(allocator)

    def _reclaim(self):
        for slot in self._slots:
            completion = slot["completion"]
            if completion is not None and completion.done():
                slot["completion"] = None

    def acquire(self):
        if not self.plan.allocations:
            return None
        if not self._available:
            raise TaichiRuntimeError(
                "Graph temporary requirements conflict or exceed the portable "
                "16-byte arena alignment contract"
            )
        self._reclaim()
        for slot in self._slots:
            if slot["completion"] is None:
                self._reuses += 1
                return _GraphTemporaryArenaLease(self, slot)
        if len(self._slots) < self.capacity:
            return _GraphTemporaryArenaLease(self, self._new_slot())
        slot = self._slots[0]
        slot["completion"].wait()
        slot["completion"] = None
        self._waits += 1
        self._reuses += 1
        return _GraphTemporaryArenaLease(self, slot)

    @property
    def stats(self):
        return {
            "materialized": bool(self._slots),
            "capacity": self.capacity if self.plan.allocations else 0,
            "slots": len(self._slots),
            "reserved_bytes": len(self._slots) * self._storage_bytes,
            "allocations": self._allocations,
            "reuses": self._reuses,
            "waits": self._waits,
        }


class _GraphOrderedTemporaryLease:
    """Generation storage; stream order, not completion polling, protects reuse."""

    def __init__(self, bindings):
        self.bindings = bindings

    def attach(self, completion):
        pass

    def cancel(self):
        pass


class _GraphOrderedTemporaryArena(_GraphTemporaryArena):
    def prepare_storage(self, allocator):
        super().prepare_storage(allocator)
        self._lease = _GraphOrderedTemporaryLease(self._slots[0]["bindings"])

    def acquire(self):
        self._reuses += 1
        return self._lease
