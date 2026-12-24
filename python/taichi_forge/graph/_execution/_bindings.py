"""Graph binding plans, version snapshots and immutable invocation batches."""

import threading
import numpy as np
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Optional
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.lang.matrix import Matrix


@dataclass(frozen=True)
class _PreparedGraphInvocation:
    arguments: object
    submission_owners: tuple
    flattened_args: object = None
    binding_version: object = None
    native_actions: object = None
    reuse_publications: bool = False
    probe_slot: Optional[int] = None


@dataclass(frozen=True)
class _GraphBindingPlan:
    """Immutable Python slot plan compiled with one Graph definition."""

    public_names: tuple
    public_name_set: frozenset
    slot_by_name: object
    fixed_names: tuple
    derived_names: tuple
    temporary_names: tuple
    control_names: tuple
    control_publish_frame_stable: bool
    memory_recipe_names: tuple
    memory_recipe_publish_frame_stable: bool
    static_fast_path_blockers: tuple

    def to_dict(self):
        return MappingProxyType(
            {
                "slot_order": self.public_names,
                "slot_by_name": self.slot_by_name,
                "fixed_names": self.fixed_names,
                "derived_names": self.derived_names,
                "temporary_names": self.temporary_names,
                "control_names": self.control_names,
                "control_publish_certificate_required": bool(self.control_names),
                "control_publish_frame_stable": self.control_publish_frame_stable,
                "memory_recipe_names": self.memory_recipe_names,
                "memory_recipe_publish_certificate_required": bool(
                    self.memory_recipe_names
                ),
                "memory_recipe_publish_frame_stable": (
                    self.memory_recipe_publish_frame_stable
                ),
                "static_fast_path_qualified": not self.static_fast_path_blockers,
                "static_fast_path_blockers": self.static_fast_path_blockers,
            }
        )


@dataclass(frozen=True)
class _GraphMemoryRecipeCertificate:
    """Publish-time proof for one immutable set of storage bindings."""

    runtime_generation: int
    bindings: tuple
    layout_requirements: tuple
    disjoint_pairs: tuple
    runtime_bindings: tuple = ()


@dataclass(frozen=True)
class _GraphControlBindingCertificate:
    """Publish-time proof for immutable structured-control resources."""

    runtime_generation: int
    bindings: tuple
    distinct_groups: tuple


@dataclass(frozen=True, eq=False)
class _GraphBindingVersion:
    """One immutable, generation-qualified public binding snapshot."""

    revision: int
    runtime_generation: int
    slot_values: tuple
    arguments: object
    execution_arguments: object
    flattened_args: object
    memory_recipe_certificate: object
    control_binding_certificate: object
    fixed_bindings_flattened: bool
    fast_path_qualified: bool
    volatile_reasons: tuple
    execution_frame: object = None
    native_actions: object = None
    submission_guards: tuple = ()


def _graph_submission_guards(arguments):
    # Only volatile access rights are checked at replay. Stable storage/shape
    # proofs remain in the BindingVersion. Shared aliases deduplicate by owner.
    return tuple(dict.fromkeys(
        guard for value in arguments.values()
        if (guard := getattr(value, "_graph_submission_guard", None)) is not None
    ))


@dataclass(frozen=True)
class GraphInvocationBatch:
    """Two immutable binding frames for one complete Graph pair workload.

    Construct through :meth:`Graph.bind_batch`.  The object pins exact
    publication-time storage identities and is accepted only by the Graph
    that created it.  Cross-invocation write hazards are discharged once at
    publication, never in the replay path.
    """

    _graph: object
    runtime_generation: int
    versions: tuple
    disjoint_pairs: tuple

    @property
    def size(self):
        return len(self.versions)


def _snapshot_graph_binding_value(value):
    # Scalars and matrices are invocation values, not resource identities.
    # Snapshot them at publish time so mutating a caller-owned Matrix cannot
    # silently change an already published BindingVersion. Device allocations
    # remain shared intentionally: their contents are dynamic kernel inputs.
    if isinstance(value, Matrix) and not value.is_host_access:
        return Matrix(np.array(value.entries, copy=True))
    return value


class GraphBindingSet:
    """Versioned runtime arguments for repeat Graph invocation.

    Construct through :meth:`Graph.bind`. ``update()`` atomically publishes a
    copy-on-write version. Python scalars and matrices are snapshotted by value;
    device resource objects are retained by identity, so their device contents
    remain dynamic. A Graph only takes the version snapshot after pacer waits.
    """

    def __init__(self, graph, arguments):
        self._graph = graph
        self._lock = threading.RLock()
        self._retired_versions = {}
        self._version = None
        graph._initialize_binding_set(self, arguments)

    @property
    def revision(self):
        with self._lock:
            return self._version.revision

    @property
    def fast_path_qualified(self):
        with self._lock:
            return self._version.fast_path_qualified

    def snapshot(self):
        """Return the current immutable public argument mapping."""

        with self._lock:
            return MappingProxyType(
                {
                    name: _snapshot_graph_binding_value(value)
                    for name, value in self._version.arguments.items()
                }
            )

    def update(self, values=None, /, **changes):
        """Atomically publish a partial copy-on-write binding update."""

        patch = {}
        if values is not None:
            if not isinstance(values, Mapping):
                raise TypeError("GraphBindingSet.update() values must be a mapping")
            patch.update(values)
        overlap = patch.keys() & changes.keys()
        if overlap:
            raise TypeError(
                "GraphBindingSet.update() received duplicate bindings: "
                + ", ".join(sorted(overlap))
            )
        patch.update(changes)
        if not patch:
            return self
        self._graph._update_binding_set(self, patch, replace_all=False)
        return self

    def replace(self, arguments):
        """Atomically replace every public binding."""

        self._graph._update_binding_set(self, arguments, replace_all=True)
        return self

    def initialize(self):
        """Run bound native-plan initializers once at an explicit cold boundary.

        Binding itself executes no numerical work. Initialization may wait and
        write the declared initialization resources; it is not rolled back on
        failure. Concurrent publication requires initializing the new revision.
        """
        with self._graph._lifecycle_lock:
            self._graph._check_runtime_valid()
            with self._lock:
                version = self._version
            if self._graph._spec._native_preparers and version.native_actions is None:
                raise TaichiRuntimeError("Native initialization requires a stable prepared Graph binding frame")
            actions = tuple((version.native_actions or {}).values())
        # Native initialization can wait; do not retain Graph publication locks.
        for action in actions:
            initialize = getattr(action, "initialize", None)
            if initialize is not None:
                initialize()
        with self._lock:
            if self._version is not version:
                raise TaichiRuntimeError("Graph binding changed during initialization; initialize the new revision")
        return self

    def native_execution_info(self):
        """Cold query of prepared native plans; reports no inferred launch counts."""
        with self._graph._lifecycle_lock:
            self._graph._check_runtime_valid()
            with self._lock:
                actions = tuple((self._version.native_actions or {}).values())
        return tuple(
            MappingProxyType(action.execution_info()) for action in actions if hasattr(action, "execution_info")
        )

    def statistics(self):
        """Inspect publication facts, including after the Graph is retired.

        Qualification describes the published binding, not whether its Graph
        is still executable. Execution and updates retain their lifetime checks.
        """
        with self._lock:
            version = self._version
            memory_recipe_certificate = version.memory_recipe_certificate
            control_binding_certificate = version.control_binding_certificate
            return MappingProxyType(
                {
                    "revision": version.revision,
                    "slot_count": len(version.slot_values),
                    "fast_path_qualified": version.fast_path_qualified,
                    "fixed_bindings_flattened": (version.fixed_bindings_flattened),
                    "volatile_reasons": version.volatile_reasons,
                    "memory_recipe_publish_validated": (
                        memory_recipe_certificate is not None
                    ),
                    "memory_recipe_certified": bool(
                        memory_recipe_certificate is not None
                        and memory_recipe_certificate.runtime_bindings
                    ),
                    "memory_recipe_names": self._memory_recipe_names,
                    "control_publish_validated": (
                        control_binding_certificate is not None
                    ),
                    "control_names": self._control_names,
                    "live_retired_versions": len(self._retired_versions),
                }
            )
