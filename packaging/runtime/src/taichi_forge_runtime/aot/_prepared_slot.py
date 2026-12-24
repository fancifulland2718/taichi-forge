"""Private experiment for repeated use of fixed-address Dense instances.

The owner supplies a fresh ordinary component replay and gives up all direct
access (including raw aliases). The exact component, model inputs, scalars
and dimensions are fixed for a slot's lifetime. Opt in only if every durable
value is in the owned roots: replay-private storage must be per-step scratch.
No implicit model key, speculative allocation, global pool or scheduling.
"""

from contextlib import closing
import weakref

from ._plan import ExecutionPlan
from ._runtime import NativeResource, _Memory


def _complete(call):
    with closing(call.submit()) as ticket:
        ticket.wait()


class _PreparedSlot:
    """One exclusive lease, one initial image and at most one incoming copy."""

    def __init__(self, instance, call, *, root_state_only):
        self._state = instance
        self._step = call
        self._runtime = rt = instance._component._module._runtime
        self._image = self._restore = self._copy = self._edge = None
        self._active = None
        self._busy = self._closed = self._dirty = False
        self._failed = False
        with rt._lock:
            instance._check_local()
            uses = [use for use in instance._uses if use.live()]
            contract = instance._component._binding_contract
            if (root_state_only is not True or rt.arch not in ("cuda", "x64", "arm64")
                    or rt._borrower is not None or instance._transfer_active
                    or instance._fixed_state is not None or instance._borrowed
                    or not instance._model_initialized or instance._initialized != set(instance._resources)
                    or not instance._groups or not 0 < instance.nbytes <= 0xffffffff
                    or any(r.get("kind") is not None for r in contract["resources"].values())
                    or any(group.nbytes % 4 for group in instance._groups.values())):
                raise ValueError("Slot requires independent initialized aligned Dense roots")
            if (len(uses) != 1 or uses[0]._call() is not call or len(call._binding_owners) != 1
                    or call._execution_domain is not None or call._family is not None
                    or call._submission_parameters.names or call._replay_owners is not None):
                raise ValueError("Slot requires one fresh ordinary fixed replay")
            info = call.info
            owned = {r._memory for r in instance._resources.values()}
            if (info["launches"] or info["native_resource_bytes"] or
                    any(isinstance(owner, (NativeResource, _Memory)) and owner not in owned
                        for owner in call._owners)):
                raise ValueError("Slot cannot adopt a used replay or external storage")
            for memory in owned:
                memory._check()
            self._capture()

    def _capture(self):
        # Snapshot exactly once, after cold setup. Include unselected members,
        # nonzero capacity tails and mixed groups without interpreting fields.
        state = self._state
        module = state._component._module
        image = self._runtime.ndarray("u8", (state.nbytes,))
        restore = None
        try:
            bindings = {"image": image}
            save_ops, reset_ops = [], []
            offset = 0
            for i, group in enumerate(state._groups.values()):
                key = f"root{i}"
                bindings[key] = group._byte_binding()
                save_ops.append(dict(kind="copy", source=key, destination="image",
                                     destination_offset=offset, size_bytes=group.nbytes))
                reset_ops.append(dict(kind="copy", source="image", destination=key,
                                      source_offset=offset, size_bytes=group.nbytes))
                offset += group.nbytes
            with module.prepare_execution(ExecutionPlan(save_ops), bindings) as save:
                _complete(save)
            restore = module.prepare_execution(ExecutionPlan(reset_ops), bindings)
            state._retain_owners(restore, (state,))
            restore.initialize()
        except BaseException:
            if restore is not None:
                restore.close()
            image.close()
            raise
        self._image, self._restore = image, restore

    def _incoming(self, source, names):
        key = (weakref.ref(source), names)
        if key != self._edge:
            call = self._state.prepare_copy_from(source._state, names)
            try:
                call.initialize()
                if self._copy is not None:
                    self._copy.close()
            except BaseException:
                call.close()
                raise
            self._copy, self._edge = call, key
        return self._copy

    def acquire(self, *, source=None, names=()):
        """Restore, optionally migrate, and expose the target only on success."""
        if isinstance(names, str):
            raise TypeError("Supply a sequence of resource names")
        names = tuple(names)
        if (source is None) != (not names) or any(type(name) is not str for name in names):
            raise ValueError("A migration requires a lease and named resources")
        if source is not None and not isinstance(source, _SlotLease):
            raise TypeError("A migration requires a slot lease")
        other = source._slot if source is not None else None
        with self._runtime._lock:
            if self._failed:
                raise RuntimeError("Failed replacement slot requires close")
            if self._closed or self._busy or self._active is not None:
                raise RuntimeError("Slot is closed or occupied")
            self._step._check()
            if other is not None:
                if other._runtime is not self._runtime:
                    raise ValueError("Migration requires the same runtime")
                source._check()
                other._busy = True
            self._busy = True
        try:
            # Neither owner can be returned during the copy. Do not hold the
            # runtime submission lock while waiting for device completion.
            copy = self._incoming(other, names) if other is not None else None
            try:
                if self._dirty:
                    _complete(self._restore)
                self._dirty = True
                if copy is not None:
                    _complete(copy)
            except BaseException:
                # A device failure is not evidence of successful rollback.
                # Keep the source intact, quarantine this destination.
                self._failed = True
                raise
            lease = _SlotLease(self)
            with self._runtime._lock:
                self._active = lease._token
            return lease
        finally:
            with self._runtime._lock:
                self._busy = False
                if other is not None:
                    other._busy = False

    def close(self):
        with self._runtime._lock:
            if self._active is not None or self._busy:
                raise RuntimeError("Slot is occupied")
            self._closed = True
            if self._copy is not None:
                self._copy.close()
            self._restore.close()
            self._image.close()
            self._state.close()


class _SlotLease:
    def __init__(self, slot):
        self._slot = slot
        self._token = object()

    def _check(self):
        if self._slot._active is not self._token or self._slot._busy or self._slot._failed:
            raise RuntimeError("Slot lease is stale or busy")

    def run(self):
        with self._slot._runtime._lock:
            self._check()
            try:
                self._slot._step.run()
            except BaseException:
                self._slot._failed = True
                raise

    def read(self, name):
        with self._slot._runtime._lock:
            self._check()
            return self._slot._state.resource(name).read()

    def write(self, name, data):
        with self._slot._runtime._lock:
            self._check()
            self._slot._state.resource(name).write(data)

    def close(self):
        with self._slot._runtime._lock:
            if self._slot._active is self._token:
                if self._slot._busy:
                    raise RuntimeError("Slot lease is busy")
                self._slot._active = None
