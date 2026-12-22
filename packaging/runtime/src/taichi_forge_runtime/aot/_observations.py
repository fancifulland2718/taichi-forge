"""Prepare a single ordered queue with bounded, independently leased snapshots."""

import json
import threading

from ._workspace import WorkspaceBusyError


def _outputs(payload, capture):
    """Check the exported pair before allocating any private workspaces."""
    base, full = (json.loads(plan.to_json()) for plan in (payload, capture))
    if (base.get("resources") != full.get("resources")
            or any(set(doc) - {"version", "operations", "resources", "constraints"} for doc in (base, full))
            or any(op["kind"] not in ("kernel", "while") for op in full["operations"])):
        raise ValueError("Expected matching observed plans")
    if ([op for op in base["operations"] if op["kind"] == "while"]
            != [op for op in full["operations"] if op["kind"] == "while"]):
        raise ValueError("Observed plan changed a control region")
    # Retained work must use the same entries, bindings and order in both.
    stream = iter(full["operations"])
    for operation in base["operations"]:
        if operation not in stream:
            raise ValueError("Observed plan does not preserve the ordered payload")
    public, sampled = set(payload.argument_names), set(capture.argument_names)
    if not public < sampled:
        raise ValueError("Expected additional observation outputs")
    constraints = full.get("constraints", [])
    common = base.get("constraints", [])
    if constraints[:len(common)] != common:
        raise ValueError("Observed plan changed payload constraints")
    extra = constraints[len(common):]
    if not extra or extra[-1]["kind"] != "disjoint_writes":
        raise ValueError("Missing observation output separation")
    arrays = {}
    for layout in extra[:-1]:
        if (layout["kind"] != "array_layout" or not layout.get("dtype")
                or layout.get("exact_shape") != [1] or layout.get("element_shape") != []):
            raise ValueError("Expected typed scalar observation outputs")
        arrays[layout["array"]] = dict(dtype=layout["dtype"], shape=(1,))
    if (set(arrays) != sampled - public or len(arrays) != len(extra) - 1
            or extra[-1]["writes"] != [dict(array=name) for name in arrays]):
        raise ValueError("Inconsistent observation output bindings")
    return arrays


class ObservedGraph:
    """Prepared payload and capture calls sharing persistent public bindings."""

    def __init__(self, module, name, arguments, capacity):
        payload = module.execution_plan(name)
        capture = module.execution_plan(name + ".observed")
        arrays = _outputs(payload, capture)
        shared = dict(arguments)
        self._lock = threading.RLock()
        self._requested = False
        self._payload = module.prepare_execution(payload, shared)
        try:
            self._pool = module.prepare_workspace_pool(capture, capacity, arguments=shared, arrays=arrays)
            try:
                self._payload.initialize()
                self._pool.initialize()
            except BaseException:
                self._pool.close()
                raise
        except BaseException:
            self._payload.close()
            raise

    def request_observation(self):
        """Coalesce display requests until a requested submission can capture."""
        with self._lock:
            self._pool._admit()
            self._requested = True

    def submit(self, *, observations=False):
        """Return a SubmissionTicket or a WorkspaceLease with named arrays.

        True reserves an exact snapshot or raises WorkspaceBusyError before
        submission. 'requested' keeps a pending request on saturation while
        continuing ordinary payload work. False leaves requests untouched.
        """
        if type(observations) is not bool and not (type(observations) is str and observations == "requested"):
            raise ValueError("observations must be True, False or 'requested'")
        with self._lock:
            self._pool._admit()
            if observations is True or (observations == "requested" and self._requested):
                try:
                    lease = self._pool.acquire()
                except WorkspaceBusyError:
                    if observations is True:
                        raise
                else:
                    lease.submit()
                    if observations == "requested":
                        self._requested = False
                    return lease
            return self._payload.submit()

    @property
    def info(self):
        with self._lock:
            return dict(payload=self._payload.info, snapshots=self._pool.info, requested=self._requested)

    def close(self):
        with self._lock:
            try:
                self._pool.close()
            finally:
                self._payload.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
