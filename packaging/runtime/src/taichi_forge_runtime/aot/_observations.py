"""Prepare a single ordered queue with bounded, independently leased snapshots."""

import ctypes as C
import json
import struct
import threading
from collections import deque
from time import perf_counter_ns
from typing import NamedTuple

from ._workspace import WorkspaceBusyError, WorkspacePool


class _ObservationPool(WorkspacePool):
    def prepare_alternates(self, capture, trial, shared):
        from ._c_api import AotError
        from ._plan import ExecutionPlan

        # Limit speculative recordings even for large user-selected pools.
        # _outputs matched both loop documents and _trial_plan checked the
        # sole replacement. Preserve every capture-only kernel and view.
        if len(self._slots) > 4:
            return False
        full = json.loads(capture.to_json())
        candidate = json.loads(trial.to_json())
        loop = next((op for op in candidate["operations"] if op["kind"] == "while"), None)
        original = next(op for op in full["operations"] if op["kind"] == "while")
        index = full["operations"].index(original)
        if loop is None:
            # The validated ordinary iteration has a private entry. Copy
            # only its repetitions, never payload offsets into a capture.
            entry = next(op for op in candidate["operations"]
                         if op["entry"].startswith(_GUARDED_ENTRY))
            full["operations"][index:index + 1] = [entry] * original["max_iterations"]
        else:
            full["operations"][index] = loop
        if loop is None or len(loop["body"]) != len(original["body"]):
            full["constraints"].append(candidate["constraints"][-1])
        plan = ExecutionPlan(
            full["operations"],
            resources=full.get("resources"), constraints=full["constraints"],
        )
        for slot in self._slots:
            try:
                slot.alternate = self._module.prepare_execution(plan, dict(shared, **slot.arrays))
            except AotError as error:
                if error.code not in (-1, -11):
                    raise
                # No step has run. Drop partial recordings as a unit and
                # retain the ordinary capture schedule for every slot.
                for prepared in self._slots:
                    if prepared.alternate is not None:
                        prepared.alternate.close()
                        prepared.alternate = None
                return False
            slot.alternate.initialize()
        return True

    def _allocate_array(self, runtime, spec):
        from ._c_api import AotError
        from ._runtime import NdArray, _Memory, _dtype

        if runtime._borrower is not None or runtime.arch not in ("cuda", "vulkan"):
            return runtime.ndarray(**spec)
        dtype, shape = spec["dtype"], spec["shape"]
        code, _, width = _dtype(dtype)
        size = width * shape[0]
        with runtime._lock:
            runtime._check()
            if runtime.arch == "cuda":
                from ._observation_cuda import observation_driver

                if not hasattr(self, "_driver"):
                    self._driver = observation_driver(runtime)
                memory = self._driver.attach(runtime, size) if self._driver is not None else None
            else:
                try:
                    memory = _Memory(runtime, size, host_read=True)
                except AotError as error:
                    if error.code != -1:  # TI_ERROR_NOT_SUPPORTED
                        raise
                    memory = None
                else:
                    memory._snapshot_map = True
            if memory is not None:
                return NdArray(memory, dtype, code, shape, ())
        return runtime.ndarray(**spec)


def _completed_bytes(array, exposed, *, cpu_map=False):
    # The caller holds the lease lock and has waited for this exact
    # submission. Never clear the runtime's pending set for later work.
    memory = array._memory
    if exposed:
        return array.read()
    if hasattr(memory, "_snapshot_pointer"):
        with memory._runtime._lock:
            memory._check()
            return C.string_at(memory._snapshot_pointer, array.nbytes)
    if not cpu_map and not getattr(memory, "_snapshot_map", False):
        return array.read()
    runtime = memory._runtime
    with runtime._lock:
        memory._check()
        api = runtime._api
        pointer = api.call(api.ti_map_memory, runtime._handle, memory._handle)
        if not pointer:
            raise RuntimeError("Snapshot mapping returned no address")
        try:
            return C.string_at(pointer, array.nbytes)
        finally:
            api.call(api.ti_unmap_memory, runtime._handle, memory._handle)


def _outputs(payload, capture):
    """Check the exported pair before allocating any private workspaces."""
    base, full = (json.loads(plan.to_json()) for plan in (payload, capture))
    resources = base.get("resources", [])
    captured = full.get("resources", [])
    if (resources != captured[:len(resources)]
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
    ports = {}
    for view in captured[len(resources):]:
        if (view["kind"] != "ndarray_view" or view["array"] not in sampled - public
                or view["shape"] != [1]):
            raise ValueError("Unexpected observation output view")
        ports.setdefault(view["array"], []).append(view["name"])
        if view["offset"] != len(ports[view["array"]]) - 1:
            raise ValueError("Invalid observation output offset")
    arrays = {}
    for layout in extra[:-1]:
        name = layout.get("array")
        count = len(ports.get(name, (name,)))
        if (layout["kind"] != "array_layout" or not layout.get("dtype")
                or layout.get("exact_shape") != [count] or layout.get("element_shape") != []):
            raise ValueError("Expected typed scalar observation outputs")
        arrays[name] = dict(dtype=layout["dtype"], shape=(count,))
    if (set(arrays) != sampled - public or len(arrays) != len(extra) - 1
            or extra[-1]["writes"] != [dict(array=name) for name in arrays]):
        raise ValueError("Inconsistent observation output bindings")
    return arrays, ports


def _tail_separation(names):
    # A single access group validates every pair even for direct users
    # of the private plan, without a quadratic list of constraints.
    return dict(kind="disjoint_writes", reads=[], writes=[dict(array=name) for name in names])


_GUARDED_ENTRY = "__forge_aot_guarded_iteration_"
_BLOCK_ENTRY = "__forge_aot_block_while_"


def _trial_name(name, payload, alternate=None, *, joined=False, direct=False, block=False):
    # Keep private plan names short and independent of JSON key order.
    # The inventory binds both plans, including the gated kernel entries.
    import hashlib

    def key(plan):
        data = json.dumps([name, json.loads(plan.to_json())], sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()[:32]

    prefix = "__forge_aot_tail_" if joined else "__forge_aot_masked_"
    if direct:
        prefix = "__forge_aot_guarded_"
    if block:
        prefix = "__forge_aot_block_"
    return prefix + key(payload) + "_" + (key(alternate) if alternate else "")


def _validate_tail(original, loop, alternate, replacement, public):
    body = loop["body"]
    index = original["operations"].index(loop)
    if (len(body) < 2 or loop["condition"] or not index
            or original["operations"][index - 1] != body[-1]
            or any(set(op) != {"kind", "entry", "arguments"} or op["kind"] != "kernel" for op in body[-2:])
            or len(replacement["body"]) != len(body) - 1):
        raise ValueError("Expected one ordered body and condition tail")
    arguments = body[-2]["arguments"] + body[-1]["arguments"]
    if not arguments or not all(isinstance(arg, str) for arg in arguments):
        raise ValueError("Expected named array bindings in the ordered control tail")
    names = list(dict.fromkeys(arguments))
    last = replacement["body"][-1]
    if (not set(names) <= set(public) or last.get("kind") != "kernel"
            or set(last) != {"kind", "entry", "arguments"} or last["arguments"] != names
            or not alternate.get("constraints") or alternate["constraints"].pop() != _tail_separation(names)):
        raise ValueError("Invalid ordered control tail bindings")
    # Normalize only the verified pair before comparing the complete plans.
    replacement["body"][-1:] = body[-2:]
    return names


def _validate_guarded(original, loop, alternate, public, *, block=False):
    index = original["operations"].index(loop)
    body = loop["body"]
    count = loop["max_iterations"]
    if (len(body) < 3 or not 0 < count <= 16 or not loop.get("continue_while_nonzero", True)
            or loop["condition"] or not index or original["operations"][index - 1] != body[-1]
            or any(set(op) != {"kind", "entry", "arguments"} or op["kind"] != "kernel" for op in body)
            or loop["predicate"] not in body[-1]["arguments"]
            or any(loop["predicate"] in op["arguments"] for op in body[:-1])):
        raise ValueError("Expected a stable guarded iteration")
    bindings = [arg for op in body for arg in op["arguments"]]
    if not all(isinstance(arg, str) and arg in public for arg in bindings):
        raise ValueError("Expected public guarded iteration bindings")
    names = list(dict.fromkeys(bindings))
    ops = alternate["operations"]
    prefix = _GUARDED_ENTRY
    if block:
        prefix = f"{_BLOCK_ENTRY}{count}_"
        count = 1
    if (len(ops) != len(original["operations"]) - 1 + count
            or not ops[index].get("entry", "").startswith(prefix)
            or any(op.get("entry", "").startswith((_GUARDED_ENTRY, _BLOCK_ENTRY)) for op in original["operations"])
            or ops[index:index + count] != [dict(kind="kernel", entry=ops[index]["entry"], arguments=names)] * count
            or not alternate.get("constraints") or alternate["constraints"].pop() != _tail_separation(names)):
        raise ValueError("Invalid guarded iteration bindings or repetitions")
    ops[index:index + count] = [loop]
    return names


def _distinct_arrays(names, arguments):
    from ._runtime import NdArray, _Memory

    owned = set()
    for name in names:
        array = arguments.get(name)
        if type(array) is not NdArray or type(array._memory) is not _Memory or not array._memory.owns_allocation:
            return False
        owned.add(id(array._memory))
    return len(owned) == len(names)


def _trial_plan(module, name, payload, inventory, arguments=None):
    if module._runtime.arch != "cuda" or module._runtime._borrower is not None:
        return None
    original = json.loads(payload.to_json())
    loops = [op for op in original["operations"] if op["kind"] == "while"]
    if len(loops) != 1 or "lowering" in loops[0]:
        return None
    if inventory is None:
        from ._component_info import _document_reader

        with _document_reader(module._source_path, module=module) as read:
            try:
                inventory = read("__content__").decode("utf8", errors="replace").splitlines()
            except (KeyError, FileNotFoundError):
                return None
    prefixes = tuple("execution:" + _trial_name(name, payload, **mode)
                     for mode in ({}, {"joined": True}, {"direct": True}, {"block": True}))
    matches = [line[len("execution:"):] for line in inventory if line.startswith(prefixes)]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("Ambiguous observed control alternate")
    candidate = module.execution_plan(matches[0])
    joined = matches[0].startswith("__forge_aot_tail_")
    block = matches[0].startswith("__forge_aot_block_")
    direct = block or matches[0].startswith("__forge_aot_guarded_")
    if matches[0] != _trial_name(name, payload, candidate, joined=joined, direct=direct, block=block):
        raise ValueError("Changed observed control alternate")
    # Joined candidates also need exact ordered arguments and storage separation.
    alternate = json.loads(candidate.to_json())
    if direct:
        names = _validate_guarded(original, loops[0], alternate, payload.argument_names, block=block)
    else:
        replacements = [op for op in alternate["operations"] if op["kind"] == "while"]
        if len(replacements) != 1 or replacements[0].pop("lowering", None) != dict(kind="cuda_masked", version=1):
            raise ValueError("Expected a masked control alternate")
        if joined:
            names = _validate_tail(original, loops[0], alternate, replacements[0], payload.argument_names)
        for before, after in zip(loops[0]["body"], replacements[0]["body"]):
            after["entry"] = before["entry"]
    alternate["version"] = original["version"]
    if alternate != original:
        raise ValueError("Observed control alternate changed the payload")
    if (joined or direct) and not _distinct_arrays(names, arguments or {}):
        return None
    return candidate


def _guarded_recordings(trial, payload, capture):
    """Return the ordinary recordings and any remaining adaptive trial."""
    from ._plan import ExecutionPlan

    if trial is None:
        return None, trial
    candidate = json.loads(trial.to_json())
    if any(op["kind"] == "while" for op in candidate["operations"]):
        return None, trial
    # _trial_plan verified the entry and repetition count, all bindings and the
    # separation proof. _outputs matched exactly one loop in both plans.
    iteration = next(op for op in candidate["operations"] if op["entry"].startswith((_GUARDED_ENTRY, _BLOCK_ENTRY)))
    block = iteration["entry"].startswith(_BLOCK_ENTRY)

    def replace(plan):
        doc = json.loads(plan.to_json())
        loop = next(op for op in doc["operations"] if op["kind"] == "while")
        # Each conditional turn already enters with a true predicate.
        # Keep the initial check, exit boundary and original budget.
        if block:
            # This ordinary entry owns the entire bounded loop. Replace
            # exactly one region at the capture's own operation offset.
            doc["operations"][doc["operations"].index(loop)] = iteration
        else:
            loop["body"] = [iteration]
        return ExecutionPlan(doc["operations"], resources=doc.get("resources"),
                             constraints=doc.get("constraints", []) + [candidate["constraints"][-1]])

    if block:
        # One recording per frame, with no speculative sibling.
        return (trial, replace(capture)), None
    return (replace(payload), replace(capture)), trial


def _prepare_pair(module, payload, capture, capacity, shared, arrays):
    call = module.prepare_execution(payload, shared)
    try:
        pool = _ObservationPool(module, capture, capacity, arguments=shared, arrays=arrays)
    except BaseException:
        call.close()
        raise
    return call, pool


class ObservationSnapshot(NamedTuple):
    index: int
    values: dict


class ObservedGraph:
    """Prepared payload and capture calls sharing persistent public bindings."""

    def __init__(self, module, name, arguments, capacity):
        from ._c_api import AotError
        from ._runtime import _dtype, _name

        _name(name)
        if "\n" in name or "\r" in name:
            raise ValueError("Expected a single-line observed Graph name")
        # Saving another module to the same directory can leave old plan
        # files behind. Only pair entries published by this module.
        content = None
        if module._source_path.is_dir():
            inventory = module._source_path / "__content__"
            try:
                content = inventory.read_text(encoding="utf8").splitlines()
            except UnicodeDecodeError:
                # The ordinary directory writer uses the local text encoding.
                content = inventory.read_text().splitlines()
            key = "execution:" + name
            if content.count(key) != 1 or content.count(key + ".observed") != 1:
                raise ValueError("Observed plans are missing from the current module inventory")
        payload = module.execution_plan(name)
        capture = module.execution_plan(name + ".observed")

        arrays, ports = _outputs(payload, capture)
        self._groups = tuple(
            (key, ports.get(key, (key,)), struct.Struct("=" + str(spec["shape"][0]) + _dtype(spec["dtype"])[1]))
            for key, spec in arrays.items()
        )
        shared = dict(arguments)
        trial = _trial_plan(module, name, payload, content, shared)
        self._alternate = self._policy = None
        self._lock = threading.RLock()
        self._requested = False
        self._latest = deque()
        self._offers = self._skipped = self._delivered = 0
        pair, trial = _guarded_recordings(trial, payload, capture)
        if pair is not None:
            try:
                self._payload, self._pool = _prepare_pair(module, *pair, capacity, shared, arrays)
            except AotError as error:
                if error.code not in (-1, -11):
                    raise
                # Rejected before initialization. Release every partial
                # frame and avoid retrying the same optional entry.
                pair = trial = None
        if pair is None:
            self._payload, self._pool = _prepare_pair(module, payload, capture, capacity, shared, arrays)
        try:
            self._payload.initialize()
            self._pool.initialize()
            self._cpu = module._runtime.arch in ("x64", "arm64") and module._runtime._borrower is None
            self._direct = self._cpu or all(
                hasattr(array._memory, "_snapshot_pointer") or getattr(array._memory, "_snapshot_map", False)
                for slot in self._pool._slots for array in slot.arrays.values()
            )
            if trial is not None:
                self._prepare_trial(module, trial, capture, shared, guarded=pair is not None)
        except BaseException:
            self.close()
            raise

    def _prepare_trial(self, module, trial, capture, shared, *, guarded):
        from .._control_policy import ControlPolicy, _GuardedControlPolicy
        from ._c_api import AotError

        try:
            alternate = module.prepare_execution(trial, shared)
        except AotError as error:
            if error.code not in (-1, -11):  # unsupported or out of memory
                raise
            return
        try:
            alternate.initialize()
            self._capture_trial = self._pool.prepare_alternates(capture, trial, shared)
            policy = _GuardedControlPolicy if guarded and self._capture_trial else ControlPolicy
            self._policy = policy(dense_snapshots=self._capture_trial)
            self._alternate = alternate
        except BaseException:
            alternate.close()
            raise

    def read(self, lease):
        """Copy a completed lease by port. Ordered fallback may also wait for later work."""
        from ._workspace import WorkspaceLease

        if not isinstance(lease, WorkspaceLease) or lease._pool is not self._pool:
            raise ValueError("Expected a snapshot lease from this observed Graph")
        with lease._lock:
            lease.wait()
            with self._pool._lock:
                slot = lease._slot()
                arrays, exposed = slot.arrays, slot.exposed
            return self._decode(arrays, exposed)

    def _decode(self, arrays, exposed, *, cpu_map=False):
        result = {}
        for key, names, layout in self._groups:
            result.update(zip(names, layout.unpack(_completed_bytes(arrays[key], exposed, cpu_map=cpu_map))))
        return result

    def request_observation(self):
        """Coalesce display requests until a requested submission can capture."""
        with self._lock:
            with self._pool._lock:
                self._pool._admit()
            self._requested = True

    def _submit_trial(self, lease):
        # The measured schedule covers the entire batch when both capture
        # routes were admitted. The same lease protects either writer.
        policy = self._policy
        serial = policy.begin(self, None, perf_counter_ns())
        try:
            if lease is None:
                ticket = (self._alternate if policy.masked else self._payload).submit()
            else:
                lease._submit(self._capture_trial and policy.masked)
                ticket = lease._completion()
        except BaseException:
            policy.interrupt()
            raise
        ticket._control_sample = policy.published(serial, lease is not None, perf_counter_ns())
        return ticket if lease is None else lease

    def _acquire_snapshot(self, *, latest=False):
        try:
            return self._pool.acquire()
        except WorkspaceBusyError:
            # One queue. Preserve a ready display for submit-then-poll if
            # possible. Never reclaim an exact lease from its consumer.
            probe = 1 if latest and len(self._latest) > 1 else 0
            if not self._latest or not self._latest[probe][1].done():
                raise
            self._latest.popleft()[1].discard()
            return self._pool.acquire()

    def submit_latest(self):
        """Run the payload once and offer a best-effort sample, without a ticket.

        Return whether a snapshot was scheduled. A full pool skips the snapshot
        only. The latest-only path requires private, directly readable storage.
        """
        with self._lock:
            with self._pool._lock:
                self._pool._admit()
            if not self._direct:
                raise RuntimeError("Latest observations require directly readable snapshot storage")
            try:
                lease = self._acquire_snapshot(latest=True)
            except WorkspaceBusyError:
                lease = None
            if lease is not None:
                with self._pool._lock:
                    exposed = lease._slot().exposed
                if exposed:
                    # An earlier exact consumer can still write this storage.
                    lease.discard()
                    lease = None
            result = self._submit(lease)
            self._offers += 1
            if lease is None:
                result.close()
                self._skipped += 1
                return False
            self._latest.append((self._offers, lease))
            return True

    def poll_observations(self):
        """Take the newest complete latest-only packet once, or None."""
        with self._lock:
            with self._pool._lock:
                self._pool._admit()
            for index, lease in reversed(self._latest):
                if lease.done():
                    with self._pool._lock:
                        arrays = lease._slot().arrays
                    values = self._decode(arrays, False, cpu_map=self._cpu)
                    while self._latest and self._latest[0][0] <= index:
                        self._latest.popleft()[1].discard()
                    self._delivered += 1
                    return ObservationSnapshot(index, values)
            return None

    def latest_observation_stats(self):
        with self._lock:
            pending = len(self._latest)
            return dict(submitted=self._offers, skipped=self._skipped, delivered=self._delivered,
                        pending=pending, superseded=self._offers - self._skipped - self._delivered - pending)

    def _submit(self, lease):
        if self._policy is not None:
            return self._submit_trial(lease)
        return self._payload.submit() if lease is None else lease.submit()

    def submit(self, *, observations=False):
        """Return a SubmissionTicket or a WorkspaceLease with named arrays.

        True reserves an exact snapshot or raises WorkspaceBusyError before
        submission. 'requested' keeps a pending request on saturation while
        continuing ordinary payload work. False leaves requests untouched.
        """
        if type(observations) is not bool and not (type(observations) is str and observations == "requested"):
            raise ValueError("observations must be True, False or 'requested'")
        with self._lock:
            with self._pool._lock:
                self._pool._admit()
            lease = None
            if observations is True or (observations == "requested" and self._requested):
                try:
                    lease = self._acquire_snapshot()
                except WorkspaceBusyError:
                    if observations is True:
                        raise
            result = self._submit(lease)
            if lease is not None and observations == "requested":
                self._requested = False
            return result

    @property
    def info(self):
        with self._lock:
            return dict(payload=self._payload.info, snapshots=self._pool.info, requested=self._requested)

    def close(self):
        with self._lock:
            try:
                self._pool.close()
            finally:
                self._latest.clear()
                try:
                    if self._alternate is not None:
                        self._alternate.close()
                finally:
                    self._payload.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
