"""Private experiment: exclusive dense replacement at a quiescent boundary.

The caller excludes submission and raw access for the entire transaction,
including through other runtimes. No domain users or external Field inputs.
Keep the original instance on abort. Publication consumes it permanently.
"""

from contextlib import ExitStack, contextmanager

from ._component import ComponentInstance, _check_configuration
from ._plan import ExecutionPlan


class _Successor(ComponentInstance):
    def __init__(self, transaction, dimensions):
        self._transaction = transaction
        super().__init__(transaction.source._component, dimensions)

    def _allocate_groups(self, component, contract, runtime):
        transaction, self._transaction = self._transaction, None
        old = transaction.source
        groups = {}
        for name, schema in contract["groups"].items():
            dims = {key: self._dimensions[key] for key in component._group_parameters[name]}
            if (name in transaction.eligible and
                    all(old._dimensions[key] == value for key, value in dims.items())):
                # Register new member handles. Old raw views must become
                # stale at publication, even if the addresses do not move.
                groups[name] = transaction.loans[name] = old._groups[name]
                transaction.hidden.update(transaction.eligible[name])
            else:
                groups[name] = self._groups[name] = runtime.dense_snode_group(schema, dims)
        return groups


class _ColdInputs:
    """The initializer can only reach fresh storage and declared cold plans."""

    def __init__(self, target, hidden):
        self._instance = target
        self._hidden = hidden

    @property
    def _target(self):
        if self._instance is None:
            raise RuntimeError("Cold replacement access has ended")
        return self._instance

    def _revoke(self):
        self._instance = None

    def _check(self, key):
        if self._target._component._aliases[key] in self._hidden:
            raise ValueError("Cannot access a reserved replacement member")

    def close(self):
        if self._instance is not None:
            self._instance.close()

    def resource(self, name):
        self._check(name)
        return self._target.resource(name)

    def initialize(self, data=None, *, zero=()):
        data, zero = dict(data or {}), tuple(zero)
        for name in (*data, *zero):
            self._check(name)
        self._target.initialize(data, zero=zero)

    def run_setup(self, name, **options):
        return self._target.run_setup(name, **options)

    def initialize_state(self, **options):
        return self._target.initialize_state(**options)


class _DenseHandoff:
    """One-shot, private experiment for ordinary CPU/CUDA dense calls.

    Every member must be classified as carried or reset. Reset members
    require zero defaults and no cold uses. All potentially mixed groups
    stay private. Exit without publish discards the candidate.
    """

    def __init__(self, source, *, carry, reset, fresh=()):
        self.source = source
        self.runtime = source._component._module._runtime
        self.loans, self.hidden = {}, set()
        self.carry, self.reset = tuple(carry), tuple(reset)
        self._fresh = tuple(fresh)
        self._stack = ExitStack()
        self._active = self._entered = self.consumed = False
        self._attempted = self._ready = False
        self._call = None
        self._target = None

    def __enter__(self):
        if self._entered:
            raise RuntimeError("Replacement is single use")
        self._entered = True
        try:
            self._stack.enter_context(self.source._close_lock)
            with self.runtime._lock:
                self._validate_source()
                self._classify()
                self.runtime.wait()
                self._stack.callback(self._resume)
                self._pause()
            self._active = True
            return self
        except BaseException:
            self._stack.close()
            raise

    def _pause(self):
        self.source._retiring_bindings = True
        self.runtime._binding_epoch += 1

    def _resume(self):
        with self.runtime._lock:
            self.source._retiring_bindings = False
            self.runtime._binding_epoch += 1

    @contextmanager
    def _access_source(self):
        # Admission is revoked only for this source. Other instances can
        # submit between cold operations. No independent domains can be
        # attached to the source while its bindings are retiring.
        with self.runtime._lock:
            self._resume()
            try:
                self._validate_source()
                yield
            finally:
                self._pause()

    def _validate_source(self):
        source = self.source
        source._check_local()
        if (self.runtime.arch not in ("cuda", "x64", "arm64") or self.runtime._borrower is not None
                or source._fixed_state is not None or source._borrowed or source._transfer_active
                or not source._model_initialized or source._initialized != set(source._resources)):
            raise ValueError("Replacement requires initialized standalone dense state")
        for use in source._uses:
            if use.live() and (use.domain is not None or len(use._call()._binding_owners) != 1):
                raise RuntimeError("Retire readers, copies and domain bindings before replacement")
        for array in source._resources.values():
            array._memory._check()

    def _classify(self):
        code = self.source._component
        spec = code._binding_contract
        carry = tuple(code._aliases[k] for k in self.carry)
        reset = tuple(code._aliases[k] for k in self.reset)
        if (len(carry) + len(reset) != len(spec["resources"])
                or set(carry + reset) != set(spec["resources"])):
            raise ValueError("Classify every member exactly once")
        self.carry, self.reset = carry, set(reset)
        cold = {code._aliases[k] for k in self._fresh}
        for plan in (*code._setup_plans.values(), code._initializer_plan):
            if plan is None:
                continue
            for symbol in plan.argument_names:
                if symbol in spec["explicit"] and spec["explicit"][symbol][0] in ("ndarray", "acceleration_structure"):
                    raise ValueError("Cold external resources cannot be isolated")
                binding = spec["bindings"].get(symbol)
                if binding and binding["kind"] == "resource":
                    cold.add(binding["name"])
        groups = {}
        for key, resource in spec["resources"].items():
            if resource.get("kind") is not None:
                raise ValueError("Replacement requires only Dense groups")
            if key in self.reset and (key in cold or resource["initialization"] != "zero"):
                raise ValueError("Reset requires cold-independent zero defaults")
            groups.setdefault(resource["group"], set()).add(key)
        self.eligible = {}
        self._clear = set()
        for group, keys in groups.items():
            if keys & cold or any(spec["resources"][k]["initialization"] != "zero" for k in keys):
                continue
            if keys <= self.reset:
                size = self.source._groups[group].nbytes
                if size % 4 or size > 0xffffffff:
                    continue
                self._clear.add(group)
            elif keys & self.reset:
                continue
            self.eligible[group] = keys

    def instantiate(self, dimensions, *, configuration=None):
        if not self._active or self._attempted:
            raise RuntimeError("Replacement needs one active candidate")
        self._attempted = True
        code = self.source._component
        _check_configuration(code._configuration, configuration)
        target = _Successor(self, dimensions)
        self._target = target
        self._cleanup = self._stack.enter_context(ExitStack())
        self._cleanup.callback(target.close)
        self._facade = _ColdInputs(target, self.hidden)
        self._stack.callback(self._facade._revoke)
        return self._facade

    def prepare(self, **options):
        if not self._active or self._target is None or self._call is not None:
            raise RuntimeError("Expected one unprepared candidate")
        if options.get("execution_domain") is not None:
            raise ValueError("Replacement requires the ordinary queue")
        target = self._target
        if options.get("arguments") or options.get("operation") is not None:
            raise ValueError("Replacement requires default replay without external arguments")
        self._facade._revoke()
        self._call = target.prepare(**options)
        copy = [key for key in self.carry if key not in self.hidden]
        if copy:
            with self._access_source(), target.prepare_copy_from(self.source, copy) as transfer:
                transfer.initialize()
                with transfer.submit() as ticket:
                    ticket.wait()
        arrays = {f"dst{i}": group._byte_binding() for i, (name, group) in enumerate(self.loans.items())
                  if name in self._clear}
        self._reset_call = None
        if arrays:
            plan = ExecutionPlan([dict(kind="fill32", destination=k, value=0) for k in arrays])
            self._reset_call = self._stack.enter_context(target._component._module.prepare_execution(plan, arrays))
            self._reset_call.initialize()
        self._ready = True

    def publish(self):
        if not self._active or not self._ready or self.consumed:
            raise RuntimeError("Replacement is not ready")
        with self._access_source():
            return self._publish()

    def _publish(self):
        target = self._target
        target._check_local()
        self._call._check()
        for array in target._resources.values():
            array._memory._check()
        remaining = {k: v for k, v in self.source._groups.items() if k not in self.loans}
        complete = {**target._groups, **self.loans}
        # All reversible work finished. A fault from here must stop the
        # owner, never retry against consumed state.
        self.consumed = True
        self.source._groups = remaining
        target._groups = complete
        self.source.close()
        if self._reset_call is not None:
            with self._reset_call.submit() as ticket:
                ticket.wait()
            self._reset_call.close()
        self._cleanup.pop_all()
        return target, self._call

    def __exit__(self, *exc):
        self._active = False
        self._stack.close()
