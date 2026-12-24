"""Submission completion and terminal results."""

import time
from dataclasses import dataclass
from taichi_forge._lib import core as _ti_core


class SubmissionTicket:
    """Completion for one opt-in ``Graph.submit()`` invocation.

    Construct tickets through ``Graph.submit()``. The runtime keeps native
    Graph ownership valid until backend completion, even when the user drops
    the ticket without waiting.
    """

    __slots__ = (
        "_admission",
        "_completion",
        "_completion_observations",
        "_control_sample",
        "_graph_token",
        "_observation",
        "_runtime_owner_retained",
        "_runtime",
        "_submission_owners",
        "_telemetry",
        "_workspace_lane",
        "_workspace_lanes",
    )

    def __init__(
        self,
        completion,
        runtime,
        admission=None,
        observation=None,
        telemetry=None,
        workspace_lane=0,
        workspace_lanes=None,
        submission_owners=(),
        completion_observations=(),
        runtime_owner_retained=False,
        graph_token=None,
    ):
        self._admission = admission
        self._completion = completion
        self._completion_observations = tuple(completion_observations)
        self._control_sample = None
        self._graph_token = graph_token
        self._observation = observation
        self._runtime_owner_retained = bool(runtime_owner_retained)
        self._runtime = runtime
        self._submission_owners = tuple(submission_owners)
        self._telemetry = telemetry
        self._workspace_lane = int(workspace_lane)
        self._workspace_lanes = tuple(
            (self._workspace_lane,)
            if workspace_lanes is None
            else (int(value) for value in workspace_lanes)
        )

    def _loan_wait_completion(self, api):
        from taichi_forge_runtime import _native
        from taichi_forge_runtime.aot._completion import SubmissionTicket as NativeTicket

        if api.library._handle != _native.load_library()._handle:
            raise ValueError("JIT completion belongs to another native runtime library")
        if not hasattr(_ti_core, "_publish_aot_completion"):
            raise NotImplementedError("The selected runtime has no JIT completion-set bridge")
        return NativeTicket(api, _ti_core._publish_aot_completion(self._completion), (self,))

    def _observe_completion(self):
        observations = self._completion_observations
        if not observations:
            return
        self._completion_observations = ()
        for observation in observations:
            observation._observe_graph_completion()

    def done(self):
        if self._admission is None:
            ready = self._completion.done()
        else:
            ready = self._admission._completion_done(self._completion)
        if ready:
            self._control_sample = None
            self._observe_completion()
            if self._runtime_owner_retained:
                self._runtime.release_runtime_submission_owner(self._completion)
                self._runtime_owner_retained = False
            self._submission_owners = ()
        return ready

    def wait(self):
        sample = self._control_sample
        if sample is not None:
            self._control_sample = None
            entered = time.perf_counter_ns()
        if self._admission is None:
            self._completion.wait()
        else:
            self._admission._completion_wait(self._completion)
        if sample is not None:
            sample[0].waited(sample[1], entered, time.perf_counter_ns())
        self._observe_completion()
        if self._runtime_owner_retained:
            self._runtime.release_runtime_submission_owner(self._completion)
            self._runtime_owner_retained = False
        self._submission_owners = ()

    def observations(self):
        """Wait if needed, then materialize this submission's snapshot."""
        if self._observation is None:
            return {}
        self.wait()
        return self._observation.materialize()

    def telemetry(self):
        """Wait if needed, then return opt-in per-submission telemetry."""
        if self._telemetry is None:
            return None
        self.wait()
        return self._telemetry.materialize()

    def pipeline_report(self):
        """Return this ticket's opt-in immutable execution-pipeline report."""
        telemetry = self.telemetry()
        return None if telemetry is None else telemetry.pipeline

    @property
    def backend(self):
        return self._completion.backend

    @property
    def program_domain(self):
        """Owning JIT Program, available without polling or waiting."""
        return self._completion.program_domain

    @property
    def sequence(self):
        return self._completion.sequence

    @property
    def workspace_lane(self):
        return self._workspace_lane

    @property
    def workspace_lanes(self):
        return self._workspace_lanes

    @property
    def _has_backend_work(self):
        return self._completion.has_backend_work

    def __del__(self):
        observations = getattr(self, "_completion_observations", ())
        if observations:
            try:
                if self._completion.done():
                    self._observe_completion()
            except Exception:
                pass

        observation = getattr(self, "_observation", None)
        if observation is not None:
            try:
                observation.discard()
            except Exception:
                pass
        telemetry = getattr(self, "_telemetry", None)
        if telemetry is not None:
            try:
                telemetry.discard()
            except Exception:
                pass


@dataclass(frozen=True)
class _GraphTerminalControlReport:
    logical_iterations: int
    executed_iterations: int
    observation_batches: int
    observation_boundaries: tuple
    lowering: str
    encoded_iterations: int
    masked_iterations: int
    chunk_sizes: tuple


@dataclass(frozen=True)
class _GraphTerminalObservation:
    value: object
    control_report: _GraphTerminalControlReport
    backend: str
    sequence: object
    workspace_lane: int
