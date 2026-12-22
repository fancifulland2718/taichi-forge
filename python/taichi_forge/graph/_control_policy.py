"""Keep the Graph import path for the shared CUDA schedule policy."""

from taichi_forge_runtime._control_policy import ControlPolicy

__all__ = ["ControlPolicy"]


class _ObservedControlPolicy(ControlPolicy):
    """Compare only equal JIT consumer sequences at the same wait cadence."""

    _match_consumer_positions = True
