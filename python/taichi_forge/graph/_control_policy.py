"""CUDA control schedule selection for JIT graphs."""

from taichi_forge_runtime._control_policy import ControlPolicy

__all__ = ["ControlPolicy"]


_CONSUMER_IDS = {
    False: 0, True: 1, "latest": 2, "requested": 3,
    "exact_and_latest": 4, "exact_and_requested": 5,
}


class _ObservedControlPolicy(ControlPolicy):
    """Compare only equal JIT consumer sequences at the same wait cadence."""

    _match_consumer_positions = True
    _max_period = 8

    def _reset(self):
        self._recent = []
        self._matches = bytearray(self._max_period + 1)
        self._restart()

    def _restart(self, pattern=()):
        # Discard route evidence on a cadence change. Keep only the last
        # few completed descriptions to recognize a new recurring sequence.
        super()._reset()
        self._consumers = bytearray()
        self._pattern = pattern
        self._position = self._cycle_ns = self._cycle_steps = 0

    def _begin_step(self, mode, now):
        # Store a byte per submission, not caller-provided mode objects.
        owner = _CONSUMER_IDS[mode]
        if self._pattern:
            expected = self._pattern[self._position][0]
            if not self._length and owner != expected[0]:
                self._restart()
            elif self._length >= len(expected) or owner != expected[self._length]:
                # The complete description may identify a new cadence, but
                # this mixed-route window must never train either schedule.
                self.masked = False
        if self._length < 128:
            self._consumers.append(owner)
        super()._begin_step(mode, now)

    def _window_cost(self, length, entered, finished):
        if not 4 <= length <= 128 or entered - self._published > 1_000_000:
            self._reset()
            return None
        # Count actual captures separately from requested ownership. A
        # missed display and a successful one have different device work.
        window = bytes(self._consumers), self._captures
        self._consumers.clear()
        recent = self._recent
        # A run of p matches at distance p proves two complete cycles.
        # Keep only one cycle of descriptors, even for long rotations.
        for period in range(2, len(recent) + 1):
            if window != recent[-period]:
                self._matches[period] = 0
            elif self._matches[period] < period:
                self._matches[period] += 1
        recent.append(window)
        if len(recent) > self._max_period:
            recent.pop(0)
        if len(self._pattern) <= 1 and recent.count(window) != len(recent):
            for period in range(2, len(recent) + 1):
                if self._matches[period] == period and any(item != window for item in recent[-period:]):
                    self._restart(tuple(recent[-period:]))
                    return None
        if not self._pattern:
            self._pattern = (window,)
        elif self._pattern[self._position] != window:
            self._restart()
            return None

        self.masked_batches += int(self.masked)
        self._cycle_ns += finished - self._start
        self._cycle_steps += length
        self._position += 1
        if self._position < len(self._pattern):
            return None
        # Weight each submitted step equally and exclude application time
        # between waits. One route covers every window in this measurement.
        cost = self._cycle_ns / self._cycle_steps
        self._position = self._cycle_ns = self._cycle_steps = 0
        return cost

    def _decide(self, conditional, masked, selected):
        super()._decide(conditional, masked, selected)
        self._remaining //= len(self._pattern)

    def _expire(self):
        self._restart(self._pattern)
