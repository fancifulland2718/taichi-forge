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
    _min_batch = 4

    def _reset(self):
        self._recent = []
        self._matches = bytearray(self._max_period + 1)
        self._restart()

    def _restart(self, pattern=()):
        # Discard route evidence on a cadence change. Keep only the last
        # few completed descriptions to recognize a new recurring sequence.
        super()._reset()
        self._consumers = bytearray()
        self._set_pattern(pattern)
        self._position = self._cycle_ns = self._cycle_steps = 0

    def _set_pattern(self, pattern):
        self._pattern = pattern
        self._sample = pattern

    def _begin_step(self, mode, now):
        # Store a byte per submission, not caller-provided mode objects.
        owner = _CONSUMER_IDS[mode]
        if self._pattern:
            expected = self._sample[self._position][0]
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
        if not self._min_batch <= length <= 128 or entered - self._published > 1_000_000:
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
            self._set_pattern((window,))
        elif self._sample[self._position] != window:
            self._restart()
            return None

        self.masked_batches += int(self.masked)
        self._cycle_ns += finished - self._start
        self._cycle_steps += length
        self._position += 1
        if self._position < len(self._sample):
            return None
        # Weight each submitted step equally and exclude application time
        # between waits. One route covers every window in this measurement.
        cost = self._cycle_ns / self._cycle_steps
        self._position = self._cycle_ns = self._cycle_steps = 0
        return cost

    def _decide(self, conditional, masked, selected):
        super()._decide(conditional, masked, selected)
        self._remaining //= len(self._sample)

    def _expire(self):
        self._restart(self._pattern)


class _RotatingChoicePolicy(_ObservedControlPolicy):
    """Bound trial cost when one sample spans several waited batches."""

    # After the first use of each recording, compare M C C M. A warm
    # review uses C M M C. Both sample early and late in the comparison
    # and both see each parity of a workload alternating across cycles.
    _balanced = (False, True, True, False, False, True) * 2

    _min_batch = 1

    def _set_pattern(self, pattern):
        super()._set_pattern(pattern)
        # Short waits often feed an immediate reader. Measure whole repeats
        # spanning at least four real waits, keeping the original period for
        # cadence matching. Do not time application work between waits.
        period = len(pattern)
        if period and any(len(owners) < 4 for owners, _ in pattern):
            self._sample = pattern * ((4 + period - 1) // period)
        self._order = self._balanced if len(self._sample) > 1 else ControlPolicy._order
        self._review = False

    def _decide(self, conditional, masked, selected):
        if len(self._sample) > 1 and len(self._samples) == len(self._balanced):
            # After first use, the balanced order gives one route three
            # even and two odd cycles, and the other the reverse. If the
            # two cost ranges are disjoint, pooled medians can compare a
            # long cycle on one route with a short cycle on the other.
            phases = (self._samples[2::2], self._samples[3::2])
            if max(phases[0]) < min(phases[1]) or max(phases[1]) < min(phases[0]):
                selected = True
                for parity, costs in enumerate(phases):
                    order = self._balanced[2 + parity :: 2]
                    slowest_masked = max(t for t, flag in zip(costs, order) if flag)
                    fastest_conditional = min(t for t, flag in zip(costs, order) if not flag)
                    if slowest_masked >= 0.90 * fastest_conditional:
                        selected = False
                        break
        super()._decide(conditional, masked, selected)

    def _expire(self):
        if len(self._sample) <= 1:
            return super()._expire()
        # The same binding, consumer positions and capture masks are still
        # required. Re-measure both routes before renewing the previous winner.
        self._samples.clear()
        self._slow = 0
        self._review = True

    def _early_decision(self):
        if len(self._sample) <= 1 or len(self._samples) != (4 if self._review else 6):
            return
        conditional, masked = self._ordered_costs(skip=0 if self._review else 1)
        # At least four real waits per route. Require the slower winning
        # cycle to beat even the faster losing cycle by more than 20%.
        # Noise and reversals keep the full twelve-cycle comparison.
        if masked[-1] < 0.8 * conditional[0]:
            selected = True
        elif conditional[-1] < 0.8 * masked[0]:
            selected = False
        else:
            return
        if not self._review or self.selected == selected:
            self._decide(sum(conditional) / 2, sum(masked) / 2, selected)
