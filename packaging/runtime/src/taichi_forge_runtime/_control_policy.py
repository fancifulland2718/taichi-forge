"""Per-binding comparison of two already supported CUDA control schedules."""

import threading
import weakref


class ControlPolicy:
    """Learn only from consecutive submissions ending in an explicit wait.

    The first four comparable batches establish the baseline. The first
    alternative batch pays capture cost but cannot represent steady replay.
    Interleave a second baseline window before deciding. No ticket, binding
    or device allocation is retained by the measurements.
    """

    # False uses the combined conditional region, True the native masked WHILE.
    _mixed_snapshots = False
    _match_consumer_positions = False
    _order = (False,) * 4 + (True,) * 4 + (False,) * 2 + (True,) * 2

    def __init__(self, *, dense_snapshots=False):
        self._dense_snapshots = dense_snapshots
        self._lock = threading.Lock()
        self._serial = 0
        self._binding = None
        self.disabled = False
        self.shared_prepared = False
        self.decisions = 0
        self.masked_batches = 0
        self._reset()

    def _reset(self):
        self._length = 0
        self._shape = None
        if self._match_consumer_positions:
            self._consumers = []
        self._samples = []
        self._remaining = 0
        self._slow = 0
        self._short_ns = self._short_steps = self._short_captures = 0
        self.selected = False
        self.masked = False
        self.costs = ()

    @property
    def active(self):
        # Only begin() for an admitted submission installs this weak reference.
        # Explicitly pinned, instrumented and dictionary calls interrupt first.
        return self._binding is not None

    def interrupt(self, *, disable=False):
        with self._lock:
            self._serial += 1
            self._binding = None
            self.disabled |= disable
            self._reset()

    def begin(self, binding, mode, now):
        with self._lock:
            self._serial += 1
            if (self._binding is None or self._binding() is not binding
                    or (not self._match_consumer_positions and self._mode != mode)):
                self._reset()
                self._binding = weakref.ref(binding)
                self._mode = mode
            if self._length and now - self._published > 1_000_000:
                self._reset()
            # Observed JIT windows may alternate display, exact and idle
            # submissions. Track ownership independently of successful
            # capture bits. Never train on a suffix after a mid-batch change.
            changed = False
            if self._match_consumer_positions and self._length < 128:
                if self._shape is not None and self._length < self._shape[0]:
                    changed = self._consumers[self._length] != mode
                    if changed and not self._length:
                        self._reset()
                        changed = False
                if self._shape is None:
                    self._consumers.append(mode)
            if self._length == 0:
                self._start = now
                self._captures = 0
                self.masked = self.selected if self._remaining else self._order[len(self._samples)]
            self._length += 1
            if changed or self._length > 128 or (self._shape and self._length > self._shape[0]):
                # A changed wait cadence cannot extend a trial indefinitely.
                self.masked = False
                self._shape = None
                self._samples.clear()
                self._remaining = 0
                self._length = 129
            return self._serial

    def published(self, serial, capture, now):
        with self._lock:
            if serial != self._serial:
                return None
            self._published = now
            if capture and self._length <= 128:
                self._captures |= 1 << (self._length - 1)
            return self, serial

    def waited(self, serial, entered, finished):
        with self._lock:
            if serial != self._serial or not self._length:
                return
            length = self._length
            self._length = 0
            short = self._dense_snapshots and length < 4 and (
                self._mixed_snapshots or self._captures == (1 << length) - 1
            )
            if ((not short and not 4 <= length <= 128) or entered - self._published > 1_000_000
                    or (self._shape is not None and self._shape[0] != length)):
                self._reset()
                return
            elapsed = finished - self._start
            if short:
                # Keep one schedule for a complete sequence of short waits.
                # Match capture positions, not just their number. Compare
                # only submit-to-wait time, never gaps between consumers.
                if self._shape is None:
                    self._shape = length, None
                expected = self._shape[1]
                mask = (1 << length) - 1
                if expected is not None and ((expected >> self._short_steps) & mask) != self._captures:
                    self._reset()
                    return
                self._short_captures |= self._captures << self._short_steps
                self._short_ns += elapsed
                self._short_steps += length
                self.masked_batches += int(self.masked)
                if self._short_steps < 16:
                    return
                self._shape = length, self._short_captures
                cost = self._short_ns / self._short_steps
                self._short_ns = self._short_steps = self._short_captures = 0
            else:
                shape = length, self._captures
                if self._shape is not None and self._shape != shape:
                    self._reset()
                    return
                self._shape = shape
                self.masked_batches += int(self.masked)
                cost = elapsed / length
            if self._remaining:
                self._remaining -= 1
                self._slow = self._slow + 1 if cost > 1.35 * self.costs[int(self.selected)] else 0
                if self._slow >= 3:
                    self._reset()
                elif not self._remaining:
                    self._expire()
                return
            self._samples.append(cost)
            if len(self._samples) < len(self._order):
                self._early_decision()
                return
            # Both schedules have six samples. Drop first use and require
            # four of five masked costs to beat the conditional median.
            a, b = self._ordered_costs()
            self._decide(a[2], b[2], b[-2] < 0.90 * a[2])

    def _ordered_costs(self, *, skip=1):
        return tuple(sorted([v for v, flag in zip(self._samples, self._order) if flag == choice][skip:])
                     for choice in (False, True))

    def _decide(self, conditional, masked, selected):
        self.costs = conditional, masked
        self.selected = selected
        self.decisions += 1
        self._remaining = 48

    def _expire(self):
        self._reset()

    def _early_decision(self):
        pass


class _GuardedControlPolicy(ControlPolicy):
    """Compare two prepared schedules sharing the same iteration entry."""

    # Balance the first four measurements in both cold and warm windows.
    _mixed_snapshots = True
    _order = (False, True, True, False, True, False, False, True, False, True, True, False)

    def _reset(self):
        super()._reset()
        self._review = False

    def _expire(self):
        # The binding, cadence and both recordings are still warm. Sample
        # both again without forgetting the shape or paying another warmup.
        self._samples.clear()
        self._slow = 0
        self._review = True

    def _early_decision(self):
        if self._review and len(self._samples) == 4:
            self._review = False
            a, b = self._ordered_costs(skip=0)
            # Renew a clear winner only. A reversal, noise or marginal
            # difference needs more evidence from these same submissions.
            if ((self.selected and b[-1] < 0.8 * a[0])
                    or (not self.selected and a[-1] < 0.8 * b[0])):
                self._decide(sum(a) / 2, sum(b) / 2, self.selected)
        elif len(self._samples) == 8:
            a, b = self._ordered_costs()
            if b[-1] < 0.8 * a[0] or a[-1] < 0.8 * b[0]:
                self._decide(a[1], b[1], b[-1] < a[0])
