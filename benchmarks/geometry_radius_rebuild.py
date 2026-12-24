"""Paired directory rebuild cost on identical moving neighborhoods."""

import argparse
from time import perf_counter

import numpy as np
import taichi_forge as ti

from benchmarks.geometry_radius_direct import open_ball
from benchmarks.geometry_radius_motion import motion
from benchmarks.geometry_radius_rows import OrderedRows, reference, sum_differences, sum_values


def crossing_motion(shape=(8, 8, 16)):
    """Move a few centers across x = 0 while their nearest endpoint switches."""
    frames, _ = motion(shape, same_cell=True)
    n = len(frames[0])
    rng = np.random.default_rng(613)
    order = rng.permutation(n)
    groups = np.zeros(n, "i")
    sources = rng.permutation(n).astype("i") - n // 2
    weights = rng.standard_normal(n).astype("f")
    weights[::7] *= 2**20

    # Each independent group has a moving center and two fixed endpoints.
    # Reuse the same three source IDs across groups. With open radius one,
    # distances 63/64 and 65/64 give one edge in each direction.
    count = max(1, n // 128)
    stop = 3 * count
    groups[:stop] = np.repeat(-1 - np.arange(count), 3)
    sources[:stop] = np.tile([43, 13, -9], count)
    for t, x in enumerate(frames):
        x[:stop] = 0
        x[:stop, 0] = np.tile([(1 if t % 2 else -1) / 64, -1, 1], count)
    movers = np.flatnonzero((order < stop) & (order % 3 == 0))
    return [x[order] for x in frames], groups[order], sources[order], weights[order], movers


class _CountedDirectory(ti.geometry.RadiusIndex):
    """Count actual installations without changing move's rebuild decision."""

    installs = 0

    def _install(self):
        super()._install()
        self.installs += 1


class Trial:
    def __init__(self, shape=(8, 8, 16)):
        frames, groups, sources, weights, movers = crossing_motion(shape)
        self.frames, self.groups, self.sources = frames, groups, sources
        self.expected = [reference(x, groups, 1, weights) for x in frames]
        self.totals = [sum(map(len, rows)) for rows, _, _ in self.expected]
        self.crossings = []
        for t, x in enumerate(frames):
            changed = np.any(np.floor(x) != np.floor(frames[t - 1]), axis=1)
            np.testing.assert_array_equal(np.flatnonzero(changed), movers)
            self.crossings.append(int(changed.sum()))
            for i in movers:
                js = self.expected[t][0][i]
                assert sources[i] == 43 and len(js) == 1 and groups[js[0]] == groups[i]
                assert sources[js[0]] == (-9 if t % 2 else 13)

        n = len(groups)
        self.m = _CountedDirectory(n, 3, 1)
        self.m.rebuild(frames[-1], groups, sources)
        self.current = ti.Vector.field(3, ti.f32, shape=n)
        self.rows = OrderedRows(self.m, open_ball)
        self.ids = ti.ndarray(ti.i32, shape=max(self.totals))
        self.values = ti.ndarray(ti.f32, shape=n)
        self.values.from_numpy(weights)
        # Retain both consumer outputs per frame for verification outside
        # timing. There is only one device neighbor array for the cycle.
        self.outputs = [(ti.ndarray(ti.f32, shape=n), ti.ndarray(ti.f32, shape=n)) for _ in frames]

    def update(self, x, extra):
        self.current.from_numpy(x)
        self.m.move(self.current)
        if extra:
            # A benchmark-only repeat on a successfully updated directory.
            # Always pay for the first, necessary installation in both arms.
            self.m._install()

    def consume(self, t, *, audit=False, capacity=None):
        sums, differences = self.outputs[t]
        snapshot = []

        def launch():
            sum_values(self.rows, self.ids, self.values, sums)
            sum_differences(self.rows, self.ids, sums, differences)
            if audit:
                snapshot.extend((self.rows._ranges.to_numpy(), self.ids.to_numpy()))

        total = self.rows.run(self.ids, launch, capacity=capacity)
        if audit:
            spans, data = snapshot
            np.testing.assert_array_equal(self.m.group.to_numpy(), self.groups)
            np.testing.assert_array_equal(self.m.source.to_numpy(), self.sources)
            np.testing.assert_array_equal(self.m.cell.to_numpy(), np.floor(self.frames[t]))
            for i, (lo, hi) in enumerate(spans):
                want = self.expected[t][0][i]
                np.testing.assert_array_equal(data[lo:hi], want, err_msg=f"frame {t}, row {i}")
        return total

    def verify_outputs(self, t):
        for result, want in zip(self.outputs[t], self.expected[t][1:]):
            np.testing.assert_array_equal(result.to_numpy(), want, err_msg=f"frame {t}")

    def cycle(self, extra, *, audit=False):
        counts = []
        start_count = self.m.installs
        ti.sync()
        start = perf_counter()
        for t, x in enumerate(self.frames):
            self.update(x, extra)
            counts.append(self.consume(t, audit=audit))
        ti.sync()
        elapsed = 1000 * (perf_counter() - start) / len(self.frames)
        assert self.m.installs - start_count == sum(c > 0 for c in self.crossings) + int(extra) * len(counts)
        assert counts == self.totals
        for t in range(len(counts)):
            self.verify_outputs(t)
        return elapsed


def measure(reps):
    trial = Trial()
    for extra in (False, True):
        trial.cycle(extra, audit=True)
    samples = np.empty((reps, 2))
    for i in range(reps):
        for extra in ((True, False) if i % 2 else (False, True)):
            samples[i, int(extra)] = trial.cycle(extra)
    normal, repeated = samples.T
    delta = repeated - normal
    share = 100 * delta / normal
    frames = len(trial.frames)
    print("points", trial.m.n, "frames", frames, "crossing rows/frame", min(trial.crossings), max(trial.crossings))
    print("edges/frame", min(trial.totals), max(trial.totals))
    print("required installs", sum(c > 0 for c in trial.crossings), "extra installs", frames)
    for label, values in (("normal", normal), ("repeat", repeated), ("paired delta", delta)):
        print(label, "ms/frame p10 p50 p90", np.percentile(values, [10, 50, 90]).round(4))
    print("paired delta / normal % p10 p50 p90", np.percentile(share, [10, 50, 90]).round(2))
    print("median share % AB BA", np.median(share[::2]).round(2), np.median(share[1::2]).round(2))
    print("delta > half of normal", np.sum(share > 50), "of", reps)


if __name__ == "__main__":
    from benchmarks.geometry_ray_precision import identity

    parser = argparse.ArgumentParser()
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    parser.add_argument("--reps", type=int, default=24)
    args = parser.parse_args()
    if args.reps < 2 or args.reps % 2:
        parser.error("use a positive even number of pairs")
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, fast_math=False, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    print(identity(arch))
    measure(args.reps)
