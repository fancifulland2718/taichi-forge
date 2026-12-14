"""One completed publication of scalar or vector field columns, read on the host."""

import argparse
from operator import index
from time import perf_counter
from weakref import ref

import numpy as np
import taichi_forge as ti
from taichi_forge.lang import impl


def _scalar(field, shape):
    return (
        isinstance(field, ti.Field)
        and field.shape == shape
        and field.dtype == ti.i32
        and not hasattr(field, "n")
    )


@ti.data_oriented
class Snapshot:
    """One ordered writer, immutable during read (including retries).

    Columns are (field, first_row) pairs. Source IDs remain local to
    the mask slice. The caller owns world selection and publication time.
    """

    def __init__(self, mask, start, size, count, order, columns, *, limit):
        start, size, limit = map(index, (start, size, limit))
        if (
            not 0 < limit <= size
            or start < 0
            or not isinstance(mask, ti.Field)
            or len(mask.shape) != 1
            or start + size > min(mask.shape[0], 2**31 - 1)
            or not _scalar(mask, mask.shape)
            or not _scalar(count, ())
            or not _scalar(order, (size,))
        ):
            raise ValueError("invalid mask slice or active list")
        self.mask, self.start, self.size = mask, start, size
        self.count, self.order = count, order
        self.layout = []
        self.fields = []
        self.starts = []
        for field, base in columns:
            base = index(base)
            if (
                not isinstance(field, ti.Field)
                or field.dtype not in (ti.i32, ti.f32)
                or len(field.shape) != 1
                or base < 0
                or base + size > min(field.shape[0], 2**31 - 1)
                or getattr(field, "m", 1) != 1
            ):
                raise ValueError("expected contiguous i32/f32 scalar or vector rows")
            first = 1 + len(self.fields)
            vector = hasattr(field, "n")
            parts = (
                [field.get_scalar_field(i) for i in range(field.n)]
                if vector
                else [field]
            )
            self.fields.extend(parts)
            self.starts.extend([base] * len(parts))
            self.layout.append(
                (
                    slice(first, first + len(parts)) if vector else first,
                    np.float32 if field.dtype == ti.f32 else np.int32,
                )
            )
        self.width = 1 + len(self.fields)
        if self.width < 2 or (size + 1) * self.width * 4 >= 2**31:
            raise ValueError("invalid packet size")
        self.limit = limit
        self.buffers = {}
        self.runtime = ref(impl.get_runtime())

    @ti.kernel
    def _copy(self, out: ti.types.ndarray(ti.i32, 2), sparse: ti.template()):
        # Header and tail are initialized even for empty and failed reads.
        for k in ti.static(range(self.width)):
            out[0, k] = 0
        if ti.static(sparse):
            out[0, 0] = self.count[None]
            for i in range(self.size):
                if self.mask[self.start + i] != 0:
                    ti.atomic_add(out[0, 1], 1)
        for i in range(out.shape[0] - 1):
            slot = i
            if ti.static(sparse):
                slot = -1
                if i < self.count[None]:
                    slot = self.order[i]
            if 0 <= slot < self.size:
                out[i + 1, 0] = ti.select(self.mask[self.start + slot] != 0, slot, -1)
                for k in ti.static(range(len(self.fields))):
                    a = self.fields[k][self.starts[k] + slot]
                    if ti.static(self.fields[k].dtype == ti.f32):
                        out[i + 1, k + 1] = ti.bit_cast(a, ti.i32)
                    else:
                        out[i + 1, k + 1] = a
            else:
                out[i + 1, 0] = -1
                for k in ti.static(range(self.width - 1)):
                    out[i + 1, k + 1] = 0

    def _packet(self, n, sparse):
        # Reuse only one prefix size and the two fixed allocations.
        key = n if n in (self.size, self.limit) else -1
        if key not in self.buffers or self.buffers[key].shape[0] != n + 1:
            self.buffers[key] = ti.ndarray(ti.i32, shape=(n + 1, self.width))
        buf = self.buffers[key]
        self._copy(buf, sparse)
        return buf.to_numpy()

    def read(self, method="full"):
        """Return sorted local slots, columns, fallback reason and host payload bytes."""
        if self.runtime() is not impl.get_runtime():
            raise RuntimeError("retired publication, rebuild the reader")
        reason = None
        size = 0
        if method not in ("full", "bounded", "prefix"):
            raise ValueError("unknown read method")
        if method != "full":
            n = self.limit
            if method == "prefix":
                n = int(self.count[None])
                size += 4
            if not 0 <= n <= self.size:
                reason = "count"
            else:
                packet = self._packet(n, True)
                size += packet.nbytes
                count, active = map(int, packet[0, :2])
                if (
                    not 0 <= count <= self.size
                    or count != active
                    or (method == "prefix" and n != count)
                ):
                    reason = "count"
                elif count > n:
                    reason = "overflow"
                else:
                    rows = packet[1 : count + 1]
                    rows = rows[np.argsort(rows[:, 0])]
                    ids = rows[:, 0]
                    # With equal cardinality, distinct active members prove
                    # equality to the authoritative mask, including omissions.
                    if count and (ids[0] < 0 or np.any(ids[1:] <= ids[:-1])):
                        reason = "membership"
        if method == "full" or reason:
            packet = self._packet(self.size, False)
            size += packet.nbytes
            rows = packet[1:][packet[1:, 0] >= 0]
        return (
            rows[:, 0],
            tuple(rows[:, s].view(dtype) for s, dtype in self.layout),
            reason,
            size,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arch", choices=("cpu", "cuda", "vulkan"))
    args = parser.parse_args()
    arch = getattr(ti, args.arch)
    ti.init(arch=arch, enable_fallback=False, offline_cache=False)
    assert ti.cfg.arch == arch
    # Synthetic logical slice inside a larger table. Coordinates, vector
    # attributes and a separate integer key are all unmodified 32-bit lanes.
    size, start = 4096, 7
    mask = ti.field(ti.i32, shape=size + start)
    count = ti.field(ti.i32, shape=())
    order = ti.field(ti.i32, shape=size)
    rng = np.random.default_rng(57)
    columns = []
    for lane in range(5):
        offset = start if lane % 2 else 0
        v = ti.Vector.field(3, ti.f32, shape=size + offset)
        columns.append((v, offset))
    ids = ti.field(ti.i32, shape=size)
    columns.append((ids, 0))
    reader = Snapshot(mask, start, size, count, order, columns, limit=64)
    for v, _ in columns[:-1]:
        v.from_numpy(rng.normal(size=(v.shape[0], 3)).astype("f"))
    ids.from_numpy(np.arange(size, dtype="i") + 2**25)

    def read(method):
        if method == "columns":
            active = np.flatnonzero(mask.to_numpy()[start:])
            arrays = [x.to_numpy() for x, _ in columns]
            return (
                active,
                [a[active + base] for a, (_, base) in zip(arrays, columns)],
                None,
                4 * mask.shape[0] + sum(a.nbytes for a in arrays),
            )
        return reader.read(method)

    methods = ("columns", "full", "bounded", "prefix")
    for n in (1, 32, size):
        slots = rng.permutation(size).astype("i")
        flags = np.zeros(size + start, "i")
        flags[slots[:n] + start] = 1
        mask.from_numpy(flags)
        count[None] = n
        order.from_numpy(slots)
        ti.sync()
        stats = []
        for method in methods:
            t = perf_counter()
            key, rows, reason, payload = read(method)
            ti.sync()
            stats.append((reason, payload, round(1e3 * (perf_counter() - t), 3)))
            if method == "columns":
                reference = (key, rows)
            np.testing.assert_array_equal(key, reference[0])
            for a, b in zip(rows, reference[1]):
                np.testing.assert_array_equal(a.view("i"), b.view("i"))
        samples = np.empty((41, len(methods)))
        for j in range(len(samples)):
            for i in np.roll(np.arange(len(methods)), j % len(methods)):
                ti.sync()
                t = perf_counter()
                read(methods[i])
                ti.sync()
                samples[j, i] = 1e3 * (perf_counter() - t)
        for i, method in enumerate(methods):
            print(
                arch,
                n,
                method,
                "fallback/bytes/first ms",
                stats[i],
                "warm ms p50/p99",
                np.percentile(samples[:, i], [50, 99]),
            )


if __name__ == "__main__":
    main()
