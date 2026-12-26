"""Select two records per group and move history by full ID on each successful frame."""

import argparse
from contextlib import closing, nullcontext

import numpy as np
import taichi_forge as ti


@ti.kernel
def migrate(
    ids: ti.types.ndarray(ti.u64, 1),
    scores: ti.types.ndarray(ti.f64, 1),
    offsets: ti.types.ndarray(ti.i32, 1),
    state: ti.types.ndarray(ti.i32, 1),
    lookup: ti.types.ndarray(ti.i32, 1),
    status: ti.types.ndarray(ti.i32, 1),
    previous_ids: ti.types.ndarray(ti.u64, 1),
    previous_offsets: ti.types.ndarray(ti.i32, 1),
    previous: ti.types.ndarray(ti.i32, 1),
    history: ti.types.ndarray(ti.f64, 1),
):
    # An upstream error poisons the next extent, so match fails too.
    for writer in range(1):
        if status[0] == 0:
            n = ti.device_extent_count(state)
            # Finish all reads of the old snapshot before saving a permutation.
            updated = ti.Vector.zero(ti.f64, 4)
            for i in ti.static(range(4)):
                if i < n:
                    old = lookup[i]
                    seed = ti.cast(100 * (i + 1), ti.f64)
                    if old >= 0:
                        seed = history[old]
                    updated[i] = seed + scores[i]
            for i in ti.static(range(4)):
                history[i] = updated[i]
                previous_ids[i] = ids[i]
            for g in range(3):
                previous_offsets[g] = offsets[g]
            ti.device_extent_publish(previous, 4, n)


def buffers():
    extents = {k: ti.DeviceExtent(n) for k, n in dict(source=8, merged=5, selected=4, current=4, previous=4).items()}
    a = {k: e.state for k, e in extents.items()}
    metadata = dict(
        offsets=3, ends=3, counts=5, inverse=8, merge_status=1, indices=4, selected_ends=3, select_status=1,
        gather_status=1, previous_offsets=3, lookup=4, reverse=4, match_status=1,
    )
    a.update({k: ti.ndarray(ti.i32, n) for k, n in metadata.items()})
    for name, n in dict(ids=8, unique=5, current_ids=4, previous_ids=4).items():
        a[name] = ti.ndarray(ti.u64, n)
    for name, n in dict(values=8, sums=5, scores=4, history=4).items():
        a[name] = ti.ndarray(ti.f64, n)
    for name in ("previous", "previous_offsets", "previous_ids", "history"):
        a[name].fill(0)
    return a, extents


def apply(a, extents, builder=None):
    ops = ti.algorithms if builder is None else builder
    ops.device_segmented_coalesce(
        a["ids"], a["offsets"], a["values"], a["unique"], a["ends"], a["counts"], a["sums"],
        a["inverse"], a["merge_status"], extent=extents["source"], output_extent=extents["merged"],
    )
    ops.device_segmented_topk(
        a["sums"], a["ends"], a["indices"], a["selected_ends"], extents["selected"], a["select_status"],
        extent=extents["merged"], k=2, largest=True,
    )
    ops.device_gather(
        (a["unique"], a["sums"]), a["indices"], (a["current_ids"], a["scores"]), extents["current"],
        a["gather_status"], source_extent=extents["merged"], index_extent=extents["selected"],
    )
    ops.device_segmented_match(
        a["previous_ids"], a["previous_offsets"], a["current_ids"], a["selected_ends"],
        a["lookup"], a["reverse"], a["match_status"],
        previous_extent=extents["previous"], current_extent=extents["current"],
    )
    args = (
        a["current_ids"], a["scores"], a["selected_ends"], a["current"], a["lookup"], a["match_status"],
        a["previous_ids"], a["previous_offsets"], a["previous"], a["history"],
    )
    if builder is None:
        migrate(*args)
    else:
        builder.dispatch(migrate, *args)


def build_graph(a, extents):
    builder = ti.graph.GraphBuilder()
    apply(a, extents, builder)
    return builder.compile()


def export(graph, a, path):
    caps = ["spirv_has_float64", "spirv_has_int64"] if ti.cfg.arch == ti.vulkan else []
    module = ti.aot.Module(caps=caps)
    module.add_execution_plan("records", graph, source_bindings=a)
    module.archive(str(path))


def frames():
    a, b, c, delta = 5, 2**32 + 5, 2**64 - 1, 2**-33
    yield dict(
        source=[5, 0], offsets=[0, 4, 5], ids=[c, a, b, a, a, 0, 0, 0],
        values=[1, 1, 1 + delta, delta, 3, 0, 0, 0],
    )
    yield dict(
        source=[4, 0], offsets=[0, 3, 4], ids=[b, c, a, a, 0, 0, 0, 0],
        values=[1 + 2 * delta, 1, 1 + delta, 2, 0, 0, 0, 0],
    )


def upload(a, data):
    types = {ti.i32: np.int32, ti.u64: np.uint64, ti.f64: np.float64}
    for name, values in data.items():
        a[name].from_numpy(np.asarray(values, types[a[name].dtype]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.eager and args.archive:
        parser.error("Select graph execution to export the example")
    ti.init(arch=getattr(ti, args.arch), default_fp=ti.f32, fast_math=False, enable_fallback=False)
    a, extents = buffers()
    with nullcontext() if args.eager else closing(build_graph(a, extents)) as graph:
        if args.archive:
            export(graph, a, args.archive)
        if graph is not None:
            bound = graph.bind({})
        for data in frames():
            upload(a, data)
            if graph is None:
                apply(a, extents)
                ti.sync()
            else:
                graph.submit(bound).wait()
            for key in ("match_status", "current_ids", "lookup", "history"):
                print(key, a[key].to_numpy().tolist())


if __name__ == "__main__":
    main()
