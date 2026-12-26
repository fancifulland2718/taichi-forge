"""Select two records per segment and sum their original tags on device."""

import argparse
from contextlib import closing
from math import nan

import numpy as np
import taichi_forge as ti
from taichi_forge.examples.graph.expand_counts import append_records


@ti.kernel
def gather_tags(
    indices: ti.types.ndarray(ti.i32, 1),
    state: ti.types.ndarray(ti.i32, 1),
    tags: ti.types.ndarray(ti.i32, 1),
    selected_tags: ti.types.ndarray(ti.i32, 1),
):
    for i in range(4):
        if i < ti.device_extent_count(state):
            selected_tags[i] = tags[indices[i]]
        else:
            selected_tags[i] = -1


def build_graph(largest=False):
    builder = ti.graph.GraphBuilder()
    fixed, records = append_records(builder)
    selected = ti.DeviceExtent(4)
    fixed.update(
        scores=ti.ndarray(ti.f32, 13),
        indices=ti.ndarray(ti.i32, 4),
        selected_groups=ti.ndarray(ti.i32, 5),
        selected=selected.state,
        selection_status=ti.ndarray(ti.i32, 1),
        selected_tags=ti.ndarray(ti.i32, 4),
        prefix=ti.ndarray(ti.i32, 4),
        sums=ti.ndarray(ti.i32, 4),
        scan_status=ti.ndarray(ti.i32, 1),
    )
    builder.device_segmented_topk(
        fixed["scores"],
        fixed["record_groups"],
        fixed["indices"],
        fixed["selected_groups"],
        selected,
        fixed["selection_status"],
        extent=records,
        k=2,
        largest=largest,
    )
    builder.dispatch(gather_tags, fixed["indices"], selected.state, fixed["tags"], fixed["selected_tags"])
    builder.device_segmented_scan(
        fixed["selected_tags"],
        fixed["selected_groups"],
        fixed["prefix"],
        fixed["sums"],
        fixed["scan_status"],
        extent=selected,
    )
    return builder.compile(), fixed


def run(archive=None, *, largest=False):
    graph, fixed = build_graph(largest)
    size = ti.ndarray(ti.i32, 1)
    fixed["points"].from_numpy(np.array([101, 305, 208, 502, 409, 703, 812], np.int32))
    base = [3, 1, 1, 5, 2, 2, 1, nan, 4, nan, nan, nan, nan]
    changed = [nan, 2, nan, -0.0, 0.0, nan, nan, nan, nan, float("inf"), nan, nan, nan]
    frames = []
    with closing(graph):
        if archive:
            module = ti.aot.Module()
            module.add_execution_plan("select_records", graph, source_bindings=fixed)
            module.archive(str(archive))
        bound = graph.bind(dict(size=size))
        for name, n, first, scores in (
            ("full", 7, 3, base),
            ("changed", 7, 3, changed),
            ("short", 4, 2, base),
            ("empty", 0, 3, base),
            ("too_many", 7, 3, base[:-1] + [7]),
            ("upstream", 7, 4, base),
            ("recovered", 7, 3, base),
        ):
            size.from_numpy(np.array([n], np.int32))
            fixed["requests"].from_numpy(np.array([first, 1, 3, 4, 2, 9, 9], np.int32))
            fixed["scores"].from_numpy(np.array(scores, np.float32))
            graph.submit(bound).wait()
            data = {
                key: fixed[key].to_numpy().tolist()
                for key in (
                    "records",
                    "record_groups",
                    "status",
                    "indices",
                    "selected_groups",
                    "selected",
                    "selection_status",
                    "selected_tags",
                    "prefix",
                    "sums",
                    "scan_status",
                )
            }
            frames.append((name, data, tuple(s.last_path for s in graph.execution_stats().segments)))
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("cpu", "cuda", "vulkan"), default="cpu")
    parser.add_argument("--archive")
    parser.add_argument("--largest", action="store_true")
    args = parser.parse_args()
    ti.init(arch=getattr(ti, args.arch), enable_fallback=False)
    for name, data, _ in run(args.archive, largest=args.largest):
        count = data["selected"][0]
        print(
            name,
            "status",
            data["selection_status"][0],
            "indices",
            data["indices"][:count],
            "groups",
            data["selected_groups"],
            "tags",
            data["selected_tags"][:count],
            "sums",
            data["sums"],
        )


if __name__ == "__main__":
    main()
