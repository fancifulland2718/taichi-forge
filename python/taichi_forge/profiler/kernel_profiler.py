from contextlib import contextmanager
from dataclasses import dataclass
from typing import Optional
import warnings

from taichi_forge._lib import core as _ti_core
from taichi_forge.lang import impl
from taichi_forge.profiler.kernel_metrics import default_cupti_metrics

_CUDA_GRAPH_RECORD = "__cuda_graph_replay__"


@dataclass(frozen=True)
class KernelProfilerCoverage:
    """Coverage of this Program's submissions since the last profiler clear.

    ``complete`` describes individual task timing. ``total_time_complete``
    also admits disjoint whole-Graph event intervals. Graph intervals include
    all nodes and scheduling within the replay, not host preparation time.
    """

    backend: str
    toolkit: str
    status: str
    complete: bool
    reasons: tuple[str, ...]
    recorded_tasks: int
    backend_graph_launches: Optional[int]
    native_submissions: Optional[int]
    recorded_graphs: int = 0
    graph_time_seconds: float = 0.0
    total_time_complete: bool = False
    sample_every: int = 1
    program_domain: Optional[int] = None
    sampling_opportunities: Optional[int] = None
    kernel_submissions: Optional[int] = None
    graph_submissions: Optional[int] = None
    failed_submissions: Optional[int] = None


class StatisticalResult:
    """Statistical result of records.

    Profiling records with the same kernel name will be counted in a ``StatisticalResult`` instance via function ``insert_record(time)``.
    Currently, only the kernel elapsed time is counted, other statistics related to the kernel will be added in the feature.
    """

    def __init__(self, name):
        self.name = name
        self.counter = 0
        self.min_time = 0.0
        self.max_time = 0.0
        self.total_time = 0.0

    def __lt__(self, other):
        # For sorted()
        return self.total_time < other.total_time

    def insert_record(self, time):
        """Insert records with the same kernel name.

        Currently, only the kernel elapsed time is counted.
        """
        if self.counter == 0:
            self.min_time = time
            self.max_time = time
        self.counter += 1
        self.total_time += time
        self.min_time = min(self.min_time, time)
        self.max_time = max(self.max_time, time)


class KernelProfiler:
    """Kernel profiler of Taichi.

    Kernel profiler acquires kernel profiling records from backend, counts records in Python scope,
    and prints the results to the console by :func:`~taichi_forge.profiler.kernel_profiler.KernelProfiler.print_info`.

    ``KernelProfiler`` now support detailed low-level performance metrics (such as memory bandwidth consumption) in its advanced mode.
    This mode is only available for the CUDA backend with CUPTI toolkit, i.e. you need ``ti.init(kernel_profiler=True, arch=ti.cuda)``.

    Note:
        For details about using CUPTI in Taichi, please visit https://docs.taichi-lang.org/docs/profiler#advanced-mode.
    """

    def __init__(self):
        self._profiling_mode = False
        self._profiling_toolkit = "default"
        self._metric_list = [default_cupti_metrics]
        self._total_time_ms = 0.0
        self._traced_records = []
        self._statistical_results = {}
        self._coverage_baseline = None
        self._coverage_warnings = set()

    # public methods

    def set_kernel_profiler_mode(self, mode=False):
        """Turn on or off :class:`~taichi_forge.profiler.kernel_profiler.KernelProfiler`."""
        if type(mode) is bool:
            self._profiling_mode = mode
            self._profiling_toolkit = "default"
            self._clear_frontend()
            self._coverage_baseline = None
            self._coverage_warnings.clear()
        else:
            raise TypeError(f"Arg `mode` must be of type boolean. Type {type(mode)} is not supported.")

    def get_kernel_profiler_mode(self):
        """Get status of :class:`~taichi_forge.profiler.kernel_profiler.KernelProfiler`."""
        return self._profiling_mode

    def set_toolkit(self, toolkit_name="default"):
        if self._check_not_turned_on_with_warning_message():
            return False
        status = impl.get_runtime().prog.set_kernel_profiler_toolkit(toolkit_name)
        if status is True:
            self._profiling_toolkit = toolkit_name
        else:
            _ti_core.warn(
                f"Failed to set kernel profiler toolkit ({toolkit_name}) , keep using ({self._profiling_toolkit})."
            )
        return status

    def get_total_time(self):
        """Get elapsed time of all kernels recorded in KernelProfiler.

        Returns:
            time (float): total time in second.
        """
        if self._check_not_turned_on_with_warning_message():
            return 0.0
        self._update_records()  # kernel records
        self._count_statistics()  # _total_time_ms is counted here
        self._warn_incomplete_coverage(total_only=True)
        return self._total_time_ms / 1000  # ms to s

    def get_coverage(self):
        """Return coverage without treating missing event records as timings."""
        if not self._profiling_mode or impl.get_runtime().prog is None:
            return KernelProfilerCoverage(
                _ti_core.arch_name(impl.current_cfg().arch) if impl.get_runtime().prog is not None else "",
                self._profiling_toolkit,
                "disabled",
                False,
                ("kernel_profiler_disabled",),
                0,
                None,
                None,
            )
        self._update_records()
        return self._coverage()

    def _coverage_snapshot(self):
        snapshot = getattr(impl.get_runtime().prog, "_runtime_statistics_snapshot", None)
        if snapshot is None:
            return None
        raw = snapshot()
        submission = raw["submission"]
        return (
            raw["program_domain"],
            int(submission["backend_graph_launches"]),
            int(submission["native_submissions"]),
            int(submission["kernel_submissions"]),
            int(submission["graph_submissions"]),
            int(submission["failed_submissions"]),
        )

    def _coverage(self):
        backend = _ti_core.arch_name(impl.current_cfg().arch)
        snapshot = self._coverage_snapshot()
        recorded = len(self._traced_records)
        graph_records = tuple(record for record in self._traced_records if record.name == _CUDA_GRAPH_RECORD)
        recorded_graphs = len(graph_records)
        graph_time_seconds = sum(record.kernel_time for record in graph_records) / 1000
        if snapshot is None:
            return KernelProfilerCoverage(
                backend,
                self._profiling_toolkit,
                "unknown",
                False,
                ("runtime_submission_statistics_unavailable",),
                recorded - recorded_graphs,
                None,
                None,
                recorded_graphs,
                graph_time_seconds,
            )
        baseline = self._coverage_baseline
        if baseline is None or baseline[0] != snapshot[0]:
            baseline = (snapshot[0], 0, 0, 0, 0, 0)
        graph_launches = snapshot[1] - baseline[1]
        native_submissions = snapshot[2] - baseline[2]
        config = getattr(impl.get_runtime().prog, "_kernel_profiler_config", dict)()
        stride = config.get("sample_every", 1)
        available = config.get("timing_available", True)
        opportunities = config.get("sampling_opportunities") if available and backend in (
            "x64", "arm64", "cuda", "vulkan"
        ) else None
        kernels, graphs, failed = (snapshot[i] - baseline[i] for i in (3, 4, 5))
        reasons = []
        if failed:
            reasons.append("submission_failed")
        if not available:
            reasons.append("timestamp_unavailable")
        elif stride > 1:
            reasons.append("periodic_sampling")
        if graph_launches or recorded_graphs:
            reasons.append(
                "cuda_graph_node_timing_unavailable" if backend == "cuda" else "backend_graph_timing_not_qualified"
            )
            if backend == "cuda" and stride == 1 and recorded_graphs != graph_launches:
                reasons.append("cuda_graph_aggregate_timing_incomplete")
        if native_submissions:
            reasons.append("native_submission_timing_not_qualified")
        missing = available and stride == 1 and (
            (opportunities is not None and opportunities > recorded)
            or (not recorded and bool(kernels or graphs) and not native_submissions and not graph_launches)
        )
        if missing:
            reasons.append("missing_intervals")
        status = "complete" if not reasons else ("partial" if recorded else "unsupported")
        return KernelProfilerCoverage(
            backend,
            self._profiling_toolkit,
            status,
            not reasons,
            tuple(reasons),
            recorded - recorded_graphs,
            graph_launches,
            native_submissions,
            recorded_graphs,
            graph_time_seconds,
            available and stride == 1 and not (native_submissions or missing or failed) and (
                not graph_launches and not recorded_graphs
                or backend == "cuda" and recorded_graphs == graph_launches
            ),
            stride,
            snapshot[0],
            opportunities,
            kernels,
            graphs,
            failed,
        )

    def _warn_incomplete_coverage(self, *, total_only=False):
        coverage = self._coverage()
        if total_only and coverage.total_time_complete:
            return
        if not coverage.complete and coverage.reasons not in self._coverage_warnings:
            warnings.warn(
                "Kernel profiler coverage is "
                + coverage.status
                + ": "
                + ", ".join(coverage.reasons)
                + ". Counts and times describe recorded tasks only; missing Graph/native "
                "records are not zero execution time. Use "
                "ti.profiler.get_kernel_profiler_coverage() to inspect coverage.",
                RuntimeWarning,
                stacklevel=4,
            )
            self._coverage_warnings.add(coverage.reasons)

    def clear_info(self):
        """Clear all records both in front-end :class:`~taichi_forge.profiler.kernel_profiler.KernelProfiler` and back-end instance ``KernelProfilerBase``.

        Note:
            The values of ``self._profiling_mode`` and ``self._metric_list`` will not be cleared.
        """
        if self._check_not_turned_on_with_warning_message():
            return None
        # sync first
        impl.get_runtime().prog.sync_kernel_profiler()
        # then clear backend & frontend info
        impl.get_runtime().prog.clear_kernel_profiler()
        self._clear_frontend()
        self._coverage_baseline = self._coverage_snapshot()
        self._coverage_warnings.clear()

        return None

    def query_info(self, name):
        """For docstring of this function, see :func:`~taichi_forge.profiler.query_kernel_profiler_info`."""
        if self._check_not_turned_on_with_warning_message():
            return None
        self._update_records()  # kernel records
        self._count_statistics()  # statistics results
        self._warn_incomplete_coverage(total_only=name == _CUDA_GRAPH_RECORD)
        # TODO : query self.StatisticalResult in python scope
        return impl.get_runtime().prog.query_kernel_profile_info(name)

    def set_metrics(self, metric_list=default_cupti_metrics):
        """For docstring of this function, see :func:`~taichi_forge.profiler.set_kernel_profiler_metrics`."""
        if self._check_not_turned_on_with_warning_message():
            return None
        self._metric_list = metric_list
        metric_name_list = [metric.name for metric in metric_list]
        self.clear_info()
        impl.get_runtime().prog.reinit_kernel_profiler_with_metrics(metric_name_list)

        return None

    @contextmanager
    def collect_metrics_in_context(self, metric_list=default_cupti_metrics):
        """This function is not exposed to user now.

        For usage of this function, see :func:`~taichi_forge.profiler.collect_kernel_profiler_metrics`.
        """
        if self._check_not_turned_on_with_warning_message():
            return None
        self.set_metrics(metric_list)
        yield self
        self.set_metrics()  # back to default metric list

        return None

    # mode of print_info
    COUNT = "count"  # print the statistical results (min,max,avg time) of Taichi kernels.
    TRACE = "trace"  # print the records of launched Taichi kernels with specific profiling metrics (time, memory load/store and core utilization etc.)

    def print_info(self, mode=COUNT):
        """Print the profiling results of Taichi kernels.

        For usage of this function, see :func:`~taichi_forge.profiler.print_kernel_profiler_info`.

        Args:
            mode (str): the way to print profiling results.
        """
        if self._check_not_turned_on_with_warning_message():
            return None
        self._update_records()  # kernel records
        self._count_statistics()  # statistics results

        coverage = self._coverage()
        if not coverage.complete:
            print(
                f"Kernel profiler coverage: {coverage.status} "
                f"({', '.join(coverage.reasons)}); recorded tasks only."
            )
        if coverage.sample_every > 1:
            print(f"Sampling one per {coverage.sample_every} eligible intervals. Totals are unscaled.")
        if coverage.recorded_graphs:
            print(
                f"CUDA Graph aggregate timing: {coverage.recorded_graphs} replays, "
                f"{coverage.graph_time_seconds:.6f} s; "
                f"total time complete: {coverage.total_time_complete}."
            )

        # COUNT mode (default) : print statistics of all kernel
        if mode == self.COUNT:
            self._print_statistics_info()
        # TRACE mode : print records of launched kernel
        elif mode == self.TRACE:
            self._print_kernel_info()
        else:
            raise ValueError("Arg `mode` must be of type 'str', and has the value 'count' or 'trace'.")

        return None

    # private methods
    def _check_not_turned_on_with_warning_message(self):
        if self._profiling_mode is False:
            _ti_core.warn("use 'ti.init(kernel_profiler = True)' to turn on KernelProfiler.")
            return True
        return False

    def _clear_frontend(self):
        """Clear member variables in :class:`~taichi_forge.profiler.kernel_profiler.KernelProfiler`.

        Note:
            The values of ``self._profiling_mode`` and ``self._metric_list`` will not be cleared.
        """
        self._total_time_ms = 0.0
        self._traced_records.clear()
        self._statistical_results.clear()

    def _update_records(self):
        """Acquires kernel records from a backend."""
        impl.get_runtime().prog.sync_kernel_profiler()
        impl.get_runtime().prog.update_kernel_profiler()
        self._clear_frontend()
        self._traced_records = impl.get_runtime().prog.get_kernel_profiler_records()

    def _count_statistics(self):
        """Counts the statistics of launched kernels during the profiling period.

        The profiling records with the same kernel name are counted as a profiling result.
        """
        for record in self._traced_records:
            if self._statistical_results.get(record.name) is None:
                self._statistical_results[record.name] = StatisticalResult(record.name)
            self._statistical_results[record.name].insert_record(record.kernel_time)
            self._total_time_ms += record.kernel_time
        self._statistical_results = {
            k: v
            for k, v in sorted(
                self._statistical_results.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        }

    def _make_table_header(self, mode):
        header_str = f"Kernel Profiler({mode}, {self._profiling_toolkit})"
        arch_name = f" @ {_ti_core.arch_name(impl.current_cfg().arch).upper()}"
        device_name = impl.get_runtime().prog.get_kernel_profiler_device_name()
        if len(device_name) > 1:  # default device_name = ' '
            device_name = " on " + device_name
        return header_str + arch_name + device_name

    def _print_statistics_info(self):
        """Print statistics of launched kernels during the profiling period."""

        # headers
        table_header = self._make_table_header("count")
        column_header = "[      %     total   count |      min       avg       max   ] Kernel name"
        # partition line
        line_length = max(len(column_header), len(table_header))
        outer_partition_line = "=" * line_length
        inner_partition_line = "-" * line_length

        # message in one line
        string_list = []
        values_list = []
        for key in self._statistical_results:
            result = self._statistical_results[key]
            fraction = result.total_time / self._total_time_ms * 100.0 if self._total_time_ms else 0.0
            string_list.append("[{:6.2f}% {:7.3f} s {:6d}x |{:9.3f} {:9.3f} {:9.3f} ms] {}")
            values_list.append(
                [
                    fraction,
                    result.total_time / 1000.0,
                    result.counter,
                    result.min_time,
                    result.total_time / result.counter,  # avg_time
                    result.max_time,
                    result.name,
                ]
            )

        # summary
        summary_line = "Sum of recorded intervals: "
        summary_line += f"{self._total_time_ms/1000:7.3f} s   "
        summary_line += f"number of results: {len(self._statistical_results)}"

        # print
        print(outer_partition_line)
        print(table_header)
        print(outer_partition_line)
        print(column_header)
        print(inner_partition_line)
        result_num = len(self._statistical_results)
        for idx in range(result_num):
            print(string_list[idx].format(*values_list[idx]))
        print(inner_partition_line)
        print(summary_line)
        print(outer_partition_line)

    def _print_kernel_info(self):
        """Print a list of launched kernels during the profiling period."""
        if not self._traced_records:
            print("Number of records:  0")
            return
        metric_list = self._metric_list
        values_num = len(self._traced_records[0].metric_values)

        # We currently get kernel attributes through CUDA Driver API,
        # there is no corresponding implementation in other backends yet.
        # Profiler dose not print invalid kernel attributes info for now.
        kernel_attribute_state = self._traced_records[0].register_per_thread > 0

        # headers
        table_header = self._make_table_header("trace")
        column_header = "[      record | duration    |"
        if kernel_attribute_state:
            column_header += "   regs  |   shared mem | grid size | block size | occupancy |"  # kernel_attributes
        for idx in range(values_num):
            column_header += metric_list[idx].header + "|"
        column_header = (column_header + "] Kernel name").replace("|]", "]")

        # partition line
        line_length = max(len(column_header), len(table_header))
        outer_partition_line = "=" * line_length
        inner_partition_line = "-" * line_length

        # message in one line: formatted_str.format(*values)
        string_list = []
        values_list = []
        for index, record in enumerate(self._traced_records):
            formatted_str = "[{:12d} |{:9.3f} ms |"
            values = [index, record.kernel_time]
            if kernel_attribute_state:
                formatted_str += "    {:4d} | {:6d} bytes |    {:6d} |     {:6d} | {:2d} blocks |"
                values += [
                    record.register_per_thread,
                    record.shared_mem_per_block,
                    record.grid_size,
                    record.block_size,
                    record.active_blocks_per_multiprocessor,
                ]
            for idx in range(values_num):
                formatted_str += metric_list[idx].val_format + "|"
                values += [record.metric_values[idx] * metric_list[idx].scale]
            formatted_str += "] {}"
            values.append(record.name)
            string_list.append(formatted_str.replace("|]", "]"))
            values_list.append(values)

        # print
        print(outer_partition_line)
        print(table_header)
        print(outer_partition_line)
        print(column_header)
        print(inner_partition_line)
        record_num = len(self._traced_records)
        for idx in range(record_num):
            print(string_list[idx].format(*values_list[idx]))
        print(inner_partition_line)
        print(f"Number of records:  {len(self._traced_records)}")
        print(outer_partition_line)


_ti_kernel_profiler = KernelProfiler()


def get_default_kernel_profiler():
    """We have only one :class:`~taichi_forge.profiler.kernelprofiler.KernelProfiler` instance(i.e. ``_ti_kernel_profiler``) now.

    For ``KernelProfiler`` using ``CuptiToolkit``, GPU devices can only work in a certain configuration.
    Profiling mode and metrics are configured by the host(CPU) via CUPTI APIs, and device(GPU) will use
    its counter registers to collect specific metrics.
    So if there are multiple instances of ``KernelProfiler``, the device will work in the latest configuration,
    the profiling configuration of other instances will be changed as a result.
    For data retention purposes, multiple instances will be considered in the future.
    """
    return _ti_kernel_profiler


def print_kernel_profiler_info(mode="count"):
    """Print the profiling results of Taichi kernels.

    To enable this profiler, set ``kernel_profiler=True`` in ``ti.init()``.
    ``'count'`` mode: print the statistics (min,max,avg time) of launched kernels,
    ``'trace'`` mode: print the records of launched kernels with specific profiling metrics (time, memory load/store and core utilization etc.),
    and defaults to ``'count'``.

    Args:
        mode (str): the way to print profiling results.

    Example::

        >>> import taichi_forge as ti

        >>> ti.init(ti.cpu, kernel_profiler=True)
        >>> var = ti.field(ti.f32, shape=1)

        >>> @ti.kernel
        >>> def compute():
        >>>     var[0] = 1.0

        >>> compute()
        >>> ti.profiler.print_kernel_profiler_info()
        >>> # equivalent calls :
        >>> # ti.profiler.print_kernel_profiler_info('count')

        >>> ti.profiler.print_kernel_profiler_info('trace')

    Note:
        Currently the result of `KernelProfiler` could be incorrect on OpenGL
        backend due to its lack of support for `ti.sync()`.

        For advanced mode of `KernelProfiler`, please visit https://docs.taichi-lang.org/docs/profiler#advanced-mode.
    """
    get_default_kernel_profiler().print_info(mode)


def query_kernel_profiler_info(name):
    """Query kernel elapsed time(min,avg,max) on devices using the kernel name.

    To enable this profiler, set `kernel_profiler=True` in `ti.init`.

    Args:
        name (str): kernel name.

    Returns:
        KernelProfilerQueryResult (class): with member variables(counter, min, max, avg)

    Example::

        >>> import taichi_forge as ti

        >>> ti.init(ti.cpu, kernel_profiler=True)
        >>> n = 1024*1024
        >>> var = ti.field(ti.f32, shape=n)

        >>> @ti.kernel
        >>> def fill():
        >>>     for i in range(n):
        >>>         var[i] = 0.1

        >>> fill()
        >>> ti.profiler.clear_kernel_profiler_info() #[1]
        >>> for i in range(100):
        >>>     fill()
        >>> query_result = ti.profiler.query_kernel_profiler_info(fill.__name__) #[2]
        >>> print("kernel executed times =",query_result.counter)
        >>> print("kernel elapsed time(min_in_ms) =",query_result.min)
        >>> print("kernel elapsed time(max_in_ms) =",query_result.max)
        >>> print("kernel elapsed time(avg_in_ms) =",query_result.avg)

    Note:
        [1] To get the correct result, query_kernel_profiler_info() must be used in conjunction with
        clear_kernel_profiler_info().

        [2] Currently the result of `KernelProfiler` could be incorrect on OpenGL
        backend due to its lack of support for `ti.sync()`.
    """
    return get_default_kernel_profiler().query_info(name)


def clear_kernel_profiler_info():
    """Clear all KernelProfiler records."""
    get_default_kernel_profiler().clear_info()


def get_kernel_profiler_total_time():
    """Get elapsed time of all kernels recorded in KernelProfiler.

    Returns:
        time (float): total time in second.
    """
    return get_default_kernel_profiler().get_total_time()


def kernel_profiler_summary(*, include_names=False, include_records=False):
    """Collect recorded intervals by task, waiting for pending timings.

    Labels and task names can contain application text and are opt-in.
    Durations are unscaled sums even when sampling or streams overlap.
    include_records adds individual durations in collection order. These
    are the same samples as intervals, never a second set of measurements.
    A null sum means there was no measured interval. Collection errors
    propagate to direct callers. Use runtime.diagnostic_report for triage.
    """
    from dataclasses import asdict

    profiler = get_default_kernel_profiler()
    coverage = profiler.get_coverage()
    n = coverage.recorded_tasks + coverage.recorded_graphs
    result = dict(coverage=asdict(coverage), intervals=[], recorded_intervals=n, sum_ms=None,
                  duration_domain=None, window_state="disabled", replay_path="unknown")
    if include_records:
        result["records"] = []
    if coverage.status == "disabled":
        return result
    cfg = getattr(impl.get_runtime().prog, "_kernel_profiler_config", dict)()
    if coverage.backend == "vulkan":
        result["timestamp_valid_bits"] = cfg.get("timestamp_valid_bits")
        result["timestamp_period_ns"] = cfg.get("timestamp_period_ns")
        # Eligibility can change even if no native launch remains to count.
        result["replay_path"] = "task_profiling_can_inhibit_replay"
    elif coverage.recorded_graphs:
        result["replay_path"] = "native_replay_observed"
    elif coverage.backend in ("x64", "arm64"):
        result["replay_path"] = "not_applicable"
    if "timestamp_unavailable" in coverage.reasons:
        state = "unsupported"
    elif coverage.failed_submissions:
        state = "submission_failed"
    elif n:
        state = "recorded"
    elif coverage.sampling_opportunities and coverage.sample_every > 1:
        state = "not_sampled"
    elif coverage.program_domain is None:
        state = "unknown"
    elif any((coverage.kernel_submissions, coverage.graph_submissions, coverage.backend_graph_launches,
              coverage.native_submissions, coverage.sampling_opportunities)):
        state = "unobserved"
    else:
        state = "empty"
    result["window_state"] = state
    profiler._count_statistics()
    result["duration_domain"] = {
        "cuda": "cuda_event" if coverage.toolkit == "default" else coverage.toolkit,
        "vulkan": "vulkan_timestamp",
        "x64": "host_wall",
        "arm64": "host_wall",
    }.get(coverage.backend, "unknown")
    if n:
        result["sum_ms"] = profiler._total_time_ms
    if include_records:
        for record in profiler._traced_records:
            row = dict(kind="graph_replay" if record.name == _CUDA_GRAPH_RECORD else "task",
                       duration_ms=record.kernel_time)
            if include_names:
                row["name"] = record.name
            result["records"].append(row)
    for record in profiler._statistical_results.values():
        row = {
            "kind": "graph_replay" if record.name == _CUDA_GRAPH_RECORD else "task",
            "count": record.counter,
            "min_ms": record.min_time,
            "mean_ms": record.total_time / record.counter,
            "max_ms": record.max_time,
            "sum_ms": record.total_time,
        }
        if include_names:
            row["name"] = record.name
        result["intervals"].append(row)
    return result


def get_kernel_profiler_coverage():
    """Describe timing coverage since the last clear (or Program creation).

    CUDA Graph replay currently bypasses per-task timing. For Graph-only work,
    ``status`` is ``unsupported``; mixed recorded/unrecorded work is ``partial``.
    Call ``ti.sync()`` and inspect ``complete`` and ``reasons`` before interpreting
    counts or total time.
    Clearing the profiler also starts a new coverage interval. This query syncs
    profiler records; it does not instrument Graph nodes or read device counts.
    """
    return get_default_kernel_profiler().get_coverage()


def set_kernel_profiler_toolkit(toolkit_name="default"):
    """Set the toolkit used by KernelProfiler.

    Currently, we only support toolkits: ``'default'`` and ``'cupti'``.

    Args:
        toolkit_name (str): string of toolkit name.

    Returns:
        status (bool): whether the setting is successful or not.

    Example::

        >>> import taichi_forge as ti

        >>> ti.init(arch=ti.cuda, kernel_profiler=True)
        >>> x = ti.field(ti.f32, shape=1024*1024)

        >>> @ti.kernel
        >>> def fill():
        >>>     for i in x:
        >>>         x[i] = i

        >>> ti.profiler.set_kernel_profiler_toolkit('cupti')
        >>> for i in range(100):
        >>>     fill()
        >>> ti.profiler.print_kernel_profiler_info()

        >>> ti.profiler.set_kernel_profiler_toolkit('default')
        >>> for i in range(100):
        >>>     fill()
        >>> ti.profiler.print_kernel_profiler_info()
    """
    return get_default_kernel_profiler().set_toolkit(toolkit_name)


def set_kernel_profiler_metrics(metric_list=default_cupti_metrics):
    """Set metrics that will be collected by the CUPTI toolkit.

    Args:
        metric_list (list): a list of :class:`~taichi_forge.profiler.CuptiMetric()` instances, default value: :data:`~taichi_forge.profiler.kernel_metrics.default_cupti_metrics`.

    Example::

        >>> import taichi_forge as ti

        >>> ti.init(kernel_profiler=True, arch=ti.cuda)
        >>> ti.profiler.set_kernel_profiler_toolkit('cupti')
        >>> num_elements = 128*1024*1024

        >>> x = ti.field(ti.f32, shape=num_elements)
        >>> y = ti.field(ti.f32, shape=())
        >>> y[None] = 0

        >>> @ti.kernel
        >>> def reduction():
        >>>     for i in x:
        >>>         y[None] += x[i]

        >>> # In the case of not parameter, Taichi will print its pre-defined metrics list
        >>> ti.profiler.get_predefined_cupti_metrics()
        >>> # get Taichi pre-defined metrics
        >>> profiling_metrics = ti.profiler.get_predefined_cupti_metrics('shared_access')

        >>> global_op_atom = ti.profiler.CuptiMetric(
        >>>     name='l1tex__t_set_accesses_pipe_lsu_mem_global_op_atom.sum',
        >>>     header=' global.atom ',
        >>>     format='    {:8.0f} ')
        >>> # add user defined metrics
        >>> profiling_metrics += [global_op_atom]

        >>> # metrics setting will be retained until the next configuration
        >>> ti.profiler.set_kernel_profiler_metrics(profiling_metrics)
        >>> for i in range(16):
        >>>     reduction()
        >>> ti.profiler.print_kernel_profiler_info('trace')

    Note:
        Metrics setting will be retained until the next configuration.
    """
    get_default_kernel_profiler().set_metrics(metric_list)


@contextmanager
def collect_kernel_profiler_metrics(metric_list=default_cupti_metrics):
    """Set temporary metrics that will be collected by the CUPTI toolkit within this context.

    Args:
        metric_list (list): a list of :class:`~taichi_forge.profiler.CuptiMetric()` instances, default value: :data:`~taichi_forge.profiler.kernel_metrics.default_cupti_metrics`.

    Example::

        >>> import taichi_forge as ti

        >>> ti.init(kernel_profiler=True, arch=ti.cuda)
        >>> ti.profiler.set_kernel_profiler_toolkit('cupti')
        >>> num_elements = 128*1024*1024

        >>> x = ti.field(ti.f32, shape=num_elements)
        >>> y = ti.field(ti.f32, shape=())
        >>> y[None] = 0

        >>> @ti.kernel
        >>> def reduction():
        >>>     for i in x:
        >>>         y[None] += x[i]

        >>> # In the case of not parameter, Taichi will print its pre-defined metrics list
        >>> ti.profiler.get_predefined_cupti_metrics()
        >>> # get Taichi pre-defined metrics
        >>> profiling_metrics = ti.profiler.get_predefined_cupti_metrics('device_utilization')

        >>> global_op_atom = ti.profiler.CuptiMetric(
        >>>     name='l1tex__t_set_accesses_pipe_lsu_mem_global_op_atom.sum',
        >>>     header=' global.atom ',
        >>>     format='    {:8.0f} ')
        >>> # add user defined metrics
        >>> profiling_metrics += [global_op_atom]

        >>> # metrics setting is temporary, and will be clear when exit from this context.
        >>> with ti.profiler.collect_kernel_profiler_metrics(profiling_metrics):
        >>>     for i in range(16):
        >>>         reduction()
        >>>     ti.profiler.print_kernel_profiler_info('trace')

    Note:
        The configuration of the ``metric_list`` will be clear when exit from this context.
    """
    get_default_kernel_profiler().set_metrics(metric_list)
    yield get_default_kernel_profiler()
    get_default_kernel_profiler().set_metrics()


__all__ = [
    "clear_kernel_profiler_info",
    "collect_kernel_profiler_metrics",
    "get_kernel_profiler_total_time",
    "get_kernel_profiler_coverage",
    "kernel_profiler_summary",
    "KernelProfilerCoverage",
    "print_kernel_profiler_info",
    "query_kernel_profiler_info",
    "set_kernel_profiler_metrics",
    "set_kernel_profiler_toolkit",
]
